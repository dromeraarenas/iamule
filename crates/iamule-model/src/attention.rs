//! Attention over a conversation of any length: the heads that share a key
//! head are grouped instead of copying the keys for each (GQA), and a long
//! call goes through the keys in blocks, with a running softmax, so no tensor
//! grows with the square of the conversation.

use candle_core::{CpuStorage, D, DType, Layout, Result, Storage, Tensor};

use crate::cached_attention::{CachedHeads, Shape, attend_cached};
use crate::stage::ROWWISE_MAX;

/// Keys per block in a long call.
pub(crate) const KEY_BLOCK: usize = 1024;

/// `q` (batch, heads, l, head_dim, f32) attends to `k` (batch, kv_heads,
/// offset + l, head_dim) and `v` (batch, kv_heads, offset + l, value_dim), in
/// any float type (the cache keeps f16), causally: row `i` sees the keys up to
/// `offset + i`. Gives (batch, heads, l, value_dim) in f32. (Values are as wide
/// as the keys in Qwen; in latent attention they are the first part of each
/// key.) The keys are turned into f32 a block at a time in a long
/// call, so no f32 copy of the whole cache is made there.
///
/// Up to [`ROWWISE_MAX`] rows, each row is computed alone against exactly the
/// keys it sees, so its bits do not depend on how the positions were split
/// into calls: a single matmul over the batch sums in an order that depends on
/// its shape, and the quantized layers downstream turn that rounding noise into
/// visible differences, enough to flip a close call between tokens. On the
/// CPU, against the f16 cache, that is `cached_attention`, which reads the
/// cache once without copying it to f32; otherwise (a GPU, f32 keys), a
/// matmul per row. Longer
/// calls (a prefill) go by blocks of [`KEY_BLOCK`] keys; every way of
/// generating starts with the same prefill, so nothing compares against
/// another split of it.
pub(crate) fn attend(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    offset: usize,
    scale: f64,
) -> Result<Tensor> {
    attend_with(q, k, v, offset, scale, None, None, 0)
}

/// [`attend`] with an optional sliding window and attention sinks. A block
/// whose `window` is set hides every key whose distance from the query
/// position is `window` or more. `sinks`, when set, is one learned logit per
/// query head (`(num_heads,)`): a virtual key of that score with a zero value
/// is appended to each row, so it takes part of the softmax mass and lowers
/// the weight of the real keys (the "attention sinks" of Spark and Flint).
///
/// `key_start` is the absolute position of the first key in `k` (0 when `k`
/// holds the whole conversation; `len - window` for a ring that keeps only
/// the last `window` keys). Row `i` narrows `k` to its own window — the keys
/// `offset + 1 - window`; by subtracting that base, so a relative view (the
/// ring) is indexed correctly.
#[allow(clippy::too_many_arguments)] // window, sinks and key_start are independent knobs of the row path
pub(crate) fn attend_with(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    offset: usize,
    scale: f64,
    window: Option<usize>,
    sinks: Option<&Tensor>,
    key_start: usize,
) -> Result<Tensor> {
    let (b, heads, l, d) = q.dims4()?;
    let (kv_heads, dv) = (k.dim(1)?, v.dim(3)?);
    let groups = heads / kv_heads;
    // Heads `kv·groups..(kv+1)·groups` share key head `kv`.
    let grouped = |rows: &Tensor, n: usize| rows.reshape((b, kv_heads, groups * n, d));
    let ungrouped = |out: Tensor, n: usize| out.reshape((b, heads, n, dv));
    // The f16 cache fast path applies only to plain (no window, no sinks)
    // short calls whose keys start at 0; everything else goes row by row.
    if window.is_none()
        && sinks.is_none()
        && key_start == 0
        && l <= ROWWISE_MAX
        && let Some(out) = attend_cached_f16(q, k, v, offset, scale)?
    {
        return Ok(out);
    }
    // Windowed attention, or attention with sinks, always goes row by row:
    // each row narrows the keys to its own window and appends its sink, so no
    // block of keys is ever fully hidden for a row (the running-softmax block
    // path assumes every row sees key 0, which a sliding window breaks). The
    // cost is O(l · window), fine for a window.
    if l <= ROWWISE_MAX || window.is_some() || sinks.is_some() {
        let (k, v) = (k.to_dtype(DType::F32)?, v.to_dtype(DType::F32)?);
        let sink: Option<Tensor> = match sinks {
            Some(s) => {
                let s = s.to_dtype(DType::F32)?.reshape((1, kv_heads, groups, 1))?;
                Some(s.broadcast_as((b, kv_heads, groups, 1))?.contiguous()?)
            }
            None => None,
        };
        let mut rows = Vec::with_capacity(l);
        for i in 0..l {
            let pos = offset + i;
            let visible = pos + 1;
            let win_start_abs = window.map_or(0, |w| visible.saturating_sub(w));
            let k_start = win_start_abs.max(key_start) - key_start;
            let take = visible - key_start - k_start;
            let q = grouped(&q.narrow(2, i, 1)?.contiguous()?, 1)?;
            let k = k.narrow(2, k_start, take)?;
            let v = v.narrow(2, k_start, take)?;
            let mut scores = (q.matmul(&k.t()?)? * scale)?; // (b, kv, groups, take)
            let take_real = take;
            if let Some(sink) = &sink {
                scores = Tensor::cat(&[&scores, sink], 3)?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            // Drop the sink's weight before the matmul: its value is zero, so
            // it would add nothing and only widen `probs` past `v`.
            let probs_real = if sink.is_some() {
                // Contiguous: the CUDA matmul refuses the strided view.
                probs.narrow(3, 0, take_real)?.contiguous()?
            } else {
                probs
            };
            rows.push(ungrouped(probs_real.matmul(&v)?, 1)?);
        }
        return Tensor::cat(&rows, 2);
    }

    // Scaled once; the keys a block at a time, with a running softmax: per
    // row, the largest score so far, the sum of the exponentials and the sum
    // of the values they weigh.
    let q = (grouped(&q.contiguous()?, l)? * scale)?;
    let n = offset + l;
    let scores_from = |start: usize| -> Result<(Tensor, Tensor)> {
        let len = KEY_BLOCK.min(n - start);
        let kb = k.narrow(2, start, len)?.to_dtype(DType::F32)?;
        let vb = v.narrow(2, start, len)?.to_dtype(DType::F32)?;
        let mut scores = q.matmul(&kb.t()?)?;
        // Only blocks reaching past the first new position need the mask,
        // the same for every group of heads.
        if start + len > offset + 1 {
            scores = scores
                .reshape((b, kv_heads, groups, l, len))?
                .broadcast_add(&causal(l, offset, start, len, q.device())?)?
                .reshape((b, kv_heads, groups * l, len))?;
        }
        Ok((scores, vb))
    };
    // Key 0 is in the first block and every row sees it, so every row has a
    // finite maximum from there on.
    let (scores, vb) = scores_from(0)?;
    let mut max = scores.max_keepdim(D::Minus1)?;
    let p = scores.broadcast_sub(&max)?.exp()?;
    let mut sum = p.sum_keepdim(D::Minus1)?;
    let mut acc = p.matmul(&vb)?;
    for start in (KEY_BLOCK..n).step_by(KEY_BLOCK) {
        let (scores, vb) = scores_from(start)?;
        let new_max = max.maximum(&scores.max_keepdim(D::Minus1)?)?;
        let p = scores.broadcast_sub(&new_max)?.exp()?;
        // What was summed so far, rescaled to the new maximum.
        let rescale = (&max - &new_max)?.exp()?;
        sum = ((sum * &rescale)? + p.sum_keepdim(D::Minus1)?)?;
        acc = (acc.broadcast_mul(&rescale)? + p.matmul(&vb)?)?;
        max = new_max;
    }
    ungrouped(acc.broadcast_div(&sum)?, l)
}

/// A short call (at most [`ROWWISE_MAX`] rows) against the f16 cache on the
/// CPU, by `attend_cached`; `None` when the call does not fit it (another
/// device or type, a batch, keys or values whose rows are not contiguous or
/// overlap, or K and V not holding exactly `offset + rows` positions: then the
/// matmul per row says what is wrong). The values may be a narrower view of
/// the keys' rows, as latent attention reads them.
fn attend_cached_f16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    offset: usize,
    scale: f64,
) -> Result<Option<Tensor>> {
    let (b, heads, rows, key_dim) = q.dims4()?;
    let f16 = |t: &Tensor| t.dtype() == DType::F16;
    if !q.device().is_cpu() || b != 1 || q.dtype() != DType::F32 || !f16(k) || !f16(v) {
        return Ok(None);
    }
    let positions = offset + rows;
    let (kv_heads, value_dim) = (k.dim(1)?, v.dim(3)?);
    let held = |t: &Tensor, width| {
        t.dims4()
            .is_ok_and(|d| d == (1, kv_heads, positions, width))
    };
    if rows == 0
        || kv_heads == 0
        || heads % kv_heads != 0
        || !held(k, key_dim)
        || !held(v, value_dim)
    {
        return Ok(None);
    }
    let (ks, kl) = k.storage_and_layout();
    let (vs, vl) = v.storage_and_layout();
    let heads_of = |storage, layout, width| cached_heads(storage, layout, positions, width);
    let (Some(kh), Some(vh)) = (heads_of(&ks, kl, key_dim), heads_of(&vs, vl, value_dim)) else {
        return Ok(None);
    };
    let shape = Shape {
        heads,
        kv_heads,
        rows,
        key_dim,
        value_dim,
    };
    let queries = q.flatten_all()?.to_vec1::<f32>()?;
    let out = attend_cached(&queries, kh, vh, shape, offset, scale as f32);
    Ok(Some(Tensor::from_vec(
        out,
        (1, heads, rows, value_dim),
        q.device(),
    )?))
}

/// The f16 data of a cache view (batch 1) of `positions` rows of `width` per
/// head: each row contiguous, the rows and the heads apart. A row may be
/// wider than the view (latent attention's values, the start of each key
/// row).
fn cached_heads<'a>(
    storage: &'a Storage,
    layout: &Layout,
    positions: usize,
    width: usize,
) -> Option<CachedHeads<'a>> {
    let Storage::Cpu(CpuStorage::F16(data)) = storage else {
        return None;
    };
    let &[_, head_stride, row_stride, 1] = layout.stride() else {
        return None;
    };
    let apart = row_stride >= width && head_stride >= (positions - 1) * row_stride + width;
    apart.then(|| CachedHeads {
        data: &data[layout.start_offset()..],
        head_stride,
        row_stride,
    })
}

/// The causal mask of keys `start..start + len` for the positions
/// `offset..offset + l`, (l, len), made on the device: 0 where a position
/// sees the key, minus infinity where it does not. The block path (a long
/// prefill) never runs with a window: windowed attention goes row by row in
/// `attend_with`, so this mask is the plain causal one.
fn causal(
    l: usize,
    offset: usize,
    start: usize,
    len: usize,
    device: &candle_core::Device,
) -> Result<Tensor> {
    let positions = Tensor::arange(offset as u32, (offset + l) as u32, device)?.reshape((l, 1))?;
    let keys = Tensor::arange(start as u32, (start + len) as u32, device)?.reshape((1, len))?;
    let seen = Tensor::zeros((l, len), DType::F32, device)?;
    let hidden = Tensor::full(f32::NEG_INFINITY, (l, len), device)?;
    keys.broadcast_le(&positions)?.where_cond(&seen, &hidden)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_transformers::utils::repeat_kv;

    use crate::kv::LayerKv;
    use crate::testing::{bits, rows};

    fn random(dims: (usize, usize, usize, usize), seed: u64) -> Tensor {
        rows(dims.0 * dims.1 * dims.2, dims.3, seed)
            .reshape(dims)
            .unwrap()
    }

    /// Every head against every key it may see, through the whole matrix.
    fn naive(q: &Tensor, k: &Tensor, v: &Tensor, offset: usize, scale: f64) -> Tensor {
        naive_windowed(q, k, v, offset, scale, None)
    }

    /// `naive` with an optional sliding window: a row hides every key whose
    /// distance from it is `window` or more, in addition to the causal mask.
    fn naive_windowed(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        offset: usize,
        scale: f64,
        window: Option<usize>,
    ) -> Tensor {
        let (_, heads, l, _) = q.dims4().unwrap();
        let (_, kv_heads, n, _) = k.dims4().unwrap();
        let k = repeat_kv(k.clone(), heads / kv_heads)
            .unwrap()
            .contiguous()
            .unwrap();
        let v = repeat_kv(v.clone(), heads / kv_heads)
            .unwrap()
            .contiguous()
            .unwrap();
        let mask: Vec<f32> = (0..l)
            .flat_map(|i| {
                let pos = offset + i;
                (0..n).map(move |j| {
                    let causal = j <= pos;
                    let within = window.is_none_or(|w| pos - j < w);
                    if causal && within {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect();
        let mask = Tensor::from_vec(mask, (1, 1, l, n), &Device::Cpu).unwrap();
        let scores = (q.matmul(&k.t().unwrap()).unwrap() * scale)
            .unwrap()
            .broadcast_add(&mask)
            .unwrap();
        candle_nn::ops::softmax_last_dim(&scores)
            .unwrap()
            .matmul(&v)
            .unwrap()
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar()
            .unwrap()
    }

    /// 8 heads over 2 kv heads, head_dim 16.
    fn case(offset: usize, l: usize, seed: u64) -> (Tensor, Tensor, Tensor) {
        (
            random((1, 8, l, 16), seed),
            random((1, 2, offset + l, 16), seed + 1),
            random((1, 2, offset + l, 16), seed + 2),
        )
    }

    const SCALE: f64 = 0.25;

    #[test]
    fn blocks_give_what_the_whole_matrix_gives() {
        for (offset, l) in [(0, 40), (3000, 40), (0, 1100), (1500, 700)] {
            let (q, k, v) = case(offset, l, offset as u64 + l as u64);
            let got = attend(&q, &k, &v, offset, SCALE).unwrap();
            assert_eq!(got.dims4().unwrap(), (1, 8, l, 16));
            let diff = max_abs_diff(&got, &naive(&q, &k, &v, offset, SCALE));
            assert!(diff < 1e-5, "offset {offset} l {l}: {diff}");
        }
    }

    #[test]
    fn single_rows_give_what_the_whole_matrix_gives() {
        for l in [1, ROWWISE_MAX] {
            let (q, k, v) = case(2000, l, 9);
            let diff = max_abs_diff(
                &attend(&q, &k, &v, 2000, SCALE).unwrap(),
                &naive(&q, &k, &v, 2000, SCALE),
            );
            assert!(diff < 1e-5, "l {l}: {diff}");
        }
    }

    #[test]
    fn windowed_attention_matches_naive_past_the_window() {
        // A short prefill and a decoding step, both with a window small enough
        // to drop keys the causal mask would have kept. Windowed attention
        // always goes row by row in `attend_with` (the block path assumes
        // every row sees key 0), so every case here takes that path.
        for (offset, l, window) in [
            (0, 40, 8),
            (2000, ROWWISE_MAX, 16),
            (1500, 700, 64),
            (3000, 40, 32),
        ] {
            let (q, k, v) = case(offset, l, offset as u64 + l as u64);
            let got = attend_with(&q, &k, &v, offset, SCALE, Some(window), None, 0).unwrap();
            assert_eq!(got.dims4().unwrap(), (1, 8, l, 16));
            let want = naive_windowed(&q, &k, &v, offset, SCALE, Some(window));
            let diff = max_abs_diff(&got, &want);
            assert!(diff < 1e-5, "offset {offset} l {l} window {window}: {diff}");
        }
        // A window that covers the whole conversation matches plain attention.
        let (q, k, v) = case(2000, 5, 7);
        let diff = max_abs_diff(
            &attend_with(&q, &k, &v, 2000, SCALE, Some(4096), None, 0).unwrap(),
            &naive(&q, &k, &v, 2000, SCALE),
        );
        assert!(diff < 1e-5, "wide window: {diff}");
    }

    #[test]
    fn sinks_lower_the_attention_mass() {
        let (q, k, v) = case(300, 5, 7);
        let no_sink = attend_with(&q, &k, &v, 300, SCALE, None, None, 0).unwrap();
        // A large positive sink per query head takes most of the softmax mass,
        // so the output (which gets no value from the sink) shrinks toward zero.
        let sinks = Tensor::full(20.0f32, (8,), &Device::Cpu).unwrap();
        let with_sink = attend_with(&q, &k, &v, 300, SCALE, None, Some(&sinks), 0).unwrap();
        let mass = |t: &Tensor| {
            t.abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .sum::<f32>()
        };
        assert!(
            mass(&with_sink) < mass(&no_sink) * 0.1,
            "sinks did not lower the mass: {} vs {}",
            mass(&with_sink),
            mass(&no_sink)
        );
        // A very negative sink changes almost nothing: it takes no mass.
        let neg = Tensor::full(-20.0f32, (8,), &Device::Cpu).unwrap();
        let with_neg = attend_with(&q, &k, &v, 300, SCALE, None, Some(&neg), 0).unwrap();
        let diff = max_abs_diff(&with_neg, &no_sink);
        assert!(diff < 1e-3, "negative sink changed the output: {diff}");
    }

    #[test]
    fn attend_with_indexes_a_relative_ring_view() {
        // The ring returns only the last `window` keys, numbered from 0, so
        // `attend_with` must subtract the absolute index of that first key
        // (`key_start`) when narrowing. Decoding at `offset = 600` with a
        // window of 513 sees the last 513 keys (positions 88..600); without
        // the base it would ask for `narrow(88, 513)` on 513 keys and fail.
        let (offset, l, window) = (600, 1, 513);
        let (q, k_full, v_full) = case(offset, l, 7);
        // The ring view: the last `window` keys, like `LayerKv::keys_values`.
        let key_start = offset + 1 - window;
        let k = k_full
            .narrow(2, key_start, window)
            .unwrap()
            .contiguous()
            .unwrap();
        let v = v_full
            .narrow(2, key_start, window)
            .unwrap()
            .contiguous()
            .unwrap();
        let got = attend_with(&q, &k, &v, offset, SCALE, Some(window), None, key_start).unwrap();
        let want = naive_windowed(&q, &k_full, &v_full, offset, SCALE, Some(window));
        let diff = max_abs_diff(&got, &want);
        assert!(diff < 1e-5, "relative ring view: {diff}");
    }

    /// K and V as `LayerKv` keeps them: f16 buffers with room for 300
    /// positions more, viewed up to the ones held.
    fn cached(k: &Tensor) -> Tensor {
        let (b, h, n, d) = k.dims4().unwrap();
        let room = Tensor::cat(&[k, &random((b, h, 300, d), 99)], 2).unwrap();
        room.to_dtype(DType::F16).unwrap().narrow(2, 0, n).unwrap()
    }

    #[test]
    fn f16_cache_rows_give_what_the_whole_matrix_gives() {
        // 250: the longer calls end past key 256, a chunk border.
        for offset in [0, 250, 300, 2000] {
            for l in [1, 5, ROWWISE_MAX] {
                let (q, k, v) = case(offset, l, 7);
                let (k, v) = (cached(&k), cached(&v));
                let f32s = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
                let diff = max_abs_diff(
                    &attend(&q, &k, &v, offset, SCALE).unwrap(),
                    &naive(&q, &f32s(&k), &f32s(&v), offset, SCALE),
                );
                assert!(diff < 1e-5, "offset {offset} l {l}: {diff}");
            }
        }
    }

    #[test]
    fn an_f16_cache_goes_through_the_cached_computation() {
        let (q, k, v) = case(2000, 5, 9);
        assert!(
            attend_cached_f16(&q, &cached(&k), &cached(&v), 2000, SCALE)
                .unwrap()
                .is_some()
        );
        // f32 keys (and a GPU) keep the matmul per row.
        assert!(
            attend_cached_f16(&q, &k, &v, 2000, SCALE)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_view_shorter_than_the_call_is_an_error() {
        // The cache holds one position fewer than offset + l: nothing may be
        // read from the room past it, as the matmul per row refuses too.
        let (q, k, v) = case(300, 5, 3);
        let short = |t: &Tensor| cached(&t.narrow(2, 0, 304).unwrap());
        assert!(attend(&q, &short(&k), &short(&v), 300, SCALE).is_err());
    }

    #[test]
    fn a_layer_cache_goes_through_the_cached_computation() {
        // As a conversation leaves it: filled, then grown by a later call.
        let (q, k, v) = case(300, 5, 3);
        let part = |t: &Tensor, from, len| t.narrow(2, from, len).unwrap();
        let mut layer = LayerKv::new(&part(&k, 0, 200), &part(&v, 0, 200), 4096).unwrap();
        layer
            .append(&part(&k, 200, 105), &part(&v, 200, 105))
            .unwrap();
        let (k, v) = layer.keys_values().unwrap();
        assert!(attend_cached_f16(&q, &k, &v, 300, SCALE).unwrap().is_some());
    }

    #[test]
    fn values_narrower_than_the_keys_give_their_own_width() {
        // As latent attention reads its cache: one key head of 96, the values
        // its first 64. Row by row and by blocks, as given and as cached.
        for (offset, l) in [(0, 1), (300, ROWWISE_MAX), (0, 40), (1500, 700)] {
            let q = random((1, 4, l, 96), 11);
            let keys = random((1, 1, offset + l, 96), 12);
            for k in [keys.clone(), cached(&keys)] {
                let v = k.narrow(3, 0, 64).unwrap();
                let got = attend(&q, &k, &v, offset, SCALE).unwrap();
                assert_eq!(got.dims4().unwrap(), (1, 4, l, 64));
                let f32s = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
                let diff = max_abs_diff(&got, &naive(&q, &f32s(&k), &f32s(&v), offset, SCALE));
                assert!(diff < 1e-5, "offset {offset} l {l}: {diff}");
            }
        }
        // The f16 computation reads the values from the start of the key rows;
        // values whose numbers are not contiguous in memory it leaves to the
        // matmul per row.
        let q = random((1, 4, 1, 96), 13);
        let k = cached(&random((1, 1, 301, 96), 14));
        let v = k.narrow(3, 0, 64).unwrap();
        assert!(attend_cached_f16(&q, &k, &v, 300, SCALE).unwrap().is_some());
        let across = cached(&random((1, 1, 64, 301), 15))
            .transpose(2, 3)
            .unwrap();
        assert!(
            attend_cached_f16(&q, &k, &across, 300, SCALE)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn an_mla_layer_cache_goes_through_the_cached_computation() {
        // One latent row of 96 per position, its first 64 the values; filled,
        // then grown by a later call.
        let q = random((1, 4, 5, 96), 3);
        let latent = random((1, 1, 305, 96), 4);
        let part = |from, len| latent.narrow(2, from, len).unwrap();
        let mut layer = LayerKv::new_latent(&part(0, 200), 64, 4096).unwrap();
        layer.append_latent(&part(200, 105)).unwrap();
        let (k, v) = layer.keys_values().unwrap();
        let got = attend_cached_f16(&q, &k, &v, 300, SCALE)
            .unwrap()
            .expect("the cached computation");
        let f32s = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
        let diff = max_abs_diff(&got, &naive(&q, &f32s(&k), &f32s(&v), 300, SCALE));
        assert!(diff < 1e-5, "{diff}");
    }

    #[test]
    fn a_row_is_the_same_alone_or_in_a_short_batch() {
        let offset = 300;
        let (q, k, v) = case(offset, ROWWISE_MAX, 4);
        // As given (f32), and as the cache keeps them (f16 with room left).
        for (k, v) in [(k.clone(), v.clone()), (cached(&k), cached(&v))] {
            let batch = attend(&q, &k, &v, offset, SCALE).unwrap();
            for i in [0, 7, ROWWISE_MAX - 1] {
                let q_i = q.narrow(2, i, 1).unwrap();
                let visible = offset + i + 1;
                let k_i = k.narrow(2, 0, visible).unwrap();
                let v_i = v.narrow(2, 0, visible).unwrap();
                let alone = attend(&q_i, &k_i, &v_i, offset + i, SCALE).unwrap();
                assert_eq!(
                    bits(&alone),
                    bits(&batch.narrow(2, i, 1).unwrap()),
                    "{:?} row {i}",
                    k.dtype()
                );
            }
        }
    }

    /// A decoding step's attention with a long cache, at the shapes of
    /// Qwen3-4B (32 heads over 8, head_dim 128) and of GLM-4.7-Flash's latent
    /// attention (20 heads over one row of 576, the values its first 512), the
    /// cache an f16 buffer with room left, as `LayerKv` keeps it. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn measure_decoding_attention() {
        use std::time::Instant;
        // Model, heads, kv heads, key width, values read from the keys (their
        // width) or from a buffer of their own, layers.
        for (model, heads, kv_heads, dk, prefix, layers) in [
            ("Qwen3-4B", 32, 8, 128, None, 36),
            ("GLM-4.7-Flash", 20, 1, 576, Some(512), 47),
        ] {
            for (n, l) in [(30, 1), (1024, 1), (4096, 1), (4096, 5), (16384, 1)] {
                let buf = |seed| {
                    random((1, kv_heads, n * 3 / 2, dk), seed)
                        .to_dtype(DType::F16)
                        .unwrap()
                        .narrow(2, 0, n)
                        .unwrap()
                };
                let k = buf(1);
                let v = match prefix {
                    Some(width) => k.narrow(3, 0, width).unwrap(),
                    None => buf(2),
                };
                let q = random((1, heads, l, dk), 3);
                let step = || attend(&q, &k, &v, n - l, 0.1).unwrap();
                step();
                let runs = 20;
                let started = Instant::now();
                for _ in 0..runs {
                    step();
                }
                let ms = started.elapsed().as_secs_f64() * 1000.0 / runs as f64;
                println!(
                    "{model} n {n} l {l}: attend {ms:.2} ms per layer, x{layers} layers: {:.0} ms",
                    ms * layers as f64
                );
            }
        }
    }
}
