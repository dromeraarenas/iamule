//! Multi-head latent attention (`deepseek2`: GLM-4.7-Flash), in absorbed
//! form: a position keeps one row in the cache, the compressed key/value
//! (the latent) followed by a key part with RoPE that every head shares.
//!
//! Each head's keys and values are the latent seen through that head's
//! `k_b` and `v_b`. Rather than expanding them for every cached position,
//! `k_b` is applied to the query (its part without RoPE moves into the latent
//! space) and `v_b` to the result: the attention itself is one key head as
//! wide as the cached row, its values the latent at the start of the row.
//! The same form in a prefill and in decoding, so a position gives the same
//! whether it comes alone or in a batch.
//!
//! `raon1` runs the same layer with two variations: its "rope" dimensions are not
//! rotated (they ride along as position-free key dimensions), and a sigmoid gate
//! `attn_gate(x)` scales each head's context before the output projection.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use candle_core::{Module, Tensor};
use candle_transformers::quantized_nn::RmsNorm;

use crate::attention::attend;
use crate::kv::{LayerKv, LayerState, write_at};
use crate::rope::Rope;
use crate::source::TensorSource;
use crate::stage::{Linear, MlaDims, ModelConfig, ROWWISE_MAX, dequantized, rms_norm};

/// A clone shares the weights with the original.
#[derive(Clone)]
pub(crate) struct MlaAttention {
    /// hidden → compressed query (q_lora), normalized by `q_a_norm`.
    q_a: Linear,
    q_a_norm: RmsNorm,
    /// Compressed query → heads × (nope + rope).
    q_b: Linear,
    /// hidden → latent (kv_lora), normalized by `kv_a_norm`, then the key
    /// part with RoPE (rope).
    kv_a: Linear,
    kv_a_norm: RmsNorm,
    /// (heads, kv_lora, nope) in f32: a head's keys without RoPE are
    /// `k_b[h]ᵀ · latent`.
    k_b: Tensor,
    /// (heads, value, kv_lora) in f32: a head's values are `v_b[h] · latent`.
    v_b: Tensor,
    o: Linear,
    /// x → heads × value: the sigmoid gate of the context (`dims.gated`).
    gate: Option<Linear>,
    dims: MlaDims,
    heads: usize,
    /// Built for the `rope` dimensions.
    rotary: Arc<Rope>,
    /// Positions the model takes: its cache never reserves more.
    max_positions: usize,
}

impl MlaAttention {
    /// The attention of block `layer`, whose tensors are `blk.{layer}.attn_*`.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        rotary: &Arc<Rope>,
        layer: usize,
    ) -> Result<Self> {
        let dims = cfg.mla.context("the model has no latent attention")?;
        let heads = cfg.num_heads;
        let name = |part: &str| format!("blk.{layer}.attn_{part}.weight");
        let eps = cfg.latent_norm_eps.unwrap_or(cfg.rms_norm_eps);
        let attention = Self {
            q_a: Linear::load(source, &name("q_a"))?,
            q_a_norm: rms_norm(source, &name("q_a_norm"), eps)?,
            q_b: Linear::load(source, &name("q_b"))?,
            kv_a: Linear::load(source, &name("kv_a_mqa"))?,
            kv_a_norm: rms_norm(source, &name("kv_a_norm"), eps)?,
            k_b: dequantized(source, &name("k_b"))?,
            v_b: dequantized(source, &name("v_b"))?,
            o: Linear::load(source, &name("output"))?,
            gate: dims
                .gated
                .then(|| Linear::load(source, &name("gate")))
                .transpose()?,
            dims,
            heads,
            rotary: rotary.clone(),
            max_positions: cfg.max_positions(),
        };
        let MlaDims {
            kv_lora,
            nope,
            value,
            ..
        } = dims;
        for (tensor, want) in [
            (&attention.k_b, (heads, kv_lora, nope)),
            (&attention.v_b, (heads, value, kv_lora)),
        ] {
            ensure!(
                tensor.dims3()? == want,
                "block {layer}: a latent projection is {:?}, expected {want:?}",
                tensor.dims()
            );
        }
        Ok(attention)
    }

    /// `x` (batch, positions, hidden) at positions `offset..`; `cache` is
    /// this layer's entry in the conversation's `KvCache`.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        cache: &mut Option<LayerState>,
    ) -> Result<Tensor> {
        self.o.forward(&self.context(x, offset, cache)?)
    }

    /// What `forward` gives before the output projection: each head's
    /// values weighed by its attention, (batch, positions, heads × value).
    fn context(&self, x: &Tensor, offset: usize, cache: &mut Option<LayerState>) -> Result<Tensor> {
        let MlaDims {
            kv_lora,
            nope,
            rope,
            value,
            ..
        } = self.dims;
        let (b, l, _) = x.dims3()?;
        let heads = self.heads;

        // Queries (b, heads, l, nope + rope).
        let q = self
            .q_b
            .forward(&self.q_a_norm.forward(&self.q_a.forward(x)?)?)?
            .reshape((b, l, heads, nope + rope))?
            .transpose(1, 2)?;
        // Each position's row: the latent, normalized, and the key part with
        // RoPE that every head shares.
        let kv = self.kv_a.forward(x)?;
        let latent = self
            .kv_a_norm
            .forward(&kv.narrow(2, 0, kv_lora)?.contiguous()?)?;
        let k_pe = kv.narrow(2, kv_lora, rope)?.unsqueeze(1)?;
        let q_pe = q.narrow(3, nope, rope)?;
        let (q_pe, k_pe) = if self.dims.rotated {
            self.rotary.apply_pairs(&q_pe, &k_pe, offset)?
        } else {
            (q_pe, k_pe)
        };
        let row = Tensor::cat(&[&latent.unsqueeze(1)?, &k_pe], 3)?;

        let (keys, values) = write_at(
            cache,
            offset,
            |layer| layer.append_latent(&row),
            || LayerKv::new_latent(&row, kv_lora, self.max_positions),
        )?
        .keys_values()?;

        // The query part without RoPE, taken into the latent space: its
        // product with the latent is the one with the head's expanded key.
        let q_latent = per_head(&q.narrow(3, 0, nope)?, &self.k_b)?;
        let query = Tensor::cat(&[&q_latent, &q_pe], 3)?;
        let scale = 1.0 / ((nope + rope) as f64).sqrt();
        let ctx = attend(&query, &keys, &values, offset, scale)?;
        // The latent context of each head, out to its values.
        let ctx = per_head(&ctx, &self.v_b)?
            .transpose(1, 2)?
            .reshape((b, l, heads * value))?;
        match &self.gate {
            Some(gate) => Ok((ctx * candle_nn::ops::sigmoid(&gate.forward(x)?)?)?),
            None => Ok(ctx),
        }
    }
}

/// Every row of `x` (batch, heads, l, n) times its head's `w` (heads, m, n)
/// transposed: (batch, heads, l, m). Up to [`ROWWISE_MAX`] rows, each row
/// alone, so its bits do not depend on the other rows of the call (see
/// `attention::attend`).
pub(crate) fn per_head(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let (b, heads, l, n) = x.dims4()?;
    let rows = x.transpose(0, 1)?.reshape((heads, b * l, n))?;
    let w = w.t()?;
    let out = if b * l <= ROWWISE_MAX {
        let each = (0..b * l)
            .map(|i| rows.narrow(1, i, 1)?.contiguous()?.matmul(&w))
            .collect::<candle_core::Result<Vec<_>>>()?;
        Tensor::cat(&each, 1)?
    } else {
        rows.matmul(&w)?
    };
    let m = out.dim(2)?;
    Ok(out.reshape((heads, b, l, m))?.transpose(0, 1)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{D, Device};

    use crate::source::GgufFile;
    use crate::testing::{TINY_HIDDEN, bits, rows, tiny_mla_gguf};

    /// Layer 0 of the tiny `deepseek2` model, and its configuration.
    fn tiny() -> (MlaAttention, ModelConfig) {
        let path = std::env::temp_dir().join(format!(
            "iamule-mla-{}-{:?}.gguf",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, tiny_mla_gguf()).unwrap();
        let mut file = GgufFile::open(&path).unwrap();
        let cfg = ModelConfig::from_metadata(file.metadata()).unwrap();
        let rope = cfg.mla.unwrap().rope;
        let rotary = Arc::new(Rope::new(rope, cfg.rope_theta, &Device::Cpu).unwrap());
        let attn = MlaAttention::load(&mut file, &cfg, &rotary, 0).unwrap();
        drop(file);
        let _ = std::fs::remove_file(&path);
        (attn, cfg)
    }

    /// Block 3 of the tiny `raon1` model: NoPE latent attention with an output gate.
    fn tiny_raon() -> MlaAttention {
        let (_file, mut source, cfg) = crate::testing::open_tiny_raon1("mla");
        let rotary = Arc::new(Rope::new(cfg.rope_dims(), cfg.rope_theta, &Device::Cpu).unwrap());
        MlaAttention::load(&mut source, &cfg, &rotary, 3).unwrap()
    }

    fn raon_hidden(n: usize, seed: u64) -> Tensor {
        rows(n, crate::testing::TINY_RAON_HIDDEN, seed)
            .unsqueeze(0)
            .unwrap()
    }

    /// `n` hidden states (1, n, hidden).
    fn hidden(n: usize, seed: u64) -> Tensor {
        rows(n, TINY_HIDDEN, seed).unsqueeze(0).unwrap()
    }

    /// The attention as the model defines it, without the absorption: each
    /// head's keys and values expanded from the latent of every position, then
    /// plain causal attention over all of `x` (1, n, hidden) at positions 0..n,
    /// head by head. Gives the context before the output projection, (1, n,
    /// heads × value).
    fn expanded(attn: &MlaAttention, x: &Tensor) -> Tensor {
        let MlaDims {
            kv_lora,
            nope,
            rope,
            ..
        } = attn.dims;
        let (heads, n) = (attn.heads, x.dim(1).unwrap());
        let q = attn
            .q_b
            .forward(
                &attn
                    .q_a_norm
                    .forward(&attn.q_a.forward(x).unwrap())
                    .unwrap(),
            )
            .unwrap()
            .reshape((n, heads, nope + rope))
            .unwrap();
        let kv = attn.kv_a.forward(x).unwrap().squeeze(0).unwrap();
        let c = attn
            .kv_a_norm
            .forward(&kv.narrow(1, 0, kv_lora).unwrap().contiguous().unwrap())
            .unwrap();
        // RoPE on the parts that carry the position: (1, heads, n, rope) and
        // (1, 1, n, rope).
        let q_pe = q.narrow(2, nope, rope).unwrap().transpose(0, 1).unwrap();
        let k_pe = kv.narrow(1, kv_lora, rope).unwrap();
        let (q_pe, k_pe) = (
            q_pe.unsqueeze(0).unwrap(),
            k_pe.unsqueeze(0).unwrap().unsqueeze(0).unwrap(),
        );
        let (q_pe, k_pe) = if attn.dims.rotated {
            attn.rotary.apply_pairs(&q_pe, &k_pe, 0).unwrap()
        } else {
            (q_pe, k_pe)
        };
        let (q_pe, k_pe) = (q_pe.squeeze(0).unwrap(), k_pe.squeeze(0).unwrap());
        let k_pe = k_pe.squeeze(0).unwrap();
        // The row as the cache keeps it, in f16: that rounding alone moves the
        // output by about 2e-3, while the absorption, checked here, moves it by
        // nothing the quantized output projection can see.
        let f16 = |t: &Tensor| {
            t.to_dtype(candle_core::DType::F16)
                .unwrap()
                .to_dtype(candle_core::DType::F32)
                .unwrap()
        };
        let (c, k_pe) = (f16(&c), f16(&k_pe));

        let scale = 1.0 / ((nope + rope) as f64).sqrt();
        let mask: Vec<f32> = (0..n)
            .flat_map(|i| (0..n).map(move |j| if j <= i { 0.0 } else { f32::NEG_INFINITY }))
            .collect();
        let mask = Tensor::from_vec(mask, (n, n), &Device::Cpu).unwrap();
        let mut outs = Vec::new();
        for h in 0..heads {
            let k_b = attn.k_b.get(h).unwrap(); // (kv_lora, nope)
            let v_b = attn.v_b.get(h).unwrap(); // (value, kv_lora)
            // Row t: k_b[h]ᵀ · c[t] and v_b[h] · c[t].
            let k_nope = c.matmul(&k_b).unwrap();
            let v = c.matmul(&v_b.t().unwrap()).unwrap();
            let k = Tensor::cat(&[&k_nope, &k_pe], 1).unwrap();
            let q_nope = q.narrow(2, 0, nope).unwrap().narrow(1, h, 1).unwrap();
            let q_h =
                Tensor::cat(&[&q_nope.squeeze(1).unwrap(), &q_pe.get(h).unwrap()], 1).unwrap();
            let scores = (q_h.matmul(&k.t().unwrap()).unwrap() * scale)
                .unwrap()
                .broadcast_add(&mask)
                .unwrap();
            let probs = candle_nn::ops::softmax(&scores, D::Minus1).unwrap();
            outs.push(probs.matmul(&v).unwrap());
        }
        let ctx = Tensor::cat(&outs, 1).unwrap().unsqueeze(0).unwrap();
        match &attn.gate {
            Some(gate) => {
                let gate = candle_nn::ops::sigmoid(&gate.forward(x).unwrap()).unwrap();
                (ctx * gate).unwrap()
            }
            None => ctx,
        }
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

    #[test]
    fn mla_matches_the_expanded_reference() {
        let (attn, _) = tiny();
        // A prefill computed row by row, and one long enough to go by blocks.
        for prefill in [7, ROWWISE_MAX + 4] {
            let x = hidden(prefill + 3, 1);
            // A prefill, then one position at a time: the whole output, and
            // the context before the quantized output projection, which hides
            // small errors.
            let calls =
                || std::iter::once((0, prefill)).chain((prefill..prefill + 3).map(|p| (p, 1)));
            let (mut cache, mut ctx_cache) = (None, None);
            let mut got = Vec::new();
            let mut ctx = Vec::new();
            for (p, n) in calls() {
                let x = x.narrow(1, p, n).unwrap();
                got.push(attn.forward(&x, p, &mut cache).unwrap());
                ctx.push(attn.context(&x, p, &mut ctx_cache).unwrap());
            }
            let (got, ctx) = (Tensor::cat(&got, 1).unwrap(), Tensor::cat(&ctx, 1).unwrap());
            assert_eq!(got.dims3().unwrap(), (1, prefill + 3, TINY_HIDDEN));
            let want = expanded(&attn, &x);
            let diff = max_abs_diff(&ctx, &want);
            assert!(diff < 1e-4, "prefill {prefill}, context: {diff}");
            let diff = max_abs_diff(&got, &attn.o.forward(&want).unwrap());
            assert!(diff < 1e-3, "prefill {prefill}: {diff}");
        }
    }

    #[test]
    fn an_mla_position_is_the_same_alone_or_batched() {
        let (attn, _) = tiny();
        let next = hidden(ROWWISE_MAX, 3);
        let mut cache = None;
        attn.forward(&hidden(5, 2), 0, &mut cache).unwrap();
        let alone: Vec<Vec<u32>> = (0..ROWWISE_MAX)
            .map(|i| {
                bits(
                    &attn
                        .forward(&next.narrow(1, i, 1).unwrap(), 5 + i, &mut cache)
                        .unwrap(),
                )
            })
            .collect();
        for n in 1..=ROWWISE_MAX {
            let batch = attn
                .forward(&next.narrow(1, 0, n).unwrap(), 5, &mut cache)
                .unwrap();
            for (i, want) in alone.iter().enumerate().take(n) {
                assert_eq!(
                    &bits(&batch.narrow(1, i, 1).unwrap()),
                    want,
                    "row {i} of {n}"
                );
            }
        }
    }

    #[test]
    fn truncating_an_mla_cache_equals_recomputing() {
        let (attn, _) = tiny();
        let (prompt, next) = (hidden(7, 4), hidden(1, 6));
        let mut fresh = None;
        attn.forward(&prompt, 0, &mut fresh).unwrap();
        let want = attn.forward(&next, 7, &mut fresh).unwrap();

        let mut rolled_back = None;
        attn.forward(&prompt, 0, &mut rolled_back).unwrap();
        attn.forward(&hidden(3, 5), 7, &mut rolled_back).unwrap();
        let got = attn.forward(&next, 7, &mut rolled_back).unwrap();
        assert_eq!(bits(&got), bits(&want));
        assert_eq!(crate::kv::cached_len(&rolled_back), 8);
    }

    #[test]
    fn an_mla_cache_holds_one_latent_row_per_position() {
        let (attn, cfg) = tiny();
        let mut cache = None;
        attn.forward(&hidden(300, 7), 0, &mut cache).unwrap();
        let layer: &LayerState = cache.as_ref().unwrap();
        assert_eq!(layer.capacity(), 512);
        // kv_lora + rope = 96 values of 2 bytes per position, nothing else.
        assert_eq!(layer.bytes(), 512 * 96 * 2);
        assert_eq!(cfg.layer_cache_bytes_per_position(), 96 * 2);
    }

    #[test]
    fn a_gated_nope_mla_matches_its_expanded_definition() {
        let attn = tiny_raon();
        assert!(!attn.dims.rotated && attn.dims.gated);
        let x = raon_hidden(9, 2);
        let (mut cache, mut ctx_cache) = (None, None);
        let (mut got, mut ctx) = (Vec::new(), Vec::new());
        for (p, n) in [(0, 6), (6, 1), (7, 1), (8, 1)] {
            let x = x.narrow(1, p, n).unwrap();
            got.push(attn.forward(&x, p, &mut cache).unwrap());
            ctx.push(attn.context(&x, p, &mut ctx_cache).unwrap());
        }
        let (got, ctx) = (Tensor::cat(&got, 1).unwrap(), Tensor::cat(&ctx, 1).unwrap());
        let want = expanded(&attn, &x);
        let diff = max_abs_diff(&ctx, &want);
        assert!(diff < 1e-4, "context: {diff}");
        let diff = max_abs_diff(&got, &attn.o.forward(&want).unwrap());
        assert!(diff < 1e-3, "output: {diff}");
        // The gate matters: without it the context differs.
        let mut ungated = attn.clone();
        ungated.gate = None;
        let plain = ungated.context(&x, 0, &mut None).unwrap();
        assert!(max_abs_diff(&plain, &want) > 1e-3);
    }

    #[test]
    fn a_nope_mla_does_not_rotate_its_keys() {
        let attn = tiny_raon();
        let x = raon_hidden(1, 4);
        let cached_row = |before: usize| {
            let mut cache = None;
            if before > 0 {
                attn.forward(&raon_hidden(before, 9), 0, &mut cache)
                    .unwrap();
            }
            attn.forward(&x, before, &mut cache).unwrap();
            let layer = cache.unwrap();
            let (keys, _) = layer.keys_values().unwrap();
            bits(
                &keys
                    .narrow(2, before, 1)
                    .unwrap()
                    .to_dtype(candle_core::DType::F32)
                    .unwrap(),
            )
        };
        assert_eq!(cached_row(0), cached_row(3));
    }

    #[test]
    fn a_gated_nope_mla_is_the_same_alone_or_in_a_chunk() {
        let attn = tiny_raon();
        let next = raon_hidden(ROWWISE_MAX, 3);
        let mut cache = None;
        attn.forward(&raon_hidden(5, 2), 0, &mut cache).unwrap();
        let alone: Vec<Vec<u32>> = (0..ROWWISE_MAX)
            .map(|i| {
                bits(
                    &attn
                        .forward(&next.narrow(1, i, 1).unwrap(), 5 + i, &mut cache)
                        .unwrap(),
                )
            })
            .collect();
        for n in 1..=ROWWISE_MAX {
            let batch = attn
                .forward(&next.narrow(1, 0, n).unwrap(), 5, &mut cache)
                .unwrap();
            for (i, want) in alone.iter().enumerate().take(n) {
                assert_eq!(
                    &bits(&batch.narrow(1, i, 1).unwrap()),
                    want,
                    "row {i} of {n}"
                );
            }
        }
    }
}
