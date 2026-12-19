//! Sparse attention (DSA) of `glm5-next`: latent attention without a rotary part,
//! where each position attends only some of the past. An indexer picks which:
//! the keys of every `kpool` positions are pooled into one (a softmax-weighted
//! mean), each position scores the pools that ended before it, keeps the best
//! `top_k / kpool` and attends their members plus the incomplete pool it is in.
//! What llama.cpp builds in `build_dsa_layer` and `build_kpool_select`.
//!
//! The cache is f32 rows, a latent, an indexer key and a pool gate per position,
//! and a pooled key per complete pool (see `kv::DsaState`). Each position computes
//! its attention on its own, over the rows it selects, so its bits do not depend
//! on the rest of the call.

use anyhow::{Result, bail, ensure};
use candle_core::{Module, Tensor};
use candle_nn::LayerNorm;
use candle_transformers::quantized_nn::RmsNorm;

use crate::kv::{DsaState, LayerState, Rows, capacity_after, truncate_layer};
use crate::mla::per_head;
use crate::source::TensorSource;
use crate::stage::{
    IndexerDims, Linear, MlaDims, ModelConfig, dequantized, dequantized_shaped, rms_norm,
};

/// A clone shares the weights with the original.
#[derive(Clone)]
pub(crate) struct DsaAttention {
    q_a: Linear,
    q_a_norm: RmsNorm,
    q_b: Linear,
    kv_a: Linear,
    kv_a_norm: RmsNorm,
    /// (heads, kv_lora, nope) in f32.
    k_b: Tensor,
    /// (heads, value, kv_lora) in f32.
    v_b: Tensor,
    o: Linear,
    indexer: Indexer,
    dims: MlaDims,
    heads: usize,
    /// Positions the model admits: the cache does not reserve past it.
    limit: usize,
}

/// The weights of the indexer, which reads the compressed query of the attention
/// and the block's input.
#[derive(Clone)]
struct Indexer {
    q_b: Linear,
    k: Linear,
    gate: Linear,
    proj: Linear,
    k_norm: LayerNorm,
    /// (kpool, key): added to the pool gate of each member.
    ape: Tensor,
    dims: IndexerDims,
}

impl DsaAttention {
    /// The attention of block `layer`, whose tensors are `blk.{layer}.attn_*` and
    /// `blk.{layer}.indexer*`.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        layer: usize,
    ) -> Result<Self> {
        let (Some(dims), Some(indexer)) = (cfg.mla, cfg.indexer) else {
            bail!("the model has no sparse attention");
        };
        ensure!(dims.rope == 0, "sparse attention has no rotary part");
        let heads = cfg.num_heads();
        let p = format!("blk.{layer}");
        let name = |part: &str| format!("{p}.attn_{part}.weight");
        let eps = cfg.rms_norm_eps;
        let attention = Self {
            q_a: Linear::load(source, &name("q_a"))?,
            q_a_norm: rms_norm(source, &name("q_a_norm"), eps)?,
            q_b: Linear::load(source, &name("q_b"))?,
            kv_a: Linear::load(source, &name("kv_a_mqa"))?,
            kv_a_norm: rms_norm(source, &name("kv_a_norm"), eps)?,
            k_b: dequantized(source, &name("k_b"))?,
            v_b: dequantized(source, &name("v_b"))?,
            o: Linear::load(source, &name("output"))?,
            indexer: Indexer::load(source, &p, indexer)?,
            dims,
            heads,
            limit: cfg.max_positions(),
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

    /// `x` (1, l, hidden), normalized, at positions `offset..`; `cache` is this
    /// layer's entry in the conversation's `KvCache`.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        cache: &mut Option<LayerState>,
    ) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        ensure!(b == 1, "sparse attention runs one conversation at a time");
        let MlaDims {
            kv_lora,
            nope,
            rope,
            value,
            ..
        } = self.dims;
        let (heads, ix) = (self.heads, &self.indexer.dims);
        truncate_layer(cache, offset)?;
        let total = offset + l;
        ensure!(
            total <= self.limit,
            "{total} positions do not fit in the {} the model admits",
            self.limit
        );
        let latent = self.kv_a_norm.forward(&self.kv_a.forward(x)?)?.squeeze(0)?;
        let (keys, gates) = self.indexer.keys_and_gates(x)?;
        if cache.is_none() {
            let room = capacity_after(0, total, self.limit);
            *cache = Some(LayerState::Sparse(DsaState::new(
                &latent, &keys, &gates, ix.kpool, room,
            )?));
        }
        let Some(LayerState::Sparse(state)) = cache else {
            bail!("a sparse-attention layer holds another kind of state");
        };
        state.reserve(capacity_after(state.capacity(), total, self.limit))?;

        let qr = self.q_a_norm.forward(&self.q_a.forward(x)?)?;
        let q = self
            .q_b
            .forward(&qr)?
            .reshape((1, l, heads, nope))?
            .transpose(1, 2)?;
        // The query's product with the latent is the one with the head's expanded key.
        let q_latent = per_head(&q, &self.k_b)?;
        state.append(&latent, &keys, &gates)?;
        let (all_keys, all_gates) = (state.keys.held()?, state.gates.held()?);
        self.indexer
            .pool(&mut state.pooled, &all_keys, &all_gates, total)?;
        let (latent, pooled) = (state.latent.held()?, state.pooled.held()?);

        let scores = self.indexer.queries(&qr, x)?;
        let scale = 1.0 / ((nope + rope) as f64).sqrt();
        let q_latent = q_latent.squeeze(0)?;
        let mut contexts = Vec::with_capacity(l);
        for i in 0..l {
            let t = offset + i;
            let picked = self.indexer.pick(&scores, i, &pooled, t)?;
            // Every visible pool plus the tail is the whole past: no copy needed.
            let rows = if ix.select_tail && picked.len() == (t + 1) / ix.kpool {
                latent.narrow(0, 0, t + 1)?
            } else {
                let cells = visible_positions(t, &picked, ix.kpool, ix.select_tail);
                let ids = Tensor::new(cells, x.device())?;
                latent.index_select(&ids, 0)?
            };
            let query = q_latent.narrow(1, i, 1)?;
            let att =
                candle_nn::ops::softmax_last_dim(&(query.broadcast_matmul(&rows.t()?)? * scale)?)?;
            contexts.push(att.broadcast_matmul(&rows)?);
        }
        let ctx = Tensor::cat(&contexts, 1)?.unsqueeze(0)?;
        debug_assert_eq!(ctx.dims(), [1, heads, l, kv_lora]);
        let out = per_head(&ctx, &self.v_b)?
            .transpose(1, 2)?
            .reshape((1, l, heads * value))?;

        self.o.forward(&out)
    }
}

/// What the indexer needs of the queries of a call: `iq` (l, iheads, key) and the
/// `weights` of the heads (l, iheads).
struct IndexerQueries {
    iq: Tensor,
    weights: Tensor,
}

impl Indexer {
    fn load(source: &mut dyn TensorSource, block: &str, dims: IndexerDims) -> Result<Self> {
        let name = |part: &str| format!("{block}.{part}");
        let vector = |source: &mut dyn TensorSource, part: &str| {
            dequantized_shaped(source, &name(part), &[dims.key])
        };
        let ape = dequantized_shaped(
            source,
            &name("indexer_compressor_ape.weight"),
            &[dims.kpool, dims.key],
        )?;
        let k_norm = LayerNorm::new(
            vector(source, "indexer.k_norm.weight")?,
            vector(source, "indexer.k_norm.bias")?,
            dims.norm_eps,
        );
        Ok(Self {
            q_b: Linear::load(source, &name("indexer.attn_q_b.weight"))?,
            k: Linear::load(source, &name("indexer.attn_k.weight"))?,
            gate: Linear::load(source, &name("indexer_compressor_gate.weight"))?,
            proj: Linear::load(source, &name("indexer.proj.weight"))?,
            k_norm,
            ape,
            dims,
        })
    }

    /// The indexer's key and pool-gate logits of each row of `x` (1, l, hidden):
    /// (l, key) each.
    fn keys_and_gates(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let keys = self.k_norm.forward(&self.k.forward(x)?)?.squeeze(0)?;
        Ok((keys, self.gate.forward(x)?.squeeze(0)?))
    }

    /// Appends to `pooled` the pooled keys of the complete pools of `keys`, `gates`
    /// (total, key) it does not hold yet, so it ends with `total / kpool` rows.
    /// A pool's key is the mean of its members' keys, weighed per component by
    /// a softmax over the members of their gate logits plus `ape`.
    fn pool(&self, pooled: &mut Rows, keys: &Tensor, gates: &Tensor, total: usize) -> Result<()> {
        let IndexerDims { kpool, key, .. } = self.dims;
        let known = pooled.len();
        let fresh = total / kpool - known;
        if fresh == 0 {
            return Ok(());
        }
        let members = |t: &Tensor| -> Result<Tensor> {
            Ok(t.narrow(0, known * kpool, fresh * kpool)?
                .reshape((fresh, kpool, key))?)
        };
        let probs = candle_nn::ops::softmax(&members(gates)?.broadcast_add(&self.ape)?, 1)?;
        pooled.append(&(probs * members(keys)?)?.sum(1)?)
    }

    /// The queries of the indexer for `x` (1, l, hidden), from the compressed
    /// query `qr` (1, l, q_lora) of the attention.
    fn queries(&self, qr: &Tensor, x: &Tensor) -> Result<IndexerQueries> {
        let IndexerDims { heads, key, .. } = self.dims;
        let l = x.dim(1)?;
        let iq = self.q_b.forward(qr)?.reshape((l, heads, key))?;
        let weights = (self.proj.forward(x)?.squeeze(0)? / ((key * heads) as f64).sqrt())?;
        Ok(IndexerQueries { iq, weights })
    }

    /// The pools row `i` of `queries` (position `t`) keeps, in ascending order:
    /// the best `top_k / kpool` of the pools that ended before it.
    fn pick(
        &self,
        queries: &IndexerQueries,
        i: usize,
        pooled: &Tensor,
        t: usize,
    ) -> Result<Vec<usize>> {
        let IndexerDims { kpool, top_k, .. } = self.dims;
        let visible = (t + 1) / kpool;
        let n_top = top_k / kpool;
        // With room for every visible pool nothing is scored: all are kept.
        if visible <= n_top {
            return Ok((0..visible).collect());
        }
        let iq = queries.iq.narrow(0, i, 1)?.squeeze(0)?;
        let weights = queries.weights.narrow(0, i, 1)?.t()?;
        let pools = pooled.narrow(0, 0, visible)?;
        let score = iq
            .matmul(&pools.t()?)?
            .relu()?
            .broadcast_mul(&weights)?
            .sum(0)?;
        Ok(top_pools(&score.to_vec1::<f32>()?, visible, n_top))
    }
}

/// The positions that position `t` may attend, in ascending order: the members of
/// the `picked` pools (ascending, all complete before `t`) and, if `select_tail`,
/// the positions after its last complete pool up to itself.
fn visible_positions(t: usize, picked: &[usize], kpool: usize, select_tail: bool) -> Vec<u32> {
    let tail = if select_tail {
        (t + 1) / kpool * kpool..t + 1
    } else {
        0..0
    };
    picked
        .iter()
        .flat_map(|&pool| pool * kpool..(pool + 1) * kpool)
        .chain(tail)
        .map(|c| c as u32)
        .collect()
}

/// The `n_top` best pools among the first `visible` by `scores`, in ascending
/// order of pool; ties go to the lower pool.
fn top_pools(scores: &[f32], visible: usize, n_top: usize) -> Vec<usize> {
    let mut best: Vec<usize> = (0..visible.min(scores.len())).collect();
    best.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    best.truncate(n_top);
    best.sort_unstable();
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    use crate::testing::{TINY_GLM5_HIDDEN, bits, open_tiny_glm5_next, rows};

    /// Layer 3 of the tiny `glm5-next` model with the indexer's `top_k` set to
    /// `top_k`, and its configuration.
    fn tiny_with(top_k: usize) -> (DsaAttention, ModelConfig) {
        let (_file, mut source, mut cfg) = open_tiny_glm5_next("dsa");
        cfg.indexer.as_mut().unwrap().top_k = top_k;
        let attn = DsaAttention::load(&mut source, &cfg, 3).unwrap();
        (attn, cfg)
    }

    fn tiny() -> DsaAttention {
        tiny_with(2).0
    }

    fn input(n: usize, seed: u64) -> Tensor {
        rows(n, TINY_GLM5_HIDDEN, seed).unsqueeze(0).unwrap()
    }

    fn state(cache: &Option<LayerState>) -> &DsaState {
        match cache {
            Some(LayerState::Sparse(state)) => state,
            _ => panic!("a sparse layer kept its state"),
        }
    }

    fn vec2(t: &Tensor) -> Vec<Vec<f32>> {
        t.to_vec2().unwrap()
    }

    #[test]
    fn visible_positions_are_the_picked_pools_and_the_tail() {
        assert_eq!(visible_positions(6, &[1], 2, true), [2, 3, 6]);
        assert_eq!(visible_positions(7, &[0, 3], 2, true), [0, 1, 6, 7]);
        assert_eq!(visible_positions(6, &[1], 2, false), [2, 3]);
        assert_eq!(visible_positions(0, &[], 2, true), [0]);
    }

    #[test]
    fn top_pools_keep_the_best_visible_ones() {
        assert_eq!(top_pools(&[0.1, 0.9, 0.5, 2.0], 3, 2), [1, 2]);
        assert_eq!(top_pools(&[1.0, 1.0, 1.0], 3, 1), [0]);
        assert_eq!(top_pools(&[], 0, 4), [] as [usize; 0]);
        // A NaN does not panic the sort.
        assert_eq!(top_pools(&[0.5, f32::NAN, 0.7], 3, 2).len(), 2);
    }

    #[test]
    fn a_pooled_key_is_the_gated_mean_of_its_members() {
        let attn = tiny();
        let x = input(5, 3);
        let mut cache = None;
        attn.forward(&x, 0, &mut cache).unwrap();
        let state = state(&cache);
        let (keys, gates) = (
            vec2(&state.keys.held().unwrap()),
            vec2(&state.gates.held().unwrap()),
        );
        let ape = vec2(&attn.indexer.ape);
        let pooled = vec2(&state.pooled.held().unwrap());
        assert_eq!(pooled.len(), 2, "five positions complete two pools of two");
        for (p, row) in pooled.iter().enumerate() {
            for c in 0..keys[0].len() {
                let logits: Vec<f32> = (0..2).map(|m| gates[2 * p + m][c] + ape[m][c]).collect();
                let max = logits.iter().cloned().fold(f32::MIN, f32::max);
                let sum: f32 = logits.iter().map(|v| (v - max).exp()).sum();
                let want: f32 = (0..2)
                    .map(|m| (logits[m] - max).exp() / sum * keys[2 * p + m][c])
                    .sum();
                assert!((row[c] - want).abs() < 1e-5, "pool {p}, component {c}");
            }
        }
    }

    /// The context before the output projection if every position attended the
    /// whole past, plainly: scores against the latent of each cached position.
    /// `picks` says which positions each position may attend (all of 0..=t when
    /// `None`). (1, l, heads * value).
    fn by_hand(
        attn: &DsaAttention,
        x: &Tensor,
        picks: Option<&dyn Fn(usize) -> Vec<usize>>,
    ) -> Tensor {
        let MlaDims {
            kv_lora,
            nope,
            value,
            ..
        } = attn.dims;
        let (heads, l) = (attn.heads, x.dim(1).unwrap());
        let qr = attn
            .q_a_norm
            .forward(&attn.q_a.forward(x).unwrap())
            .unwrap();
        let q = vec2(&attn.q_b.forward(&qr).unwrap().squeeze(0).unwrap());
        let latent = vec2(
            &attn
                .kv_a_norm
                .forward(&attn.kv_a.forward(x).unwrap())
                .unwrap()
                .squeeze(0)
                .unwrap(),
        );
        let k_b: Vec<Vec<Vec<f32>>> = attn.k_b.to_vec3().unwrap();
        let v_b: Vec<Vec<Vec<f32>>> = attn.v_b.to_vec3().unwrap();
        let mut out = Vec::new();
        for (t, q_row) in q.iter().enumerate().take(l) {
            let cells = picks.map_or_else(|| (0..=t).collect(), |picks| picks(t));
            for h in 0..heads {
                // The head's query without the position, into the latent space.
                let q_h = &q_row[h * nope..(h + 1) * nope];
                let q_lat: Vec<f32> = (0..kv_lora)
                    .map(|r| (0..nope).map(|n| k_b[h][r][n] * q_h[n]).sum())
                    .collect();
                let logits: Vec<f32> = cells
                    .iter()
                    .map(|&c| {
                        (0..kv_lora).map(|r| q_lat[r] * latent[c][r]).sum::<f32>()
                            / (nope as f32).sqrt()
                    })
                    .collect();
                let max = logits.iter().cloned().fold(f32::MIN, f32::max);
                let sum: f32 = logits.iter().map(|v| (v - max).exp()).sum();
                let ctx: Vec<f32> = (0..kv_lora)
                    .map(|r| {
                        cells
                            .iter()
                            .zip(&logits)
                            .map(|(&c, v)| (v - max).exp() / sum * latent[c][r])
                            .sum()
                    })
                    .collect();
                for v_row in v_b[h].iter().take(value) {
                    out.push((0..kv_lora).map(|r| v_row[r] * ctx[r]).sum::<f32>());
                }
            }
        }
        Tensor::new(out, &Device::Cpu)
            .unwrap()
            .reshape((1, l, heads * value))
            .unwrap()
    }

    fn assert_close(got: &Tensor, want: &Tensor) {
        crate::testing::assert_close(
            &vec2(&got.squeeze(0).unwrap()),
            &vec2(&want.squeeze(0).unwrap()),
        );
    }

    #[test]
    fn dsa_with_room_for_every_pool_is_full_causal_attention() {
        let (attn, _) = tiny_with(64);
        let x = input(9, 5);
        let got = attn.forward(&x, 0, &mut None).unwrap();
        let want = attn.o.forward(&by_hand(&attn, &x, None)).unwrap();
        assert_close(&got, &want);
    }

    #[test]
    fn dsa_attends_only_the_picked_pools_and_the_tail() {
        let attn = tiny();
        let x = input(9, 6);
        let mut cache = None;
        let got = attn.forward(&x, 0, &mut cache).unwrap();

        // The indexer by hand, in scalar loops, from the cached rows.
        let ix = attn.indexer.dims;
        let qr = attn
            .q_a_norm
            .forward(&attn.q_a.forward(&x).unwrap())
            .unwrap();
        let iq = vec2(&attn.indexer.q_b.forward(&qr).unwrap().squeeze(0).unwrap());
        let w = vec2(&attn.indexer.proj.forward(&x).unwrap().squeeze(0).unwrap());
        let pooled = vec2(&state(&cache).pooled.held().unwrap());
        let picks = |t: usize| -> Vec<usize> {
            let visible = (t + 1) / ix.kpool;
            let scores: Vec<f32> = (0..visible)
                .map(|p| {
                    (0..ix.heads)
                        .map(|h| {
                            let dot: f32 = (0..ix.key)
                                .map(|c| iq[t][h * ix.key + c] * pooled[p][c])
                                .sum();
                            dot.max(0.0) * w[t][h] / ((ix.key * ix.heads) as f32).sqrt()
                        })
                        .sum()
                })
                .collect();
            visible_positions(
                t,
                &top_pools(&scores, visible, ix.top_k / ix.kpool),
                ix.kpool,
                ix.select_tail,
            )
            .into_iter()
            .map(|c| c as usize)
            .collect()
        };
        // Some position must have more pools than it may keep, or this proves nothing.
        assert!((0..9).any(|t| (t + 1) / ix.kpool > ix.top_k / ix.kpool));
        assert!((0..9).any(|t| picks(t).len() < t + 1));
        let want = attn.o.forward(&by_hand(&attn, &x, Some(&picks))).unwrap();
        assert_close(&got, &want);
    }

    #[test]
    fn a_prompt_shorter_than_a_pool_attends_its_tail() {
        let attn = tiny();
        let x = input(1, 2);
        let got = attn.forward(&x, 0, &mut None).unwrap();
        assert!(bits(&got).iter().all(|b| f32::from_bits(*b).is_finite()));
        let want = attn.o.forward(&by_hand(&attn, &x, None)).unwrap();
        assert_close(&got, &want);
    }

    #[test]
    fn a_dsa_position_is_the_same_alone_or_in_a_chunk() {
        let attn = tiny();
        let x = input(9, 7);
        let whole = attn.forward(&x, 0, &mut None).unwrap();

        let mut cache = None;
        let steps: Vec<Tensor> = (0..9)
            .map(|t| {
                attn.forward(&x.narrow(1, t, 1).unwrap(), t, &mut cache)
                    .unwrap()
            })
            .collect();
        assert_eq!(bits(&whole), bits(&Tensor::cat(&steps, 1).unwrap()));

        let mut cache = None;
        let first = attn
            .forward(&x.narrow(1, 0, 4).unwrap(), 0, &mut cache)
            .unwrap();
        let second = attn
            .forward(&x.narrow(1, 4, 5).unwrap(), 4, &mut cache)
            .unwrap();
        assert_eq!(
            bits(&whole),
            bits(&Tensor::cat(&[first, second], 1).unwrap())
        );
    }

    #[test]
    fn truncating_a_dsa_cache_equals_recomputing() {
        let attn = tiny();
        let x = input(9, 8);
        let mut cache = None;
        let first = attn.forward(&x, 0, &mut cache).unwrap();
        // Mid-pool: position 5 is the second member of pool 2.
        truncate_layer(&mut cache, 5).unwrap();
        assert_eq!(state(&cache).pooled.len(), 2);
        assert_eq!(state(&cache).len(), 5);
        let again = attn
            .forward(&x.narrow(1, 5, 4).unwrap(), 5, &mut cache)
            .unwrap();
        assert_eq!(bits(&again), bits(&first.narrow(1, 5, 4).unwrap()));
        assert_eq!(state(&cache).pooled.len(), 4);
    }

    #[test]
    fn a_dsa_state_holds_one_row_per_position_and_one_per_pool() {
        let attn = tiny();
        let mut cache = None;
        attn.forward(&input(9, 9), 0, &mut cache).unwrap();
        let state = state(&cache);
        assert_eq!(state.latent.held().unwrap().dims(), [9, 4]);
        assert_eq!(state.keys.held().unwrap().dims(), [9, 4]);
        assert_eq!(state.gates.held().unwrap().dims(), [9, 4]);
        assert_eq!(state.pooled.held().unwrap().dims(), [4, 4]);
        assert_eq!(state.latent.held().unwrap().dtype(), DType::F32);
        // Offsets past the cache are refused, as in every layer.
        let err = attn.forward(&input(1, 1), 12, &mut cache).unwrap_err();
        assert!(err.to_string().contains("beyond"), "{err}");
    }

    /// `attn` with room for `positions`, and its configuration.
    fn tiny_admitting(positions: usize) -> (DsaAttention, ModelConfig) {
        let (mut attn, cfg) = tiny_with(2);
        attn.limit = positions;
        (attn, cfg)
    }

    /// Feeds `x` (1, n, hidden) to a fresh cache in calls of the given lengths.
    fn in_calls(attn: &DsaAttention, x: &Tensor, calls: &[usize]) -> (Tensor, Option<LayerState>) {
        let (mut cache, mut at, mut out) = (None, 0, Vec::new());
        for &len in calls {
            let part = x.narrow(1, at, len).unwrap();
            out.push(attn.forward(&part, at, &mut cache).unwrap());
            at += len;
        }
        (Tensor::cat(&out, 1).unwrap(), cache)
    }

    #[test]
    fn a_dsa_cache_reserves_in_steps_and_costs_its_bytes_per_position() {
        let (attn, cfg) = tiny_with(2);
        let x = input(9, 9);
        let mut cache = None;
        for t in 0..9 {
            attn.forward(&x.narrow(1, t, 1).unwrap(), t, &mut cache)
                .unwrap();
        }
        let state = state(&cache);
        // The tiny model admits 64 positions.
        assert_eq!((state.len(), state.capacity()), (9, 64));
        assert_eq!(state.pooled.capacity(), 32);
        assert_eq!(state.bytes(), cfg.cache_bytes(3..4, 64));
    }

    #[test]
    fn a_dsa_cache_that_outgrows_its_buffer_keeps_its_rows() {
        let (attn, _) = tiny_admitting(1024);
        let x = input(300, 11);
        let (whole, _) = in_calls(&attn, &x, &[300]);
        // 1 + 255 fill the first granule, the next 44 cross it: 256 * 1.5 rounds to 512.
        let (steps, cache) = in_calls(&attn, &x, &[1, 255, 44]);
        assert_eq!(bits(&whole), bits(&steps));
        let state = state(&cache);
        assert_eq!((state.len(), state.capacity()), (300, 512));
        assert_eq!(state.pooled.capacity(), 256);
        assert_eq!(state.pooled.len(), 150);
    }

    #[test]
    fn a_dsa_cache_never_reserves_past_the_model() {
        let (attn, _) = tiny_admitting(300);
        let x = input(300, 12);
        let (_, mut cache) = in_calls(&attn, &x, &[299, 1]);
        assert_eq!(state(&cache).capacity(), 300);
        let err = attn.forward(&input(1, 1), 302, &mut cache).unwrap_err();
        assert!(err.to_string().contains("beyond"), "{err}");
        // One position more than the model admits is refused before reserving.
        let err = attn.forward(&input(1, 1), 300, &mut cache).unwrap_err();
        assert!(err.to_string().contains("do not fit"), "{err}");
        assert_eq!(state(&cache).capacity(), 300);
    }

    #[test]
    fn rewriting_over_truncated_dsa_rows_equals_recomputing() {
        let attn = tiny();
        let (first, other) = (input(9, 13), input(4, 14));
        let mut cache = None;
        attn.forward(&first, 0, &mut cache).unwrap();
        // Mid-pool: position 5 is the second member of pool 2.
        let capacity = state(&cache).capacity();
        let again = attn.forward(&other, 5, &mut cache).unwrap();
        assert_eq!(state(&cache).capacity(), capacity);

        let mut fresh = None;
        attn.forward(&first.narrow(1, 0, 5).unwrap(), 0, &mut fresh)
            .unwrap();
        let want = attn.forward(&other, 5, &mut fresh).unwrap();
        assert_eq!(bits(&again), bits(&want));
    }

    /// Time of one generated position with 512 and with 8,192 positions cached. The
    /// indexer keeps every pool (nothing is scored: scoring grows with the length by
    /// design), so what is left is the cache's own cost, which with buffers that grow
    /// in steps does not depend on the length. Prints both; asserts nothing.
    #[test]
    #[ignore = "a measure, not a check"]
    fn how_long_a_dsa_step_takes_as_the_cache_grows() {
        let (mut attn, _) = tiny_admitting(16_384);
        attn.indexer.dims.top_k = 1 << 20;
        let x = input(8_300, 21);
        let mut cache = None;
        let mut at = 0;
        for target in [512, 8_192] {
            attn.forward(&x.narrow(1, at, target - at).unwrap(), at, &mut cache)
                .unwrap();
            at = target;
            let mut times: Vec<f64> = (0..50)
                .map(|_| {
                    let start = std::time::Instant::now();
                    attn.forward(&x.narrow(1, at, 1).unwrap(), at, &mut cache)
                        .unwrap();
                    // Back to the length, so every call is at the same one.
                    truncate_layer(&mut cache, at).unwrap();
                    start.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            times.sort_by(f64::total_cmp);
            eprintln!(
                "{target} positions cached: {:.3} ms per position",
                times[25]
            );
        }
    }
}
