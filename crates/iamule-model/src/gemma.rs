//! The `gemma4` architecture (Gemma 4 and the Nemotron Bolt models built on
//! it): attention whose geometry changes per layer, GELU feed-forwards with
//! norms after them, per-layer embeddings (see `ple`), keys and values shared
//! with an earlier layer and, in the 26B-A4B, a mixture of experts beside the
//! dense feed-forward.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::gguf_file::Value;
use candle_core::{DType, Device, Module, Tensor};
use candle_transformers::quantized_nn::RmsNorm;

use crate::attention::attend_with;
use crate::kv::{LayerKv, LayerState, write_at};
use crate::moe::{ExpertBank, ExpertCompute, MoeFfn};
use crate::rope::Rope;
use crate::source::TensorSource;
use crate::stage::{Linear, ModelConfig, dequantized, ring_attend_then_write, rms_norm};

/// What `gemma4` adds to a model: per-layer attention geometry, shared keys,
/// per-layer embeddings and the final logit soft cap.
#[derive(Debug, Clone, PartialEq)]
pub struct GemmaDims {
    /// Head size of sliding-window layers; full-attention layers use `ModelConfig::head_dim`.
    pub swa_head_dim: usize,
    /// KV heads of each layer.
    pub kv_heads: Vec<usize>,
    /// RoPE base of sliding-window layers; full-attention layers use `rope_theta`.
    pub swa_rope_theta: f64,
    /// How many of the last layers read another layer's keys and values.
    pub shared_kv_layers: usize,
    /// Width of one layer's per-layer embedding; 0 without them.
    pub ple_dim: usize,
    /// `logits = cap · tanh(logits / cap)`; 0 turns it off.
    pub logit_softcap: f32,
}

/// An integer of a GGUF, whatever width it was written with.
fn int_of(value: &Value) -> Result<usize> {
    let n = match value {
        Value::U8(v) => i64::from(*v),
        Value::I8(v) => i64::from(*v),
        Value::U16(v) => i64::from(*v),
        Value::I16(v) => i64::from(*v),
        Value::U32(v) => i64::from(*v),
        Value::I32(v) => i64::from(*v),
        Value::U64(v) => i64::try_from(*v)?,
        Value::I64(v) => *v,
        other => bail!("{other:?} is not an integer"),
    };
    Ok(usize::try_from(n)?)
}

impl GemmaDims {
    /// Reads the `gemma4.*` keys of a GGUF whose trunk has `layers` blocks.
    pub(crate) fn read(metadata: &HashMap<String, Value>, layers: usize) -> Result<Self> {
        let need = |key: &str| {
            metadata
                .get(&format!("gemma4.{key}"))
                .with_context(|| format!("missing gemma4.{key}"))
        };
        // A sliding-window pattern and size are what tell the layers apart:
        // without them every layer would silently be full attention.
        need("attention.sliding_window")?;
        need("attention.sliding_window_pattern")?;
        let shared_kv_layers = match metadata.get("gemma4.attention.shared_kv_layers") {
            Some(v) => int_of(v)?,
            None => 0,
        };
        // llama.cpp asserts the same: the layers that own keys must include one
        // sliding and one full layer for the others to read.
        ensure!(
            layers >= shared_kv_layers + 2,
            "gemma4 has {layers} layers and {shared_kv_layers} of them share keys: too many"
        );
        let kv_heads = match need("attention.head_count_kv")? {
            Value::Array(items) => items.iter().map(int_of).collect::<Result<Vec<_>>>()?,
            one => vec![int_of(one)?; layers],
        };
        ensure!(
            kv_heads.len() == layers,
            "gemma4.attention.head_count_kv has {} entries for {layers} layers",
            kv_heads.len()
        );
        Ok(Self {
            swa_head_dim: int_of(need("attention.key_length_swa")?)?,
            kv_heads,
            swa_rope_theta: match metadata.get("gemma4.rope.freq_base_swa") {
                Some(v) => f64::from(v.to_f32()?),
                None => 10_000.0,
            },
            shared_kv_layers,
            ple_dim: int_of(need("embedding_length_per_layer_input")?)?,
            logit_softcap: match metadata.get("gemma4.final_logit_softcapping") {
                Some(v) => v.to_f32()?,
                None => 30.0,
            },
        })
    }
}

/// What a gemma4 layer takes besides the hidden states.
#[derive(Default)]
pub(crate) struct LayerInputs<'a> {
    /// This layer's per-layer embedding `(1, n, ple_dim)`, if the model has them.
    pub per_layer: Option<Tensor>,
    /// The keys and values of the layer this one shares, if it owns none.
    pub shared: Option<&'a LayerKv>,
}

/// The two RoPE tables of a gemma4 model: full-attention layers rotate with
/// `rope_theta` and the factors of `rope_freqs.weight`, sliding ones with
/// their own base.
pub(crate) struct GemmaRopes {
    pub full: Arc<Rope>,
    pub swa: Arc<Rope>,
    device: Device,
}

impl GemmaRopes {
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        device: &Device,
    ) -> Result<Self> {
        let g = cfg.gemma.as_ref().context("not a gemma4 model")?;
        // Required, as in llama.cpp: without its factors a full-attention layer
        // would rotate every pair and quietly give other numbers.
        let freqs = dequantized(source, "rope_freqs.weight")?;
        let factors = freqs.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let full = Rope::with_factors(cfg.head_dim(), cfg.rope_theta(), &factors, device)?;
        Ok(Self {
            full: Arc::new(full),
            swa: Arc::new(Rope::new(g.swa_head_dim, g.swa_rope_theta, device)?),
            device: device.clone(),
        })
    }
}

/// The inputs of a layer's per-layer embedding step.
struct PleStep {
    inp_gate: Linear,
    proj: Linear,
    post_norm: RmsNorm,
}

/// The feed-forward of a dense layer: `down(gelu(gate(x)) * up(x))`.
struct GeluMlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl GeluMlp {
    fn load(source: &mut dyn TensorSource, layer: usize) -> Result<Self> {
        let mut part = |name: &str| Linear::load(source, &format!("blk.{layer}.ffn_{name}.weight"));
        Ok(Self {
            gate: part("gate")?,
            up: part("up")?,
            down: part("down")?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gated = (self.gate.forward(x)?.gelu()? * self.up.forward(x)?)?;
        self.down.forward(&gated)
    }
}

/// The experts that sit beside the dense feed-forward of a MoE layer.
struct ExpertBranch {
    /// Norm of what the experts compute on.
    pre_norm: RmsNorm,
    /// Norms of the dense branch and of the expert branch, before they are added.
    post_norm_dense: RmsNorm,
    post_norm_experts: RmsNorm,
    /// `ffn_gate_inp.scale`: scales what the router reads.
    router_scale: Tensor,
    moe: MoeFfn,
}

/// One gemma4 layer.
#[derive(Clone)]
pub(crate) struct GemmaBlock(Arc<Inner>);

struct Inner {
    attn_norm: RmsNorm,
    q: Linear,
    /// `None` in a layer that reads another layer's keys and values.
    k: Option<Linear>,
    /// `None` when the layer has no value projection: the values are then the
    /// raw key projection.
    v: Option<Linear>,
    o: Linear,
    q_norm: RmsNorm,
    k_norm: Option<RmsNorm>,
    post_attn_norm: RmsNorm,
    ffn_norm: RmsNorm,
    mlp: GeluMlp,
    /// The experts beside the dense feed-forward; the 26B-A4B has them in every layer.
    experts: Option<ExpertBranch>,
    post_ffn_norm: RmsNorm,
    ple: Option<PleStep>,
    /// Weights of one for the width of the hidden states (the router's norm has none).
    ones_hidden: Tensor,
    /// `layer_output_scale`: multiplies the layer's whole output.
    out_scale: Tensor,
    /// Weights of one, for the norm of the values, which has none.
    ones: Tensor,
    rope: Arc<Rope>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f64,
    /// Keys a query sees (sliding layers), if any.
    window: Option<usize>,
    /// Whether later layers read this one's keys: its cache keeps the whole conversation.
    is_source: bool,
    max_positions: usize,
}

impl GemmaBlock {
    /// Layer `layer`, whose tensors are `blk.{layer}.*`.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        ropes: &GemmaRopes,
        layer: usize,
    ) -> Result<Self> {
        let g = cfg.gemma.as_ref().context("not a gemma4 model")?;
        let p = format!("blk.{layer}");
        let eps = cfg.rms_norm_eps;
        let norm = |source: &mut dyn TensorSource, name: &str| {
            rms_norm(source, &format!("{p}.{name}.weight"), eps)
        };
        let owns_kv = cfg.kv_source(layer).is_none();
        let sliding = cfg.is_sliding(layer);
        let head_dim = cfg.layer_head_dim(layer);
        let attn_norm = norm(source, "attn_norm")?;
        let q = Linear::load(source, &format!("{p}.attn_q.weight"))?;
        let (k, v, k_norm) = if owns_kv {
            let k = Linear::load(source, &format!("{p}.attn_k.weight"))?;
            // Only full-attention layers may leave `attn_v` out (V is then the raw K
            // projection); a sliding layer without it is a broken file, not a variant.
            let v_name = format!("{p}.attn_v.weight");
            let v = if sliding || source.has(&v_name) {
                Some(Linear::load(source, &v_name)?)
            } else {
                None
            };
            (Some(k), v, Some(norm(source, "attn_k_norm")?))
        } else {
            (None, None, None)
        };
        let experts = if cfg.is_moe_layer(layer) {
            Some(ExpertBranch {
                pre_norm: norm(source, "pre_ffw_norm_2")?,
                post_norm_dense: norm(source, "post_ffw_norm_1")?,
                post_norm_experts: norm(source, "post_ffw_norm_2")?,
                router_scale: dequantized(source, &format!("{p}.ffn_gate_inp.scale"))?,
                moe: MoeFfn::load(source, cfg, layer as u32)?,
            })
        } else {
            None
        };
        let ple = if g.ple_dim > 0 {
            Some(PleStep {
                inp_gate: Linear::load(source, &format!("{p}.inp_gate.weight"))?,
                proj: Linear::load(source, &format!("{p}.proj.weight"))?,
                post_norm: norm(source, "post_norm")?,
            })
        } else {
            None
        };
        Ok(Self(Arc::new(Inner {
            attn_norm,
            q,
            k,
            v,
            o: Linear::load(source, &format!("{p}.attn_output.weight"))?,
            q_norm: norm(source, "attn_q_norm")?,
            k_norm,
            post_attn_norm: norm(source, "post_attention_norm")?,
            ffn_norm: norm(source, "ffn_norm")?,
            mlp: GeluMlp::load(source, layer)?,
            experts,
            ones_hidden: Tensor::ones(cfg.hidden_size, DType::F32, &ropes.device)?,
            post_ffn_norm: norm(source, "post_ffw_norm")?,
            ple,
            out_scale: dequantized(source, &format!("{p}.layer_output_scale.weight"))?,
            ones: Tensor::ones(head_dim, DType::F32, &ropes.device)?,
            rope: if sliding {
                ropes.swa.clone()
            } else {
                ropes.full.clone()
            },
            heads: cfg.num_heads(),
            kv_heads: cfg.layer_kv_heads(layer),
            head_dim,
            eps,
            window: if sliding { cfg.sliding_window } else { None },
            is_source: cfg.is_kv_source(layer),
            max_positions: cfg.max_positions(),
        })))
    }

    /// `x` `(1, n, hidden)` at positions `offset..`, through this layer.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        cache: &mut Option<LayerState>,
        inputs: LayerInputs<'_>,
        local: &ExpertBank,
        remote: &dyn ExpertCompute,
    ) -> Result<Tensor> {
        let m = &*self.0;
        let h = m.attention(&m.attn_norm.forward(x)?, offset, cache, inputs.shared)?;
        let r = (x + m.post_attn_norm.forward(&h)?)?;
        let normed = m.ffn_norm.forward(&r)?;
        let f = m.mlp.forward(&normed)?;
        let f = match &m.experts {
            Some(branch) => {
                let dense = branch.post_norm_dense.forward(&f)?;
                let experts = m.expert_branch(branch, &r, local, remote)?;
                (dense + experts)?
            }
            None => f,
        };
        let mut y = (&r + m.post_ffn_norm.forward(&f)?)?;
        if let (Some(ple), Some(input)) = (&m.ple, &inputs.per_layer) {
            let gated = (ple.inp_gate.forward(&y)?.gelu()? * input)?;
            y = (&y + ple.post_norm.forward(&ple.proj.forward(&gated)?)?)?;
        }
        Ok(y.broadcast_mul(&m.out_scale)?)
    }
}

impl Inner {
    /// What the experts add to residual `r`: the router reads the weightless
    /// norm of it, scaled; the experts the pre-norm of it.
    fn expert_branch(
        &self,
        branch: &ExpertBranch,
        r: &Tensor,
        local: &ExpertBank,
        remote: &dyn ExpertCompute,
    ) -> Result<Tensor> {
        let hidden = r.dim(2)?;
        let router_in =
            candle_nn::ops::rms_norm(&r.contiguous()?, &self.ones_hidden, self.eps as f32)?;
        let scale = 1.0 / (hidden as f32).sqrt();
        let router_in = (router_in * f64::from(scale))?.broadcast_mul(&branch.router_scale)?;
        let expert_in = branch.pre_norm.forward(r)?;
        let out = branch
            .moe
            .forward_routed(&router_in, &expert_in, local, remote)?;
        Ok(branch.post_norm_experts.forward(&out)?)
    }

    /// The attention step on the normed input `a`; the context after the output projection.
    fn attention(
        &self,
        a: &Tensor,
        offset: usize,
        cache: &mut Option<LayerState>,
        shared: Option<&LayerKv>,
    ) -> Result<Tensor> {
        let (b, l, _) = a.dims3()?;
        let heads_of = |t: Tensor, n: usize| -> Result<Tensor> {
            Ok(t.reshape((b, l, n, self.head_dim))?.transpose(1, 2)?)
        };
        let per_head = |t: &Tensor, norm: Option<&RmsNorm>| -> Result<Tensor> {
            let (b, n, l, d) = t.dims4()?;
            let flat = t.flatten(0, 2)?;
            let normed = match norm {
                Some(norm) => norm.forward(&flat)?,
                None => candle_nn::ops::rms_norm(&flat.contiguous()?, &self.ones, self.eps as f32)?,
            };
            Ok(normed.reshape((b, n, l, d))?)
        };
        let q = per_head(
            &heads_of(self.q.forward(a)?, self.heads)?,
            Some(&self.q_norm),
        )?;
        // The reference scales nothing by 1/sqrt(head_dim).
        let scale = 1.0;
        let ctx = match (&self.k, shared) {
            (Some(k_proj), _) => {
                let raw = k_proj.forward(a)?;
                let values = match &self.v {
                    Some(v_proj) => v_proj.forward(a)?,
                    None => raw.clone(),
                };
                let k = per_head(&heads_of(raw, self.kv_heads)?, self.k_norm.as_ref())?;
                let v = per_head(&heads_of(values, self.kv_heads)?, None)?;
                let (q, k) = self.rope.apply(&q, &k, offset)?;
                if self.window.is_some() && !self.is_source {
                    ring_attend_then_write(cache, offset, &q, &k, &v, scale, self.window, None)?
                } else {
                    let layer = write_at(
                        cache,
                        offset,
                        |layer| layer.append(&k, &v),
                        || LayerKv::new(&k, &v, self.max_positions),
                    )?;
                    let key_start = layer.key_start();
                    let (k, v) = layer.keys_values()?;
                    attend_with(&q, &k, &v, offset, scale, self.window, None, key_start)?
                }
            }
            (None, Some(layer)) => {
                let q = self.rope.apply_one(&q, offset)?;
                let (k, v) = layer.keys_values()?;
                attend_with(
                    &q,
                    &k,
                    &v,
                    offset,
                    scale,
                    self.window,
                    None,
                    layer.key_start(),
                )?
            }
            (None, None) => bail!("a layer that shares keys was given none"),
        };
        let ctx = ctx
            .transpose(1, 2)?
            .reshape((b, l, self.heads * self.head_dim))?;
        self.o.forward(&ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe::NoExperts;
    use crate::source::GgufFile;
    use crate::testing::{
        TempFile, bits, relative_gap, rows, tiny_gemma4_dense_gguf, tiny_gemma4_moe_gguf,
    };

    #[test]
    fn gelu_is_the_tanh_approximation() {
        let x = Tensor::new(&[1.0f32, -1.0, 0.0], &Device::Cpu).unwrap();
        let y = x.gelu().unwrap().to_vec1::<f32>().unwrap();
        assert!((y[0] - 0.841_192).abs() < 1e-5, "{}", y[0]); // erf GELU would give 0.841345
        assert!((y[1] + 0.158_808).abs() < 1e-5 && y[2] == 0.0);
    }

    /// Layer `layer` of the dense fixture, on its own.
    fn block(tag: &str, layer: usize) -> (GemmaBlock, TempFile) {
        let gguf = tiny_gemma4_dense_gguf();
        let file = TempFile::new(tag, &gguf);
        let cfg = ModelConfig::read(&file.0).unwrap();
        let mut source = GgufFile::open(&file.0).unwrap();
        let ropes = GemmaRopes::load(&mut source, &cfg, &Device::Cpu).unwrap();
        (
            GemmaBlock::load(&mut source, &cfg, &ropes, layer).unwrap(),
            file,
        )
    }

    fn run(
        block: &GemmaBlock,
        x: &Tensor,
        offset: usize,
        cache: &mut Option<LayerState>,
    ) -> Tensor {
        let n = x.dim(1).unwrap();
        // Each position has a per-layer input of its own, whatever the call splits.
        let per_layer = rows(8, 4, 5)
            .unsqueeze(0)
            .unwrap()
            .narrow(1, offset, n)
            .unwrap();
        let inputs = LayerInputs {
            per_layer: Some(per_layer),
            ..Default::default()
        };
        block
            .forward(x, offset, cache, inputs, &ExpertBank::default(), &NoExperts)
            .unwrap()
    }

    fn input(n: usize, seed: u64) -> Tensor {
        rows(n, 16, seed).unsqueeze(0).unwrap()
    }

    #[test]
    fn a_sliding_layer_ignores_keys_older_than_its_window() {
        let (block, _f) = block("gemma-window", 0); // window 4
        let x = input(8, 1);
        let first = run(&block, &x, 0, &mut None);
        // Change position 0's input only.
        let mut data = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        data[..16].iter_mut().for_each(|v| *v += 0.7);
        let changed = Tensor::from_vec(data, (1, 8, 16), &Device::Cpu).unwrap();
        let second = run(&block, &changed, 0, &mut None);
        let at = |t: &Tensor, i: usize| bits(&t.narrow(1, i, 1).unwrap());
        assert_eq!(at(&first, 7), at(&second, 7), "position 7 sees only 4..=7");
        assert_ne!(at(&first, 3), at(&second, 3), "position 3 sees position 0");
    }

    #[test]
    fn the_layer_output_scale_multiplies_the_whole_output() {
        let (mut block, _f) = block("gemma-scale", 2);
        let x = input(3, 2);
        let scale_of = |value: f32| Tensor::new(&[value], &Device::Cpu).unwrap();
        let inner = Arc::get_mut(&mut block.0).unwrap();
        inner.out_scale = scale_of(1.0);
        let one = run(&block, &x, 0, &mut None);
        Arc::get_mut(&mut block.0).unwrap().out_scale = scale_of(0.5);
        let half = run(&block, &x, 0, &mut None);
        assert_eq!(bits(&(one * 0.5).unwrap()), bits(&half));
    }

    #[test]
    fn a_gemma4_block_position_is_the_same_alone_or_in_a_chunk_to_rounding() {
        for layer in [0, 2] {
            let (block, _f) = block(&format!("gemma-chunk-{layer}"), layer);
            let x = input(6, 3);
            let chunk = run(&block, &x, 0, &mut None);
            let mut cache = None;
            let mut alone = Vec::new();
            for i in 0..6 {
                alone.push(run(&block, &x.narrow(1, i, 1).unwrap(), i, &mut cache));
            }
            // Equal to rounding, not bits: a sliding layer attends the keys of
            // its own chunk in f32 where token by token reads them back from
            // the f16 cache, and the F32 fixture (its width fits no quantized
            // block) sums a row alone in another order than inside a chunk.
            let gap = relative_gap(&chunk, &Tensor::cat(&alone, 1).unwrap());
            assert!(gap < 2e-3, "layer {layer}: {gap}");
        }
    }

    #[test]
    fn a_full_attention_layer_without_attn_v_uses_the_raw_key_projection_as_values() {
        // The MoE fixture's layer 2 has no `attn_v`.
        let gguf = tiny_gemma4_moe_gguf();
        let file = TempFile::new("gemma-no-v", &gguf);
        let cfg = ModelConfig::read(&file.0).unwrap();
        let mut source = GgufFile::open(&file.0).unwrap();
        assert!(source.tensor("blk.2.attn_v.weight").is_err());
        let ropes = GemmaRopes::load(&mut source, &cfg, &Device::Cpu).unwrap();
        let block = GemmaBlock::load(&mut source, &cfg, &ropes, 2).unwrap();
        let x = input(3, 9);
        let inputs = LayerInputs::default();
        let bank = ExpertBank::load(&mut source, (0..4).map(|e| (2, e)), &Device::Cpu).unwrap();
        let mut cache = None;
        block
            .forward(&x, 0, &mut cache, inputs, &bank, &NoExperts)
            .unwrap();
        let (_, v) = cache.unwrap().keys_values().unwrap(); // (1, kv_heads = 1, 3, 8)
        // By hand: attn_norm, the key projection, then a norm per head without weights.
        let mut dense = |name: &str| dequantized(&mut source, name).unwrap();
        let (norm, wk) = (
            dense("blk.2.attn_norm.weight"),
            dense("blk.2.attn_k.weight"),
        );
        let x = x.squeeze(0).unwrap();
        let ms = (x.sqr().unwrap().mean_keepdim(1).unwrap() + 1e-6).unwrap();
        let a = x
            .broadcast_div(&ms.sqrt().unwrap())
            .unwrap()
            .broadcast_mul(&norm)
            .unwrap();
        let raw = a.matmul(&wk.t().unwrap()).unwrap(); // (3, 8)
        let ms = (raw.sqr().unwrap().mean_keepdim(1).unwrap() + 1e-6).unwrap();
        let want = raw.broadcast_div(&ms.sqrt().unwrap()).unwrap();
        let got = v
            .squeeze(0)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        assert!(relative_gap(&want, &got) < 1e-2);
    }
}
