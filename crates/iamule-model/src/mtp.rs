//! The MTP layer of GLM-4.7-Flash: one more block, trained to predict one
//! token further ahead, which the client drafts with. It is not in the GGUF:
//! its tensors come from the model's original safetensors (BF16, Hugging Face
//! names), and `MtpSource` hands them out named and stored as llama.cpp's
//! conversion would have, so the block loads like any other.
//!
//! A step (`Mtp::forward`), as vLLM's `deepseek_mtp` computes it:
//! `h' = block(eh_proj([enorm(embedded) ; hnorm(hidden)]))`, the embedded
//! tokens first, with the MTP's own cache; its prediction is the model's head
//! after the MTP's own norm (`shared_head.norm`).
//!
//! `glm5-next` carries its NextN block in the GGUF itself (`Mtp::load_nextn`) and
//! follows llama.cpp's graph instead: the state it reads is the trunk's after the
//! final norm, position 0 looks at its token, the block has no hyper-connections
//! (a plain residual), and the state a step chains on is `h'` after the norm.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::{GgmlDType, QTensor, gguf_file};
use candle_core::{D, DType, Device, Module, Tensor};
use candle_transformers::quantized_nn::RmsNorm;

use crate::generate::HiddenDraft;
use crate::kv::KvCache;
use crate::moe::{ExpertBank, NoExperts};
use crate::rope::Rope;
use crate::safetensors::SafeTensorInfo;
use crate::source::{OnDevice, TensorSource, computing_on};
use crate::stage::{Block, Linear, LmHead, MlaDims, ModelConfig, Stage, rms_norm};
use crate::vocab::DraftVocab;

/// The Hugging Face name of each tensor of the MTP layer, after
/// `model.layers.{layer}.`, by its GGUF name after `blk.{layer}.` (the
/// MTP's own ones as llama.cpp names them, `nextn.*`). The experts and the
/// latent projections (`attn_k_b`, `attn_v_b`) are made apart.
const MLA_NAMES: &[(&str, &str)] = &[
    ("attn_q_a.weight", "self_attn.q_a_proj.weight"),
    ("attn_q_a_norm.weight", "self_attn.q_a_layernorm.weight"),
    ("attn_q_b.weight", "self_attn.q_b_proj.weight"),
    (
        "attn_kv_a_mqa.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
    ),
    ("attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight"),
    ("attn_output.weight", "self_attn.o_proj.weight"),
    ("attn_norm.weight", "input_layernorm.weight"),
    ("ffn_norm.weight", "post_attention_layernorm.weight"),
    ("ffn_gate_inp.weight", "mlp.gate.weight"),
    ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
    (
        "ffn_gate_shexp.weight",
        "mlp.shared_experts.gate_proj.weight",
    ),
    ("ffn_up_shexp.weight", "mlp.shared_experts.up_proj.weight"),
    (
        "ffn_down_shexp.weight",
        "mlp.shared_experts.down_proj.weight",
    ),
    ("nextn.enorm.weight", "enorm.weight"),
    ("nextn.hnorm.weight", "hnorm.weight"),
    ("nextn.eh_proj.weight", "eh_proj.weight"),
    ("nextn.shared_head_norm.weight", "shared_head.norm.weight"),
];

/// The same layer of a grouped-query model (GLM-4.5-Air). Its matrices keep
/// the order Hugging Face and candle both use (`[out, in]`; the GGUF file
/// writes dimensions in reverse, which the reader puts back). Its q/k/v biases
/// and its norm after the attention residual have no counterpart in MLA.
const GQA_NAMES: &[(&str, &str)] = &[
    ("attn_q.weight", "self_attn.q_proj.weight"),
    ("attn_k.weight", "self_attn.k_proj.weight"),
    ("attn_v.weight", "self_attn.v_proj.weight"),
    ("attn_output.weight", "self_attn.o_proj.weight"),
    ("attn_q.bias", "self_attn.q_proj.bias"),
    ("attn_k.bias", "self_attn.k_proj.bias"),
    ("attn_v.bias", "self_attn.v_proj.bias"),
    ("attn_norm.weight", "input_layernorm.weight"),
    (
        "post_attention_norm.weight",
        "post_attention_layernorm.weight",
    ),
    ("ffn_gate_inp.weight", "mlp.gate.weight"),
    ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
    (
        "ffn_gate_shexp.weight",
        "mlp.shared_experts.gate_proj.weight",
    ),
    ("ffn_up_shexp.weight", "mlp.shared_experts.up_proj.weight"),
    (
        "ffn_down_shexp.weight",
        "mlp.shared_experts.down_proj.weight",
    ),
    ("nextn.enorm.weight", "enorm.weight"),
    ("nextn.hnorm.weight", "hnorm.weight"),
    ("nextn.eh_proj.weight", "eh_proj.weight"),
    ("nextn.shared_head_norm.weight", "shared_head.norm.weight"),
];

/// The MTP layer of Qwen3.5/3.6 (`qwen35moe`): a `qwen35moe` block (gated
/// GQA, with q/k norms and a shared expert that has a gate of its own) and
/// the MTP's own tensors (`fc`, two pre-fc norms, the shared head norm).
/// The attention block uses the standard `attn_*` names; the MTP block of a
/// Qwen3.5/3.6 model publishes `attn_o_proj` (not `attn_output`), and the
/// router has no `e_score_correction_bias`. `mtp.pre_fc_norm_*` are the two
/// norms before `fc` (one over the embeddings, one over the hidden states),
/// and `mtp.norm` is the shared head norm.
const QWEN35_NAMES: &[(&str, &str)] = &[
    ("attn_q.weight", "self_attn.q_proj.weight"),
    ("attn_k.weight", "self_attn.k_proj.weight"),
    ("attn_v.weight", "self_attn.v_proj.weight"),
    ("attn_output.weight", "self_attn.o_proj.weight"),
    ("attn_q_norm.weight", "self_attn.q_norm.weight"),
    ("attn_k_norm.weight", "self_attn.k_norm.weight"),
    ("attn_norm.weight", "input_layernorm.weight"),
    (
        "post_attention_norm.weight",
        "post_attention_layernorm.weight",
    ),
    ("ffn_gate_inp.weight", "mlp.gate.weight"),
    (
        "ffn_gate_shexp.weight",
        "mlp.shared_expert.gate_proj.weight",
    ),
    ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
    (
        "ffn_down_shexp.weight",
        "mlp.shared_expert.down_proj.weight",
    ),
    ("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"),
    ("nextn.enorm.weight", "pre_fc_norm_embedding.weight"),
    ("nextn.hnorm.weight", "pre_fc_norm_hidden.weight"),
    ("nextn.eh_proj.weight", "fc.weight"),
    ("nextn.shared_head_norm.weight", "norm.weight"),
];

/// The tensors of the MTP piece (block `layer` of the original safetensors),
/// by their GGUF names: matrices in Q8_0 (candle quantizes deterministically),
/// norms, the router and its bias in F32. Its metadata is the model's, from
/// the GGUF.
pub struct MtpSource<'a> {
    piece: &'a [u8],
    /// Each tensor by its Hugging Face name, with where its bytes start in `piece`.
    tensors: HashMap<&'a str, (usize, &'a SafeTensorInfo)>,
    layer: u32,
    metadata: &'a HashMap<String, gguf_file::Value>,
    heads: usize,
    /// Latent attention dimensions, or `None` for a grouped-query model.
    mla: Option<MlaDims>,
    /// GGUF to Hugging Face names of the layer: MLA's, GQA's or Qwen3.5/3.6's.
    names: &'static [(&'static str, &'static str)],
    /// The Hugging Face prefix of the layer's tensors: `model.layers.{n}.`
    /// for GLM, `mtp.` for Qwen3.5/3.6.
    hf_prefix: String,
}

impl<'a> MtpSource<'a> {
    /// `piece` holds the bytes of `tensors` one after another, in that order
    /// (their offsets in the file are not used): the MTP piece as the store
    /// keeps it. They are block `layer`, the same number in both namings.
    /// `metadata` is the model's.
    pub fn new(
        piece: &'a [u8],
        tensors: &'a [SafeTensorInfo],
        layer: u32,
        metadata: &'a HashMap<String, gguf_file::Value>,
    ) -> Result<Self> {
        let config = ModelConfig::from_metadata(metadata)?;
        let arch = metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_default();
        let mla = config.mla;
        let (names, hf_prefix) = match arch.as_str() {
            "qwen35moe" => (QWEN35_NAMES, "mtp.".to_string()),
            _ => {
                ensure!(
                    mla.is_some() || config.has_post_attention_norm(),
                    "the model has neither latent attention nor a GLM grouped-query layout: its MTP layer is not read here"
                );
                (
                    if mla.is_some() { MLA_NAMES } else { GQA_NAMES },
                    format!("model.layers.{layer}."),
                )
            }
        };
        let mut by_name = HashMap::with_capacity(tensors.len());
        let mut at = 0;
        for t in tensors {
            by_name.insert(t.name.as_str(), (at, t));
            at += t.len as usize;
        }
        ensure!(
            at == piece.len(),
            "the MTP piece has {} bytes, its tensors {at}",
            piece.len()
        );
        Ok(Self {
            piece,
            tensors: by_name,
            layer,
            metadata,
            heads: config.num_heads,
            mla,
            names,
            hf_prefix,
        })
    }

    /// `name` without its `blk.{layer}.`.
    fn in_layer<'n>(&self, name: &'n str) -> Result<&'n str> {
        name.strip_prefix(&format!("blk.{}.", self.layer))
            .with_context(|| format!("{name} is not in block {}, the MTP's", self.layer))
    }

    /// The full Hugging Face name of `name` (the part after `blk.{layer}.`).
    /// Qwen3.5/3.6 split the MTP layer: the block tensors live under
    /// `mtp.layers.0.*` and the MTP's own (`fc`, `pre_fc_norm_*`, `norm`)
    /// under `mtp.*` directly. GLM keeps everything under `model.layers.{n}.*`.
    fn full_name(&self, name: &str) -> String {
        if self.hf_prefix == "mtp." {
            // The block tensors are `self_attn.*`, `input_layernorm.weight`,
            // `post_attention_layernorm.weight` and the `mlp.*` (gate, experts,
            // shared expert). The MTP's own are the rest (`fc.weight`,
            // `pre_fc_norm_*`, `norm.weight`).
            let is_block = name.starts_with("self_attn.")
                || name.starts_with("input_layernorm")
                || name.starts_with("post_attention_layernorm")
                || name.starts_with("mlp.");
            if is_block {
                format!("mtp.layers.0.{name}")
            } else {
                format!("mtp.{name}")
            }
        } else {
            format!("{}{name}", self.hf_prefix)
        }
    }

    /// Tensor `{full_name(name)}`, in f32.
    fn read(&self, name: &str) -> Result<Tensor> {
        self.read_item(name, None)
    }

    /// Item `item` of the first dimension of `{full_name(name)}` (one expert
    /// of a fused experts tensor), or all of it when `None`, in f32. Only the
    /// bytes of the item are converted.
    fn read_item(&self, name: &str, item: Option<usize>) -> Result<Tensor> {
        let full = self.full_name(name);
        let &(at, info) = self
            .tensors
            .get(full.as_str())
            .with_context(|| format!("the MTP piece has no {full}"))?;
        let dtype = match info.dtype.as_str() {
            "BF16" => DType::BF16,
            "F16" => DType::F16,
            "F32" => DType::F32,
            other => bail!("{full} is {other}: expected BF16, F16 or F32"),
        };
        let len = info.len as usize;
        ensure!(
            len == info.shape.iter().product::<usize>() * dtype.size_in_bytes(),
            "{full}: {len} bytes for {:?} {dtype:?}",
            info.shape
        );
        let bytes = &self.piece[at..at + len];
        let (bytes, shape) = match item {
            None => (bytes, &info.shape[..]),
            Some(i) => {
                ensure!(
                    i < info.shape[0],
                    "{full} has {} items, not {i}",
                    info.shape[0]
                );
                let size = len / info.shape[0];
                (&bytes[i * size..(i + 1) * size], &info.shape[1..])
            }
        };
        Ok(Tensor::from_raw_buffer(bytes, dtype, shape, &Device::Cpu)?.to_dtype(DType::F32)?)
    }

    /// From `kv_b_proj` (heads × (nope + value), kv_lora), whose rows hold
    /// per head its keys without RoPE, then its values: `attn_k_b` (heads,
    /// kv_lora, nope), each head's key rows transposed, or with `values`
    /// `attn_v_b` (heads, value, kv_lora), its value rows.
    fn latent_projection(&self, values: bool) -> Result<Tensor> {
        let MlaDims {
            kv_lora,
            nope,
            value,
            ..
        } = self.mla.context("the model has no latent attention")?;
        let kv_b = self.read("self_attn.kv_b_proj.weight")?;
        let want = [self.heads * (nope + value), kv_lora];
        ensure!(
            kv_b.dims() == want,
            "kv_b_proj is {:?}, expected {want:?}",
            kv_b.dims()
        );
        let per_head = kv_b.reshape((self.heads, nope + value, kv_lora))?;
        let part = if values {
            per_head.narrow(1, nope, value)?
        } else {
            per_head.narrow(1, 0, nope)?.transpose(1, 2)?
        };
        Ok(part.contiguous()?)
    }
}

/// `t` stored as the GGUF would: F32 when `exact`, else Q8_0.
fn stored(t: &Tensor, exact: bool, name: &str) -> Result<QTensor> {
    let dtype = if exact {
        GgmlDType::F32
    } else {
        GgmlDType::Q8_0
    };
    QTensor::quantize(t, dtype).with_context(|| format!("storing {name} as {dtype:?}"))
}

impl TensorSource for MtpSource<'_> {
    fn tensor(&mut self, name: &str) -> Result<QTensor> {
        let part = self.in_layer(name)?;
        let t = match part {
            "attn_k_b.weight" => self.latent_projection(false)?,
            "attn_v_b.weight" => self.latent_projection(true)?,
            _ if part.contains("_exps.") => bail!("{name} is read per expert"),
            _ => {
                let (_, hf) = self
                    .names
                    .iter()
                    .find(|(gguf, _)| *gguf == part)
                    .with_context(|| format!("the MTP layer has no {name}"))?;
                self.read(hf)?
            }
        };
        // Matrices in Q8_0; vectors, the router and the latent projections
        // (as the attention keeps them) in F32.
        let exact = t.rank() == 1
            || matches!(
                part,
                "ffn_gate_inp.weight" | "attn_k_b.weight" | "attn_v_b.weight"
            );
        stored(&t, exact, name)
    }

    fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
        let proj = match self.in_layer(name)? {
            "ffn_gate_exps.weight" => "gate_proj",
            "ffn_up_exps.weight" => "up_proj",
            "ffn_down_exps.weight" => "down_proj",
            _ => bail!("{name} is not an expert tensor"),
        };
        let per_expert = format!("mlp.experts.{expert}.{proj}.weight");
        let t = if self
            .tensors
            .contains_key(self.full_name(&per_expert).as_str())
        {
            self.read(&per_expert)?
        } else {
            // Qwen3.5/3.6 publish the experts fused: `gate_up_proj`
            // (experts, 2 * ff, hidden), the gate rows then the up rows, and
            // `down_proj` (experts, hidden, ff).
            let e = expert as usize;
            if proj == "down_proj" {
                self.read_item("mlp.experts.down_proj", Some(e))?
            } else {
                let both = self.read_item("mlp.experts.gate_up_proj", Some(e))?;
                let ff = both.dim(0)? / 2;
                both.narrow(0, if proj == "gate_proj" { 0 } else { ff }, ff)?
                    .contiguous()?
            }
        };
        stored(&t, false, name)
    }

    fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
        self.metadata
    }
}

/// The MTP layer, all its experts included: block `num_layers` of the model.
pub struct Mtp {
    enorm: RmsNorm,
    hnorm: RmsNorm,
    /// [enorm(embedded) ; hnorm(hidden)] (2 × hidden) → hidden.
    eh_proj: Linear,
    block: Block,
    /// `shared_head.norm`, before the model's head.
    norm: RmsNorm,
    /// The NextN block of a `glm5-next` GGUF, which llama.cpp's graph defines
    /// (see the module doc), not the vLLM one of the other MTPs.
    nextn: bool,
    experts: ExpertBank,
    /// The head of the model's ends cut down to a draft vocabulary, if the
    /// MTP proposes among its tokens only; else it uses the ends' whole head.
    head: Option<LmHead>,
}

impl Mtp {
    /// Reads block `config.num_layers` (the one after the model's last) and
    /// its experts from `source`, onto `device`.
    pub fn load(
        source: &mut dyn TensorSource,
        config: &ModelConfig,
        device: &Device,
    ) -> Result<Self> {
        Self::build(source, config, device, false)
    }

    /// The NextN block a `glm5-next` or `sensenova_loop` GGUF carries after its trunk,
    /// read from `source` (the model's own file) onto `device`. Its head norm is
    /// `shared_head_norm`, or the model's `output_norm` if the file has none. The block
    /// of `sensenova_loop` runs the graph of `qwen35` (as [`Mtp::load`]), not the one
    /// of `glm5-next`.
    pub fn load_nextn(
        source: &mut dyn TensorSource,
        config: &ModelConfig,
        device: &Device,
    ) -> Result<Self> {
        ensure!(
            config.nextn_layers > 0,
            "the model has no NextN block (nextn_predict_layers is 0)"
        );
        Self::build(source, config, device, config.visits.is_none())
    }

    fn build(
        source: &mut dyn TensorSource,
        config: &ModelConfig,
        device: &Device,
        nextn: bool,
    ) -> Result<Self> {
        let source = &mut OnDevice {
            inner: source,
            device,
        };
        let layer = config.num_layers;
        let eps = config.rms_norm_eps;
        let name = |part: &str| format!("blk.{layer}.nextn.{part}.weight");
        let rotary = Arc::new(Rope::new(config.rope_dims(), config.rope_theta, device)?);
        let experts = config.expert_pieces(layer..layer + 1, 0..config.expert_count as u32);
        // The MTP block is full attention (gated GQA in qwen35moe, like the
        // trunk's full-attention blocks): load it as such, even when the trunk
        // mixes linear and full attention by `full_attention_interval`. So the
        // config for the block drops the linear dims; `Block::load` then
        // chooses GQA, not `LinearAttention`. The NextN block of `glm5-next`
        // has no hyper-connections either: a plain residual.
        let block_config = {
            let mut c = config.clone();
            c.linear = None;
            if nextn {
                c.hyper = None;
            }
            c
        };
        let head_norm =
            if (nextn || config.visits.is_some()) && !source.has(&name("shared_head_norm")) {
                "output_norm.weight".to_string()
            } else {
                name("shared_head_norm")
            };
        Ok(Self {
            enorm: rms_norm(source, &name("enorm"), eps)?,
            hnorm: rms_norm(source, &name("hnorm"), eps)?,
            eh_proj: Linear::load(source, &name("eh_proj"))?,
            norm: rms_norm(source, &head_norm, eps)?,
            block: Block::load(source, &block_config, &rotary, layer)?,
            nextn,
            experts: ExpertBank::load(source, experts, device)?,
            head: None,
        })
    }

    /// An empty cache for a conversation: one layer.
    pub fn new_cache(&self) -> KvCache {
        KvCache::new(1)
    }

    /// `embedded`: the next tokens, embedded (1, n, hidden); `hidden`: the
    /// chain's final states of the positions before them, before the final
    /// norm (1, n, hidden). Gives h' (1, n, hidden) at positions `offset..`
    /// of `cache`, first dropping any cached position at or beyond `offset`.
    /// As in vLLM's MTP layer, position 0 does not look at its token: its
    /// embedding counts as zeros. (The NextN block of `glm5-next` does look at it,
    /// and `hidden` is the state after the final norm.)
    pub fn forward(
        &self,
        embedded: &Tensor,
        hidden: &Tensor,
        offset: usize,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        ensure!(
            cache.layers.len() == 1,
            "the MTP's cache has one layer, not {}",
            cache.layers.len()
        );
        let embedded = if offset == 0 && !self.nextn {
            let n = embedded.dim(1)?;
            let zeros = embedded.narrow(1, 0, 1)?.zeros_like()?;
            if n == 1 {
                zeros
            } else {
                Tensor::cat(&[&zeros, &embedded.narrow(1, 1, n - 1)?], 1)?
            }
        } else {
            embedded.clone()
        };
        let x = Tensor::cat(
            &[
                &self.enorm.forward(&embedded)?,
                &self.hnorm.forward(hidden)?,
            ],
            D::Minus1,
        )?;
        self.block.forward(
            &self.eh_proj.forward(&x)?,
            offset,
            &mut cache.layers[0],
            &self.experts,
            &NoExperts,
        )
    }

    /// h' (1, n, hidden) → the token each position proposes: the MTP's own
    /// norm, then its cut head or else the head of `ends`.
    pub fn predict(&self, ends: &Stage, h: &Tensor) -> Result<Vec<u32>> {
        let head = match &self.head {
            Some(head) => head,
            None => ends.lm_head().context("these ends have no LM head")?,
        };
        head.predict(&self.norm.forward(h)?)
    }

    /// The state a step after `h'` chains on: `h'` itself, or in the NextN block
    /// of `glm5-next` its normed form.
    fn chained(&self, h: &Tensor) -> Result<Tensor> {
        if self.nextn {
            Ok(self.norm.forward(h)?)
        } else {
            Ok(h.clone())
        }
    }

    /// This MTP proposing only the tokens of `vocab`: a copy of the head of
    /// `ends` cut down to their rows. The ends keep their whole head, with
    /// which the model itself predicts.
    pub fn with_draft_vocab(mut self, ends: &Stage, vocab: &DraftVocab) -> Result<Self> {
        let head = ends.lm_head().context("these ends have no LM head")?;
        self.head = Some(computing_on(ends.device(), || head.cut_to(vocab))?);
        Ok(self)
    }

    /// The vocabulary its proposals are cut to, if any.
    pub fn draft_vocab(&self) -> Option<&DraftVocab> {
        self.head.as_ref().and_then(LmHead::vocab)
    }
}

/// The MTP as the draft of one conversation: its own cache, and the
/// model's ends (embedding and head), which the MTP shares.
pub struct MtpDraft {
    mtp: Arc<Mtp>,
    ends: Arc<Stage>,
    cache: KvCache,
    /// The last chunk the target computed: its first position and its final
    /// states (1, n, hidden), from which proposals start.
    last: Option<(usize, Tensor)>,
}

impl MtpDraft {
    pub fn new(mtp: Arc<Mtp>, ends: Arc<Stage>) -> Self {
        let cache = mtp.new_cache();
        Self {
            mtp,
            ends,
            cache,
            last: None,
        }
    }

    /// Bytes of memory its cache takes.
    pub fn cache_bytes(&self) -> u64 {
        self.cache.bytes()
    }

    /// The rows its cache holds for positions `..positions`, as f32 bits: to
    /// compare two drafts in tests.
    #[cfg(any(test, feature = "testing"))]
    pub fn cache_bits(&self, positions: usize) -> Result<Vec<u32>> {
        let layer = self.cache.layers[0]
            .as_ref()
            .context("the MTP's cache is empty")?;
        let rows = layer.keys_values()?.0.narrow(2, 0, positions)?;
        Ok(crate::testing::bits(&rows.to_dtype(DType::F32)?))
    }

    /// `tokens` embedded (1, n, hidden): the NextN block reads one stream of the
    /// four the model's embedding repeats.
    fn embed(&self, tokens: &[u32]) -> Result<Tensor> {
        let embedded = self.ends.embed(tokens)?;
        if self.mtp.nextn {
            Ok(embedded
                .narrow(2, 0, self.ends.config().hidden_size)?
                .contiguous()?)
        } else {
            Ok(embedded)
        }
    }

    /// One MTP step from `hidden` (1, 1, hidden) at `position`, with `token`
    /// after it: h' at `position`, in the cache.
    fn step(&mut self, token: u32, hidden: &Tensor, position: usize) -> Result<Tensor> {
        let embedded = self.embed(&[token])?;
        self.mtp
            .forward(&embedded, hidden, position, &mut self.cache)
    }

    /// The body of [`HiddenDraft::propose`], without the GPU's turn.
    fn propose_alone(&mut self, valid: usize, next: u32, k: usize) -> Result<Vec<u32>> {
        let (from, chunk) = self
            .last
            .as_ref()
            .context("the MTP has seen no state yet")?;
        let rows = chunk.dim(1)?;
        ensure!(
            (*from..from + rows).contains(&valid),
            "position {valid} is not in the last chunk, {from}..{}",
            from + rows
        );
        let state = chunk.narrow(1, valid - from, 1)?;
        let mut h = self.step(next, &state, valid)?;
        let mut proposed = Vec::with_capacity(k);
        while proposed.len() < k {
            if let Some(&last) = proposed.last() {
                let state = self.mtp.chained(&h)?;
                h = self.step(last, &state, valid + proposed.len())?;
            }
            proposed.extend(self.mtp.predict(&self.ends, &h)?);
        }
        Ok(proposed)
    }
}

impl HiddenDraft for MtpDraft {
    /// Drops the cache from `offset` on, computes the positions whose next
    /// token is known and keeps the chunk for the proposals. On a GPU, its caller
    /// runs it within its turn there (`computing_on`): it does not take one.
    fn absorb(&mut self, offset: usize, hidden: &Tensor, next: &[u32]) -> Result<()> {
        let hidden = if self.mtp.nextn {
            let (wide, narrow) = (
                self.ends.config().residual_width(),
                self.ends.config().hidden_size,
            );
            ensure!(
                hidden.dim(2)? == wide,
                "the NextN reads the trunk's {wide} columns ({narrow} per stream), got {}",
                hidden.dim(2)?
            );
            self.ends.normed_hidden(hidden)?
        } else {
            hidden.clone()
        };
        let n = hidden.dim(1)?;
        ensure!(
            next.len() == n || next.len() + 1 == n,
            "{} next tokens for {n} positions",
            next.len()
        );
        ensure!(
            offset <= self.cache.len(),
            "the MTP holds {} positions: it cannot go on at {offset}",
            self.cache.len()
        );
        self.cache.truncate(offset)?;
        if !next.is_empty() {
            let embedded = self.embed(next)?;
            let known = hidden.narrow(1, 0, next.len())?;
            self.mtp
                .forward(&embedded, &known, offset, &mut self.cache)?;
        }
        self.last = Some((offset, hidden));
        Ok(())
    }

    /// Computes position `valid` from its state in the last chunk and `next`,
    /// then chains k − 1 steps on its own h'. Alone on the GPU if the MTP is there
    /// (`computing_on`), as the generation loop calls it between the target's calls.
    /// (`absorb` does not: its caller computes the target's ends in the same turn.)
    fn propose(&mut self, valid: usize, next: u32, k: usize) -> Result<Vec<u32>> {
        let device = self.ends.device().clone();
        computing_on(&device, || self.propose_alone(valid, next, k))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::path::Path;

    use candle_core::IndexOp;

    use super::*;
    use crate::safetensors::{SafetensorsHeader, json_len};
    use crate::source::GgufFile;
    use crate::stage::{ROWWISE_MAX, StageSpec, argmax_tokens};
    use crate::testing::{
        TINY_EXPERTS, TINY_GLM5_HIDDEN, TINY_HIDDEN, TINY_LAYERS, TINY_QWEN35_LAYERS, TINY_VOCAB,
        bits, rows, tiny_glm4moe_gguf, tiny_glm4moe_mtp_safetensors, tiny_mla_gguf,
        tiny_mtp_safetensors, tiny_qwen35_gguf, tiny_qwen35_mtp_safetensors,
    };
    use crate::vocab::DraftVocab;

    /// The MTP piece of a safetensors `file`: its tensors in the order of
    /// the header, and their bytes one after another.
    fn piece_of(file: &[u8]) -> (Vec<u8>, Vec<SafeTensorInfo>) {
        let (header, _) = SafetensorsHeader::parse(file).unwrap();
        let bytes = header
            .tensors
            .iter()
            .flat_map(|t| &file[t.offset as usize..(t.offset + t.len) as usize])
            .copied()
            .collect();
        (bytes, header.tensors)
    }

    fn values(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        values(&(a - b).unwrap())
            .into_iter()
            .fold(0.0, |m, x| m.max(x.abs()))
    }

    /// `got` holds the values of `want` rounded to BF16 and, unless it is
    /// F32, then to Q8_0 (an error of at most half a step of 1/127 of its
    /// block's largest value).
    fn assert_holds(got: &QTensor, want: &Tensor, name: &str) {
        assert_eq!(got.shape().dims(), want.dims(), "{name}");
        let (got, want) = (values(&got.dequantize(&Device::Cpu).unwrap()), values(want));
        let largest = want.iter().fold(0f32, |m, x| m.max(x.abs()));
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            let bound = b.abs() / 256.0 + largest / 100.0;
            assert!((a - b).abs() <= bound, "{name}[{i}]: {a} vs {b}");
        }
    }

    #[test]
    fn mtp_names_map_to_the_gguf_layout() {
        // The safetensors hold block 1 of the tiny model: read as block 1,
        // each tensor must be the GGUF's.
        let gguf = tiny_mla_gguf();
        let mut reader = Cursor::new(&gguf);
        let content = gguf_file::Content::read(&mut reader).unwrap();
        let (piece, tensors) = piece_of(&tiny_mtp_safetensors(1));
        let mut source = MtpSource::new(&piece, &tensors, 1, &content.metadata).unwrap();
        assert_eq!(source.metadata().len(), content.metadata.len());

        let mut names: Vec<&String> = content
            .tensor_infos
            .keys()
            .filter(|n| n.starts_with("blk.1."))
            .collect();
        names.sort();
        assert_eq!(names.len(), 18);
        for name in names {
            let want = content
                .tensor(&mut reader, name, &Device::Cpu)
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap();
            if name.contains("_exps") {
                // Read per expert, as from a store of pieces.
                assert!(source.tensor(name).is_err(), "{name} whole");
                for e in 0..TINY_EXPERTS {
                    let got = source.expert(name, e).unwrap();
                    assert_eq!(got.dtype(), GgmlDType::Q8_0, "{name}");
                    assert_holds(&got, &want.i(e as usize).unwrap(), name);
                }
                assert!(source.expert(name, TINY_EXPERTS).is_err());
                continue;
            }
            let got = source.tensor(name).unwrap();
            // Matrices in Q8_0; norms, the bias, the router and the latent
            // projections (split out of `kv_b_proj`) in F32, BF16-exact.
            let f32 = want.rank() == 1
                || ["ffn_gate_inp", "attn_k_b", "attn_v_b"]
                    .iter()
                    .any(|p| name.contains(p));
            let dtype = if f32 { GgmlDType::F32 } else { GgmlDType::Q8_0 };
            assert_eq!(got.dtype(), dtype, "{name}");
            if f32 {
                let (a, b) = (
                    values(&got.dequantize(&Device::Cpu).unwrap()),
                    values(&want),
                );
                assert_eq!(got.shape().dims(), want.dims(), "{name}");
                for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                    assert!((a - b).abs() <= b.abs() / 256.0, "{name}[{i}]: {a} vs {b}");
                }
            } else {
                assert_holds(&got, &want, name);
            }
        }

        // The MTP's own tensors.
        let h = TINY_HIDDEN;
        for (part, dims, dtype) in [
            ("enorm", vec![h], GgmlDType::F32),
            ("hnorm", vec![h], GgmlDType::F32),
            ("eh_proj", vec![h, 2 * h], GgmlDType::Q8_0),
            ("shared_head_norm", vec![h], GgmlDType::F32),
        ] {
            let t = source
                .tensor(&format!("blk.1.nextn.{part}.weight"))
                .unwrap();
            assert_eq!(
                (t.shape().dims(), t.dtype()),
                (dims.as_slice(), dtype),
                "{part}"
            );
        }
        // Another block, a name it has not got, a tensor that is not an expert's.
        assert!(source.tensor("blk.0.attn_q_a.weight").is_err());
        assert!(source.tensor("blk.1.attn_q.weight").is_err());
        assert!(source.expert("blk.1.attn_q_a.weight", 0).is_err());
    }

    /// GLM-4.5-Air's MTP layer comes from safetensors with Hugging Face names.
    /// Read through `MtpSource`, every tensor is the one of block 1 of the GGUF,
    /// including the grouped-query biases and the norm after the attention
    /// residual, which the MLA mapping has no names for.
    #[test]
    fn gqa_mtp_names_map_to_the_gguf_layout() {
        let gguf = tiny_glm4moe_gguf();
        let mut reader = Cursor::new(&gguf);
        let content = gguf_file::Content::read(&mut reader).unwrap();
        let (piece, tensors) = piece_of(&tiny_glm4moe_mtp_safetensors(1));
        let mut source = MtpSource::new(&piece, &tensors, 1, &content.metadata).unwrap();
        let mut names: Vec<&String> = content
            .tensor_infos
            .keys()
            .filter(|n| n.starts_with("blk.1."))
            .collect();
        names.sort();
        assert_eq!(names.len(), 17);
        for name in names {
            let want = content
                .tensor(&mut reader, name, &Device::Cpu)
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap();
            if name.contains("_exps") {
                assert!(source.tensor(name).is_err(), "{name} whole");
                for e in 0..TINY_EXPERTS {
                    assert_holds(
                        &source.expert(name, e).unwrap(),
                        &want.i(e as usize).unwrap(),
                        name,
                    );
                }
                continue;
            }
            let got = source.tensor(name).unwrap();
            // The router and the vectors are kept in F32, as in the MLA layer.
            let exact = want.rank() == 1 || name.contains("ffn_gate_inp");
            let dtype = if exact {
                GgmlDType::F32
            } else {
                GgmlDType::Q8_0
            };
            assert_eq!(got.dtype(), dtype, "{name}");
            assert_holds(&got, &want, name);
        }
        for (part, dims, dtype) in [
            ("enorm", vec![TINY_HIDDEN], GgmlDType::F32),
            ("hnorm", vec![TINY_HIDDEN], GgmlDType::F32),
            (
                "eh_proj",
                vec![TINY_HIDDEN, 2 * TINY_HIDDEN],
                GgmlDType::Q8_0,
            ),
            ("shared_head_norm", vec![TINY_HIDDEN], GgmlDType::F32),
        ] {
            let t = source
                .tensor(&format!("blk.1.nextn.{part}.weight"))
                .unwrap();
            assert_eq!(
                (t.shape().dims(), t.dtype()),
                (dims.as_slice(), dtype),
                "{part}"
            );
        }
        assert!(source.tensor("blk.1.attn_q_a.weight").is_err());
        assert!(source.tensor("blk.0.attn_q.weight").is_err());
    }

    /// A whole MTP step of a grouped-query model: the block runs with its own
    /// q/k/v biases and partial RoPE, and predicts with the model's head.
    #[test]
    fn a_gqa_mtp_step_runs_the_glm4moe_block() {
        let gguf = tiny_glm4moe_gguf();
        let metadata = gguf_file::Content::read(&mut Cursor::new(&gguf))
            .unwrap()
            .metadata;
        let config = ModelConfig::from_metadata(&metadata).unwrap();
        assert!(config.mla.is_none());
        let layer = TINY_LAYERS;
        let (piece, tensors) = piece_of(&tiny_glm4moe_mtp_safetensors(layer));
        let mut source = MtpSource::new(&piece, &tensors, layer, &metadata).unwrap();
        let mtp = Mtp::load(&mut source, &config, &Device::Cpu).unwrap();
        let mut cache = mtp.new_cache();
        assert_eq!(config.layer_cache_bytes_per_position(), 512);

        let embedded = rows(7, TINY_HIDDEN, 1).unsqueeze(0).unwrap();
        let hidden = rows(7, TINY_HIDDEN, 2).unsqueeze(0).unwrap();
        let mut last = None;
        for (at, len) in [(0, 5), (5, 2)] {
            let got = mtp
                .forward(
                    &embedded.narrow(1, at, len).unwrap(),
                    &hidden.narrow(1, at, len).unwrap(),
                    at,
                    &mut cache,
                )
                .unwrap();
            assert_eq!(got.dims3().unwrap(), (1, len, TINY_HIDDEN));
            assert!(values(&got).iter().all(|x| x.is_finite()));
            last = Some(got);
        }
        assert_eq!(cache.len(), 7);
        let ends = tiny_ends_on("glm4moe-step", true, &Device::Cpu, tiny_glm4moe_gguf());
        let head_norm = source
            .tensor(&format!("blk.{layer}.nextn.shared_head_norm.weight"))
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap();
        let norm = |x: &Tensor| {
            candle_nn::ops::rms_norm(x, &head_norm, config.rms_norm_eps as f32).unwrap()
        };
        let h = last.unwrap().narrow(1, 1, 1).unwrap();
        // Its own norm, then the target's head, gives one token.
        let logits = ends.lm_head().unwrap().logits(&norm(&h)).unwrap();
        assert_eq!(
            mtp.predict(&ends, &h).unwrap(),
            argmax_tokens(&logits).unwrap()
        );
        assert!(
            mtp.forward(&embedded, &hidden, 0, &mut KvCache::new(2))
                .is_err()
        );
    }

    /// The MTP layer of Qwen3.5/3.6 (`qwen35moe`) loads through `MtpSource`
    /// and `Mtp::load`: its block (gated GQA, q/k norms, shared expert with a
    /// gate of its own) and the MTP's own tensors (`fc`, two pre-fc norms, the
    /// shared head norm) come from the safetensors by their Hugging Face
    /// names; a step on CPU returns finite hidden states and predicts with
    /// the model's head.
    #[test]
    fn qwen35_mtp_loads_and_predicts() {
        let gguf = tiny_qwen35_gguf();
        let metadata = gguf_file::Content::read(&mut Cursor::new(&gguf))
            .unwrap()
            .metadata;
        let config = ModelConfig::from_metadata(&metadata).unwrap();
        assert!(config.mla.is_none());
        assert_eq!(config.num_layers, TINY_QWEN35_LAYERS as usize);
        // The MTP block is the one after the trunk: layer 4 of the qwen35moe
        // model, the same shape as the trunk's full-attention block (index 3).
        let layer = config.num_layers as u32;
        let (piece, tensors) = piece_of(&tiny_qwen35_mtp_safetensors());
        let mut source = MtpSource::new(&piece, &tensors, layer, &metadata).unwrap();
        let mtp = Mtp::load(&mut source, &config, &Device::Cpu).unwrap();
        let mut cache = mtp.new_cache();
        assert_eq!(cache.layers.len(), 1);

        // The block's tensors are reachable through the GGUF names, mapped to
        // the qwen35moe Hugging Face layout (`mtp.layers.0.*`).
        for name in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "attn_q_norm",
            "attn_k_norm",
            "attn_norm",
            "post_attention_norm",
            "ffn_gate_inp",
            "ffn_gate_inp_shexp",
            "ffn_gate_shexp",
            "ffn_up_shexp",
            "ffn_down_shexp",
        ] {
            assert!(
                source.tensor(&format!("blk.{layer}.{name}.weight")).is_ok(),
                "{name}"
            );
        }
        for e in 0..TINY_EXPERTS {
            assert!(
                source
                    .expert(&format!("blk.{layer}.ffn_gate_exps.weight"), e)
                    .is_ok(),
                "expert {e}"
            );
        }
        // The MTP's own tensors are at `blk.{layer}.nextn.*`.
        for part in ["enorm", "hnorm", "eh_proj", "shared_head_norm"] {
            assert!(
                source
                    .tensor(&format!("blk.{layer}.nextn.{part}.weight"))
                    .is_ok(),
                "{part}"
            );
        }
        // A name that is neither in the block nor the MTP's own fails.
        assert!(source.tensor("blk.0.attn_q.weight").is_err());
        assert!(source.expert("blk.0.attn_q.weight", 0).is_err());

        let embedded = rows(7, TINY_HIDDEN, 1).unsqueeze(0).unwrap();
        let hidden = rows(7, TINY_HIDDEN, 2).unsqueeze(0).unwrap();
        let mut last = None;
        for (at, len) in [(0, 5), (5, 2)] {
            let got = mtp
                .forward(
                    &embedded.narrow(1, at, len).unwrap(),
                    &hidden.narrow(1, at, len).unwrap(),
                    at,
                    &mut cache,
                )
                .unwrap();
            assert_eq!(got.dims3().unwrap(), (1, len, TINY_HIDDEN));
            assert!(values(&got).iter().all(|x| x.is_finite()));
            last = Some(got);
        }
        assert_eq!(cache.len(), 7);
        // Its own norm, then the target's head, gives one token, as the GLM
        // MTP does: the qwen35moe MTP only differs in the names and the block.
        let ends = tiny_ends_on("qwen35moe-step", true, &Device::Cpu, tiny_qwen35_gguf());
        let head_norm = source
            .tensor(&format!("blk.{layer}.nextn.shared_head_norm.weight"))
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap();
        let norm = |x: &Tensor| {
            candle_nn::ops::rms_norm(x, &head_norm, config.rms_norm_eps as f32).unwrap()
        };
        let h = last.unwrap().narrow(1, 1, 1).unwrap();
        let logits = ends.lm_head().unwrap().logits(&norm(&h)).unwrap();
        assert_eq!(
            mtp.predict(&ends, &h).unwrap(),
            argmax_tokens(&logits).unwrap()
        );
    }

    #[test]
    fn a_piece_of_the_wrong_length_is_refused() {
        let metadata = gguf_file::Content::read(&mut Cursor::new(tiny_mla_gguf()))
            .unwrap()
            .metadata;
        let (piece, tensors) = piece_of(&tiny_mtp_safetensors(1));
        assert!(MtpSource::new(&piece[1..], &tensors, 1, &metadata).is_err());
    }

    #[test]
    fn an_mtp_step_follows_its_definition() {
        let gguf = tiny_mla_gguf();
        let metadata = gguf_file::Content::read(&mut Cursor::new(&gguf))
            .unwrap()
            .metadata;
        let config = ModelConfig::from_metadata(&metadata).unwrap();
        // The MTP is the block after the model's last.
        let layer = TINY_LAYERS;
        let (piece, tensors) = piece_of(&tiny_mtp_safetensors(layer));
        let mut source = MtpSource::new(&piece, &tensors, layer, &metadata).unwrap();
        let mtp = Mtp::load(&mut source, &config, &Device::Cpu).unwrap();
        let mut weight = |part: &str| {
            source
                .tensor(&format!("blk.{layer}.nextn.{part}.weight"))
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap()
        };
        let (enorm, hnorm, head_norm) =
            (weight("enorm"), weight("hnorm"), weight("shared_head_norm"));
        let eps = config.rms_norm_eps as f32;
        // The RMS norm formula, as candle's `RmsNorm` computes it.
        let norm = |x: &Tensor, w: &Tensor| candle_nn::ops::rms_norm(x, w, eps).unwrap();
        // block(eh_proj([first ; second])), in the block's cache of `cache`.
        let by_hand = |first: &Tensor, second: &Tensor, offset: usize, cache: &mut KvCache| {
            let x = Tensor::cat(&[first, second], 2).unwrap();
            let x = mtp.eh_proj.forward(&x).unwrap();
            mtp.block
                .forward(&x, offset, &mut cache.layers[0], &mtp.experts, &NoExperts)
                .unwrap()
        };

        let embedded = rows(7, TINY_HIDDEN, 1).unsqueeze(0).unwrap();
        let hidden = rows(7, TINY_HIDDEN, 2).unsqueeze(0).unwrap();
        let mut cache = mtp.new_cache();
        let (mut want_cache, mut swapped_cache) = (mtp.new_cache(), mtp.new_cache());
        assert_eq!(cache.layers.len(), 1);
        // A prefill, then one position at a time, each at its offset in the
        // MTP's own cache.
        let mut last = None;
        for (at, len) in [(0, 5), (5, 1), (6, 1)] {
            let e = embedded.narrow(1, at, len).unwrap();
            let h = hidden.narrow(1, at, len).unwrap();
            let got = mtp.forward(&e, &h, at, &mut cache).unwrap();
            assert_eq!(got.dims3().unwrap(), (1, len, TINY_HIDDEN));
            // Position 0 does not look at its token: its embedding is zeros.
            let seen = if at == 0 {
                let zeros = e.narrow(1, 0, 1).unwrap().zeros_like().unwrap();
                Tensor::cat(&[&zeros, &e.narrow(1, 1, len - 1).unwrap()], 1).unwrap()
            } else {
                e.clone()
            };
            let want = by_hand(&norm(&seen, &enorm), &norm(&h, &hnorm), at, &mut want_cache);
            let diff = max_abs_diff(&got, &want);
            assert!(diff < 1e-5, "at {at}: {diff}");
            // The embedded tokens go first: the other order is another model.
            let swapped = by_hand(&norm(&h, &hnorm), &norm(&e, &enorm), at, &mut swapped_cache);
            assert!(max_abs_diff(&got, &swapped) > 1e-2, "at {at}");
            last = Some(got);
        }
        assert_eq!(cache.len(), 7);
        let wrong = &mut KvCache::new(2);
        assert!(mtp.forward(&embedded, &hidden, 0, wrong).is_err());

        // A prediction: the MTP's own norm, then the model's head.
        let (ends, no_head) = (tiny_ends("step", true), tiny_ends("step", false));
        let h = last.unwrap();
        let logits = ends
            .lm_head()
            .unwrap()
            .logits(&norm(&h, &head_norm))
            .unwrap();
        assert_eq!(
            mtp.predict(&ends, &h).unwrap(),
            argmax_tokens(&logits).unwrap()
        );
        assert!(mtp.predict(&no_head, &h).is_err());
    }

    /// Cut to a draft vocabulary, the MTP proposes the best of its ids by the
    /// whole head's scores, and nothing outside it; the ends keep their whole head.
    #[test]
    fn an_mtp_cut_to_a_draft_vocabulary_proposes_only_its_ids() {
        let ends = tiny_ends("cut", true);
        let vocab = DraftVocab::new((0..TINY_VOCAB as u32).step_by(2).collect()).unwrap();
        let whole = tiny_mtp();
        let cut = tiny_mtp().with_draft_vocab(&ends, &vocab).unwrap();
        assert_eq!(cut.draft_vocab(), Some(&vocab));
        assert_eq!(whole.draft_vocab(), None);
        let h = rows(6, TINY_HIDDEN, 11).unsqueeze(0).unwrap();
        let normed = whole.norm.forward(&h).unwrap();
        let scores = ends.lm_head().unwrap().logits(&normed).unwrap();
        let ids = Tensor::new(vocab.ids(), &Device::Cpu).unwrap();
        let want: Vec<u32> = argmax_tokens(&scores.index_select(&ids, 2).unwrap())
            .unwrap()
            .into_iter()
            .map(|i| vocab.ids()[i as usize])
            .collect();
        let got = cut.predict(&ends, &h).unwrap();
        assert_eq!(got, want);
        assert!(got.iter().all(|&t| vocab.contains(t)));
        assert_eq!(
            whole.predict(&ends, &h).unwrap(),
            argmax_tokens(&scores).unwrap()
        );
        assert_eq!(ends.draft_vocab(), None);
    }

    /// The MTP of the tiny model (its block `TINY_LAYERS`).
    fn tiny_mtp() -> Mtp {
        tiny_mtp_on(&Device::Cpu)
    }

    /// [`tiny_mtp`] on `device`.
    fn tiny_mtp_on(device: &Device) -> Mtp {
        let metadata = gguf_file::Content::read(&mut Cursor::new(tiny_mla_gguf()))
            .unwrap()
            .metadata;
        let config = ModelConfig::from_metadata(&metadata).unwrap();
        let (piece, tensors) = piece_of(&tiny_mtp_safetensors(TINY_LAYERS));
        let mut source = MtpSource::new(&piece, &tensors, TINY_LAYERS, &metadata).unwrap();
        Mtp::load(&mut source, &config, device).unwrap()
    }

    /// The ends of the tiny model: its embedding, and its head if `head`.
    /// `tag` names the test, so tests running together use files of their own.
    fn tiny_ends(tag: &str, head: bool) -> Stage {
        tiny_ends_on(tag, head, &Device::Cpu, tiny_mla_gguf())
    }

    /// [`tiny_ends`] on `device`, from the bytes of another tiny `gguf`.
    fn tiny_ends_on(tag: &str, head: bool, device: &Device, gguf: Vec<u8>) -> Stage {
        let path = std::env::temp_dir().join(format!(
            "iamule-mtp-ends-{tag}-{head}-{}-{}.gguf",
            device.is_cpu(),
            std::process::id()
        ));
        std::fs::write(&path, gguf).unwrap();
        let spec = StageSpec {
            layers: 0..0,
            embed: true,
            head,
            experts: 0..0,
        };
        let ends = Stage::load(&mut GgufFile::open(&path).unwrap(), spec, device).unwrap();
        let _ = std::fs::remove_file(&path);
        ends
    }

    /// As vLLM's MTP layer, position 0 (absolute, not the first of a call)
    /// does not look at its token.
    #[test]
    fn the_mtp_ignores_the_token_at_position_0() {
        let mtp = tiny_mtp();
        let hidden = rows(6, TINY_HIDDEN, 7).unsqueeze(0).unwrap();
        let embedded = rows(6, TINY_HIDDEN, 8).unsqueeze(0).unwrap();
        let other = rows(1, TINY_HIDDEN, 9).unsqueeze(0).unwrap();
        // `embedded` with row `i` replaced by `other`.
        let changed = |i: usize| {
            let rows = (0..6).map(|r| {
                let row = if r == i { &other } else { &embedded };
                row.narrow(1, if r == i { 0 } else { r }, 1).unwrap()
            });
            Tensor::cat(&rows.collect::<Vec<_>>(), 1).unwrap()
        };
        let all = |e: &Tensor| bits(&mtp.forward(e, &hidden, 0, &mut mtp.new_cache()).unwrap());
        assert_eq!(all(&changed(0)), all(&embedded));
        assert_ne!(all(&changed(1)), all(&embedded));
        // Position 5, first of its call, looks at its token.
        let last = |e: &Tensor| {
            let mut cache = mtp.new_cache();
            let (head, h) = (e.narrow(1, 0, 5).unwrap(), hidden.narrow(1, 0, 5).unwrap());
            mtp.forward(&head, &h, 0, &mut cache).unwrap();
            let (tail, h) = (e.narrow(1, 5, 1).unwrap(), hidden.narrow(1, 5, 1).unwrap());
            bits(&mtp.forward(&tail, &h, 5, &mut cache).unwrap())
        };
        assert_ne!(last(&changed(5)), last(&embedded));
    }

    /// The rows the draft's cache holds, as f32 bits.
    fn held(draft: &MtpDraft) -> Vec<u32> {
        let layer = draft.cache.layers[0].as_ref().unwrap();
        bits(&layer.keys_values().unwrap().0.to_dtype(DType::F32).unwrap())
    }

    #[test]
    fn the_mtp_draft_resyncs_after_a_rejection() {
        let (mtp, ends) = (Arc::new(tiny_mtp()), Arc::new(tiny_ends("resync", true)));
        // The target's states of the conversation's positions, and its tokens.
        let hidden = rows(8, TINY_HIDDEN, 10).unsqueeze(0).unwrap();
        let tokens: Vec<u32> = (0..9).map(|i| (i * 7 + 3) % TINY_VOCAB as u32).collect();

        // From scratch: positions 0..7 in one call, then proposals after 6.
        let mut fresh = MtpDraft::new(mtp.clone(), ends.clone());
        fresh
            .absorb(0, &hidden.narrow(1, 0, 7).unwrap(), &tokens[1..8])
            .unwrap();
        assert_eq!(fresh.cache.len(), 7);
        let before = held(&fresh);
        let want = fresh.propose(6, tokens[7], 2).unwrap();
        assert_eq!(want.len(), 2);
        // Position 6 again, then one chained position.
        assert_eq!(fresh.cache.len(), 8);
        assert_eq!(held(&fresh)[..before.len()], before);

        // A prefill of positions 0..5, then 3 proposals after position 4.
        let mut draft = MtpDraft::new(mtp, ends);
        draft
            .absorb(0, &hidden.narrow(1, 0, 5).unwrap(), &tokens[1..5])
            .unwrap();
        assert_eq!(draft.cache.len(), 4);
        assert_eq!(draft.propose(4, tokens[5], 3).unwrap().len(), 3);
        // The target checks [t5, d1, d2, d3]: d1 is right, d2 wrong, so the
        // states of positions 7 and 8 are of tokens not in the conversation.
        let wrong = (tokens[7] + 1) % TINY_VOCAB as u32;
        let checked = Tensor::cat(
            &[
                &hidden.narrow(1, 5, 2).unwrap(),
                &rows(2, TINY_HIDDEN, 11).unsqueeze(0).unwrap(),
            ],
            1,
        )
        .unwrap();
        draft.absorb(5, &checked, &[tokens[6], wrong, 9]).unwrap();
        // Position 6 went with the wrong token.
        assert_eq!(draft.cache.len(), 8);
        assert_ne!(held(&draft)[..before.len()], before);
        // One accepted: the target's correction follows position 6.
        let got = draft.propose(6, tokens[7], 2).unwrap();
        assert_eq!(got, want);
        assert_eq!(held(&draft), held(&fresh));
    }

    #[test]
    fn the_mtp_draft_refuses_what_it_cannot_follow() {
        let (mtp, ends) = (Arc::new(tiny_mtp()), Arc::new(tiny_ends("refuses", true)));
        let hidden = rows(4, TINY_HIDDEN, 12).unsqueeze(0).unwrap();
        let mut draft = MtpDraft::new(mtp, ends);
        // Nothing absorbed yet.
        assert!(draft.propose(0, 1, 1).is_err());
        draft
            .absorb(0, &hidden.narrow(1, 0, 3).unwrap(), &[1, 2])
            .unwrap();
        // Not a position of the last chunk.
        assert!(draft.propose(3, 1, 1).is_err());
        // A chunk after a gap: position 2 was never computed.
        assert!(
            draft
                .absorb(3, &hidden.narrow(1, 3, 1).unwrap(), &[])
                .is_err()
        );
        // Too many or too few next tokens.
        assert!(draft.absorb(0, &hidden, &[1, 2, 3, 4, 5]).is_err());
        assert!(draft.absorb(0, &hidden, &[1, 2]).is_err());
        // With k = 0 it takes the position in and proposes nothing.
        assert_eq!(draft.propose(2, 3, 0).unwrap(), Vec::<u32>::new());
        assert_eq!(draft.cache.len(), 3);
        draft
            .absorb(3, &hidden.narrow(1, 3, 1).unwrap(), &[])
            .unwrap();
    }

    /// A position gives the same bits alone or with others in one call of
    /// up to `ROWWISE_MAX` rows: chained drafts and accepted tokens reach the
    /// MTP in calls of several rows.
    #[test]
    fn an_mtp_position_is_the_same_alone_or_batched() {
        let mtp = tiny_mtp();
        let (prompt, n) = (5, ROWWISE_MAX);
        let embedded = rows(prompt + n, TINY_HIDDEN, 3).unsqueeze(0).unwrap();
        let hidden = rows(prompt + n, TINY_HIDDEN, 4).unsqueeze(0).unwrap();
        let call = |at: usize, len: usize, cache: &mut KvCache| {
            let (e, h) = (embedded.narrow(1, at, len), hidden.narrow(1, at, len));
            mtp.forward(&e.unwrap(), &h.unwrap(), at, cache).unwrap()
        };
        let mut cache = mtp.new_cache();
        call(0, prompt, &mut cache);
        let alone: Vec<Vec<u32>> = (prompt..prompt + n)
            .map(|at| bits(&call(at, 1, &mut cache)))
            .collect();
        // Each call goes back to `prompt`: the cache drops what came after.
        for len in 1..=n {
            let batch = call(prompt, len, &mut cache);
            for (i, want) in alone.iter().enumerate().take(len) {
                assert_eq!(
                    &bits(&batch.narrow(1, i, 1).unwrap()),
                    want,
                    "row {i} of {len}"
                );
            }
        }
    }

    /// The mapping, applied to block 46 of the original safetensors, gives
    /// block 46 of the GGUF (which llama.cpp converted from them): the latent
    /// projections split out of `kv_b_proj`, both projections with RoPE
    /// columns (`q_b_proj`, `kv_a_proj_with_mqa`), the output projection and
    /// expert 0. The error is the norm of the difference over the norm of the
    /// GGUF's, and its bound depends on how the GGUF stores the tensor (see
    /// `tolerance`).
    #[test]
    #[ignore = "network: reads block 46 of GLM-4.7-Flash from Hugging Face, and the GLM-4.7-Flash GGUF (IAMULE_TEST_GLM_FULL)"]
    fn the_mtp_mapping_matches_the_gguf_on_layer_46() {
        use std::io::Read;
        const REPO: &str = "https://huggingface.co/zai-org/GLM-4.7-Flash/resolve/main";
        const LAYER: u32 = 46;
        let path = std::env::var("IAMULE_TEST_GLM_FULL").unwrap_or_else(|_| {
            format!(
                "{}/../../models/GLM-4.7-Flash-Q4_K_M.gguf",
                env!("CARGO_MANIFEST_DIR")
            )
        });
        let agent = crate::testing::http_agent();
        // `len` bytes from `from`, or the whole file.
        let fetch = |url: &str, range: Option<(u64, u64)>| -> Vec<u8> {
            let mut request = agent.get(url);
            if let Some((from, len)) = range {
                request = request.header("Range", format!("bytes={from}-{}", from + len - 1));
            }
            let mut response = request.call().unwrap();
            if range.is_some() {
                assert_eq!(response.status().as_u16(), 206, "{url}: no partial content");
            }
            let mut bytes = Vec::new();
            response
                .body_mut()
                .with_config()
                .limit(64 << 20)
                .reader()
                .read_to_end(&mut bytes)
                .unwrap();
            bytes
        };

        // Where each tensor is: the index of the shards, then each shard's header.
        let index: serde_json::Value = serde_json::from_slice(&fetch(
            &format!("{REPO}/model.safetensors.index.json"),
            None,
        ))
        .unwrap();
        let mut headers: HashMap<String, SafetensorsHeader> = HashMap::new();
        let (mut piece, mut tensors) = (Vec::new(), Vec::new());
        for part in [
            "self_attn.kv_b_proj",
            "self_attn.kv_a_proj_with_mqa",
            "self_attn.q_b_proj",
            "self_attn.o_proj",
            "mlp.experts.0.gate_proj",
            "mlp.experts.0.up_proj",
            "mlp.experts.0.down_proj",
        ] {
            let name = format!("model.layers.{LAYER}.{part}.weight");
            let shard = index["weight_map"][&name].as_str().unwrap().to_string();
            let url = format!("{REPO}/{shard}");
            let header = headers.entry(shard).or_insert_with(|| {
                let prefix: [u8; 8] = fetch(&url, Some((0, 8))).try_into().unwrap();
                let bytes = fetch(&url, Some((0, 8 + json_len(prefix))));
                SafetensorsHeader::parse(&bytes).unwrap().0
            });
            let info = header
                .tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap()
                .clone();
            piece.extend(fetch(&url, Some((info.offset, info.len))));
            tensors.push(info);
        }

        let mut gguf = GgufFile::open(Path::new(&path)).unwrap();
        let metadata = gguf.metadata().clone();
        let mut source = MtpSource::new(&piece, &tensors, LAYER, &metadata).unwrap();
        // Most of the difference is the GGUF's own quantization error (about
        // 0.5 % for Q8_0, 2 % for Q6_K, 7 % for Q4_K, measured on this block),
        // so the bound follows the GGUF's type, not the tensor's name. A wrong
        // mapping (transposed, another head or expert, permuted RoPE columns)
        // gives about 100 %.
        let tolerance = |dtype: GgmlDType| match dtype {
            GgmlDType::Q8_0 => 0.01,
            GgmlDType::Q6K | GgmlDType::Q5K => 0.05,
            GgmlDType::Q4K => 0.10,
            other => panic!("no tolerance for {other:?}"),
        };
        let mut failures = Vec::new();
        let mut compare = |name: &str, ours: QTensor, theirs: QTensor| {
            let kind = theirs.dtype();
            let tolerance = tolerance(kind);
            let (ours, theirs) = (
                ours.dequantize(&Device::Cpu).unwrap(),
                theirs.dequantize(&Device::Cpu).unwrap(),
            );
            assert_eq!(ours.dims(), theirs.dims(), "{name}");
            let norm = |t: &Tensor| values(t).iter().map(|x| x * x).sum::<f32>().sqrt();
            let error = norm(&(&ours - &theirs).unwrap()) / norm(&theirs);
            println!("{name} ({kind:?} in the GGUF): relative error {error:.4}");
            if error > tolerance {
                failures.push(format!("{name}: {error} > {tolerance}"));
            }
        };
        for part in [
            "attn_k_b",
            "attn_v_b",
            "attn_kv_a_mqa",
            "attn_q_b",
            "attn_output",
        ] {
            let name = format!("blk.{LAYER}.{part}.weight");
            compare(
                &name,
                source.tensor(&name).unwrap(),
                gguf.tensor(&name).unwrap(),
            );
        }
        for part in ["gate", "up", "down"] {
            let name = format!("blk.{LAYER}.ffn_{part}_exps.weight");
            let (ours, theirs) = (
                source.expert(&name, 0).unwrap(),
                gguf.expert(&name, 0).unwrap(),
            );
            compare(&name, ours, theirs);
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// The MTP and the ends it uses on the GPU take in the target's states and propose
    /// what they do on the CPU: its cache within the tolerance, the same tokens.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn an_mtp_on_the_gpu_drafts_as_on_the_cpu() {
        use crate::testing::{GPU_PART_TOLERANCE, relative_gap};
        let gpu = crate::testing::gpu();
        let hidden = rows(8, TINY_HIDDEN, 10).unsqueeze(0).unwrap();
        let tokens: Vec<u32> = (0..9).map(|i| (i * 7 + 3) % TINY_VOCAB as u32).collect();
        let run = |device: &Device| {
            let mtp = Arc::new(tiny_mtp_on(device));
            let ends = Arc::new(tiny_ends_on("gpu-draft", true, device, tiny_mla_gguf()));
            let mut draft = MtpDraft::new(mtp, ends);
            let states = hidden.narrow(1, 0, 7).unwrap().to_device(device).unwrap();
            draft.absorb(0, &states, &tokens[1..8]).unwrap();
            let layer = draft.cache.layers[0].as_ref().unwrap();
            let cached = layer.keys_values().unwrap().0.to_dtype(DType::F32).unwrap();
            let proposed = draft.propose(6, tokens[7], 3).unwrap();
            (cached.to_device(&Device::Cpu).unwrap(), proposed)
        };
        let (want_cache, want) = run(&Device::Cpu);
        let (got_cache, got) = run(&gpu);
        let gap = relative_gap(&want_cache, &got_cache);
        println!("cache relative gap {gap}; proposed {want:?} on the CPU, {got:?} on the GPU");
        assert!(gap < GPU_PART_TOLERANCE, "{gap}");
        assert_eq!(got, want, "other tokens proposed on the GPU");
    }

    /// The tiny `glm5-next` model with its NextN block: the NextN, and a stage that
    /// is the whole trunk and the ends at once (what the draft shares).
    fn tiny_nextn(tag: &str) -> (Mtp, Stage) {
        let (file, mut source, config) = crate::testing::open_tiny_glm5_next_mtp(tag);
        let mtp = Mtp::load_nextn(&mut source, &config, &Device::Cpu).unwrap();
        let spec = StageSpec {
            layers: 0..4,
            embed: true,
            head: true,
            experts: 0..config.expert_count as u32,
        };
        let trunk = Stage::load(&mut GgufFile::open(&file.0).unwrap(), spec, &Device::Cpu).unwrap();
        (mtp, trunk)
    }

    #[test]
    fn sensenova_nextn_loads_from_the_last_block() {
        let (file, mut source, config) = crate::testing::open_tiny_sensenova("sensenova-nextn");
        assert_eq!((config.num_layers, config.nextn_layers), (6, 1));
        // Block 6 holds the NextN: full attention, no mHC, the qwen35 graph.
        let mtp = Mtp::load_nextn(&mut source, &config, &Device::Cpu).unwrap();
        assert!(!mtp.nextn);
        let trunk = Stage::load(
            &mut GgufFile::open(&file.0).unwrap(),
            StageSpec::full(&config),
            &Device::Cpu,
        )
        .unwrap();
        let tokens = [3u32, 1, 4, 1, 5];
        let embedded = trunk.embed(&tokens).unwrap();
        let hidden = trunk
            .forward(&embedded, 0, &mut trunk.new_cache(), &NoExperts)
            .unwrap();
        let h = mtp
            .forward(&embedded, &hidden, 0, &mut mtp.new_cache())
            .unwrap();
        assert_eq!(h.dims(), [1, 5, config.hidden_size]);
        let flat = h.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(flat.iter().all(|v| v.is_finite()) && flat.iter().any(|v| *v != 0.0));
        assert_eq!(mtp.predict(&trunk, &h).unwrap().len(), 5);
    }

    const NEXTN_PROMPT: [u32; 9] = [3, 1, 4, 1, 5, 9, 2, 6, 5];

    /// The trunk's states over the prompt, (1, 9, 4 * hidden), and the same after
    /// the final norm.
    fn trunk_states(trunk: &Stage) -> (Tensor, Tensor) {
        let wide = trunk
            .forward(
                &trunk.embed(&NEXTN_PROMPT).unwrap(),
                0,
                &mut trunk.new_cache(),
                &NoExperts,
            )
            .unwrap();
        let normed = trunk.normed_hidden(&wide).unwrap();
        (wide, normed)
    }

    /// One token of the tiny model, embedded (1, 1, hidden), as the NextN reads it.
    fn one_stream(trunk: &Stage, tokens: &[u32]) -> Tensor {
        trunk
            .embed(tokens)
            .unwrap()
            .narrow(2, 0, TINY_GLM5_HIDDEN)
            .unwrap()
            .contiguous()
            .unwrap()
    }

    /// The NextN's step by hand, from llama.cpp's graph (`graph_mtp`), with the
    /// pieces of the block loaded on their own: `eh_proj([enorm(e) ; hnorm(s)])`,
    /// then a plain residual around the sparse attention and the experts.
    #[test]
    fn a_nextn_step_follows_llama_cpps_graph() {
        let (mtp, trunk) = tiny_nextn("nextn-graph");
        let (_file, mut source, config) =
            crate::testing::open_tiny_glm5_next_mtp("nextn-graph-by-hand");
        let norm = |source: &mut GgufFile, name: &str| {
            rms_norm(source, &format!("blk.4.{name}.weight"), config.rms_norm_eps).unwrap()
        };
        let (enorm, hnorm) = (
            norm(&mut source, "nextn.enorm"),
            norm(&mut source, "nextn.hnorm"),
        );
        let (attn_norm, ffn_norm) = (
            norm(&mut source, "attn_norm"),
            norm(&mut source, "ffn_norm"),
        );
        let eh_proj = Linear::load(&mut source, "blk.4.nextn.eh_proj.weight").unwrap();
        let attention = crate::dsa::DsaAttention::load(&mut source, &config, 4).unwrap();
        let moe = crate::moe::MoeFfn::load(&mut source, &config, 4).unwrap();
        let experts = ExpertBank::load(
            &mut source,
            config.expert_pieces(4..5, 0..config.expert_count as u32),
            &Device::Cpu,
        )
        .unwrap();

        let (_, state) = trunk_states(&trunk);
        let e = one_stream(&trunk, &NEXTN_PROMPT);
        let by_hand =
            |e: &Tensor, s: &Tensor, at: usize, cache: &mut Option<crate::kv::LayerState>| {
                let x = eh_proj
                    .forward(
                        &Tensor::cat(
                            &[&enorm.forward(e).unwrap(), &hnorm.forward(s).unwrap()],
                            D::Minus1,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let a = (&x
                    + attention
                        .forward(&attn_norm.forward(&x).unwrap(), at, cache)
                        .unwrap())
                .unwrap();
                let ffn = moe
                    .forward(&ffn_norm.forward(&a).unwrap(), &experts, &NoExperts)
                    .unwrap();
                (&a + ffn).unwrap()
            };
        let (mut want_cache, mut cache) = (None, mtp.new_cache());
        let want = by_hand(&e, &state, 0, &mut want_cache);
        let got = mtp.forward(&e, &state, 0, &mut cache).unwrap();
        assert_eq!(got.dims(), [1, 9, TINY_GLM5_HIDDEN]);
        assert!(max_abs_diff(&got, &want) < 1e-5);
        // A later call goes on from the cache.
        let e1 = one_stream(&trunk, &[7]);
        let s1 = state.narrow(1, 8, 1).unwrap();
        let want = by_hand(&e1, &s1, 9, &mut want_cache);
        let got = mtp.forward(&e1, &s1, 9, &mut cache).unwrap();
        assert!(max_abs_diff(&got, &want) < 1e-5);

        // Its prediction: the shared head's norm, then the model's head.
        let head_norm = norm(&mut source, "nextn.shared_head_norm");
        let logits = trunk
            .lm_head()
            .unwrap()
            .logits(&head_norm.forward(&got).unwrap())
            .unwrap();
        assert_eq!(
            mtp.predict(&trunk, &got).unwrap(),
            argmax_tokens(&logits).unwrap()
        );
    }

    /// Unlike the vLLM MTP, the NextN of `glm5-next` looks at the token of position 0.
    #[test]
    fn a_nextn_step_reads_the_token_at_position_0() {
        let (mtp, trunk) = tiny_nextn("nextn-pos0");
        let (_, state) = trunk_states(&trunk);
        let first = |tokens: &[u32]| {
            let e = one_stream(&trunk, tokens);
            bits(
                &mtp.forward(&e, &state.narrow(1, 0, 1).unwrap(), 0, &mut mtp.new_cache())
                    .unwrap(),
            )
        };
        assert_ne!(first(&[3]), first(&[4]));
    }

    /// A step chains on the normed state of the one before, not on `h'`.
    #[test]
    fn a_nextn_draft_chains_on_its_normed_state() {
        let (mtp, trunk) = tiny_nextn("nextn-chain");
        let (mtp, trunk) = (Arc::new(mtp), Arc::new(trunk));
        let (wide, normed) = trunk_states(&trunk);
        let mut draft = MtpDraft::new(mtp.clone(), trunk.clone());
        draft.absorb(0, &wide, &NEXTN_PROMPT[1..]).unwrap();
        let got = draft.propose(8, 7, 3).unwrap();

        let mut cache = mtp.new_cache();
        let e = one_stream(&trunk, &NEXTN_PROMPT[1..]);
        mtp.forward(&e, &normed.narrow(1, 0, 8).unwrap(), 0, &mut cache)
            .unwrap();
        let mut h = mtp
            .forward(
                &one_stream(&trunk, &[7]),
                &normed.narrow(1, 8, 1).unwrap(),
                8,
                &mut cache,
            )
            .unwrap();
        let mut want = mtp.predict(&trunk, &h).unwrap();
        for at in 9..11 {
            let state = mtp.norm.forward(&h).unwrap();
            let last = *want.last().unwrap();
            h = mtp
                .forward(&one_stream(&trunk, &[last]), &state, at, &mut cache)
                .unwrap();
            want.extend(mtp.predict(&trunk, &h).unwrap());
        }
        assert_eq!(got, want);
        // Chaining on h' itself is another draft: the test would not tell it apart otherwise.
        let mut cache = mtp.new_cache();
        mtp.forward(&e, &normed.narrow(1, 0, 8).unwrap(), 0, &mut cache)
            .unwrap();
        let h = mtp
            .forward(
                &one_stream(&trunk, &[7]),
                &normed.narrow(1, 8, 1).unwrap(),
                8,
                &mut cache,
            )
            .unwrap();
        let unnormed = mtp
            .forward(&one_stream(&trunk, &[want[0]]), &h, 9, &mut cache)
            .unwrap();
        let normed_step = mtp
            .forward(
                &one_stream(&trunk, &[want[0]]),
                &mtp.norm.forward(&h).unwrap(),
                9,
                &mut cache,
            )
            .unwrap();
        assert_ne!(bits(&unnormed), bits(&normed_step));
    }

    /// The draft takes the trunk's four streams: it applies the final norm itself,
    /// and refuses a state of another width.
    #[test]
    fn a_nextn_draft_takes_the_streams_of_the_trunk() {
        let (mtp, trunk) = tiny_nextn("nextn-streams");
        let (mtp, trunk) = (Arc::new(mtp), Arc::new(trunk));
        let (wide, normed) = trunk_states(&trunk);
        assert_eq!(wide.dims(), [1, 9, 4 * TINY_GLM5_HIDDEN]);
        let mut draft = MtpDraft::new(mtp.clone(), trunk.clone());
        draft.absorb(0, &wide, &NEXTN_PROMPT[1..]).unwrap();
        let (_, kept) = draft.last.as_ref().unwrap();
        assert_eq!(bits(kept), bits(&normed));

        let err = draft.absorb(0, &normed, &NEXTN_PROMPT[1..]).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("128") && message.contains("32"),
            "{message}"
        );
    }

    #[test]
    fn a_nextn_position_is_the_same_alone_or_batched() {
        let (mtp, _) = tiny_nextn("nextn-batched");
        let (prompt, n) = (5, ROWWISE_MAX);
        let embedded = rows(prompt + n, TINY_GLM5_HIDDEN, 3).unsqueeze(0).unwrap();
        let hidden = rows(prompt + n, TINY_GLM5_HIDDEN, 4).unsqueeze(0).unwrap();
        let call = |at: usize, len: usize, cache: &mut KvCache| {
            let (e, h) = (embedded.narrow(1, at, len), hidden.narrow(1, at, len));
            mtp.forward(&e.unwrap(), &h.unwrap(), at, cache).unwrap()
        };
        let mut cache = mtp.new_cache();
        call(0, prompt, &mut cache);
        let alone: Vec<Vec<u32>> = (prompt..prompt + n)
            .map(|at| bits(&call(at, 1, &mut cache)))
            .collect();
        for len in 1..=n {
            let batch = call(prompt, len, &mut cache);
            for (i, want) in alone.iter().enumerate().take(len) {
                assert_eq!(
                    &bits(&batch.narrow(1, i, 1).unwrap()),
                    want,
                    "row {i} of {len}"
                );
            }
        }
    }

    #[test]
    fn a_nextn_draft_resyncs_after_a_rejection() {
        let (mtp, trunk) = tiny_nextn("nextn-resync");
        let (mtp, trunk) = (Arc::new(mtp), Arc::new(trunk));
        let (wide, _) = trunk_states(&trunk);
        let tokens = NEXTN_PROMPT;

        let mut fresh = MtpDraft::new(mtp.clone(), trunk.clone());
        fresh
            .absorb(0, &wide.narrow(1, 0, 8).unwrap(), &tokens[1..8])
            .unwrap();
        let want = fresh.propose(6, tokens[7], 2).unwrap();

        // A prefill of five positions, three proposals, and the target says d1 is
        // right and d2 is not: the draft takes the states of the checked call (the
        // last ones are of tokens not in the conversation, mid-pool).
        let mut draft = MtpDraft::new(mtp, trunk.clone());
        draft
            .absorb(0, &wide.narrow(1, 0, 5).unwrap(), &tokens[1..5])
            .unwrap();
        assert_eq!(draft.propose(4, tokens[5], 3).unwrap().len(), 3);
        let wrong = (tokens[7] + 1) % TINY_VOCAB as u32;
        let other = rows(2, 4 * TINY_GLM5_HIDDEN, 11).unsqueeze(0).unwrap();
        let checked = Tensor::cat(&[&wide.narrow(1, 5, 2).unwrap(), &other], 1).unwrap();
        draft.absorb(5, &checked, &[tokens[6], wrong, 9]).unwrap();
        assert_eq!(draft.propose(6, tokens[7], 2).unwrap(), want);
    }

    #[test]
    fn a_model_without_a_nextn_block_has_no_mtp() {
        let (_file, mut source, config) = crate::testing::open_tiny_glm5_next("no-nextn");
        let err = Mtp::load_nextn(&mut source, &config, &Device::Cpu)
            .err()
            .expect("a model without a NextN block has no MTP");
        assert!(err.to_string().contains("no NextN block"), "{err}");
    }

    /// The NextN's drafts do not change the text: the generation loop that hands
    /// the draft the trunk's states writes what plain generation writes.
    #[test]
    fn drafting_with_the_nextn_writes_what_plain_generation_writes() {
        use crate::generate::{GreedyLm, continue_hidden_stream, generate};
        use crate::pace::Pace;
        use std::sync::Mutex;

        struct Target {
            stage: Arc<Stage>,
            cache: KvCache,
            draft: Arc<Mutex<MtpDraft>>,
        }
        impl GreedyLm for Target {
            async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
                let h = self.stage.forward(
                    &self.stage.embed(tokens)?,
                    offset,
                    &mut self.cache,
                    &NoExperts,
                )?;
                self.draft
                    .lock()
                    .unwrap()
                    .absorb(offset, &h, &tokens[1..])?;
                self.stage.predict(&h)
            }
        }
        fn block_on<F: std::future::Future>(f: F) -> F::Output {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
                .block_on(f)
        }
        let (mtp, trunk) = tiny_nextn("nextn-generate");
        let (_, mut plain) = tiny_nextn("nextn-plain");
        let want = block_on(generate(&mut plain, &NEXTN_PROMPT[..5], 8, &[]))
            .unwrap()
            .0;

        let trunk = Arc::new(trunk);
        let draft = Arc::new(Mutex::new(MtpDraft::new(Arc::new(mtp), trunk.clone())));
        let mut target = Target {
            stage: trunk.clone(),
            cache: trunk.new_cache(),
            draft: draft.clone(),
        };
        let done = block_on(continue_hidden_stream(
            &mut target,
            &draft,
            &NEXTN_PROMPT[..5],
            0,
            8,
            Pace::Fixed(2),
            0,
            &[],
            |_| {},
        ))
        .unwrap();
        assert_eq!(done.tokens, want);
        assert!(done.stats.drafted > 0);
    }
}
