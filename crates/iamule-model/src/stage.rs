//! A quantized (GGUF) model that can be loaded as a *stage*: a contiguous
//! range of transformer blocks, optionally with the token embedding in front
//! and the final norm + LM head behind. Qwen3 and Qwen3-MoE blocks have plain
//! grouped-query attention; GLM blocks (`deepseek2`) have latent attention (see
//! `mla`), and the first of them a dense feed-forward.
//!
//! The Qwen3 blocks are adapted from candle-transformers' `quantized_qwen3`
//! (MIT OR Apache-2.0). The differences are what distributed decoding needs:
//! - only the tensors of the requested layers are read, from any `TensorSource`;
//! - hidden states go in and out, so stages can be chained over the network;
//! - the KV cache lives outside the stage (one `KvCache` per conversation) and
//!   can be truncated to any offset (rolling back rejected drafts);
//! - the head returns a prediction for every position, not just the last;
//! - a mixture-of-experts block computes the experts the stage holds and asks
//!   an `ExpertCompute` for the others (see `moe`).

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::ggml_file::qtensor_from_ggml;
use candle_core::quantized::{GgmlDType, QTensor, gguf_file};
use candle_core::{D, DType, Device, Module, Tensor};
use candle_transformers::models::with_tracing::QMatMul;
use candle_transformers::quantized_nn::RmsNorm;
use tracing::{info, warn};

use crate::attention::attend_with;
use crate::dsa::DsaAttention;
use crate::gemma::{GemmaBlock, GemmaDims, GemmaRopes, LayerInputs};
use crate::generate::{CHUNK, GreedyLm};
use crate::hyper::{HcMixer, combine};
use crate::kda::KdaAttention;
use crate::kv::{KvCache, LayerKv, LayerState, truncate_layer, write_at};
use crate::linear_attn::LinearAttention;
use crate::mamba2::Mamba2;
use crate::mhc::{HyperConnection, HyperHead, TwoStreamRouter, mean_of_streams};
use crate::mla::MlaAttention;
use crate::moe::{ExpertBank, ExpertCompute, MoeFfn, NoExperts};
use crate::ngram_ple::{PleLayer, PleTable};
use crate::ple::{self, PerLayerEmbeddings};
use crate::positions::Positions;
use crate::rope::{Rope, Yarn};
use crate::source::{TensorSource, computing_on, ensure_not_cancelled};
use crate::vocab::DraftVocab;

/// Dimensions of multi-head latent attention (`deepseek2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaDims {
    /// Rank of the compressed query.
    pub q_lora: usize,
    /// Rank of the compressed key/value (the latent each position caches).
    pub kv_lora: usize,
    /// Per-head key dimensions that carry no position.
    pub nope: usize,
    /// Per-head key dimensions rotated by RoPE.
    pub rope: usize,
    /// Per-head value dimensions.
    pub value: usize,
    /// Whether the `rope` dimensions are rotated (`false` in `raon1`: they carry
    /// no position and are only concatenated).
    pub rotated: bool,
    /// Whether a sigmoid gate `attn_gate(x)` scales the context before the
    /// output projection (`raon1`).
    pub gated: bool,
}

/// SiTU-GLU (`raon1`): `beta*tanh(g/beta)*sigmoid(g) * linear_beta*tanh(u/linear_beta)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Situ {
    pub beta: f32,
    pub linear_beta: f32,
}

/// Reasoning-effort steering (`raon1`): `alpha * blk.N.ffn_effort_steer` is added to
/// the feed-forward output of the blocks that carry that tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Effort {
    pub alpha: f64,
}

/// The alpha KRAFTON's reference uses with thinking off (`NO_THINKING_ALPHA`).
pub(crate) const RAON_DIRECT_ANSWER_ALPHA: f64 = 0.1;

/// Dimensions of linear attention (gated delta net, `qwen35moe`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearDims {
    /// Width of the causal convolution over the positions.
    pub conv_kernel: usize,
    /// Width of a key and of a value head: the state is `state` x `state` per head.
    pub state: usize,
    /// Heads of q and k.
    pub k_heads: usize,
    /// Heads of v (and of the state); a multiple of `k_heads`.
    pub v_heads: usize,
    /// Width of the values of all the heads: `v_heads * state`.
    pub inner: usize,
    /// Every `interval`-th block (the last of each group) has full attention;
    /// the others are linear.
    pub interval: usize,
}

impl LinearDims {
    /// Channels the convolution runs over: q, k and v side by side.
    pub(crate) fn conv_channels(&self) -> usize {
        2 * self.k_heads * self.state + self.inner
    }

    /// Bytes of the fixed state of one linear block: the convolution's last
    /// inputs and the delta rule's matrix, both in f32.
    pub fn state_bytes(&self) -> u64 {
        let floats =
            (self.conv_kernel - 1) * self.conv_channels() + self.v_heads * self.state * self.state;
        floats as u64 * 4
    }

    /// Bytes of the state a ggml trunk keeps for one linear block, all of it held
    /// once: the delta rule's matrix, the convolution's window and the inputs of the
    /// up to `MAX_MARKS` pending positions (convolution, k, v, decay and beta).
    pub fn ggml_state_bytes(&self) -> u64 {
        let pending = crate::kv::MAX_MARKS;
        let floats = (self.conv_kernel - 1 + pending) * self.conv_channels()
            + self.v_heads * self.state * self.state
            + pending * self.state * (self.k_heads + self.v_heads)
            + 2 * pending * self.v_heads;
        floats as u64 * 4
    }
}

/// Hyper-connections: the residual is `streams` parallel copies of the hidden
/// state, mixed before each sublayer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HyperDims {
    pub streams: usize,
    pub mixing: HyperMixing,
}

/// How the streams of a hyper-connection are mixed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HyperMixing {
    /// `qwen4exp`: a gate from a projection of rank `.0` of all the streams.
    LowRank(usize),
    /// `glm5-next` (mHC): the streams mix with a matrix made doubly stochastic
    /// by `iterations` Sinkhorn iterations.
    Sinkhorn { iterations: usize, eps: f64 },
    /// `maxwell-moe`: as `Sinkhorn`, with DeepSeek-V4's arithmetic: the streams' RMS
    /// is `sqrt(mean) + eps`, and a learned mixer, not an average, collapses the
    /// streams before the head.
    SinkhornDsv4 { iterations: usize, eps: f64 },
    /// `raon1`: the mixing matrix is a doubly stochastic one built on the Helmert
    /// basis, `magnitude` scales the branch gate.
    Helmert { eps: f64, magnitude: f64 },
}

impl HyperDims {
    /// The rank of the gate, in a model that mixes with a low-rank one.
    pub fn low_rank(&self) -> Option<usize> {
        match self.mixing {
            HyperMixing::LowRank(rank) => Some(rank),
            HyperMixing::Sinkhorn { .. }
            | HyperMixing::SinkhornDsv4 { .. }
            | HyperMixing::Helmert { .. } => None,
        }
    }

    /// Whether the model mixes with DeepSeek-V4's arithmetic (`maxwell-moe`).
    pub fn is_dsv4(&self) -> bool {
        matches!(self.mixing, HyperMixing::SinkhornDsv4 { .. })
    }

    /// The Sinkhorn iterations and epsilon, in a model that mixes with them.
    pub fn sinkhorn(&self) -> Option<(usize, f64)> {
        match self.mixing {
            HyperMixing::Sinkhorn { iterations, eps }
            | HyperMixing::SinkhornDsv4 { iterations, eps } => Some((iterations, eps)),
            HyperMixing::LowRank(_) | HyperMixing::Helmert { .. } => None,
        }
    }
}

/// Per-layer token embeddings (`qwen4exp`): n-gram hashes pick rows of a
/// table on disk, and one block adds them to the residual.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleDims {
    /// The block that consumes the rows.
    pub layer: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    /// Width of one table row, in elements.
    pub head_width: usize,
    pub conv_kernel: usize,
    /// The token that cuts the n-gram context.
    pub eos: u32,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleDims {
    /// Table rows each token reads: one per head of every n-gram size from 2.
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Columns the rows of one token take once side by side.
    pub fn width(&self) -> usize {
        self.heads() * self.head_width
    }

    /// Inputs of the PLE convolution a conversation keeps: the filter reads
    /// `ngram`-dilated taps.
    pub fn history(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram
    }
}

/// Dimensions of KDA, the linear attention of `glm5-next`: one head width for q,
/// k and v, with as many heads as the model has.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdaDims {
    pub conv_kernel: usize,
    pub head_dim: usize,
    /// `Some(b)`: the decay gate is `b * sigmoid(-(g * a))`; `None`: `softplus(g) * a`.
    pub gate_lower_bound: Option<f32>,
    /// `raon1` (RDA): a write gate of its own and a full-rank output gate.
    pub rda: bool,
}

impl KdaDims {
    /// Bytes of the fixed state of one KDA block of `heads` heads: the
    /// convolution's last inputs for q, k and v and the delta rule's matrix, f32.
    pub fn state_bytes(&self, heads: usize) -> u64 {
        let inner = heads * self.head_dim;
        let floats = 3 * (self.conv_kernel - 1) * inner + heads * self.head_dim * self.head_dim;
        floats as u64 * 4
    }
}

/// The indexer of sparse attention (DSA): it scores pools of `kpool` positions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexerDims {
    pub heads: usize,
    pub key: usize,
    pub top_k: usize,
    pub kpool: usize,
    /// Whether a position also attends the incomplete pool it is in.
    pub select_tail: bool,
    /// Epsilon of the layer norm of the indexer keys (`attention.layer_norm_epsilon`).
    pub norm_eps: f64,
}

impl IndexerDims {
    /// Bytes one position adds to the cache of a DSA block (f32): its latent, the
    /// indexer's key and gate, and its share of the pooled keys.
    pub fn bytes_per_position(&self, kv_lora: usize) -> u64 {
        ((kv_lora + 2 * self.key) * 4 + self.key * 4 / self.kpool) as u64
    }
}

/// How the gate of a `qwen35*` full-attention block activates before the
/// output projection (`attention.output_gate_type`). Neither Qwen3.5
/// (`qwen35moe`) nor Qwen3.8 (`qwen35`) declare the key in their GGUFs, and
/// llama.cpp applies a sigmoid there in both, so a missing key is a sigmoid;
/// a future GGUF saying `swish` gets a SiLU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputGate {
    Sigmoid,
    Silu,
}

/// How a mixture-of-experts block weighs the experts it picks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Routing {
    /// Softmax over the router logits (Qwen3-MoE).
    Softmax { normalize: bool },
    /// Sigmoid of the logits; the top-k selection only looks at the sigmoid
    /// scores and then scales them (Flint).
    Sigmoid { scale: f32, normalize: bool },
    /// Sigmoid of the logits; a per-expert bias only decides which experts are
    /// picked, and the weights are scaled (GLM, DeepSeek).
    SigmoidBias { scale: f32, normalize: bool },
}

/// The architecture whose experts carry biases and OpenAI's SwiGLU.
const GPT_OSS: &str = "gpt-oss";
/// Architecture name of Maxwell-V1-Flash: grouped-query attention, sigmoid MoE and mHC.
const MAXWELL_MOE: &str = "maxwell-moe";
/// Raon-1-mini: RDA and gated NoPE latent attention, Helmert hyper-connections, SiTU.
const RAON1: &str = "raon1";
/// The architecture of SenseNova-Loop: `qwen35` with a loop over shared blocks and mHC.
pub(crate) const SENSENOVA_LOOP: &str = "sensenova_loop";
/// The error of a model without M-RoPE given the positions of media.
const NO_MEDIA_POSITIONS: &str = "this model takes no media positions";
/// The longest context at which Maxwell-V1-Flash still uses dense attention.
const MAXWELL_DENSE_CONTEXT: usize = 16_384;

/// Muse Glimmer: dense grouped-query attention with a gate, four norms per
/// block, a normed embedding and scaled, capped logits.
const MUSE_GLIMMER: &str = "muse-glimmer";

/// The architecture with Mamba2 blocks and relu² MoE MLPs (Nemotron-H).
pub(crate) const NEMOTRON_H_MOE: &str = "nemotron_h_moe";

/// Whether the model these `metadata` describe has biases on its experts
/// (`gpt-oss`): a piece source can then be asked for them, and for no other
/// model, whose sources are not asked for tensors that do not exist.
pub(crate) fn has_expert_bias(metadata: &HashMap<String, gguf_file::Value>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(|arch| arch.to_string().ok())
        .is_some_and(|arch| arch == GPT_OSS)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub num_layers: usize,
    /// Blocks after the trunk that predict further ahead (`nextn_predict_layers`):
    /// the GGUF holds them, the stages do not run them.
    pub nextn_layers: usize,
    pub hidden_size: usize,
    pub(crate) num_heads: usize,
    num_kv_heads: usize,
    /// Per-head width of Qwen attention. MLA layers do not use it: they take
    /// their dimensions from `mla` (here it is nope + rope, for reference).
    head_dim: usize,
    /// Width of the part of a head RoPE rotates. It is the whole head in Qwen,
    /// `mla.rope` in latent attention, and a prefix (`rope.dimension_count`)
    /// in GLM-4.5-Air.
    rope_dim: usize,
    /// M-RoPE (Qwen3.5 and up): the pairs of the rotated width that turn with
    /// `[t, h, w]`; `None` in a model that takes no media positions.
    pub mrope: Option<[usize; 3]>,
    /// Whether q and k have their own RMS norm (Qwen) or not (GLM-4.5-Air).
    qk_norm: bool,
    /// Whether RoPE rotates neighbors `(0, 1), (2, 3)…` (`llama`) instead of
    /// each value with the one half a head away (every other architecture).
    rope_pairs: bool,
    /// Whether the norm before the feed-forward comes after the attention
    /// residual (`post_attention_norm` in GLM-4.5-Air) instead of being the
    /// block's `ffn_norm` (Qwen, GLM-4.7-Flash).
    post_attention_norm: bool,
    pub(crate) rms_norm_eps: f64,
    pub(crate) rope_theta: f64,
    /// Positions the model takes, from its GGUF.
    max_positions: usize,
    /// Experts per MoE block; 0 in a dense model.
    pub expert_count: usize,
    /// Experts each position is routed to; 0 in a dense model.
    pub expert_used_count: usize,
    /// Blocks at the start that use a dense feed-forward even in a MoE model.
    pub leading_dense: usize,
    /// Experts every position goes through, besides the routed ones.
    pub shared_experts: usize,
    /// Latent attention dimensions; `None` for the plain attention of Qwen.
    pub mla: Option<MlaDims>,
    /// Linear attention dimensions; `None` when every block has full attention.
    pub linear: Option<LinearDims>,
    /// Mamba2 dimensions (`nemotron_h_moe`); `None` in a model without Mamba2 blocks.
    pub mamba2: Option<crate::mamba2::Mamba2Dims>,
    /// One entry per block (`nemotron_h_moe`): the block's key/value heads, 0
    /// in a block without full attention. Empty when every block shares
    /// `num_kv_heads`.
    pub(crate) kv_heads_per_layer: Vec<usize>,
    /// One entry per block (`nemotron_h_moe`): the block's feed-forward
    /// length, over zero exactly in its mixture-of-experts blocks. Empty in
    /// other architectures.
    pub(crate) ff_per_layer: Vec<usize>,
    /// The gate full attention applies to its context: the q projection is
    /// doubled with a gate that scales it (`qwen35*`, whose shared expert has
    /// a gate of its own too); `None` in models without one.
    pub(crate) output_gate: Option<OutputGate>,
    /// The gate of a linear-attention block on its output: SiLU in Qwen3.5,
    /// sigmoid in Qwen4.
    pub(crate) linear_gate: OutputGate,
    /// Hyper-connections: the residual is several streams wide (`qwen4exp`).
    pub hyper: Option<HyperDims>,
    /// Per-layer token embeddings (`qwen4exp`).
    pub ple: Option<PleDims>,
    /// Qwen3.5 doubles `attn_q` with a per-head gate; MiniCPM5 has a separate
    /// `attn_gate` linear instead.
    pub(crate) attn_gate: bool,
    /// Qwen3.5 scales the shared expert by `sigmoid(ffn_gate_inp_shexp · x)`.
    pub(crate) shared_gate: bool,
    /// The router bias is named `exp_probs_b`, without the `.bias` of the other
    /// architectures.
    pub(crate) bare_router_bias: bool,
    pub routing: Routing,
    /// Sliding-window attention: the size of the window a block keeps of the
    /// past (the ring in `LayerKv`). `None` in a model whose every block keeps
    /// the whole conversation. Read from `attention.sliding_window` (Spark,
    /// Flint) in the GGUF.
    pub sliding_window: Option<usize>,
    /// One entry per block: whether it uses sliding-window attention (`true`)
    /// or full attention (`false`). A model without SWA leaves it empty, and
    /// every block is treated as full.
    pub swa: Vec<bool>,
    /// One entry per block: whether the block skips RoPE (NoPE, `true`) or
    /// applies it (`false`). A model that does not declare NoPE leaves it
    /// empty, and every block rotates.
    pub nope: Vec<bool>,
    /// What `gemma4` adds (per-layer geometry, shared keys, per-layer
    /// embeddings, soft cap); `None` in every other architecture.
    pub gemma: Option<GemmaDims>,
    /// YaRN parameters of a model whose RoPE is stretched with it and that this
    /// engine runs with them (`gpt-oss`); any other YaRN model keeps its original context.
    pub(crate) yarn: Option<Yarn>,
    /// Whether the router adds a bias to its logits and every block's attention
    /// output has one (`gpt-oss`).
    pub(crate) expert_bias: bool,
    /// Whether the MoE MLPs (routed experts and the shared one) are relu²:
    /// relu(up(x))² → down, with no gate (`nemotron_h_moe`).
    pub(crate) relu2: bool,
    /// KDA attention (`glm5-next`).
    pub kda: Option<KdaDims>,
    /// The indexer of the sparse-attention blocks (`glm5-next`).
    pub indexer: Option<IndexerDims>,
    /// One entry per block: whether it has KDA (`true`) or sparse attention
    /// (`false`). Empty outside `glm5-next`.
    pub(crate) kda_layers: Vec<bool>,
    /// One entry per block: the limit of its experts' SwiGLU, if any.
    pub(crate) swiglu_clamp_exp: Vec<Option<f32>>,
    /// The same for the shared expert and the dense feed-forward.
    pub(crate) swiglu_clamp_shexp: Vec<Option<f32>>,
    /// SiTU activation of every feed-forward (`raon1`); `None`: SwiGLU.
    pub situ: Option<Situ>,
    /// Effort steering (`raon1`); `None` when the model declares none.
    pub effort: Option<Effort>,
    /// Muse Glimmer also norms the output of each sublayer, before it is added to
    /// the residual, with this epsilon (llama.cpp fixes it: no GGUF key).
    pub(crate) post_norm_eps: Option<f64>,
    /// Whether the token rows are normed to unit RMS, with no weights
    /// (`muse-glimmer`).
    pub(crate) embed_rms: bool,
    /// What the logits are multiplied by (`muse-glimmer`).
    pub(crate) logit_scale: Option<f32>,
    /// `cap * tanh(logits / cap)` after the scale (`muse-glimmer`; `gemma4` keeps
    /// its own in `gemma`).
    pub(crate) logit_softcap: Option<f32>,
    /// Epsilon of the latent norms of MLA when the model sets one of its own.
    pub latent_norm_eps: Option<f64>,
    /// Recurrent core of an `inkling2_loop` model: the physical layers that
    /// repeat, and how many times the core runs. `None` in every other
    /// architecture.
    pub loop_core: Option<(Range<usize>, usize)>,
    /// The loop of a `sensenova_loop` model: its layers revisit shared blocks.
    /// `None` in every other architecture.
    pub visits: Option<Visits>,
}

/// The loop of a `sensenova_loop` model. Its `num_layers` logical layers run
/// blocks `core` `count` times in a row, each visit with a state of its own, and
/// the layers after the loop are the blocks of the same number. Layers whose
/// block is in `mhc` keep two residual streams (mHC) instead of one.
#[derive(Debug, Clone, PartialEq)]
pub struct Visits {
    /// Logical layers of the model, without NextN.
    pub layers: usize,
    /// The blocks that repeat.
    pub core: Range<usize>,
    /// Times the core runs.
    pub count: usize,
    /// The blocks with mHC, inside `core`.
    pub mhc: Range<usize>,
    /// Sinkhorn iterations of every mHC router.
    pub sinkhorn_iterations: usize,
    /// Factor of the mHC sublayer input.
    pub pre_scale: f64,
}

/// Streams of the mHC of `sensenova_loop`.
pub(crate) const SENSENOVA_STREAMS: usize = 2;
/// The most Sinkhorn iterations llama.cpp accepts.
const MAX_SINKHORN_ITERATIONS: usize = 20;

impl Visits {
    fn read(
        metadata: &HashMap<String, gguf_file::Value>,
        num_layers: usize,
        nextn: usize,
        linear: Option<LinearDims>,
    ) -> Result<Self> {
        let get = |name: &str| {
            let key = format!("{SENSENOVA_LOOP}.{name}");
            metadata
                .get(&key)
                .with_context(|| format!("GGUF metadata has no {key}"))
        };
        let int = |name: &str| -> Result<usize> { Ok(get(name)?.to_u32()? as usize) };
        let (start, end, count) = (int("loop.start")?, int("loop.end")?, int("loop.count")?);
        ensure!(
            nextn <= 1 && count >= 1 && start < end && end <= num_layers,
            "invalid sensenova_loop layer range {start}..{end} x{count} with {nextn} NextN layers"
        );
        let mhc_streams = int("hyper_connection.count")?;
        let iterations = int("hyper_connection.sinkhorn_iterations")?;
        let mhc = int("hyper_connection.start")?..int("hyper_connection.end")?;
        let pre_scale = f64::from(get("hyper_connection.pre_scale")?.to_f32()?);
        ensure!(
            !get("hyper_connection.fixed_identity")?.to_bool()?,
            "sensenova_loop with fixed_identity is not supported"
        );
        ensure!(
            mhc.start < mhc.end
                && mhc_streams == SENSENOVA_STREAMS
                && (1..=MAX_SINKHORN_ITERATIONS).contains(&iterations)
                && pre_scale.is_finite()
                && pre_scale > 0.0,
            "unsupported sensenova_loop mHC configuration: {mhc:?}, {mhc_streams} streams, {iterations} iterations, scale {pre_scale}"
        );
        // Streams are made when a visit enters the range and averaged when it
        // leaves it, so the range has to be whole visits of the core.
        ensure!(
            start <= mhc.start && mhc.end <= end,
            "the sensenova_loop mHC range {mhc:?} is not inside the loop {start}..{end}"
        );
        let visits = Self {
            layers: num_layers,
            core: start..end,
            count,
            mhc,
            sinkhorn_iterations: iterations,
            pre_scale,
        };
        ensure!(
            visits.extra() <= num_layers - end,
            "the sensenova_loop execution plan exceeds the {num_layers} layers"
        );
        // A layer is linear or full by its position, and a visit shares its
        // block's weights: the two have to agree.
        let kind = |layer: usize| linear.is_some_and(|l| !(layer + 1).is_multiple_of(l.interval));
        let pattern: Vec<bool> =
            match metadata.get(&format!("{SENSENOVA_LOOP}.attention.recurrent_layers")) {
                Some(v) => v
                    .to_vec()?
                    .iter()
                    .map(|b| b.to_bool().map_err(Into::into))
                    .collect::<Result<Vec<bool>>>()?,
                None => Vec::new(),
            };
        ensure!(
            (0..num_layers).all(|layer| kind(layer) == kind(visits.block_of(layer)))
                && (pattern.is_empty()
                    || pattern.len() >= num_layers
                        && (0..num_layers).all(|layer| pattern[layer] == kind(layer))),
            "sensenova_loop visits have different attention types"
        );
        Ok(visits)
    }

    /// The block of the GGUF (`blk.N`) that runs logical layer `layer`: the
    /// loop's layers wrap around its core, the others are the block of their number.
    pub fn block_of(&self, layer: usize) -> usize {
        let loop_end = self.core.end + self.extra();
        if (self.core.start..loop_end).contains(&layer) {
            self.core.start + (layer - self.core.start) % (self.core.end - self.core.start)
        } else {
            layer
        }
    }

    /// Layers the loop adds to the blocks that run once.
    fn extra(&self) -> usize {
        (self.count - 1) * (self.core.end - self.core.start)
    }

    /// Blocks of the trunk that hold weights (32 in the real model): the pieces
    /// of its layout and the layers a stage of it spans.
    pub fn trunk_len(&self) -> usize {
        self.layers - self.extra()
    }

    /// The trunk piece of block `block` of the GGUF; `None` for the NextN block
    /// and for the numbers the loop's revisits skip.
    pub fn piece_of_block(&self, block: usize) -> Option<usize> {
        if block < self.core.end {
            Some(block)
        } else if (self.core.end + self.extra()..self.layers).contains(&block) {
            Some(block - self.extra())
        } else {
            None
        }
    }

    /// Whether logical layer `layer` keeps two residual streams.
    pub fn is_mhc(&self, layer: usize) -> bool {
        self.mhc.contains(&self.block_of(layer))
    }
}

/// The Sinkhorn hyper-connections (mHC) of `glm5-next` and `maxwell-moe`.
fn sinkhorn_hyper_dims(
    metadata: &HashMap<String, gguf_file::Value>,
    arch: &str,
) -> Result<HyperDims> {
    let get = |name: &str| {
        let key = format!("{arch}.hyper_connection.{name}");
        metadata
            .get(&key)
            .with_context(|| format!("GGUF metadata has no {key}"))
    };
    let iterations = get("sinkhorn_iterations")?.to_u32()? as usize;
    let eps = get("epsilon")?.to_f32()? as f64;
    let hyper = HyperDims {
        streams: get("count")?.to_u32()? as usize,
        mixing: if arch == MAXWELL_MOE {
            HyperMixing::SinkhornDsv4 { iterations, eps }
        } else {
            HyperMixing::Sinkhorn { iterations, eps }
        },
    };
    // llama.cpp builds the mixing for four streams only.
    ensure!(
        hyper.streams == 4,
        "unsupported hyper_connection.count {} (only 4 streams are implemented)",
        hyper.streams
    );
    ensure!(
        iterations >= 1,
        "hyper_connection.sinkhorn_iterations is {iterations}, at least one iteration is needed"
    );
    Ok(hyper)
}

/// Which of the `num_layers` blocks are recurrent (a block with no key/value heads
/// is; the array may cover a NextN block too).
fn recurrent_layers(
    metadata: &HashMap<String, gguf_file::Value>,
    arch: &str,
    num_layers: usize,
) -> Result<Vec<bool>> {
    let key = format!("{arch}.attention.head_count_kv");
    let heads = metadata
        .get(&key)
        .with_context(|| format!("GGUF metadata has no {key}"))?
        .to_vec()?;
    ensure!(
        heads.len() >= num_layers,
        "attention.head_count_kv has {} entries for {num_layers} blocks",
        heads.len()
    );
    heads[..num_layers]
        .iter()
        .map(|v| Ok(u32::try_from(integer(v)?)? == 0))
        .collect()
}

/// The KDA (`rda == false`) or RDA dimensions of `metadata`.
fn kda_dims(
    metadata: &HashMap<String, gguf_file::Value>,
    arch: &str,
    rda: bool,
) -> Result<KdaDims> {
    let int = |name: &str| -> Result<usize> {
        let key = format!("{arch}.{name}");
        let value = metadata
            .get(&key)
            .with_context(|| format!("GGUF metadata has no {key}"))?;
        Ok(value.to_u32()? as usize)
    };
    let kda = KdaDims {
        conv_kernel: int("ssm.conv_kernel")?,
        head_dim: int("kda.head_dim")?,
        gate_lower_bound: metadata
            .get(&format!("{arch}.kda.gate_lower_bound"))
            .map(|v| v.to_f32())
            .transpose()?,
        rda,
    };
    ensure!(
        kda.conv_kernel >= 2 && kda.head_dim > 0,
        "inconsistent KDA dimensions {kda:?}"
    );
    Ok(kda)
}

/// The `raon1` dimensions of `metadata`: which blocks are RDA, the hyper-connections
/// (Raon's Helmert mixing, four streams) and the RDA.
fn raon1_dims(
    metadata: &HashMap<String, gguf_file::Value>,
    arch: &str,
    num_layers: usize,
) -> Result<(Vec<bool>, HyperDims, KdaDims)> {
    let get = |name: &str| {
        let key = format!("{arch}.hyper_connection.{name}");
        metadata
            .get(&key)
            .with_context(|| format!("GGUF metadata has no {key}"))
    };
    let hyper = HyperDims {
        streams: get("count")?.to_u32()? as usize,
        mixing: HyperMixing::Helmert {
            eps: get("epsilon")?.to_f32()? as f64,
            magnitude: get("magnitude")?.to_f32()? as f64,
        },
    };
    ensure!(
        hyper.streams == 4,
        "unsupported hyper_connection.count {} (only 4 streams are implemented)",
        hyper.streams
    );
    let kda = kda_dims(metadata, arch, true)?;
    ensure!(
        kda.gate_lower_bound.is_some(),
        "raon1 needs kda.gate_lower_bound (the unbounded gate is not implemented)"
    );
    Ok((recurrent_layers(metadata, arch, num_layers)?, hyper, kda))
}

/// The `glm5-next` dimensions of `metadata`: which of the `num_layers` blocks are KDA
/// (a block with no key/value heads is; the array covers the NextN block too), the
/// hyper-connections, the KDA and the indexer.
fn glm5_next_dims(
    metadata: &HashMap<String, gguf_file::Value>,
    arch: &str,
    num_layers: usize,
) -> Result<(Vec<bool>, HyperDims, KdaDims, IndexerDims)> {
    let key = |name: &str| format!("{arch}.{name}");
    let get = |name: &str| {
        let key = key(name);
        metadata
            .get(&key)
            .with_context(|| format!("GGUF metadata has no {key}"))
    };
    let int = |name: &str| -> Result<usize> { Ok(get(name)?.to_u32()? as usize) };
    let kda_layers = recurrent_layers(metadata, arch, num_layers)?;
    let hyper = sinkhorn_hyper_dims(metadata, arch)?;
    let kda = kda_dims(metadata, arch, false)?;
    let indexer = IndexerDims {
        heads: int("attention.indexer.head_count")?,
        key: int("attention.indexer.key_length")?,
        top_k: int("attention.indexer.top_k")?,
        kpool: int("attention.indexer.kpool")?,
        select_tail: match metadata.get(&key("attention.indexer.kpool_select_tail")) {
            Some(v) => v.to_bool()?,
            None => true,
        },
        norm_eps: match metadata.get(&key("attention.layer_norm_epsilon")) {
            Some(v) => v.to_f32()? as f64,
            None => 1e-6,
        },
    };
    ensure!(
        indexer.kpool > 1
            && indexer.top_k >= indexer.kpool
            && indexer.top_k.is_multiple_of(indexer.kpool)
            && indexer.heads > 0
            && indexer.key > 0,
        "inconsistent indexer dimensions {indexer:?}"
    );
    // A missing key means the tail is selected, as in llama.cpp.
    // Without the tail a position before its first complete pool would attend nothing.
    ensure!(
        indexer.select_tail,
        "attention.indexer.kpool_select_tail = false is not implemented"
    );
    // A block that reuses the selection of the one before is not implemented.
    if let Some(types) = metadata.get(&key("attention.indexer.types")) {
        let all_full = types
            .to_vec()?
            .iter()
            .take(num_layers)
            .map(|t| match t.to_bool() {
                Ok(flag) => Ok(flag),
                Err(_) => Ok(integer(t)? != 0),
            })
            .collect::<Result<Vec<bool>>>()?
            .into_iter()
            .all(|full| full);
        ensure!(
            all_full,
            "attention.indexer.types shares the indexer of a block with the next ones, which is not implemented"
        );
    }
    Ok((kda_layers, hyper, kda, indexer))
}

/// The model's SiTU betas, if its metadata declares them.
pub(crate) fn situ_of(metadata: &HashMap<String, gguf_file::Value>) -> Result<Option<Situ>> {
    let beta = |name: &str| {
        metadata
            .get(&format!("raon1.activation.{name}"))
            .map(|v| v.to_f32())
            .transpose()
    };
    Ok(match (beta("situ_beta")?, beta("situ_linear_beta")?) {
        (Some(beta), Some(linear_beta)) => Some(Situ { beta, linear_beta }),
        _ => None,
    })
}

/// An integer metadata value of any width or sign (GGUF writers differ: the real
/// `glm5-next` per-block arrays are int32, our own tests write uint32).
fn integer(value: &gguf_file::Value) -> Result<i64> {
    use gguf_file::Value::*;
    Ok(match value {
        U8(v) => *v as i64,
        I8(v) => *v as i64,
        U16(v) => *v as i64,
        I16(v) => *v as i64,
        U32(v) => *v as i64,
        I32(v) => *v as i64,
        U64(v) => i64::try_from(*v)?,
        I64(v) => *v,
        other => bail!("not an integer: {other:?}"),
    })
}

/// The limit `{arch}.{suffix}` sets on the SwiGLU of block `layer`: an array
/// with one entry per block or a scalar for all. Absent, or not above 1e-6, it is
/// `None`, as in llama.cpp.
pub(crate) fn clamp_of(
    metadata: &HashMap<String, gguf_file::Value>,
    suffix: &str,
    layer: usize,
) -> Result<Option<f32>> {
    let arch = metadata
        .get("general.architecture")
        .context("GGUF metadata has no general.architecture")?
        .to_string()?;
    let Some(value) = metadata.get(&format!("{arch}.{suffix}")) else {
        return Ok(None);
    };
    let limit = match value {
        gguf_file::Value::Array(items) => items.get(layer).map(|v| v.to_f32()).transpose()?,
        scalar => Some(scalar.to_f32()?),
    };
    Ok(limit.filter(|&limit| limit > 1e-6))
}

impl ModelConfig {
    /// Layers a stage can span: the blocks of the trunk that hold weights. A
    /// `sensenova_loop` runs more layers than that (its loop revisits blocks).
    pub fn trunk_len(&self) -> usize {
        self.visits
            .as_ref()
            .map_or(self.num_layers, Visits::trunk_len)
    }

    /// The layers a stage of `layers` (in [`ModelConfig::trunk_len`] units) runs:
    /// the same, but in a looped model, all of them (its trunk is whole or nothing).
    fn run_layers(&self, layers: Range<usize>) -> Range<usize> {
        match &self.visits {
            Some(_) if layers.is_empty() => 0..0,
            Some(_) => 0..self.num_layers,
            None => layers,
        }
    }

    /// Whether block `layer` has a mixture-of-experts feed-forward: in a
    /// model with experts, every block after the leading dense ones (none in
    /// Qwen3-MoE, one in GLM). In `nemotron_h_moe`, every block whose
    /// feed-forward length is over zero.
    pub fn is_moe_layer(&self, layer: usize) -> bool {
        if self.mamba2.is_some() {
            return self.ff_at(layer) > 0;
        }
        self.expert_count > 0 && layer >= self.leading_dense
    }

    /// Key/value heads of block `layer` in `nemotron_h_moe` (0 beyond the
    /// per-layer array).
    fn kv_heads_at(&self, layer: usize) -> usize {
        self.kv_heads_per_layer.get(layer).copied().unwrap_or(0)
    }

    /// Feed-forward length of block `layer` in `nemotron_h_moe` (0 beyond the
    /// per-layer array).
    fn ff_at(&self, layer: usize) -> usize {
        self.ff_per_layer.get(layer).copied().unwrap_or(0)
    }

    /// Whether block `layer` is a MoE block of `nemotron_h_moe`: it has no
    /// attention or state, so it holds nothing in the cache.
    fn holds_nothing(&self, layer: usize) -> bool {
        self.mamba2.is_some() && self.is_moe_layer(layer)
    }

    /// Whether block `layer` is a Mamba2 one (`nemotron_h_moe`): it has
    /// neither key/value heads nor a feed-forward of its own, and keeps a
    /// fixed state instead of a cache of keys and values.
    pub fn is_mamba(&self, layer: usize) -> bool {
        self.mamba2.is_some() && self.kv_heads_at(layer) == 0 && self.ff_at(layer) == 0
    }

    /// Whether block `layer` has linear attention, with a fixed state instead
    /// of a cache of keys and values.
    pub fn is_linear(&self, layer: usize) -> bool {
        self.linear
            .is_some_and(|linear| !(layer + 1).is_multiple_of(linear.interval))
    }

    /// How far back a conversation's cache can go: `None`, to any position;
    /// `Some(n)`, only inside the last call, and only if it had at most `n`
    /// positions (0: never). Blocks with a fixed state fold the positions in.
    pub fn rewind_window(&self) -> Option<usize> {
        if self.mamba2.is_some() || self.loop_core.is_some() {
            Some(0)
        } else if self.linear.is_some() || self.kda_layers.contains(&true) {
            Some(crate::kv::MAX_MARKS)
        } else {
            None
        }
    }

    /// Whether block `layer` has KDA, with a fixed state like a linear block.
    pub fn is_kda(&self, layer: usize) -> bool {
        self.kda_layers.get(layer).copied().unwrap_or(false)
    }

    /// The limit on the SwiGLU of the experts of block `layer`, if any (experts
    /// read it themselves from the metadata; the config only checks it in tests).
    #[cfg(test)]
    pub(crate) fn clamp_exp(&self, layer: usize) -> Option<f32> {
        self.swiglu_clamp_exp.get(layer).copied().flatten()
    }

    /// The limit on the SwiGLU of the shared expert, and of the dense
    /// feed-forward, of block `layer`, if any.
    pub(crate) fn clamp_shexp(&self, layer: usize) -> Option<f32> {
        self.swiglu_clamp_shexp.get(layer).copied().flatten()
    }

    /// Width of the residual between blocks: `streams * hidden_size`, or
    /// `hidden_size` when there is a single stream.
    pub fn residual_width(&self) -> usize {
        self.hyper
            .map_or(self.hidden_size, |h| h.streams * self.hidden_size)
    }

    /// Width of what enters block `layer`: the residual, plus the PLE rows
    /// still on their way to the PLE block (`layer <= ple.layer`).
    pub fn width_entering(&self, layer: usize) -> usize {
        match &self.ple {
            Some(ple) if layer <= ple.layer => self.residual_width() + ple.width(),
            _ if self.gemma.is_some() => self.stream_width(),
            _ => self.residual_width(),
        }
    }

    /// Whether the model has no latent or linear attention, no Mamba2 blocks
    /// and no experts anywhere. Sliding-window attention does not disqualify it.
    pub fn is_dense(&self) -> bool {
        self.mla.is_none()
            && self.linear.is_none()
            && self.mamba2.is_none()
            && self.gemma.is_none()
            && (0..self.num_layers).all(|i| !self.is_moe_layer(i))
    }

    /// Whether the ggml trunk can run every block: dense, with QK norm and
    /// NEOX RoPE (the only layout the trunk builds).
    pub fn fits_ggml_trunk(&self) -> bool {
        self.is_dense() && self.qk_norm && !self.rope_pairs
    }

    /// Whether the ggml trunk has what every block of this model needs when some are linear:
    /// dense Qwen3.5 (`qwen35`), with nothing else around its blocks.
    pub fn fits_ggml_hybrid(&self) -> bool {
        self.linear.is_some()
            && self.output_gate.is_some()
            && self.mla.is_none()
            && self.mamba2.is_none()
            && self.gemma.is_none()
            && self.hyper.is_none()
            && self.ple.is_none()
            && self.visits.is_none()
            && self.loop_core.is_none()
            && !self.kda_layers.contains(&true)
            && (0..self.num_layers).all(|i| !self.is_moe_layer(i))
            && self.qk_norm
            && !self.rope_pairs
    }

    /// Whether a stage of this model runs on ggml once a device is loaded. A model with
    /// linear blocks on CUDA, or when `IAMULE_ENGINE=ggml` asks: on other devices it has
    /// not been tried.
    pub fn ggml_admits(&self) -> bool {
        self.fits_ggml_trunk()
            || (self.fits_ggml_hybrid()
                && (ggml_asked()
                    || crate::ggml::get().is_some_and(|g| g.kind() == crate::ggml::Kind::Cuda)))
    }

    /// Head size of `layer`'s attention.
    pub fn layer_head_dim(&self, layer: usize) -> usize {
        match &self.gemma {
            Some(g) if self.is_sliding(layer) => g.swa_head_dim,
            _ => self.head_dim,
        }
    }

    /// Key/value heads of `layer`.
    pub fn layer_kv_heads(&self, layer: usize) -> usize {
        self.gemma
            .as_ref()
            .map_or(self.num_kv_heads, |g| g.kv_heads[layer])
    }

    /// First layer that reads the keys of another one, `num_layers` if none does.
    fn first_shared(&self) -> usize {
        self.num_layers - self.gemma.as_ref().map_or(0, |g| g.shared_kv_layers)
    }

    /// The layer whose keys and values `layer` reads; `None` if it keeps its
    /// own. The last layers of a model with shared keys read the last layer
    /// that owns keys of the same kind (sliding or full).
    pub fn kv_source(&self, layer: usize) -> Option<usize> {
        let first = self.first_shared();
        (layer >= first).then(|| first - if self.is_sliding(layer) { 2 } else { 1 })
    }

    /// First layer of the run that must stay on one node: the layers that
    /// share keys read those of `shared_tail()..first_shared`, so a stage
    /// cannot start inside it. `None` if no layer shares keys.
    pub fn shared_tail(&self) -> Option<usize> {
        let first = self.first_shared();
        (first < self.num_layers).then(|| first - 2)
    }

    /// For each of `layers`, whether it keeps no keys and values of its own:
    /// it reads another layer's, or (`nemotron_h_moe`) is a MoE block with no
    /// attention or state at all.
    pub(crate) fn keyless(&self, layers: Range<usize>) -> Vec<bool> {
        self.run_layers(layers)
            .map(|l| self.kv_source(l).is_some() || self.holds_nothing(l))
            .collect()
    }

    /// Whether the keys of `layer` are read by a later layer: its cache must
    /// hold the whole conversation, not only a window.
    pub fn is_kv_source(&self, layer: usize) -> bool {
        self.shared_tail()
            .is_some_and(|tail| (tail..self.first_shared()).contains(&layer))
    }

    /// Values a position takes in the activations that travel between stages:
    /// the hidden states, and after them one input per layer when the model
    /// has per-layer embeddings.
    pub fn stream_width(&self) -> usize {
        let ple = self.gemma.as_ref().map_or(0, |g| g.ple_dim);
        self.hidden_size + ple * self.num_layers
    }

    /// Whether block `layer` uses sliding-window attention: a SWA pattern
    /// entry if the model declares one, `false` (full attention) otherwise.
    pub fn is_sliding(&self, layer: usize) -> bool {
        self.swa.get(layer).copied().unwrap_or(false)
    }

    /// Whether block `layer` applies RoPE: a NoPE pattern entry if the model
    /// declares one, `true` (apply RoPE) otherwise. A block beyond the
    /// pattern keeps the default of its architecture.
    pub fn uses_rope(&self, layer: usize) -> bool {
        !self.nope.get(layer).copied().unwrap_or(false)
    }

    /// Blocks of `layers` that keep keys and values per position.
    pub fn cached_layers(&self, layers: Range<usize>) -> usize {
        layers
            .filter(|&layer| {
                !self.is_linear(layer)
                    && !self.is_kda(layer)
                    && !self.is_mamba(layer)
                    && !self.holds_nothing(layer)
            })
            .count()
    }

    /// Of `fixed_state_bytes`, those of the Mamba2 blocks: they keep no marks to
    /// roll back with, so a cache never holds a second copy of them.
    pub fn unmarked_state_bytes(&self, layers: Range<usize>) -> u64 {
        let layers = self.run_layers(layers);
        self.mamba2.map_or(0, |dims| {
            layers.filter(|&l| self.is_mamba(l)).count() as u64 * dims.state_bytes()
        })
    }

    /// Bytes of fixed state the recurrent blocks of `layers` (linear
    /// attention or Mamba2) take, however long the conversation is.
    pub fn fixed_state_bytes(&self, layers: Range<usize>) -> u64 {
        let mamba = self.unmarked_state_bytes(layers.clone());
        let layers = self.run_layers(layers);
        let ple_tail = self
            .ple
            .as_ref()
            .filter(|ple| layers.contains(&ple.layer))
            .map_or(0, |ple| (ple.history() * self.residual_width()) as u64 * 4);
        let linear = self.linear.map_or(0, |linear| {
            layers.clone().filter(|&l| self.is_linear(l)).count() as u64 * linear.state_bytes()
        });
        let kda = self.kda.map_or(0, |kda| {
            layers.clone().filter(|&l| self.is_kda(l)).count() as u64
                * kda.state_bytes(self.num_heads)
        });
        linear + kda + mamba + ple_tail
    }

    /// Bytes of fixed state a ggml trunk over `layers` keeps for a conversation.
    pub fn ggml_state_bytes(&self, layers: Range<usize>) -> u64 {
        self.linear.map_or(0, |linear| {
            let blocks = self.run_layers(layers).filter(|&l| self.is_linear(l));
            blocks.count() as u64 * linear.ggml_state_bytes()
        })
    }

    /// Each (layer, expert) of `experts` in the blocks of `layers` that have
    /// experts.
    pub fn expert_pieces(
        &self,
        layers: Range<usize>,
        experts: Range<u32>,
    ) -> impl Iterator<Item = (u32, u32)> {
        layers
            .filter(|&layer| self.is_moe_layer(layer))
            .flat_map(move |layer| experts.clone().map(move |e| (layer as u32, e)))
    }

    /// Fails unless `positions` are one for each of `rows` rows after `offset`
    /// cached ones, and, in a model without M-RoPE, those of plain text.
    pub fn check_positions(&self, positions: &Positions, offset: usize, rows: usize) -> Result<()> {
        positions.check(rows, self.max_positions)?;
        ensure!(
            self.mrope.is_some() || positions.is_plain(offset),
            NO_MEDIA_POSITIONS
        );
        Ok(())
    }

    /// Width of the part of a head that RoPE rotates.
    pub(crate) fn rope_dims(&self) -> usize {
        self.rope_dim
    }

    /// Whether blocks norm after the attention residual (GLM-4.5-Air).
    pub(crate) fn has_post_attention_norm(&self) -> bool {
        self.post_attention_norm
    }

    /// Attention geometry and norm parameters, shared with the ggml trunk.
    pub(crate) fn num_heads(&self) -> usize {
        self.num_heads
    }

    pub(crate) fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    pub(crate) fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub(crate) fn rms_norm_eps(&self) -> f32 {
        self.rms_norm_eps as f32
    }

    pub(crate) fn rope_theta(&self) -> f64 {
        self.rope_theta
    }

    /// Positions the model takes: the context its GGUF declares. A model
    /// whose RoPE is stretched with YaRN keeps its original context unless
    /// the engine runs YaRN for it (`yarn`).
    pub fn max_positions(&self) -> usize {
        self.max_positions
    }

    /// Bytes of cache one position takes in one block that keeps keys and values: they are in
    /// f16, or in latent attention its one row (the latent and the key part
    /// with RoPE).
    pub fn layer_cache_bytes_per_position(&self) -> u64 {
        // A sparse-attention block keeps f32 rows: the latent and the indexer's.
        if let (Some(mla), Some(indexer)) = (self.mla, self.indexer) {
            return indexer.bytes_per_position(mla.kv_lora);
        }
        let values = match self.mla {
            Some(mla) => mla.kv_lora + mla.rope,
            None => 2 * self.num_kv_heads * self.head_dim,
        };
        values as u64 * 2
    }

    /// Bytes of cache one position takes in `layer`: what
    /// `layer_cache_bytes_per_position` says, except in `gemma4`, where the
    /// geometry changes per layer and a layer that reads another's keys keeps
    /// none.
    pub fn layer_cache_bytes(&self, layer: usize) -> u64 {
        if self.is_linear(layer)
            || self.is_mamba(layer)
            || self.holds_nothing(layer)
            || self.kv_source(layer).is_some()
        {
            return 0;
        }
        if self.gemma.is_none() {
            return self.layer_cache_bytes_per_position();
        }
        2 * 2 * (self.layer_kv_heads(layer) * self.layer_head_dim(layer)) as u64
    }

    /// Bytes of KV cache `positions` take across `layers`: a full-attention block
    /// grows with the conversation; a sliding-window block keeps a ring of
    /// `window + MAX_MARKS` positions allocated up front; linear and Mamba2
    /// layers keep no KV and count nothing. Used to budget the RAM/VRAM a
    /// stage takes.
    pub fn cache_bytes(&self, layers: Range<usize>, positions: usize) -> u64 {
        let mut total = 0u64;
        for layer in self.run_layers(layers) {
            if self.is_linear(layer) || self.is_kda(layer) || self.is_mamba(layer) {
                continue;
            }
            let per = self.layer_cache_bytes(layer);
            // A layer whose keys others read keeps the whole conversation.
            let cap = if self.is_sliding(layer) && !self.is_kv_source(layer) {
                // Rings are allocated at full size up front, even before the
                // conversation fills the window.
                self.sliding_window
                    .map_or(positions, |w| w + crate::kv::MAX_MARKS)
            } else {
                positions
            };
            total += per * cap as u64;
        }
        total
    }

    pub fn read(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let content = gguf_file::Content::read(&mut file)?;
        Self::from_metadata(&content.metadata)
    }

    /// Dense `qwen3` and `llama`, mixture-of-experts `qwen3moe`, latent-attention
    /// `deepseek2` (GLM-4.7-Flash), grouped-query `glm4moe` (GLM-4.5-Air) and
    /// linear-attention `qwen35moe` (Qwen3.5) and `qwen35` (dense Qwen3.8)
    /// and `gpt-oss` models, the grouped-query `hy_v3` (Hy3) with a norm on q
    /// and k and a sigmoid router, and `glm5-next` (GLM-5.3-Flash: KDA, sparse
    /// attention, hyper-connections). Their keys are prefixed with the architecture.
    pub fn from_metadata(metadata: &HashMap<String, gguf_file::Value>) -> Result<Self> {
        let get = |key: &str| {
            metadata
                .get(key)
                .with_context(|| format!("GGUF metadata has no {key}"))
        };
        let arch = get("general.architecture")?.to_string()?;
        ensure!(
            matches!(
                arch.as_str(),
                "qwen3"
                    | "llama"
                    | "qwen3moe"
                    | "qwen35"
                    | "qwen35moe"
                    | "deepseek2"
                    | "glm4moe"
                    | "minicpm5_moe"
                    | "hy_v3"
                    | "qwen4exp"
                    | "spark2_5"
                    | "flint"
                    | "gemma4"
                    | NEMOTRON_H_MOE
                    | GPT_OSS
                    | "glm5-next"
                    | MAXWELL_MOE
                    | RAON1
                    | "inkling2_loop"
                    | SENSENOVA_LOOP
                    | MUSE_GLIMMER
            ),
            "expected a qwen3, llama, qwen3moe, qwen35, qwen35moe, qwen4exp, deepseek2, glm4moe, minicpm5_moe, hy_v3, spark2_5, flint, gemma4, nemotron_h_moe, gpt-oss, glm5-next, maxwell-moe, raon1, inkling2_loop, sensenova_loop or muse-glimmer model, found {arch}"
        );
        let llama = arch == "llama";
        let glimmer = arch == MUSE_GLIMMER;
        let hy3 = arch == "hy_v3";
        let maxwell = arch == MAXWELL_MOE;
        let raon = arch == RAON1;
        let key = |name: &str| format!("{arch}.{name}");
        let int = |name: &str| -> Result<usize> { Ok(get(&key(name))?.to_u32()? as usize) };
        // `inkling2_loop` stores a head count as one value per block. Every
        // entry is the same, so a scalar and a uniform array are both a count.
        let count = |name: &str| -> Result<usize> {
            let value = get(&key(name))?;
            if let Ok(n) = value.to_u32() {
                return Ok(n as usize);
            }
            if let Ok(n) = value.to_i32() {
                ensure!(n > 0, "{name} is {n}");
                return Ok(n as usize);
            }
            let items = value.to_vec()?;
            ensure!(!items.is_empty(), "{name} array is empty");
            let one = |el: &gguf_file::Value| -> Result<u32> {
                if let Ok(n) = el.to_u32() {
                    Ok(n)
                } else {
                    let n = el.to_i32()?;
                    ensure!(n > 0, "{name} has a non-positive entry");
                    Ok(n as u32)
                }
            };
            let first = one(&items[0])?;
            for el in &items[1..] {
                ensure!(one(el)? == first, "{name} is not uniform");
            }
            Ok(first as usize)
        };
        let float = |name: &str| -> Result<f64> { Ok(get(&key(name))?.to_f32()? as f64) };
        let int_or = |name: &str, default: usize| -> Result<usize> {
            match metadata.get(&key(name)) {
                Some(v) => Ok(v.to_u32()? as usize),
                None => Ok(default),
            }
        };
        let int_or_zero = |name: &str| int_or(name, 0);
        let scaling = match metadata.get(&key("rope.scaling.type")) {
            Some(v) => v.to_string()?.clone(),
            None => "none".to_string(),
        };
        // YaRN runs for `gpt-oss` and `sensenova_loop` only: any other YaRN model keeps
        // its original context. A GGUF without betas has llama.cpp's (32 and 1).
        let yarn = if matches!(arch.as_str(), GPT_OSS | SENSENOVA_LOOP) && scaling == "yarn" {
            let beta = |name: &str, default: f32| -> Result<f32> {
                match metadata.get(&key(name)) {
                    Some(v) => Ok(v.to_f32()?),
                    None => Ok(default),
                }
            };
            Some(Yarn {
                factor: get(&key("rope.scaling.factor"))?.to_f32()?,
                original_context: int("rope.scaling.original_context_length")?,
                beta_fast: beta("rope.scaling.yarn_beta_fast", 32.0)?,
                beta_slow: beta("rope.scaling.yarn_beta_slow", 1.0)?,
            })
        } else {
            None
        };
        let mut max_positions = if scaling == "yarn" && yarn.is_none() {
            int("rope.scaling.original_context_length")?
        } else {
            int("context_length")?
        };
        if arch == "qwen4exp" {
            // Sparse attention is not implemented: with at most `top_k`
            // positions it keeps every causal cell, so it equals dense
            // attention, and beyond that this engine would be wrong.
            max_positions = max_positions.min(int("attention.indexer.top_k")?);
        }
        if maxwell {
            // Block-sparse attention (the indexer) is not implemented: the maker
            // serves dense attention below this length, and beyond it this
            // engine would drift from the reference.
            max_positions = max_positions.min(MAXWELL_DENSE_CONTEXT);
        }
        let sigmoid_params = || -> Result<(f32, bool)> {
            let gating = int("expert_gating_func")?;
            ensure!(
                gating == 2,
                "unsupported expert_gating_func {gating} (only 2, sigmoid, is implemented)"
            );
            Ok((
                get(&key("expert_weights_scale"))?.to_f32()?,
                get(&key("expert_weights_norm"))?.to_bool()?,
            ))
        };
        // Latent attention whose keys split into `nope` and `rope` dimensions.
        let mla_dims = |rotated: bool, gated: bool| -> Result<MlaDims> {
            let rope = int("rope.dimension_count")?;
            Ok(MlaDims {
                q_lora: int("attention.q_lora_rank")?,
                kv_lora: int("attention.kv_lora_rank")?,
                nope: int("attention.key_length_mla")?
                    .checked_sub(rope)
                    .context("attention.key_length_mla is shorter than rope.dimension_count")?,
                rope,
                value: int("attention.value_length_mla")?,
                rotated,
                gated,
            })
        };
        let key_length = int("attention.key_length")?;
        let (head_dim, rope_dim, mla, routing, qk_norm, post_attention_norm) = match arch.as_str() {
            "deepseek2" => {
                let mla = mla_dims(true, false)?;
                let (scale, normalize) = sigmoid_params()?;
                (
                    mla.nope + mla.rope,
                    mla.rope,
                    Some(mla),
                    Routing::SigmoidBias { scale, normalize },
                    true,
                    false,
                )
            }
            // Latent attention with no rotary part: the keys are all `nope`.
            "glm5-next" => {
                ensure!(
                    int_or_zero("rope.dimension_count")? == 0,
                    "glm5-next latent attention has no rotary part"
                );
                let mla = MlaDims {
                    q_lora: int("attention.q_lora_rank")?,
                    kv_lora: int("attention.kv_lora_rank")?,
                    nope: int("attention.key_length_mla")?,
                    rope: 0,
                    value: int("attention.value_length_mla")?,
                    rotated: false,
                    gated: false,
                };
                let (scale, normalize) = sigmoid_params()?;
                (
                    mla.nope,
                    0,
                    Some(mla),
                    Routing::SigmoidBias { scale, normalize },
                    false,
                    false,
                )
            }
            // Latent attention whose `rope` dimensions are not rotated, with a gate on
            // its output.
            RAON1 => {
                let mla = mla_dims(false, true)?;
                let (scale, normalize) = sigmoid_params()?;
                (
                    mla.nope + mla.rope,
                    mla.rope,
                    Some(mla),
                    Routing::SigmoidBias { scale, normalize },
                    false,
                    false,
                )
            }
            "glm4moe" => {
                let (scale, normalize) = sigmoid_params()?;
                (
                    key_length,
                    int("rope.dimension_count")?,
                    None,
                    Routing::SigmoidBias { scale, normalize },
                    false,
                    true,
                )
            }
            // Only the first `rope.dimension_count` values of a head rotate,
            // and the norm before the feed-forward is named as in GLM-4.5-Air.
            "qwen35" | "qwen35moe" | SENSENOVA_LOOP => (
                key_length,
                int("rope.dimension_count")?,
                None,
                Routing::Softmax { normalize: true },
                true,
                true,
            ),
            // As Qwen3.5, but the hyper-connections replace every norm.
            "qwen4exp" => (
                key_length,
                int("rope.dimension_count")?,
                None,
                Routing::Softmax { normalize: true },
                true,
                false,
            ),
            // Grouped-query attention, RoPE on the whole head and a shared expert
            // without a gate; Hy3 also has a norm on q and on k, MiniCPM5 does not.
            // Maxwell is the same with a norm on q and k, and its streams are mHC.
            "minicpm5_moe" | "hy_v3" | MAXWELL_MOE => {
                let (scale, normalize) = sigmoid_params()?;
                (
                    key_length,
                    key_length,
                    None,
                    Routing::SigmoidBias { scale, normalize },
                    hy3 || maxwell,
                    false,
                )
            }
            "flint" => {
                let (scale, normalize) = sigmoid_params()?;
                (
                    key_length,
                    key_length,
                    None,
                    Routing::Sigmoid { scale, normalize },
                    true,
                    false,
                )
            }
            // Softmax routing over every expert, the top ones renormalized; the
            // GGUF has no `expert_gating_func` to read.
            "gemma4" => (
                key_length,
                key_length,
                None,
                Routing::Softmax { normalize: true },
                true,
                false,
            ),
            // Sigmoid routing with a bias like GLM, but the GGUF declares no
            // `expert_gating_func`: the scale and the normalization are read
            // directly. Its attention blocks have no QK norm and skip RoPE.
            NEMOTRON_H_MOE => (
                key_length,
                int("rope.dimension_count")?,
                None,
                Routing::SigmoidBias {
                    scale: get(&key("expert_weights_scale"))?.to_f32()?,
                    normalize: get(&key("expert_weights_norm"))?.to_bool()?,
                },
                false,
                false,
            ),
            // No RoPE. The router is a sigmoid whose bias only picks experts;
            // the chosen scores are renormalized and multiplied by
            // `expert_weights_scale`. The GGUF does not carry a gating-func key.
            "inkling2_loop" => (
                key_length,
                0,
                None,
                Routing::SigmoidBias {
                    scale: get(&key("expert_weights_scale"))?.to_f32()?,
                    normalize: true,
                },
                false,
                false,
            ),
            // llama.cpp picks the `expert_used_count` highest logits and takes
            // their softmax; that is the softmax over all of them renormalized
            // over the picked ones. The norm before the feed-forward is named
            // as in GLM-4.5-Air.
            GPT_OSS => (
                key_length,
                key_length,
                None,
                Routing::Softmax { normalize: true },
                false,
                true,
            ),
            // Plain grouped-query attention: only `llama` has no QK norm.
            _ => (
                key_length,
                key_length,
                None,
                Routing::Softmax { normalize: true },
                !llama,
                false,
            ),
        };
        let linear = if matches!(
            arch.as_str(),
            "qwen35" | "qwen35moe" | "qwen4exp" | SENSENOVA_LOOP
        ) {
            let linear = LinearDims {
                conv_kernel: int("ssm.conv_kernel")?,
                state: int("ssm.state_size")?,
                k_heads: int("ssm.group_count")?,
                v_heads: int("ssm.time_step_rank")?,
                inner: int("ssm.inner_size")?,
                interval: int("full_attention_interval")?,
            };
            ensure!(
                linear.conv_kernel >= 2
                    && linear.interval >= 1
                    && linear.k_heads > 0
                    && linear.v_heads.is_multiple_of(linear.k_heads)
                    && linear.inner == linear.v_heads * linear.state,
                "inconsistent linear attention dimensions {linear:?}"
            );
            Some(linear)
        } else {
            None
        };
        // Mamba2 (`nemotron_h_moe`): the `ssm.*` keys, required and named in
        // the error when one is missing.
        let mamba2 = if arch == NEMOTRON_H_MOE {
            let ssm = |name: &str| -> Result<usize> {
                let key = key(name);
                let value = metadata
                    .get(&key)
                    .with_context(|| format!("missing {key} key"))?;
                Ok(value.to_u32()? as usize)
            };
            let dims = crate::mamba2::Mamba2Dims {
                inner: ssm("ssm.inner_size")?,
                state: ssm("ssm.state_size")?,
                groups: ssm("ssm.group_count")?,
                conv_kernel: ssm("ssm.conv_kernel")?,
                heads: ssm("ssm.time_step_rank")?,
            };
            ensure!(
                dims.conv_kernel >= 2
                    && dims.inner > 0
                    && dims.state > 0
                    && dims.heads > 0
                    && dims.groups > 0
                    && dims.inner.is_multiple_of(dims.heads)
                    && dims.inner.is_multiple_of(dims.groups)
                    && dims.heads.is_multiple_of(dims.groups),
                "inconsistent mamba2 dimensions {dims:?}"
            );
            Some(dims)
        } else {
            None
        };
        // GLM-4.5-Air's `block_count` includes its MTP block: the GGUF holds
        // one more layer than the trunk the stages run.
        let nextn = int_or_zero("nextn_predict_layers")?;
        let blocks = int("block_count")?;
        ensure!(nextn <= blocks, "{nextn} MTP layers in {blocks} blocks");
        let num_layers = blocks - nextn;
        // `nemotron_h_moe` marks each block's kind in two per-layer arrays:
        // its key/value heads (over zero: full attention) and its feed-forward
        // length (over zero: mixture of experts; both zero: Mamba2).
        let per_layer = |name: &str| -> Result<Vec<usize>> {
            let values = int_array(metadata, &key(name))?;
            ensure!(
                values.len() == num_layers,
                "{name} has {} entries for {num_layers} blocks",
                values.len()
            );
            Ok(values.iter().map(|&v| v as usize).collect())
        };
        let (kv_heads_per_layer, ff_per_layer) = if mamba2.is_some() {
            let (kv, ff) = (
                per_layer("attention.head_count_kv")?,
                per_layer("feed_forward_length")?,
            );
            // A block is attention or MoE, never both.
            if let Some(i) = kv.iter().zip(&ff).position(|(&kv, &ff)| kv > 0 && ff > 0) {
                bail!("block {i} has key/value heads and a feed-forward length");
            }
            (kv, ff)
        } else {
            (Vec::new(), Vec::new())
        };
        // Sliding-window attention (Spark, Flint): an optional window size and
        // a per-block pattern of which blocks slide. NoPE is the same shape:
        // which blocks skip RoPE. Both arrays, when present, must cover every
        // trunk block; an MTP layer has no attention and is not in the array.
        let bool_array = |name: &str| -> Result<Option<Vec<bool>>> {
            match metadata.get(&key(name)) {
                None => Ok(None),
                Some(v) => {
                    let items = v.to_vec()?;
                    let flags: Vec<bool> = items
                        .iter()
                        .map(|el| {
                            el.to_bool()
                                .unwrap_or_else(|_| integer(el).unwrap_or(0) != 0)
                        })
                        .collect();
                    Ok(Some(flags))
                }
            }
        };
        let swa = bool_array("attention.sliding_window_pattern")?;
        // gpt-oss declares no pattern: llama.cpp slides on the even blocks.
        let swa = match swa {
            None if arch == GPT_OSS && metadata.contains_key(&key("attention.sliding_window")) => {
                Some((0..num_layers).map(|i| i % 2 == 0).collect())
            }
            swa => swa,
        };
        if let Some(pattern) = &swa {
            ensure!(
                pattern.len() == num_layers,
                "sliding window pattern has {} entries for {num_layers} blocks",
                pattern.len()
            );
        }
        let nope = bool_array("attention.nope")?;
        if let Some(pattern) = &nope {
            ensure!(
                pattern.len() == num_layers,
                "nope pattern has {} entries for {num_layers} blocks",
                pattern.len()
            );
        }
        let sliding_window = match metadata.get(&key("attention.sliding_window")) {
            Some(v) => Some(v.to_u32()? as usize),
            None => None,
        };
        // In Muse Glimmer only the sliding blocks rotate.
        let nope = if glimmer {
            let swa = swa.as_ref().with_context(|| {
                format!(
                    "GGUF metadata has no {}",
                    key("attention.sliding_window_pattern")
                )
            })?;
            Some(swa.iter().map(|&slides| !slides).collect())
        } else {
            nope
        };
        // One RoPE table serves every block that rotates.
        if glimmer && let Some(base) = metadata.get(&key("rope.freq_base_swa")) {
            ensure!(
                f64::from(base.to_f32()?) == float("rope.freq_base")?,
                "a rope.freq_base_swa other than rope.freq_base is not supported"
            );
        }
        let glm5 = arch == "glm5-next";
        let (kda_layers, mhc, kda, indexer) = if glm5 {
            let (kda_layers, mhc, kda, indexer) = glm5_next_dims(metadata, arch, num_layers)?;
            (kda_layers, Some(mhc), Some(kda), Some(indexer))
        } else if raon {
            let (kda_layers, mhc, kda) = raon1_dims(metadata, arch, num_layers)?;
            (kda_layers, Some(mhc), Some(kda), None)
        } else if maxwell {
            (
                Vec::new(),
                Some(sinkhorn_hyper_dims(metadata, arch)?),
                None,
                None,
            )
        } else {
            (Vec::new(), None, None, None)
        };
        // A model without a shared-expert limit of its own uses the experts'.
        // llama.cpp reads them for the NextN blocks too (`n_layer_all`).
        let clamps = |suffix: &str| -> Result<Vec<Option<f32>>> {
            (0..num_layers + nextn)
                .map(|layer| clamp_of(metadata, suffix, layer))
                .collect()
        };
        let swiglu_clamp_exp = clamps("swiglu_clamp_exp")?;
        let swiglu_clamp_shexp = if metadata.contains_key(&key("swiglu_clamp_shexp")) {
            clamps("swiglu_clamp_shexp")?
        } else {
            swiglu_clamp_exp.clone()
        };
        let num_heads = count("attention.head_count")?;
        let is_qwen4 = arch == "qwen4exp";
        let (hyper, ple) = if is_qwen4 {
            if let (Some(pattern), Some(linear)) =
                (bool_array("attention.recurrent_layers")?, linear)
            {
                ensure!(
                    pattern.len() == num_layers
                        && pattern
                            .iter()
                            .enumerate()
                            .all(|(i, &r)| r == (!(i + 1).is_multiple_of(linear.interval))),
                    "recurrent_layers does not follow full_attention_interval"
                );
            }
            let top_k = int("attention.indexer.top_k")?;
            for ratio in int_array(metadata, &key("attention.compress_ratios"))? {
                ensure!(
                    ratio == 0 || top_k.is_multiple_of(ratio as usize),
                    "attention.compress_ratios {ratio} does not divide attention.indexer.top_k {top_k}"
                );
            }
            let low_rank = int("hyper_connection.low_rank")?;
            let hyper = HyperDims {
                streams: int("hyper_connection.count")?,
                mixing: HyperMixing::LowRank(low_rank),
            };
            ensure!(
                hyper.streams > 1 && low_rank > 0,
                "inconsistent hyper_connection dimensions {hyper:?}"
            );
            // A model without `ple.layers` has no per-layer embeddings.
            let ple = if metadata.contains_key(&key("ple.layers")) {
                Some(ple_dims(
                    metadata,
                    &key("ple."),
                    int("embedding_length_per_layer_input")?,
                    num_layers,
                    linear,
                )?)
            } else {
                None
            };
            (Some(hyper), ple)
        } else {
            (mhc, None)
        };
        let gemma = (arch == "gemma4")
            .then(|| GemmaDims::read(metadata, num_layers))
            .transpose()?;
        let visits = (arch == SENSENOVA_LOOP)
            .then(|| Visits::read(metadata, num_layers, nextn, linear))
            .transpose()?;
        Ok(Self {
            max_positions,
            num_layers,
            nextn_layers: nextn,
            hidden_size: int("embedding_length")?,
            num_heads,
            // The widest layer's; `gemma4` and `nemotron_h_moe` have a count
            // per layer.
            num_kv_heads: match &gemma {
                Some(g) => g.kv_heads.iter().copied().max().unwrap_or(0),
                None if glm5 || raon => num_heads,
                None if mamba2.is_some() => kv_heads_per_layer.iter().copied().max().unwrap_or(0),
                None => count("attention.head_count_kv")?,
            },
            head_dim,
            rope_dim,
            mrope: matches!(arch.as_str(), "qwen35" | "qwen35moe" | SENSENOVA_LOOP)
                .then(|| mrope_sections(metadata, &key("rope.dimension_sections"), rope_dim))
                .flatten(),
            qk_norm,
            rope_pairs: llama || glimmer,
            post_attention_norm,
            rms_norm_eps: float("attention.layer_norm_rms_epsilon")?,
            // `glm5-next` and `raon1` rotate nothing and declare no base.
            rope_theta: if glm5 || raon {
                0.0
            } else if arch == "inkling2_loop" && !metadata.contains_key(&key("rope.freq_base")) {
                1.0
            } else {
                float("rope.freq_base")?
            },
            expert_count: int_or_zero("expert_count")?,
            expert_used_count: int_or_zero("expert_used_count")?,
            // `hy_v3` has one leading dense block and one shared expert and
            // declares neither.
            leading_dense: int_or("leading_dense_block_count", usize::from(hy3))?,
            // `qwen35moe` has one shared expert and does not say so.
            shared_experts: if matches!(arch.as_str(), "qwen35moe" | "qwen4exp") {
                1
            } else {
                int_or("expert_shared_count", usize::from(hy3))?
            },
            mla,
            linear,
            mamba2,
            kv_heads_per_layer,
            ff_per_layer,
            linear_gate: if is_qwen4 {
                OutputGate::Sigmoid
            } else {
                OutputGate::Silu
            },
            hyper,
            ple,
            output_gate: match arch.as_str() {
                "qwen35" | "qwen35moe" | "qwen4exp" | SENSENOVA_LOOP => {
                    // The pinned GGUFs declare no type; llama.cpp uses a sigmoid.
                    let gate = metadata
                        .get(&key("attention.output_gate_type"))
                        .map(|v| v.to_string())
                        .transpose()?
                        .map_or("sigmoid", String::as_str);
                    Some(match gate {
                        "sigmoid" => OutputGate::Sigmoid,
                        "swish" | "silu" => OutputGate::Silu,
                        t => bail!("unsupported output_gate_type {t}"),
                    })
                }
                _ => None,
            },
            attn_gate: arch == "minicpm5_moe" || glimmer,
            shared_gate: matches!(arch.as_str(), "qwen35moe" | "qwen4exp"),
            bare_router_bias: hy3,
            routing,
            sliding_window,
            swa: swa.unwrap_or_default(),
            // Every Mamba2/MoE block has no query and key to rotate, and its
            // attention blocks are NoPE: nothing rotates in `nemotron_h_moe`.
            nope: if mamba2.is_some() {
                vec![true; num_layers]
            } else {
                nope.unwrap_or_default()
            },
            gemma,
            yarn,
            expert_bias: arch == GPT_OSS,
            relu2: arch == NEMOTRON_H_MOE,
            kda,
            indexer,
            kda_layers,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            situ: situ_of(metadata)?,
            effort: metadata
                .contains_key(&key("reasoning_effort.alpha"))
                .then_some(Effort {
                    alpha: RAON_DIRECT_ANSWER_ALPHA,
                }),
            latent_norm_eps: metadata
                .get(&key("attention.latent_norm_rms_epsilon"))
                .map(|v| v.to_f32().map(f64::from))
                .transpose()?,
            visits,
            loop_core: if arch == "inkling2_loop" {
                let start = int("loop.start")?;
                let end = int("loop.end")?;
                let passes = int("loop.count")?;
                ensure!(
                    start < end && end <= num_layers && passes >= 1,
                    "loop {start}..{end} x{passes} does not fit {num_layers} blocks"
                );
                Some((start..end, passes))
            } else {
                None
            },
            post_norm_eps: glimmer.then_some(1e-8),
            embed_rms: glimmer,
            logit_scale: glimmer
                .then(|| -> Result<f32> { Ok(get(&key("logit_scale"))?.to_f32()?) })
                .transpose()?,
            logit_softcap: match metadata.get(&key("final_logit_softcapping")) {
                Some(cap) if glimmer => Some(cap.to_f32()?),
                _ => None,
            },
        })
    }
}

/// An array of integers of the GGUF (any width, signed or not) as `u64`.
fn int_array(metadata: &HashMap<String, gguf_file::Value>, key: &str) -> Result<Vec<u64>> {
    let Some(value) = metadata.get(key) else {
        return Ok(Vec::new());
    };
    value
        .to_vec()?
        .iter()
        .map(|v| match v {
            gguf_file::Value::I32(i) => {
                u64::try_from(*i).with_context(|| format!("{key} has a negative entry"))
            }
            v => Ok(v.to_u64()?),
        })
        .collect()
}

/// The M-RoPE sections `[t, h, w]` of the GGUF, written with or without an unused
/// fourth one of 0. Anything else that does not fill the rotated width is left out
/// with a warning: text does not need them.
fn mrope_sections(
    metadata: &HashMap<String, gguf_file::Value>,
    key: &str,
    rope_dim: usize,
) -> Option<[usize; 3]> {
    if !metadata.contains_key(key) {
        return None;
    }
    let sections = int_array(metadata, key).ok().and_then(|all| match all[..] {
        [t, h, w] | [t, h, w, 0] => {
            let three = [t, h, w].map(|v| usize::try_from(v).unwrap_or(usize::MAX));
            let sum = three.iter().fold(0usize, |sum, &v| sum.saturating_add(v));
            (three.iter().all(|&v| v > 0) && sum == rope_dim / 2).then_some(three)
        }
        _ => None,
    });
    if sections.is_none() {
        tracing::warn!("{key} does not fit this model: it takes no media positions");
    }
    sections
}

/// The PLE keys of a `qwen4exp` GGUF (`prefix` is `qwen4exp.ple.`), checked
/// against each other and against the model.
fn ple_dims(
    metadata: &HashMap<String, gguf_file::Value>,
    prefix: &str,
    head_width: usize,
    num_layers: usize,
    linear: Option<LinearDims>,
) -> Result<PleDims> {
    let int = |name: &str| -> Result<usize> {
        let key = format!("{prefix}{name}");
        let v = metadata
            .get(&key)
            .with_context(|| format!("GGUF metadata has no {key}"))?;
        Ok(v.to_u32()? as usize)
    };
    let array = |name: &str| int_array(metadata, &format!("{prefix}{name}"));
    let layers = array("layers")?;
    ensure!(
        layers.len() == 1,
        "{prefix}layers must name exactly one layer, found {}",
        layers.len()
    );
    let layer = layers[0] as usize;
    ensure!(
        layer < num_layers && linear.is_some_and(|l| !(layer + 1).is_multiple_of(l.interval)),
        "{prefix}layers names layer {layer}, which is not a linear-attention block of the model"
    );
    let dims = PleDims {
        layer,
        ngram: int("ngram_size")?,
        heads_per_ngram: int("heads_per_ngram")?,
        head_width,
        conv_kernel: int("conv_kernel")?,
        eos: int("eos_token_id")? as u32,
        multipliers: array("layer_multipliers")?,
        head_offsets: array("head_offsets")?,
        head_vocab_sizes: array("head_vocab_sizes")?,
    };
    ensure!(
        dims.ngram >= 2 && dims.heads_per_ngram > 0 && head_width > 0 && dims.conv_kernel >= 2,
        "inconsistent {prefix}* dimensions"
    );
    ensure!(
        dims.multipliers.len() >= dims.ngram,
        "{prefix}layer_multipliers has {} entries for n-grams of {}",
        dims.multipliers.len(),
        dims.ngram
    );
    ensure!(
        dims.head_offsets.len() == dims.heads() && dims.head_vocab_sizes.len() == dims.heads(),
        "{prefix}head_offsets and {prefix}head_vocab_sizes must have {} entries",
        dims.heads()
    );
    for (offset, vocab) in dims.head_offsets.iter().zip(&dims.head_vocab_sizes) {
        ensure!(
            *vocab > 0 && offset + vocab <= u32::MAX as u64,
            "a head of {prefix}head_offsets reaches past the 32-bit row index"
        );
    }
    Ok(dims)
}

/// A quantized linear layer that gives a position the same result whether it
/// arrives alone or in a batch.
///
/// On x86-64 CPUs, Q6_K with up to 16 rows uses one routine for any number of
/// rows (compact weights; the repacked copy is only for more rows, a prefill
/// every way of generating shares), and Q4_K has a single routine below 32
/// rows. On the GPU the MMVQ kernel covers 1 to 8 rows and is not yet checked
/// on a card, so a lone Q6_K row is still sent as two copies.
#[derive(Clone)]
pub(crate) struct Linear {
    inner: QMatMul,
    pad_single: bool,
}

impl Linear {
    pub(crate) fn new(weights: QTensor) -> Result<Self> {
        Self::from_arc(Arc::new(weights))
    }

    /// Multiplying by `weights`, shared.
    pub(crate) fn from_arc(weights: Arc<QTensor>) -> Result<Self> {
        let pad_single = weights.dtype() == GgmlDType::Q6K && !weights.device().is_cpu();
        Ok(Self {
            inner: QMatMul::from_weights(weights)?,
            pad_single,
        })
    }

    pub(crate) fn load(source: &mut dyn TensorSource, name: &str) -> Result<Self> {
        Self::new(source.tensor(name)?)
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        if self.pad_single && b * l == 1 {
            let twice = Tensor::cat(&[x, x], 1)?;
            Ok(self.inner.forward(&twice)?.narrow(1, 0, 1)?.contiguous()?)
        } else {
            Ok(self.inner.forward(x)?)
        }
    }
}

/// An LM head: the whole vocabulary, or a draft's cut down to a
/// [`DraftVocab`], whose row `i` scores token `vocab.ids()[i]`.
#[derive(Clone)]
pub(crate) struct LmHead {
    linear: Linear,
    /// What `linear` multiplies by (the same tensor, not a copy), to cut rows from.
    weights: Arc<QTensor>,
    vocab: Option<DraftVocab>,
}

impl LmHead {
    fn new(weights: QTensor) -> Result<Self> {
        let weights = Arc::new(weights);
        Ok(Self {
            linear: Linear::from_arc(weights.clone())?,
            weights,
            vocab: None,
        })
    }

    /// This whole head cut down to the rows of `vocab`, on the same device:
    /// the quantized bytes of those rows, copied as they are.
    pub(crate) fn cut_to(&self, vocab: &DraftVocab) -> Result<Self> {
        ensure!(self.vocab.is_none(), "this head is cut already");
        let (rows, width) = self.weights.shape().dims2()?;
        let dtype = self.weights.dtype();
        let row_bytes = width / dtype.block_size() * dtype.type_size();
        let data = self.weights.data()?;
        ensure!(
            data.len() == rows * row_bytes,
            "the head holds {} bytes, not {rows} rows of {row_bytes}",
            data.len()
        );
        let mut cut = Vec::with_capacity(vocab.ids().len() * row_bytes);
        for &id in vocab.ids() {
            let id = id as usize;
            ensure!(id < rows, "token {id} is past the head's {rows} rows");
            cut.extend_from_slice(&data[id * row_bytes..(id + 1) * row_bytes]);
        }
        let dims = vec![vocab.ids().len(), width];
        let weights = Arc::new(qtensor_from_ggml(
            dtype,
            &cut,
            dims,
            &self.weights.device(),
        )?);
        Ok(Self {
            linear: Linear::from_arc(weights.clone())?,
            weights,
            vocab: Some(vocab.clone()),
        })
    }

    /// Normed hidden states (1, n, hidden) → logits (1, n, rows of the head).
    pub(crate) fn logits(&self, normed: &Tensor) -> Result<Tensor> {
        self.linear.forward(normed)
    }

    /// Normed hidden states (1, n, hidden) → the token each position predicts.
    pub(crate) fn predict(&self, normed: &Tensor) -> Result<Vec<u32>> {
        let best = argmax_tokens(&self.logits(normed)?)?;
        Ok(match &self.vocab {
            None => best,
            Some(vocab) => best.into_iter().map(|i| vocab.ids()[i as usize]).collect(),
        })
    }

    pub(crate) fn vocab(&self) -> Option<&DraftVocab> {
        self.vocab.as_ref()
    }
}

pub(crate) fn rms_norm(source: &mut dyn TensorSource, name: &str, eps: f64) -> Result<RmsNorm> {
    Ok(RmsNorm::from_qtensor(source.tensor(name)?, eps)?)
}

/// A tensor of `source` in f32, on the device it is on.
pub(crate) fn dequantized(source: &mut dyn TensorSource, name: &str) -> Result<Tensor> {
    let tensor = source.tensor(name)?;
    Ok(tensor.dequantize(&tensor.device())?)
}

/// Like [`dequantized`], but the tensor must have exactly the dims `want`.
pub(crate) fn dequantized_shaped(
    source: &mut dyn TensorSource,
    name: &str,
    want: &[usize],
) -> Result<Tensor> {
    let tensor = dequantized(source, name)?;
    ensure!(
        tensor.dims() == want,
        "{name} is {:?}, expected {want:?}",
        tensor.dims()
    );
    Ok(tensor)
}

/// The attention sinks of block `layer`, read from `blk.{layer}.attn_sinks.weight`
/// as `(num_heads,)`. `Ok(None)` when the block has no sinks (the tensor is not
/// in the file); an error when the tensor is there but does not match the head
/// count, so a sink that exists but is unreadable or mis-shaped is not silently
/// dropped.
fn load_sinks(
    source: &mut dyn TensorSource,
    layer: usize,
    num_heads: usize,
) -> Result<Option<Tensor>> {
    let name = format!("blk.{layer}.attn_sinks.weight");
    let Ok(sinks) = dequantized(source, &name) else {
        return Ok(None);
    };
    let shape = sinks.dims();
    ensure!(
        shape == [num_heads],
        "{name} has shape {shape:?}, expected ({num_heads},)"
    );
    Ok(Some(sinks))
}

/// The SwiGLU feed-forward of a dense block and of each expert:
/// `down(silu(gate(x)) * up(x))`. With a `clamp` limit (`glm5-next`) the gate
/// is capped above and the up projection on both sides:
/// `down(silu(min(gate(x), limit)) * clamp(up(x), -limit, limit))`.
pub(crate) fn swiglu(
    gate: &Linear,
    up: &Linear,
    down: &Linear,
    x: &Tensor,
    clamp: Option<f32>,
) -> Result<Tensor> {
    let (mut g, mut u) = (gate.forward(x)?, up.forward(x)?);
    if let Some(limit) = clamp {
        let limit = limit as f64;
        g = g.minimum(limit)?;
        u = u.clamp(-limit, limit)?;
    }
    down.forward(&(candle_nn::ops::silu(&g)? * u)?)
}

/// SiTU-GLU (`raon1`), element by element:
/// `beta*tanh(g/beta)*sigmoid(g) * linear_beta*tanh(u/linear_beta)`.
pub(crate) fn situ(gate: &Tensor, up: &Tensor, s: Situ) -> Result<Tensor> {
    let bounded = |t: &Tensor, limit: f32| -> Result<Tensor> {
        let limit = limit as f64;
        Ok(((t / limit)?.tanh()? * limit)?)
    };
    Ok((bounded(gate, s.beta)? * candle_nn::ops::sigmoid(gate)? * bounded(up, s.linear_beta)?)?)
}

/// OpenAI's SwiGLU (gpt-oss): the gate is capped at `limit` and the up path
/// clamped to `±limit` and shifted by one, with a sigmoid scaled by `alpha`
/// (`swiglu_oai` in llama.cpp b12835, `ops.cpp`).
pub(crate) fn swiglu_oai_values(gate: &[f32], up: &[f32]) -> Vec<f32> {
    const ALPHA: f32 = 1.702;
    const LIMIT: f32 = 7.0;
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let g = g.min(LIMIT);
            let u = u.clamp(-LIMIT, LIMIT);
            g / (1.0 + (-ALPHA * g).exp()) * (u + 1.0)
        })
        .collect()
}

/// [`swiglu_oai_values`] on tensors of one shape, in the device they are on.
pub(crate) fn swiglu_oai(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let shape = gate.shape().clone();
    let flat = |t: &Tensor| t.flatten_all()?.to_vec1::<f32>();
    let out = swiglu_oai_values(&flat(gate)?, &flat(up)?);
    Ok(Tensor::from_vec(out, shape, gate.device())?)
}

#[derive(Clone)]
pub(crate) struct Mlp {
    /// None in a `nemotron_h_moe` relu² MLP, which has no gate.
    gate: Option<Linear>,
    up: Linear,
    down: Linear,
    /// The limit of the SwiGLU, if the model sets one.
    clamp: Option<f32>,
    /// SiTU in place of SwiGLU (`raon1`).
    situ: Option<Situ>,
}

impl Mlp {
    /// The feed-forward of block `prefix` (`blk.N`) whose tensors are named
    /// `ffn_{gate,up,down}{suffix}.weight`: no suffix in a dense block,
    /// `_shexp` for the shared expert of a MoE one. A `relu2` MLP
    /// (`nemotron_h_moe`) has no gate tensor, only `ffn_{up,down}`, and
    /// relu(up(x))² as activation.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        prefix: &str,
        suffix: &str,
        relu2: bool,
    ) -> Result<Self> {
        let mut part =
            |name: &str| Linear::load(source, &format!("{prefix}.ffn_{name}{suffix}.weight"));
        Ok(Self {
            gate: (!relu2).then(|| part("gate")).transpose()?,
            up: part("up")?,
            down: part("down")?,
            clamp: None,
            situ: None,
        })
    }

    pub(crate) fn with_situ(self, situ: Option<Situ>) -> Self {
        Self { situ, ..self }
    }

    pub(crate) fn with_clamp(self, clamp: Option<f32>) -> Self {
        Self { clamp, ..self }
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match &self.gate {
            Some(gate) => match self.situ {
                Some(s) => self
                    .down
                    .forward(&situ(&gate.forward(x)?, &self.up.forward(x)?, s)?),
                None => swiglu(gate, &self.up, &self.down, x, self.clamp),
            },
            None => {
                let u = self.up.forward(x)?;
                self.down.forward(&u.relu()?.sqr()?)
            }
        }
    }
}

/// The feed-forward of a block.
#[derive(Clone)]
enum Ffn {
    Dense(Mlp),
    Moe(MoeFfn),
}

/// The attention of a block.
#[derive(Clone)]
enum Attention {
    /// Grouped-query attention (Qwen3).
    Gqa(GqaAttention),
    /// Multi-head latent attention (GLM).
    Mla(MlaAttention),
    /// Gated delta net (Qwen3.5), with a fixed state.
    Linear(LinearAttention),
    /// Kimi delta attention (`glm5-next`), with a fixed state.
    Kda(KdaAttention),
    /// Sparse latent attention (`glm5-next`).
    Dsa(DsaAttention),
}

impl Attention {
    /// `cache` is this layer's entry in the conversation's `KvCache`. Only
    /// grouped-query attention has media positions (`ModelConfig::check_positions`).
    fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        positions: &Positions,
        cache: &mut Option<LayerState>,
    ) -> Result<Tensor> {
        match self {
            Self::Gqa(attn) => attn.forward(x, offset, positions, cache),
            Self::Mla(attn) => attn.forward(x, offset, cache),
            Self::Linear(attn) => attn.forward(x, offset, cache),
            Self::Kda(attn) => attn.forward(x, offset, cache),
            Self::Dsa(attn) => attn.forward(x, offset, cache),
        }
    }
}

#[derive(Clone)]
struct GqaAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    /// Qwen3 norms each head; GLM-4.5-Air has no such tensors.
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    /// GLM-4.5-Air adds a bias after each of q, k and v.
    q_bias: Option<Tensor>,
    k_bias: Option<Tensor>,
    v_bias: Option<Tensor>,
    /// gpt-oss adds a bias after the output projection.
    o_bias: Option<Tensor>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_pairs: bool,
    /// Qwen3.5/3.8: `q` also holds, after the query of each head, a gate that
    /// scales the context before the output projection.
    output_gate: Option<OutputGate>,
    /// MiniCPM5: a separate linear maps the block input to a gate on the
    /// attention context before the output projection.
    attn_gate: Option<Linear>,
    rotary: Arc<Rope>,
    /// Positions the model takes: its cache never reserves more.
    max_positions: usize,
    /// Sliding-window attention: the number of past keys this block keeps
    /// (a ring in `LayerKv`). `None` keeps the whole conversation.
    window: Option<usize>,
    /// Attention sinks (Spark, Flint): a learned vector a block attends to
    /// before any real key, read from `blk.N.attn_sinks.weight`. `None` for
    /// a block without sinks.
    sinks: Option<Tensor>,
    /// Whether this block applies RoPE. `false` for a NoPE block.
    rope: bool,
}

/// Attention for a sliding-window ring layer: attends over the old ring keys
/// concatenated with the new ones before writing, then stores only the last
/// `cap` of the call. Writing first would overwrite keys the early rows of a
/// long block still need (a prefill of 256 at `offset = 512` with window 513
/// would lose the keys it overwrites), and a single call longer than the ring
/// would not fit. `window` is `Some` here.
#[allow(clippy::too_many_arguments)] // cache, offset, the new tensors, scale, window and sinks are all required by the call
pub(crate) fn ring_attend_then_write(
    cache: &mut Option<LayerState>,
    offset: usize,
    q: &Tensor,
    k_new: &Tensor,
    v_new: &Tensor,
    scale: f64,
    window: Option<usize>,
    sinks: Option<&Tensor>,
) -> Result<Tensor> {
    truncate_layer(cache, offset)?;
    let (k_all, v_all, key_start) = match cache {
        Some(LayerState::Attention(kv)) => {
            let (k_old, v_old) = kv.keys_values()?;
            let key_start = kv.key_start();
            let k_old = k_old.to_dtype(DType::F32)?;
            let v_old = v_old.to_dtype(DType::F32)?;
            let k_all = Tensor::cat(&[&k_old, k_new], 2)?;
            let v_all = Tensor::cat(&[&v_old, v_new], 2)?;
            (k_all, v_all, key_start)
        }
        _ => (k_new.clone(), v_new.clone(), 0),
    };
    let ctx = attend_with(q, &k_all, &v_all, offset, scale, window, sinks, key_start)?;
    let window = window.expect("ring_attend_then_write is for a windowed layer");
    match cache {
        Some(LayerState::Attention(kv)) => kv.append(k_new, v_new)?,
        _ => {
            *cache = Some(LayerState::Attention(LayerKv::new_ring(
                k_new, v_new, window,
            )?))
        }
    }
    Ok(ctx)
}

impl GqaAttention {
    /// The attention of block `layer`, whose tensors are `blk.{layer}.attn_*`.
    fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        rotary: &Arc<Rope>,
        layer: usize,
    ) -> Result<Self> {
        let name = |part: &str| format!("blk.{layer}.attn_{part}.weight");
        let eps = cfg.rms_norm_eps;
        let q = Linear::load(source, &name("q"))?;
        let k = Linear::load(source, &name("k"))?;
        let v = Linear::load(source, &name("v"))?;
        let o = Linear::load(source, &name("output"))?;
        let mut bias = |part: &str| -> Option<Tensor> {
            dequantized(source, &format!("blk.{layer}.attn_{part}.bias")).ok()
        };
        let q_bias = bias("q");
        let k_bias = bias("k");
        let v_bias = bias("v");
        let o_bias = if cfg.expert_bias {
            bias("output")
        } else {
            None
        };
        // A gpt-oss block without one of its four biases would answer differently
        // in silence.
        ensure!(
            !cfg.expert_bias
                || (q_bias.is_some() && k_bias.is_some() && v_bias.is_some() && o_bias.is_some()),
            "a gpt-oss block needs q/k/v/output biases"
        );
        // Qwen (3.5/3.8 too) has no biases; GLM-4.5-Air has all three. A missing one
        // there would silently change the answer, so refuse to load instead.
        if cfg.post_attention_norm && cfg.output_gate.is_none() && !cfg.attn_gate {
            ensure!(
                q_bias.is_some() && k_bias.is_some() && v_bias.is_some(),
                "a grouped-query block with a post-attention norm needs q/k/v biases"
            );
        }
        let attn_gate = if cfg.attn_gate && cfg.linear.is_none() {
            Some(Linear::load(
                source,
                &format!("blk.{layer}.attn_gate.weight"),
            )?)
        } else {
            None
        };
        let q_norm = cfg
            .qk_norm
            .then(|| rms_norm(source, &name("q_norm"), eps))
            .transpose()?;
        let k_norm = cfg
            .qk_norm
            .then(|| rms_norm(source, &name("k_norm"), eps))
            .transpose()?;
        // Spark/Flint: a sliding-window block keeps `window` of the past, may
        // skip RoPE (NoPE) and may prepend attention sinks. A block whose
        // architecture is full attention (no SWA pattern entry) keeps all.
        let window = if cfg.is_sliding(layer) {
            cfg.sliding_window
        } else {
            None
        };
        let sinks = load_sinks(source, layer, cfg.num_heads)?;
        let rope = cfg.uses_rope(layer);
        Ok(Self {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            q_bias,
            k_bias,
            v_bias,
            o_bias,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            rope_dim: cfg.rope_dim,
            rope_pairs: cfg.rope_pairs,
            output_gate: cfg.output_gate,
            attn_gate,
            rotary: rotary.clone(),
            max_positions: cfg.max_positions,
            window,
            sinks,
            rope,
        })
    }

    /// The keys go in the cache from `offset`; `positions` is what RoPE turns by.
    fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        positions: &Positions,
        cache: &mut Option<LayerState>,
    ) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        let split = |t: Tensor, heads: usize, bias: Option<&Tensor>| -> Result<Tensor> {
            let t = t.reshape((b, l, heads, self.head_dim))?.transpose(1, 2)?;
            Ok(match bias {
                Some(bias) => t.broadcast_add(&bias.reshape((1, heads, 1, self.head_dim))?)?,
                None => t,
            })
        };
        let (q, gate) = if let Some(output_gate) = self.output_gate {
            let both = self
                .q
                .forward(x)?
                .reshape((b, l, self.num_heads, 2 * self.head_dim))?;
            let gate = both
                .narrow(3, self.head_dim, self.head_dim)?
                .contiguous()?
                .reshape((b, l, self.num_heads * self.head_dim))?;
            let gate = match output_gate {
                OutputGate::Sigmoid => candle_nn::ops::sigmoid(&gate)?,
                OutputGate::Silu => candle_nn::ops::silu(&gate)?,
            };
            (
                split(
                    both.narrow(3, 0, self.head_dim)?.contiguous()?,
                    self.num_heads,
                    None,
                )?,
                Some(gate),
            )
        } else {
            (
                split(self.q.forward(x)?, self.num_heads, self.q_bias.as_ref())?,
                self.attn_gate.as_ref().map(|g| g.forward(x)).transpose()?,
            )
        };
        let k = split(self.k.forward(x)?, self.num_kv_heads, self.k_bias.as_ref())?;
        let v = split(self.v.forward(x)?, self.num_kv_heads, self.v_bias.as_ref())?;

        // Qwen3 norms each head first. GLM-4.5-Air has no q/k norm and rotates
        // only the first `rope_dim` dimensions of every head, NEOX style.
        let norm = |t: Tensor, norm: Option<&RmsNorm>, heads: usize| -> Result<Tensor> {
            Ok(match norm {
                Some(norm) => {
                    norm.forward(&t.flatten(0, 2)?)?
                        .reshape((b, heads, l, self.head_dim))?
                }
                None => t,
            })
        };
        let q = norm(q, self.q_norm.as_ref(), self.num_heads)?;
        let k = norm(k, self.k_norm.as_ref(), self.num_kv_heads)?;
        let (q, k) = if !self.rope {
            (q, k)
        } else if self.rope_pairs {
            self.rotary.apply_pairs(&q, &k, offset)?
        } else if self.rope_dim == self.head_dim {
            self.rotary.apply_at(&q, &k, positions)?
        } else {
            self.rotary.apply_prefix_at(&q, &k, positions)?
        };

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let ctx = if self.window.is_some() {
            // A sliding-window ring: attend over the old ring keys concatenated
            // with the new ones before writing, then store only the last
            // `cap` of the call. Writing first would overwrite keys the early
            // rows of a long block still need to attend to, and a single call
            // longer than the ring would not fit.
            ring_attend_then_write(
                cache,
                offset,
                &q,
                &k,
                &v,
                scale,
                self.window,
                self.sinks.as_ref(),
            )?
        } else {
            let layer = write_at(
                cache,
                offset,
                |layer| layer.append(&k, &v),
                || LayerKv::new(&k, &v, self.max_positions),
            )?;
            let key_start = layer.key_start();
            let (k, v) = layer.keys_values()?;
            attend_with(
                &q,
                &k,
                &v,
                offset,
                scale,
                None,
                self.sinks.as_ref(),
                key_start,
            )?
        }
        .transpose(1, 2)?
        .reshape((b, l, self.num_heads * self.head_dim))?;
        let ctx = match (self.output_gate, gate) {
            (Some(_), Some(gate)) => (ctx * gate)?,
            (None, Some(gate)) => (ctx * candle_nn::ops::sigmoid(&gate)?)?,
            (_, None) => ctx,
        };
        let out = self.o.forward(&ctx)?;
        Ok(match &self.o_bias {
            Some(bias) => out.broadcast_add(bias)?,
            None => out,
        })
    }
}

/// What surrounds a block's sublayers: how the residual is kept and normed.
#[derive(Clone)]
enum Residual {
    /// RMS norms around the sublayers (every model but qwen4exp).
    Plain {
        attn_norm: RmsNorm,
        ffn_norm: Option<RmsNorm>,
        /// GLM-4.5-Air's norm sits after the attention residual, not before the FFN.
        post_attn_norm: Option<RmsNorm>,
        /// Muse Glimmer's norms of what the attention and the feed-forward give,
        /// besides the ones before them.
        post: Option<Box<(RmsNorm, RmsNorm)>>,
        /// The mHC of the attention and of the feed-forward (`glm5-next`): the block
        /// then reads and writes the streams, not one hidden state.
        mhc: Option<Box<(HyperConnection, HyperConnection)>>,
        /// The mHC of two streams of a `sensenova_loop` block in the loop: the
        /// same, with its own routers.
        pair_mhc: Option<Box<(TwoStreamRouter, TwoStreamRouter)>>,
    },
    /// Hyper-connections: a mixer before each sublayer, no norms.
    Hyper(Box<HyperResidual>),
}

#[derive(Clone)]
struct HyperResidual {
    attn: HcMixer,
    ffn: HcMixer,
    /// The PLE block: adds the table rows to the residual before the mixers.
    ple: Option<PleLayer>,
    /// Columns of PLE rows after the residual in the input: the blocks up
    /// to the PLE block carry them along, the PLE block consumes them.
    carried: usize,
}

/// A clone shares the weights with the original.
#[derive(Clone)]
pub(crate) struct Block {
    residual: Residual,
    attn: Attention,
    ffn: Ffn,
    /// `alpha * ffn_effort_steer` (`hidden`, f32), added to the feed-forward output
    /// of the blocks that carry the tensor (`raon1`).
    steer: Option<Tensor>,
}

impl Block {
    /// Block `i`, whose tensors are `blk.{i}.*`.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        rotary: &Arc<Rope>,
        i: usize,
    ) -> Result<Self> {
        let p = format!("blk.{i}");
        let eps = cfg.rms_norm_eps;
        let residual = if cfg.hyper.is_some_and(|hyper| hyper.low_rank().is_some()) {
            let ple_layer = cfg.ple.as_ref().filter(|ple| i <= ple.layer);
            Residual::Hyper(Box::new(HyperResidual {
                attn: HcMixer::load(source, cfg, &format!("{p}.hc_attn"), true)?,
                ffn: HcMixer::load(source, cfg, &format!("{p}.hc_ffn"), true)?,
                ple: match ple_layer {
                    Some(ple) if i == ple.layer => Some(PleLayer::load(source, cfg, i)?),
                    _ => None,
                },
                carried: ple_layer.map_or(0, PleDims::width),
            }))
        } else {
            let attn_norm = rms_norm(source, &format!("{p}.attn_norm.weight"), eps)?;
            let (ffn_norm, post_attn_norm) = if cfg.post_attention_norm {
                (
                    None,
                    Some(rms_norm(
                        source,
                        &format!("{p}.post_attention_norm.weight"),
                        eps,
                    )?),
                )
            } else {
                (
                    Some(rms_norm(source, &format!("{p}.ffn_norm.weight"), eps)?),
                    None,
                )
            };
            let mhc = cfg
                .hyper
                .map(|_| -> Result<_> {
                    Ok(Box::new((
                        HyperConnection::load(source, cfg, i, "attn")?,
                        HyperConnection::load(source, cfg, i, "ffn")?,
                    )))
                })
                .transpose()?;
            let pair_mhc = cfg
                .visits
                .as_ref()
                .filter(|visits| visits.mhc.contains(&i))
                .map(|_| -> Result<_> {
                    Ok(Box::new((
                        TwoStreamRouter::load(source, cfg, i, "attn")?,
                        TwoStreamRouter::load(source, cfg, i, "ffn")?,
                    )))
                })
                .transpose()?;
            let post = cfg
                .post_norm_eps
                .map(|eps| -> Result<_> {
                    Ok(Box::new((
                        rms_norm(source, &format!("{p}.post_attention_norm.weight"), eps)?,
                        rms_norm(source, &format!("{p}.post_ffw_norm.weight"), eps)?,
                    )))
                })
                .transpose()?;
            Residual::Plain {
                attn_norm,
                ffn_norm,
                post_attn_norm,
                post,
                mhc,
                pair_mhc,
            }
        };
        let attn = match cfg.mla {
            Some(_) if cfg.kda.is_some() && cfg.is_kda(i) => {
                Attention::Kda(KdaAttention::load(source, cfg, i)?)
            }
            Some(_) if cfg.indexer.is_some() => Attention::Dsa(DsaAttention::load(source, cfg, i)?),
            Some(_) => Attention::Mla(MlaAttention::load(source, cfg, rotary, i)?),
            None if cfg.is_linear(i) => Attention::Linear(LinearAttention::load(source, cfg, i)?),
            None => Attention::Gqa(GqaAttention::load(source, cfg, rotary, i)?),
        };
        // A cut of the model may keep the effort keys but not the tensors.
        let steer_name = format!("{p}.ffn_effort_steer.weight");
        let steer = match cfg.effort {
            Some(effort) if source.has(&steer_name) => {
                Some((dequantized_shaped(source, &steer_name, &[cfg.hidden_size])? * effort.alpha)?)
            }
            _ => None,
        };
        Ok(Self {
            residual,
            attn,
            steer,
            ffn: if cfg.is_moe_layer(i) {
                Ffn::Moe(MoeFfn::load(source, cfg, i as u32)?)
            } else {
                // llama.cpp limits the SwiGLU of the dense feed-forward of `glm5-next`
                // with the shared expert's limit (`swiglu_clamp_shexp`).
                Ffn::Dense(
                    Mlp::load(source, &p, "", false)?
                        .with_clamp(cfg.clamp_shexp(i))
                        .with_situ(cfg.situ),
                )
            },
        })
    }

    fn feed_forward(
        &self,
        normed: &Tensor,
        local: &ExpertBank,
        remote: &dyn ExpertCompute,
    ) -> Result<Tensor> {
        match &self.ffn {
            Ffn::Dense(mlp) => mlp.forward(normed),
            Ffn::Moe(moe) => moe.forward(normed, local, remote),
        }
    }

    /// A MoE block computes the experts in `local` itself and asks `remote`
    /// for the others; a dense block uses neither.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        positions: &Positions,
        cache: &mut Option<LayerState>,
        local: &ExpertBank,
        remote: &dyn ExpertCompute,
    ) -> Result<Tensor> {
        match &self.residual {
            Residual::Plain {
                attn_norm,
                ffn_norm,
                post_attn_norm,
                post,
                mhc,
                pair_mhc,
            } => {
                let before_ffn = |x: &Tensor| -> Result<Tensor> {
                    match (post_attn_norm, ffn_norm) {
                        (Some(norm), _) | (_, Some(norm)) => Ok(norm.forward(x)?),
                        (None, None) => bail!("a block has no feed-forward norm"),
                    }
                };
                if let Some(mhc) = mhc {
                    // `x` holds the streams: each sublayer reads a mix of them and
                    // the result goes back into all of them.
                    let (attn_hc, ffn_hc) = &**mhc;
                    let (cur, mix) = attn_hc.mix(x)?;
                    let h =
                        self.attn
                            .forward(&attn_norm.forward(&cur)?, offset, positions, cache)?;
                    let x = attn_hc.merge(&h, x, &mix)?;
                    let (cur, mix) = ffn_hc.mix(&x)?;
                    let mut h = self.feed_forward(&before_ffn(&cur)?, local, remote)?;
                    if let Some(steer) = &self.steer {
                        h = h.broadcast_add(&steer.to_dtype(h.dtype())?)?;
                    }
                    return ffn_hc.merge(&h, &x, &mix);
                }
                if let Some(pair) = pair_mhc {
                    // `x` holds the two streams of a visit to the loop.
                    let (attn_hc, ffn_hc) = &**pair;
                    let (cur, route) = attn_hc.route(x)?;
                    let h =
                        self.attn
                            .forward(&attn_norm.forward(&cur)?, offset, positions, cache)?;
                    let x = attn_hc.merge(x, &h, &route)?;
                    let (cur, route) = ffn_hc.route(&x)?;
                    let h = self.feed_forward(&before_ffn(&cur)?, local, remote)?;
                    return ffn_hc.merge(&x, &h, &route);
                }
                let mut h = self
                    .attn
                    .forward(&attn_norm.forward(x)?, offset, positions, cache)?;
                if let Some(post) = post {
                    h = post.0.forward(&h)?;
                }
                let x = (x + h)?;
                let mut h = self.feed_forward(&before_ffn(&x)?, local, remote)?;
                if let Some(post) = post {
                    h = post.1.forward(&h)?;
                }
                Ok((&x + h)?)
            }
            Residual::Hyper(hyper) => {
                let HyperResidual {
                    attn,
                    ffn,
                    ple,
                    carried,
                } = &**hyper;
                let streams = attn.streams;
                let width = x.dim(2)?;
                let residual = width.saturating_sub(*carried);
                ensure!(
                    residual == streams * attn.hidden && width == residual + carried,
                    "this block takes {} columns ({} of residual and {carried} of PLE rows), got {width}",
                    streams * attn.hidden + carried,
                    streams * attn.hidden
                );
                let rows = x.narrow(2, residual, *carried)?.contiguous()?;
                let mut x = x.narrow(2, 0, residual)?.contiguous()?;
                // The PLE block touches the state before the attention does:
                // one rollback point for the delta rule, the convolution and
                // the PLE's tail, the state at `offset`.
                let mut ple_state = None;
                if let (Some(ple), Attention::Linear(linear)) = (ple, &self.attn) {
                    let state = linear.state_at(cache, offset, x.device())?;
                    let tail = ple.tail(state, offset, x.device())?;
                    x = ple.forward(&x, &rows, tail)?;
                    ple_state = Some(state);
                }
                let (mixed, inject) = attn.mix(&x)?;
                let h = match (ple_state, &self.attn) {
                    (Some(state), Attention::Linear(linear)) => {
                        linear.forward_in(&mixed, offset, state)?
                    }
                    _ => self.attn.forward(&mixed, offset, positions, cache)?,
                };
                let x = combine(&x, &h, &inject_of(inject)?, streams)?;
                let (mixed, inject) = ffn.mix(&x)?;
                let h = self.feed_forward(&mixed, local, remote)?;
                let x = combine(&x, &h, &inject_of(inject)?, streams)?;
                // The rows go on to the PLE block, unless this is it.
                if *carried > 0 && ple.is_none() {
                    Ok(Tensor::cat(&[&x, &rows], 2)?)
                } else {
                    Ok(x)
                }
            }
        }
    }
}

/// The scatter logits a block's mixer gives; only the head's mixer has none.
fn inject_of(inject: Option<Tensor>) -> Result<Tensor> {
    inject.context("a block's hyper-connection mixer has no inject rows")
}

/// The RoPE tables a stage's layers share.
pub(crate) enum Ropes {
    Plain(Arc<Rope>),
    Gemma(GemmaRopes),
}

impl Ropes {
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        device: &Device,
    ) -> Result<Self> {
        Ok(if cfg.gemma.is_some() {
            Self::Gemma(GemmaRopes::load(source, cfg, device)?)
        } else {
            let rope = match cfg.yarn {
                Some(yarn) => Rope::yarn(cfg.rope_dims(), cfg.rope_theta, yarn, device)?,
                None => Rope::new(cfg.rope_dims(), cfg.rope_theta, device)?,
            };
            Self::Plain(Arc::new(match cfg.mrope {
                Some(sections) => rope.with_sections(sections)?,
                None => rope,
            }))
        })
    }
}

/// What a stage runs for one layer: the block of every architecture but
/// `gemma4` and `nemotron_h_moe`, or one of theirs.
#[derive(Clone)]
pub(crate) enum Layer {
    Plain(Box<Block>),
    Gemma(Box<GemmaBlock>),
    Nemotron(Box<NemotronBlock>),
}

impl Layer {
    /// Layer `i`, whose tensors are `blk.{i}.*`.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        ropes: &Ropes,
        i: usize,
    ) -> Result<Self> {
        if cfg.mamba2.is_some() {
            return Ok(Self::Nemotron(Box::new(NemotronBlock::load(
                source, cfg, ropes, i,
            )?)));
        }
        Ok(match ropes {
            Ropes::Plain(rotary) => Self::Plain(Box::new(Block::load(source, cfg, rotary, i)?)),
            Ropes::Gemma(ropes) => Self::Gemma(Box::new(GemmaBlock::load(source, cfg, ropes, i)?)),
        })
    }

    /// `inputs` is only read by `gemma4` layers.
    #[allow(clippy::too_many_arguments)] // a layer call takes all of them
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        positions: &Positions,
        cache: &mut Option<LayerState>,
        inputs: LayerInputs<'_>,
        local: &ExpertBank,
        remote: &dyn ExpertCompute,
    ) -> Result<Tensor> {
        match self {
            Self::Plain(block) => block.forward(x, offset, positions, cache, local, remote),
            Self::Gemma(block) => block.forward(x, offset, cache, inputs, local, remote),
            Self::Nemotron(block) => block.forward(x, offset, cache, local, remote),
        }
    }
}

/// A `nemotron_h_moe` block: one norm, then the block's mixer — a Mamba2
/// recurrence, full attention without RoPE, or a relu² MoE — added back to
/// the residual.
#[derive(Clone)]
pub(crate) struct NemotronBlock {
    norm: RmsNorm,
    mixer: NemotronMixer,
}

/// The mixer of a `nemotron_h_moe` block, from the model's per-layer arrays.
#[derive(Clone)]
enum NemotronMixer {
    Mamba2(Box<Mamba2>),
    Gqa(Box<GqaAttention>),
    Moe(Box<MoeFfn>),
}

impl NemotronBlock {
    /// Block `i`, whose tensors are `blk.{i}.*`.
    fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        ropes: &Ropes,
        i: usize,
    ) -> Result<Self> {
        let norm = rms_norm(
            source,
            &format!("blk.{i}.attn_norm.weight"),
            cfg.rms_norm_eps,
        )?;
        let mixer = if cfg.is_mamba(i) {
            let dims = cfg.mamba2.expect("a mamba block comes with mamba2 dims");
            NemotronMixer::Mamba2(Box::new(Mamba2::load(source, dims, cfg.rms_norm_eps, i)?))
        } else if cfg.is_moe_layer(i) {
            NemotronMixer::Moe(Box::new(MoeFfn::load(source, cfg, i as u32)?))
        } else {
            // Every attention block of the model takes the model's key/value
            // head count (the widest of the array) and no RoPE.
            let Ropes::Plain(rotary) = ropes else {
                bail!("a nemotron_h_moe model has no gemma ropes")
            };
            NemotronMixer::Gqa(Box::new(GqaAttention::load(source, cfg, rotary, i)?))
        };
        Ok(Self { norm, mixer })
    }

    fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        cache: &mut Option<LayerState>,
        local: &ExpertBank,
        remote: &dyn ExpertCompute,
    ) -> Result<Tensor> {
        let h = self.norm.forward(x)?;
        let h = match &self.mixer {
            NemotronMixer::Mamba2(mamba) => mamba.forward(&h, offset, cache)?,
            // No RoPE in this model: the positions are never read.
            NemotronMixer::Gqa(attn) => {
                attn.forward(&h, offset, &Positions::Run(offset as u32), cache)?
            }
            NemotronMixer::Moe(moe) => moe.forward(&h, local, remote)?,
        };
        Ok((x + h)?)
    }
}

/// The token table, kept quantized as it is in the file: only the rows of the
/// tokens asked for are turned into f32, and they come out with the same bits
/// as the rows of the whole table dequantized. (As f32 the table of the 30B
/// alone would take more than a gigabyte of the client's memory.)
#[derive(Clone)]
struct TokenTable(Arc<QTensor>);

impl TokenTable {
    fn new(table: QTensor, hidden: usize) -> Result<Self> {
        let (_, width) = table.shape().dims2()?;
        ensure!(
            width == hidden,
            "the token table is {width} wide, the model {hidden}"
        );
        // A row must be whole blocks to be read on its own.
        ensure!(
            hidden.is_multiple_of(table.dtype().block_size()),
            "the token table ({:?}) cannot be read row by row at width {hidden}",
            table.dtype()
        );
        Ok(Self(Arc::new(table)))
    }

    /// Token ids → hidden states of shape (1, tokens, hidden), on `device`. The
    /// rows are read where the table is (main memory, also for a stage on a GPU),
    /// so they are the CPU's to the bit, and only they are copied to `device`.
    fn rows(&self, tokens: &[u32], device: &Device) -> Result<Tensor> {
        let ids = Tensor::new(tokens, &self.0.device())?.unsqueeze(0)?;
        Ok(self.0.embedding(&ids)?.to_device(device)?)
    }
}

/// What part of the model a stage holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageSpec {
    pub layers: Range<usize>,
    /// Token embedding: the stage accepts token ids.
    pub embed: bool,
    /// Final norm + LM head: the stage produces predictions.
    pub head: bool,
    /// The experts the stage holds of each of `layers` that has experts (see
    /// `ModelConfig::is_moe_layer`); the others are asked for through an
    /// `ExpertCompute`. `0..0` in a dense model.
    pub experts: Range<u32>,
}

impl StageSpec {
    /// The whole model, every expert included.
    pub fn full(cfg: &ModelConfig) -> Self {
        Self {
            layers: 0..cfg.trunk_len(),
            embed: true,
            head: true,
            experts: 0..cfg.expert_count as u32,
        }
    }
}

/// Whether `spec` is a way to load an `inkling2_loop` model: its ends alone or
/// its whole trunk (the loop revisits layers with residuals between blocks, so
/// the trunk cannot be split by layers or experts).
fn loop_spec_is_loadable(spec: &StageSpec, layers: usize, experts: u32) -> bool {
    spec.layers.is_empty() || (spec.layers == (0..layers) && spec.experts == (0..experts))
}

/// The stage's blocks: the usual ones in candle, or the dense trunk in ggml.
/// ggml is only chosen once the process has loaded the DLLs (`IAMULE_DEVICE=vulkan`, or
/// `IAMULE_ENGINE=ggml` on a CUDA build).
enum Trunk {
    Candle(Vec<Layer>),
    Ggml(Box<crate::ggml::trunk::Trunk>),
    /// Inkling-2: one set of weights, several visits, experts kept on the host.
    Inkling(Box<crate::inkling::Inkling>),
}

impl Trunk {
    fn len(&self) -> usize {
        match self {
            Self::Candle(blocks) => blocks.len(),
            Self::Ggml(trunk) => trunk.len(),
            Self::Inkling(model) => model.slots(),
        }
    }

    /// An empty cache of the kind this trunk reads; `keyless` marks the layers
    /// that read another layer's keys and keep none of their own.
    fn new_cache(&self, keyless: Vec<bool>) -> KvCache {
        match self {
            Self::Candle(_) => KvCache::with_keyless(keyless),
            Self::Ggml(trunk) => KvCache::for_ggml(trunk.len(), trunk.spec()),
            Self::Inkling(model) => KvCache::new(model.slots()),
        }
    }
}

/// What turns the last hidden states into the input of the LM head.
#[derive(Clone)]
enum FinalNorm {
    Rms(RmsNorm),
    /// The hyper-connection mixer of the head: it averages the streams.
    Hyper(HcMixer),
    /// The norm after the streams (mHC) are averaged.
    MeanOfStreams(RmsNorm, usize),
    /// `maxwell-moe`: the streams collapse with a learned mix, then the norm.
    LearnedMix(HyperHead, RmsNorm),
}

impl FinalNorm {
    fn forward(&self, hidden: &Tensor) -> Result<Tensor> {
        match self {
            Self::Rms(norm) => Ok(norm.forward(hidden)?),
            Self::Hyper(mixer) => Ok(mixer.mix(hidden)?.0),
            Self::MeanOfStreams(norm, streams) => {
                Ok(norm.forward(&mean_of_streams(hidden, *streams)?)?)
            }
            Self::LearnedMix(head, norm) => Ok(norm.forward(&head.collapse(hidden)?)?),
        }
    }
}

/// Whether `IAMULE_ENGINE=ggml` asks for the ggml trunk: then nothing stands in for it.
fn ggml_asked() -> bool {
    std::env::var("IAMULE_ENGINE").is_ok_and(|v| v == "ggml")
}

pub struct Stage {
    config: ModelConfig,
    spec: StageSpec,
    embed: Option<TokenTable>,
    /// The per-layer token table, read from disk, next to the embedding.
    pub(crate) ngram: Option<PleTable>,
    /// The per-layer embeddings of a `gemma4` model that has them, with the ends.
    ple: Option<Arc<PerLayerEmbeddings>>,
    trunk: Trunk,
    /// The experts of `spec.experts` in every MoE block of the stage.
    experts: ExpertBank,
    head: Option<(FinalNorm, LmHead)>,
    /// What an `inkling2_loop` head does after the LM head; `None` otherwise.
    finish: Option<crate::inkling::LogitFinish>,
    device: Device,
    /// The cache of the one conversation `GreedyLm` runs (local draft and reference).
    lm_cache: KvCache,
    /// The tokens of that conversation, which a model with a PLE needs to embed.
    lm_tokens: Vec<u32>,
}

impl Stage {
    pub fn load(source: &mut dyn TensorSource, spec: StageSpec, device: &Device) -> Result<Self> {
        Self::load_reusing(source, spec, device, None)
    }

    /// Like `load`, but every block, expert and end `reuse` already holds is
    /// shared from it (same weights, nothing read or copied): a stage made
    /// from a bigger one reads nothing, and one made from a smaller one reads
    /// only what that one lacks. `reuse` must be a stage of the same model, on the
    /// same device.
    pub fn load_reusing(
        source: &mut dyn TensorSource,
        spec: StageSpec,
        device: &Device,
        reuse: Option<&Stage>,
    ) -> Result<Self> {
        Self::load_on(source, spec, device, reuse, true)
    }

    /// Like `load_reusing` on the CPU, but its trunk runs in candle even when the process
    /// loaded a ggml device: the layers an automatic node keeps in RAM next to those it
    /// puts on that device.
    pub fn load_in_ram(
        source: &mut dyn TensorSource,
        spec: StageSpec,
        reuse: Option<&Stage>,
    ) -> Result<Self> {
        Self::load_on(source, spec, &Device::Cpu, reuse, false)
    }

    /// `load_reusing`, the dense trunk in ggml only if `ggml` lets it.
    fn load_on(
        source: &mut dyn TensorSource,
        spec: StageSpec,
        device: &Device,
        reuse: Option<&Stage>,
        ggml: bool,
    ) -> Result<Self> {
        let config = ModelConfig::from_metadata(source.metadata())?;
        // Inkling experts are read compressed to the host before the source is
        // wrapped (the wrapper would upload them one by one); `Inkling::load` then
        // moves them to the GPU as a whole, if they fit.
        let finish = crate::inkling::LogitFinish::from_metadata(source.metadata())?;
        if config.visits.is_some() {
            ensure!(
                loop_spec_is_loadable(&spec, config.trunk_len(), config.expert_count as u32),
                "a sensenova_loop trunk is indivisible: asked for layers {:?} of {}",
                spec.layers,
                config.trunk_len()
            );
        }
        let inkling_experts = if config.loop_core.is_some() {
            ensure!(
                loop_spec_is_loadable(&spec, config.num_layers, config.expert_count as u32),
                "an inkling2_loop trunk is indivisible: asked for layers {:?} and experts {:?} of {} and {}",
                spec.layers,
                spec.experts,
                config.num_layers,
                config.expert_count
            );
            if spec.layers.is_empty() {
                None
            } else {
                // Same weights on the host: share them instead of reading 14 GB again
                // (experts that went to the GPU are read again).
                let shared = match reuse.map(|old| &old.trunk) {
                    Some(Trunk::Inkling(old)) => old.host_experts(),
                    _ => None,
                };
                Some(match shared {
                    Some(host) => host,
                    None => Arc::new(crate::inkling::HostExperts::read(source, &config)?),
                })
            }
        } else {
            None
        };
        // Sources hand out tensors in main memory; they go to `device` as they are read.
        let source = &mut crate::source::OnDevice {
            inner: source,
            device,
        };
        ensure!(
            spec.layers.end <= config.trunk_len(),
            "layers {:?} out of range: the model has {}",
            spec.layers,
            config.trunk_len()
        );
        ensure!(
            spec.experts.start <= spec.experts.end
                && spec.experts.end as usize <= config.expert_count,
            "experts {:?} out of range: the model has {} per layer",
            spec.experts,
            config.expert_count
        );
        if let Some(old) = reuse {
            ensure!(
                old.config == config,
                "a stage of another model cannot be reused"
            );
            ensure!(
                old.device.same_device(device),
                "a stage on another device cannot be reused"
            );
            ensure!(
                old.draft_vocab().is_none(),
                "a draft's stage, its head cut to a draft vocabulary, cannot be reused"
            );
        }

        // Tensors are asked for piece by piece (the ends, then each layer's
        // trunk, then each expert), so a source that reads whole pieces reads
        // each of them once.
        let embed = match reuse.and_then(|old| old.embed.clone()) {
            Some(embed) if spec.embed => Some(embed),
            // Not moved to the device: on a GPU it stays in main memory.
            _ if spec.embed => Some(TokenTable::new(
                source.inner.tensor("token_embd.weight")?,
                config.hidden_size,
            )?),
            _ => None,
        };
        let ngram = match (&config.ple, spec.embed) {
            (Some(dims), true) => match reuse.and_then(|old| old.ngram.clone()) {
                Some(ple) => Some(ple),
                None => Some(PleTable::load(source, dims)?),
            },
            _ => None,
        };
        let ple = match reuse.and_then(|old| old.ple.clone()) {
            Some(ple) if spec.embed => Some(ple),
            // `IAMULE_PLE` matters only to a model that has per-layer embeddings.
            _ if spec.embed && config.gemma.as_ref().is_some_and(|g| g.ple_dim > 0) => {
                PerLayerEmbeddings::load(source, &config, device, ple::Where::from_env()?)?
                    .map(Arc::new)
            }
            _ => None,
        };
        let head = match reuse.and_then(|old| old.head.clone()) {
            Some(head) if spec.head => Some(head),
            _ if spec.head => {
                let rms = |source: &mut dyn TensorSource| {
                    rms_norm(source, "output_norm.weight", config.rms_norm_eps)
                };
                let norm = match config.hyper {
                    Some(hyper) if hyper.low_rank().is_some() => {
                        FinalNorm::Hyper(HcMixer::load(source, &config, "output_hc", false)?)
                    }
                    Some(hyper) if hyper.is_dsv4() => {
                        FinalNorm::LearnedMix(HyperHead::load(source, &config)?, rms(source)?)
                    }
                    Some(hyper) => FinalNorm::MeanOfStreams(rms(source)?, hyper.streams),
                    None => FinalNorm::Rms(rms(source)?),
                };
                // Small Qwen3 models tie the LM head to the embedding table. (Both
                // tensors live in the same piece of a store, so a piece that cannot
                // be read fails here too rather than standing in for the other.)
                let weights = match source.tensor("output.weight") {
                    Ok(w) => w,
                    Err(_) => source.tensor("token_embd.weight")?,
                };
                Some((norm, LmHead::new(weights)?))
            }
            _ => None,
        };

        // Inkling keeps its own expert bytes; the shared bank would look for
        // `ffn_gate_exps`, which this architecture does not have.
        let pieces = if inkling_experts.is_some() {
            Vec::new()
        } else {
            config
                .expert_pieces(spec.layers.clone(), spec.experts.clone())
                .collect()
        };
        let old_experts: Vec<&ExpertBank> = reuse.map(|old| &old.experts).into_iter().collect();
        let experts = ExpertBank::load_reusing(source, pieces, device, &old_experts)?;

        // The libraries are only loaded when asked for (`backends::prepare`,
        // `backends::prepare_cuda`). The engine decision is internal:
        // `device()` still returns the candle device of the ends. Models with
        // experts or latent attention stay on the CPU, with one notice.
        let gpu = crate::ggml::get().filter(|_| ggml);
        let admitted = config.ggml_admits();
        if let (Some(gpu), false) = (gpu, admitted)
            && config.loop_core.is_none()
        {
            info!(
                "{} trunk cannot run this model's layers: computing with candle",
                gpu.kind().name()
            );
        }
        // A trunk ggml cannot bring up is computed by candle, unless ggml was asked for.
        let ggml_trunk = match gpu.filter(|_| admitted && inkling_experts.is_none()) {
            Some(gpu) => {
                // Sharing the old trunk's layers matters most here: a rebuild runs while the
                // old stage still serves, so a second copy would need twice the VRAM of those
                // layers.
                let old = reuse.and_then(|old| match &old.trunk {
                    Trunk::Ggml(old) => Some(&**old),
                    _ => None,
                });
                // Straight from main memory: through `source` each weight would first go to
                // candle's device and be there twice.
                let loaded = crate::ggml::trunk::Trunk::load_reusing(
                    &mut *source.inner,
                    &config,
                    spec.layers.clone(),
                    gpu,
                    old,
                )
                .and_then(|trunk| {
                    trunk.probe()?;
                    Ok(trunk)
                });
                match loaded {
                    Ok(trunk) => Some(trunk),
                    Err(e) if !ggml_asked() => {
                        warn!(
                            "the {} trunk did not start ({e:#}): computing with candle",
                            gpu.kind().name()
                        );
                        None
                    }
                    Err(e) => return Err(e),
                }
            }
            None => None,
        };
        let trunk = if let Some(experts) = inkling_experts {
            Trunk::Inkling(Box::new(crate::inkling::Inkling::load(
                source, &config, experts, device,
            )?))
        } else if let Some(trunk) = ggml_trunk {
            Trunk::Ggml(Box::new(trunk))
        } else {
            Self::check_whole_tail(&config, &spec.layers)?;
            let ropes = Ropes::load(source, &config, device)?;
            let logical = config.run_layers(spec.layers.clone());
            let mut blocks: Vec<Layer> = Vec::with_capacity(logical.len());
            for i in logical {
                let block = config.visits.as_ref().map_or(i, |v| v.block_of(i));
                let reused = reuse.and_then(|old| match &old.trunk {
                    // A looped trunk is whole, in the old stage or not at all.
                    Trunk::Candle(old_blocks) if config.visits.is_some() => {
                        (old.spec.layers == spec.layers).then(|| old_blocks[i].clone())
                    }
                    Trunk::Candle(old_blocks) => old
                        .spec
                        .layers
                        .contains(&i)
                        .then(|| old_blocks[i - old.spec.layers.start].clone()),
                    _ => None,
                });
                blocks.push(match reused {
                    Some(layer) => layer,
                    // A revisit shares the weights of the block it runs again
                    // (the trunk is whole, so that block is already here).
                    None if block != i => blocks[block].clone(),
                    None => Layer::load(source, &config, &ropes, block)?,
                });
            }
            Trunk::Candle(blocks)
        };

        let keyless = config.keyless(spec.layers.clone());
        Ok(Self {
            config,
            spec,
            embed,
            ngram,
            ple,
            lm_cache: trunk.new_cache(keyless),
            lm_tokens: Vec::new(),
            trunk,
            experts,
            head,
            finish,
            device: device.clone(),
        })
    }

    /// A stage that holds a layer reading another layer's keys must hold that
    /// layer too: the keys are not in the activations that travel.
    fn check_whole_tail(config: &ModelConfig, layers: &Range<usize>) -> Result<()> {
        for layer in layers.clone() {
            if let Some(source) = config.kv_source(layer)
                && !layers.contains(&source)
            {
                bail!(
                    "layers {}..{} share the keys of layer {source}: a gemma4 stage must hold layers {}.. together",
                    layers.start,
                    layers.end,
                    config.shared_tail().unwrap_or(source)
                );
            }
        }
        Ok(())
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn spec(&self) -> &StageSpec {
        &self.spec
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Whether its trunk runs on a GPU: candle's (`device`) or ggml's, whose stages keep
    /// the CPU as their device (for the ends) and their weights and caches on the GPU.
    pub fn on_gpu(&self) -> bool {
        !self.device.is_cpu() || matches!(self.trunk, Trunk::Ggml(_))
    }

    /// Whether its cache is for all its layers at once, whichever a call runs: a
    /// ggml trunk's.
    pub fn cache_is_whole(&self) -> bool {
        matches!(self.trunk, Trunk::Ggml(_))
    }

    /// Bytes of fixed state a conversation keeps for `layers`, and of those, the
    /// ones held only once (the rest is copied to roll back inside a call). A ggml
    /// trunk keeps the state of all its linear blocks, once.
    pub fn state_costs(&self, layers: Range<usize>) -> [u64; 2] {
        match &self.trunk {
            Trunk::Ggml(_) => [self.config.ggml_state_bytes(self.spec.layers.clone()); 2],
            _ => [
                self.config.fixed_state_bytes(layers.clone()),
                self.config.unmarked_state_bytes(layers),
            ],
        }
    }

    /// Bytes of fixed state a conversation keeps in this stage used as a draft: candle
    /// holds a copy for each position it can go back over, a ggml trunk its one state.
    pub fn draft_state_bytes(&self) -> u64 {
        let [once, _] = self.state_costs(self.spec.layers.clone());
        match self.cache_is_whole() {
            true => once,
            false => once * (crate::kv::MAX_MARKS as u64 + 1),
        }
    }

    /// Bytes of cache one position takes in `layers`: only the blocks that
    /// keep keys and values grow with the conversation.
    pub fn cache_bytes_per_position(&self, layers: Range<usize>) -> u64 {
        (self.config.run_layers(layers))
            .map(|l| self.config.layer_cache_bytes(l))
            .sum()
    }

    /// Bytes of cache `positions` take in `layers`: a sliding-window block
    /// caps at its window plus rollback headroom, so memory stops growing
    /// once the conversation is longer than the window.
    pub fn cache_bytes(&self, layers: Range<usize>, positions: usize) -> u64 {
        self.config.cache_bytes(layers, positions)
    }

    /// Positions the model takes (the cache's limit).
    pub fn max_positions(&self) -> usize {
        self.config.max_positions()
    }

    /// An empty cache for a new conversation on this stage.
    pub fn new_cache(&self) -> KvCache {
        self.trunk
            .new_cache(self.config.keyless(self.spec.layers.clone()))
    }

    /// Token ids → hidden states of shape (1, tokens, width); `embed_in(tokens, 0..tokens.len())`:
    /// `tokens` start the conversation. With per-layer embeddings (`gemma4`), the
    /// wide stream (1, tokens, `stream_width()`).
    pub fn embed(&self, tokens: &[u32]) -> Result<Tensor> {
        self.embed_in(tokens, 0..tokens.len())
    }

    /// Hidden states of `context[range]`, shape (1, tokens, width): the token
    /// rows, `streams` copies side by side in a model with hyper-connections.
    /// A model with a PLE table also needs the tokens before `range.start`
    /// (the n-grams reach back), and appends the table rows as extra columns
    /// for the blocks up to the PLE block to carry.
    pub fn embed_in(&self, context: &[u32], range: Range<usize>) -> Result<Tensor> {
        let Some(embed) = &self.embed else {
            bail!("this stage has no token embedding")
        };
        ensure!(
            range.start <= range.end && range.end <= context.len(),
            "positions {range:?} are out of the {} tokens given",
            context.len()
        );
        let tokens = &context[range.clone()];
        let rows = embed.rows(tokens, &self.device)?;
        if self.config.gemma.is_some() {
            // gemma4 scales its embeddings by the root of the width.
            let rows = (rows * f64::from((self.config.hidden_size as f32).sqrt()))?;
            return match &self.ple {
                Some(ple) => ple.widen(tokens, &rows),
                None => Ok(rows),
            };
        }
        let rows = if self.config.embed_rms {
            let mean = rows.sqr()?.mean_keepdim(D::Minus1)?;
            rows.broadcast_div(&(mean + self.config.rms_norm_eps)?.sqrt()?)?
        } else {
            rows
        };
        let mut wide = match self.config.hyper {
            // The wide residual starts as `streams` identical copies of the row.
            Some(hyper) => Tensor::cat(&vec![&rows; hyper.streams], D::Minus1)?,
            None => rows,
        };
        if let Some(ngram) = &self.ngram {
            let table_rows = ngram.embed(context, range, &self.device)?;
            wide = Tensor::cat(&[&wide, &table_rows], D::Minus1)?;
        }
        Ok(wide)
    }

    /// The experts this stage holds.
    pub fn experts(&self) -> &ExpertBank {
        &self.experts
    }

    /// Runs this stage's blocks on hidden states at positions `offset..` of the
    /// conversation `cache` holds, first dropping any cached position at or
    /// beyond `offset`. MoE blocks ask `experts` for the experts the stage
    /// does not hold (`NoExperts` when it holds them all, or in a dense model).
    pub fn forward(
        &self,
        hidden: &Tensor,
        offset: usize,
        cache: &mut KvCache,
        experts: &dyn ExpertCompute,
    ) -> Result<Tensor> {
        self.forward_layers(hidden, offset, cache, experts, self.spec.layers.clone())
    }

    /// Like `forward`, through `layers` only: some of the stage's layers, by
    /// their number in the model. Two nodes may hold some of the same layers,
    /// and a client has each run its share. A conversation must always come
    /// through the same layers of a stage: the others hold nothing of it.
    pub fn forward_layers(
        &self,
        hidden: &Tensor,
        offset: usize,
        cache: &mut KvCache,
        experts: &dyn ExpertCompute,
        layers: Range<usize>,
    ) -> Result<Tensor> {
        let positions = Positions::Run(offset as u32);
        self.forward_layers_at(hidden, offset, &positions, cache, experts, layers)
    }

    /// Like `forward_layers`, its rows at `positions` for the rotary embedding:
    /// `offset` only says how many rows the cache holds.
    pub fn forward_layers_at(
        &self,
        hidden: &Tensor,
        offset: usize,
        positions: &Positions,
        cache: &mut KvCache,
        experts: &dyn ExpertCompute,
        layers: Range<usize>,
    ) -> Result<Tensor> {
        self.config
            .check_positions(positions, offset, hidden.dim(1)?)?;
        ensure!(
            cache.layers.len() == self.trunk.len(),
            "a cache for {} layers cannot serve a stage of {}",
            cache.layers.len(),
            self.trunk.len()
        );
        let held = &self.spec.layers;
        ensure!(
            held.start <= layers.start && layers.start <= layers.end && layers.end <= held.end,
            "layers {layers:?} are not among the stage's {held:?}"
        );
        let run = layers.start - held.start..layers.end - held.start;
        match &self.trunk {
            Trunk::Candle(blocks) => {
                let width = self.config.width_entering(layers.start);
                let size = self.config.hidden_size;
                ensure!(
                    hidden.dim(2)? == width,
                    "expected rows of {width} values, got {}",
                    hidden.dim(2)?
                );
                // Only `gemma4` carries per-layer inputs beside the hidden states.
                let wide = self.config.gemma.is_some() && width != size;
                let mut h = self.hidden_of(hidden)?;
                Self::check_whole_tail(&self.config, &layers)?;
                // A looped trunk runs every one of its layers, whose numbers are not
                // the ones of the stage.
                let (first, run) = if self.config.visits.is_some() {
                    ensure!(
                        layers == self.spec.layers,
                        "a sensenova_loop stage runs every layer, not {layers:?}"
                    );
                    (0, 0..blocks.len())
                } else {
                    (held.start, run)
                };
                let visits = self.config.visits.as_ref();
                for at in run {
                    let layer = first + at;
                    let block = visits.map(|v| v.block_of(layer));
                    // A visit to the mHC range starts from two copies of the hidden state.
                    if visits.is_some_and(|v| block == Some(v.mhc.start)) {
                        h = Tensor::cat(&[&h, &h], D::Minus1)?;
                    }
                    let per_layer = match (&self.config.gemma, wide) {
                        (Some(g), true) => Some(ple::input_of(hidden, size, g.ple_dim, layer)?),
                        _ => None,
                    };
                    // The layer whose keys this one reads has run in this call: it is before it.
                    let (before, rest) = cache.layers.split_at_mut(at);
                    let shared = match self.config.kv_source(layer) {
                        Some(source) => match &before[source - first] {
                            Some(LayerState::Attention(kv)) => Some(kv),
                            _ => bail!(
                                "layer {layer} shares the keys of layer {source}, which has none cached"
                            ),
                        },
                        None => None,
                    };
                    let inputs = LayerInputs { per_layer, shared };
                    h = blocks[at].forward(
                        &h,
                        offset,
                        positions,
                        &mut rest[0],
                        inputs,
                        &self.experts,
                        experts,
                    )?;
                    // ...and leaves it as their mean.
                    if visits.is_some_and(|v| block.map(|b| b + 1) == Some(v.mhc.end)) {
                        h = mean_of_streams(&h, SENSENOVA_STREAMS)?;
                    }
                }
                if wide {
                    ple::with_hidden(hidden, &h)
                } else {
                    Ok(h)
                }
            }
            Trunk::Ggml(trunk) => {
                // A ggml cache is created under demand so that a failed allocation is an
                // error, never a hidden switch to the CPU.
                let cache = cache.ggml_cache()?;
                let _ = experts;
                // The trunk's output is on the host; the ends of the stage are on its device.
                trunk
                    .forward_at(hidden, offset, positions, cache, layers)?
                    .to_device(&self.device)
                    .map_err(Into::into)
            }
            Trunk::Inkling(model) => {
                ensure!(
                    layers == self.spec.layers,
                    "an inkling2_loop stage runs every layer, not {layers:?}"
                );
                ensure!(positions.is_plain(offset), NO_MEDIA_POSITIONS);
                let _ = experts;
                model.forward(hidden, offset, cache)
            }
        }
    }

    /// Runs the blocks once on dummy input, with a cache that is then thrown
    /// away. The first pass after loading is many times slower than the next
    /// ones (the weights are still being brought into memory), so a node does
    /// it before taking requests rather than on someone's first question.
    /// Experts held elsewhere are not asked for: they answer zeros here.
    /// `cancel` is checked between the two passes: a load stopped while warming
    /// up does not keep running one more long prefill.
    pub fn warm_up(&self, cancel: Option<&AtomicBool>) -> Result<()> {
        computing_on(&self.device, || self.warm_up_alone(cancel))
    }

    fn warm_up_alone(&self, cancel: Option<&AtomicBool>) -> Result<()> {
        self.warm_up_passes(cancel, |_| {})
    }

    /// The passes of `warm_up`; `after_pass` sees how many rows each one ran.
    fn warm_up_passes(
        &self,
        cancel: Option<&AtomicBool>,
        mut after_pass: impl FnMut(usize),
    ) -> Result<()> {
        let mut cache = self.new_cache();
        // Both ways of computing attention: one position at a time, and a
        // single masked matmul for a long prefill.
        for rows in [1, ROWWISE_MAX + 1] {
            ensure_not_cancelled(cancel)?;
            let hidden = Tensor::zeros(
                (1, rows, self.config.width_entering(self.spec.layers.start)),
                DType::F32,
                &self.device,
            )?;
            self.forward(&hidden, 0, &mut cache, &ZerosForMissing)?;
            after_pass(rows);
        }
        Ok(())
    }

    /// How long the blocks take on one position, the best of `runs` (after
    /// `warm_up`), with a cache that is thrown away. Experts held elsewhere answer
    /// zeros: this times the stage itself.
    pub fn time_one_position(&self, runs: usize) -> Result<std::time::Duration> {
        computing_on(&self.device, || self.time_one_position_alone(runs))
    }

    fn time_one_position_alone(&self, runs: usize) -> Result<std::time::Duration> {
        let hidden = Tensor::zeros(
            (1, 1, self.config.width_entering(self.spec.layers.start)),
            DType::F32,
            &self.device,
        )?;
        let mut best = std::time::Duration::MAX;
        for _ in 0..runs.max(1) {
            let mut cache = self.new_cache();
            let started = std::time::Instant::now();
            // Reading the result back waits for a GPU to finish.
            self.forward(&hidden, 0, &mut cache, &ZerosForMissing)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            best = best.min(started.elapsed());
        }
        Ok(best)
    }

    /// Hidden states (1, tokens, hidden) → logits (1, tokens, vocabulary); in a
    /// draft cut to a [`DraftVocab`], a column per id of it, in its order.
    pub fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let Some((_, head)) = &self.head else {
            bail!("this stage has no LM head")
        };
        let logits = head.logits(&self.normed_hidden(hidden)?)?;
        if let Some(finish) = &self.finish {
            return finish.apply(&logits);
        }
        let logits = match self.config.logit_scale {
            Some(scale) => (logits * f64::from(scale))?,
            None => logits,
        };
        let gemma = self.config.gemma.as_ref().map(|g| g.logit_softcap);
        match self.config.logit_softcap.or(gemma) {
            Some(cap) if cap > 0.0 => {
                let cap = f64::from(cap);
                Ok(((logits / cap)?.tanh()? * cap)?)
            }
            _ => Ok(logits),
        }
    }

    /// The hidden states of what a stage gives (the wide stream of a model with
    /// per-layer embeddings carries more).
    fn hidden_of(&self, stream: &Tensor) -> Result<Tensor> {
        if self.config.stream_width() == self.config.hidden_size {
            Ok(stream.clone())
        } else {
            ple::hidden_of(stream, self.config.hidden_size)
        }
    }

    /// Hidden states (1, tokens, hidden) → the token predicted after each position.
    pub fn predict(&self, hidden: &Tensor) -> Result<Vec<u32>> {
        let Some((_, head)) = &self.head else {
            bail!("this stage has no LM head")
        };
        if let Some(finish) = &self.finish {
            let z = finish.apply(&head.logits(&self.normed_hidden(hidden)?)?)?;
            return argmax_tokens(&z);
        }
        // The soft cap of `logits` is monotonic: it does not move the argmax.
        head.predict(&self.normed_hidden(hidden)?)
    }

    /// What the head reads of `stream` (1, n, residual width): the streams collapsed
    /// and the final norm applied, (1, n, hidden).
    pub(crate) fn normed_hidden(&self, stream: &Tensor) -> Result<Tensor> {
        let Some((norm, _)) = &self.head else {
            bail!("this stage has no LM head")
        };
        norm.forward(&self.hidden_of(stream)?)
    }

    /// The LM head without the final norm, for a layer with a norm of its own
    /// (the MTP's).
    pub(crate) fn lm_head(&self) -> Option<&LmHead> {
        self.head.as_ref().map(|(_, head)| head)
    }

    /// This stage as a draft that proposes only the tokens of `vocab`: its LM
    /// head cut down to their rows (the whole one is freed). Its predictions
    /// are still token ids; reading tokens (the embedding) does not change.
    pub fn with_draft_vocab(mut self, vocab: &DraftVocab) -> Result<Self> {
        let Some((_, head)) = &mut self.head else {
            bail!("this stage has no LM head")
        };
        *head = computing_on(&self.device, || head.cut_to(vocab))?;
        Ok(self)
    }

    /// The vocabulary its head is cut to, if it is a draft's.
    pub fn draft_vocab(&self) -> Option<&DraftVocab> {
        self.lm_head().and_then(LmHead::vocab)
    }
}

/// Logits (1, tokens, vocabulary) → the argmax token of each position.
pub(crate) fn argmax_tokens(logits: &Tensor) -> Result<Vec<u32>> {
    Ok(logits.argmax(D::Minus1)?.squeeze(0)?.to_vec1()?)
}

/// For warming up only: the experts a stage does not hold answer zeros.
struct ZerosForMissing;

impl ExpertCompute for ZerosForMissing {
    fn compute(&self, _layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
        work.iter()
            .map(|(_, rows)| Ok(rows.zeros_like()?))
            .collect()
    }
}

/// Calls of at most this many positions compute attention one position at a
/// time; see `attention::attend`. Verification batches are far smaller. The
/// MoE router follows the same rule (see `moe::Router::logits`).
pub const ROWWISE_MAX: usize = 16;

/// A whole model in one process, used as the local draft model and as the
/// reference the distributed pipeline must match. It runs one conversation,
/// in the stage's own cache.
impl GreedyLm for Stage {
    async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
        let mut cache = std::mem::replace(&mut self.lm_cache, KvCache::new(0));
        let mut seen = std::mem::take(&mut self.lm_tokens);
        let device = self.device.clone();
        let result = computing_on(&device, || {
            self.run_in_chunks(tokens, offset, &mut cache, &mut seen)
        });
        self.lm_cache = cache;
        self.lm_tokens = seen;
        result
    }

    fn keep_from(&mut self, position: usize) {
        self.lm_cache.keep_from(position);
    }
}

impl Stage {
    /// Keeps `tokens`, which start at position `offset`, in `seen` (the tokens
    /// of the conversation so far) when the model's embedding needs them (a PLE).
    /// A call may repeat positions already seen, never skip ahead of them.
    pub fn remember(&self, seen: &mut Vec<u32>, tokens: &[u32], offset: usize) -> Result<()> {
        if self.ngram.is_none() {
            return Ok(());
        }
        ensure!(
            offset <= seen.len(),
            "tokens before position {offset} are unknown to the PLE"
        );
        seen.truncate(offset);
        seen.extend_from_slice(tokens);
        Ok(())
    }

    /// The embedding of `chunk`, which starts at position `from` of the
    /// conversation `seen` (as [`Stage::remember`] left it).
    pub fn embed_chunk(&self, seen: &[u32], from: usize, chunk: &[u32]) -> Result<Tensor> {
        if self.ngram.is_none() {
            return self.embed(chunk);
        }
        self.embed_in(seen, from..from + chunk.len())
    }

    /// A whole model's call, in chunks of [`CHUNK`] positions: the
    /// predictions of the last chunk, as [`GreedyLm::argmax`] gives them.
    /// `seen` are the tokens of the conversation up to `offset` (a model with
    /// a PLE needs them to embed): the call's tokens replace what follows.
    /// A cache told how far it may go back ([`GreedyLm::keep_from`]) keeps the
    /// marks of earlier calls.
    fn run_in_chunks(
        &self,
        tokens: &[u32],
        offset: usize,
        cache: &mut KvCache,
        seen: &mut Vec<u32>,
    ) -> Result<Vec<u32>> {
        self.remember(seen, tokens, offset)?;
        let older = cache.hold_marks(offset)?;
        let mut h = None;
        for (i, chunk) in tokens.chunks(CHUNK).enumerate() {
            let at = offset + i * CHUNK;
            let embedded = self.embed_chunk(seen, at, chunk)?;
            h = Some(self.forward(&embedded, at, cache, &NoExperts)?);
        }
        let Some(h) = h else {
            bail!("nothing to compute")
        };
        let predicted = self.predict(&h)?;
        cache.join_marks(older)?;
        Ok(predicted)
    }
}

/// One conversation of a whole model loaded once: many of them share the
/// stage, each keeps its own cache. The client's draft model runs one per
/// conversation.
pub struct SharedLm {
    stage: Arc<Stage>,
    cache: KvCache,
    /// The conversation's tokens, for a model with a PLE.
    seen: Vec<u32>,
}

impl SharedLm {
    pub fn new(stage: Arc<Stage>) -> Self {
        let cache = stage.new_cache();
        Self {
            stage,
            cache,
            seen: Vec::new(),
        }
    }

    /// Bytes this conversation's cache takes.
    pub fn cache_bytes(&self) -> u64 {
        self.cache.bytes()
    }
}

impl GreedyLm for SharedLm {
    async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
        let stage = &self.stage;
        computing_on(stage.device(), || {
            stage.run_in_chunks(tokens, offset, &mut self.cache, &mut self.seen)
        })
    }

    fn keep_from(&mut self, position: usize) {
        self.cache.keep_from(position);
    }
}

#[cfg(test)]
mod tests {
    //! The ones that load a real model are ignored by default:
    //! `cargo test -p iamule-model --release -- --ignored`
    //! The model path comes from IAMULE_TEST_MODEL (default: the 0.6B draft).

    use std::collections::HashMap;
    use std::path::PathBuf;

    use super::*;
    use crate::generate::{CHUNK, generate, generate_speculative};
    use crate::moe::NoExperts;
    use crate::positions::PositionMap;
    use crate::source::GgufFile;
    use crate::testing::{
        TINY_HIDDEN, TINY_VOCAB, TempFile, bits, relative_gap, rows, tiny_dense_gguf_of,
        tiny_llama_gguf_of,
    };
    use crate::vocab::DraftVocab;

    #[test]
    fn a_loop_model_loads_its_ends_or_its_whole_trunk() {
        let spec = |layers: Range<usize>, ends: bool, experts: Range<u32>| StageSpec {
            layers,
            embed: ends,
            head: ends,
            experts,
        };
        assert!(loop_spec_is_loadable(&spec(0..0, true, 0..0), 24, 128));
        assert!(loop_spec_is_loadable(&spec(0..24, false, 0..128), 24, 128));
        assert!(loop_spec_is_loadable(&spec(0..24, true, 0..128), 24, 128));
        assert!(!loop_spec_is_loadable(&spec(0..12, false, 0..128), 24, 128));
        assert!(!loop_spec_is_loadable(&spec(6..24, false, 0..128), 24, 128));
        assert!(!loop_spec_is_loadable(&spec(0..24, false, 0..64), 24, 128));
    }

    fn model_path() -> PathBuf {
        std::env::var_os("IAMULE_TEST_MODEL").map_or_else(
            || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-0.6B-Q8_0.gguf"),
            PathBuf::from,
        )
    }

    fn load(path: &Path, spec: StageSpec) -> Stage {
        Stage::load(&mut GgufFile::open(path).unwrap(), spec, &Device::Cpu).unwrap()
    }

    fn block_on<F: Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(f)
    }

    /// Two conversations computed on the GPU at once, each on a thread of its own
    /// (a node's layers and its coordinator's draft, say), give the tokens each
    /// gives alone.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU and the 0.6B draft in IAMULE_TEST_MODEL"]
    fn two_threads_on_the_gpu_answer_as_one_does() {
        let gpu = crate::testing::gpu();
        let path = model_path();
        let config = ModelConfig::read(&path).unwrap();
        let mut file = GgufFile::open(&path).unwrap();
        let stage = Arc::new(Stage::load(&mut file, StageSpec::full(&config), &gpu).unwrap());
        let greedy = |prompt: &[u32]| {
            let mut lm = SharedLm::new(stage.clone());
            let mut said = Vec::new();
            let mut next = *block_on(lm.argmax(prompt, 0)).unwrap().last().unwrap();
            for at in prompt.len()..prompt.len() + 48 {
                said.push(next);
                next = block_on(lm.argmax(&[next], at)).unwrap()[0];
            }
            said
        };
        let other: Vec<u32> = PROMPT.iter().rev().copied().collect();
        let (one, two) = (greedy(PROMPT), greedy(&other));
        for round in 0..5 {
            let (a, b) = std::thread::scope(|s| {
                let a = s.spawn(|| greedy(PROMPT));
                let b = s.spawn(|| greedy(&other));
                (a.join().unwrap(), b.join().unwrap())
            });
            assert_eq!((&a, &b), (&one, &two), "round {round}");
        }
    }

    /// The ggml trunk (Vulkan or CUDA, by the library in `IAMULE_GGML_DIR`) says what candle
    /// says: 48 greedy tokens of the same prompt. Run it alone: candle is the reference only
    /// while this process has not loaded ggml.
    #[test]
    #[ignore = "needs the ggml DLLs (IAMULE_GGML_DIR) and a dense Qwen3 GGUF (IAMULE_TEST_MODEL)"]
    fn the_ggml_trunk_gives_the_text_of_candle() {
        assert!(
            crate::ggml::get().is_none(),
            "ggml is already loaded in this process: run this test alone"
        );
        let path = model_path();
        let config = ModelConfig::read(&path).unwrap();
        let spec = || StageSpec::full(&config);
        let say = |stage: Stage| {
            let mut lm = SharedLm::new(Arc::new(stage));
            block_on(generate(&mut lm, PROMPT, 48, &[])).unwrap().0
        };
        let candle = say(load(&path, spec()));
        crate::ggml::test_gpu();
        let ggml = say(load(&path, spec()));
        assert_eq!(candle, ggml);
    }

    /// A dense Qwen3.5 GGUF on the ggml trunk starts like candle: 32 greedy tokens of the
    /// same prompt. Run it alone, with `IAMULE_ENGINE=ggml`.
    #[test]
    #[ignore = "needs IAMULE_ENGINE=ggml, the ggml DLLs (IAMULE_GGML_DIR) and a dense Qwen3.5 GGUF (IAMULE_TEST_MODEL)"]
    fn the_ggml_trunk_starts_like_candle_on_qwen35() {
        assert!(
            crate::ggml::get().is_none(),
            "ggml is already loaded in this process: run this test alone"
        );
        let path = model_path();
        let config = ModelConfig::read(&path).unwrap();
        assert!(config.fits_ggml_hybrid() && config.ggml_admits());
        let say = |stage: Stage| {
            let mut lm = SharedLm::new(Arc::new(stage));
            block_on(generate(&mut lm, PROMPT, 32, &[])).unwrap().0
        };
        let candle = say(load(&path, StageSpec::full(&config)));
        crate::ggml::test_gpu();
        let stage = load(&path, StageSpec::full(&config));
        assert!(stage.cache_is_whole(), "the stage did not take ggml");
        assert_eq!(candle, say(stage));
        // Looking proposals up goes back inside the last call: the same text.
        let mut stage = load(&path, StageSpec::full(&config));
        let prompt = [PROMPT, &candle, PROMPT].concat();
        let want = block_on(generate(&mut stage, &prompt, 48, &[])).unwrap().0;
        let (got, looked) = block_on(crate::generate::generate_lookup(
            &mut stage,
            &prompt,
            48,
            crate::lookup::LOOKUP_MAX,
            &[],
        ))
        .unwrap();
        assert!(looked.looked_up > 0, "{looked:?}");
        assert_eq!(got, want);
    }

    /// With ggml loaded, a stage loaded as usual runs its trunk on ggml's device and one
    /// loaded `in_ram` in candle on the CPU (an automatic node's layers past the GPU's
    /// room, #182); both on candle's CPU device, and with the same text.
    #[test]
    #[ignore = "needs the ggml DLLs (IAMULE_GGML_DIR) and a dense Qwen3 GGUF (IAMULE_TEST_MODEL)"]
    fn a_stage_in_ram_stays_off_the_ggml_device() {
        let path = model_path();
        let config = ModelConfig::read(&path).unwrap();
        let gpu = crate::ggml::test_gpu();
        let on_gpu = load(&path, StageSpec::full(&config));
        let in_ram = Stage::load_in_ram(
            &mut GgufFile::open(&path).unwrap(),
            StageSpec::full(&config),
            None,
        )
        .unwrap();
        assert!(on_gpu.on_gpu(), "{}", gpu.name());
        assert!(!in_ram.on_gpu());
        assert!(on_gpu.device().is_cpu() && in_ram.device().is_cpu());
        let say = |stage: Stage| {
            let mut lm = SharedLm::new(Arc::new(stage));
            block_on(generate(&mut lm, PROMPT, 16, &[])).unwrap().0
        };
        assert_eq!(say(on_gpu), say(in_ram));
    }

    /// The trunk's weights sit in ggml's own buffers, not in candle's, yet `gpu_memory`
    /// (what `memory::Gpu` meters a node with) reads the whole device, so a ggml stage
    /// still counts against the node's GPU budget. Only the trunk is loaded (no embedding,
    /// head or experts), so every byte taken is ggml's.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA package in IAMULE_GGML_DIR and a dense Qwen3 GGUF (IAMULE_TEST_MODEL)"]
    fn the_gpu_meter_counts_the_vram_of_the_ggml_trunk() {
        let path = model_path();
        let config = ModelConfig::read(&path).unwrap();
        let device = Device::new_cuda(0).unwrap();
        let gpu = crate::ggml::test_gpu();
        assert_eq!(
            gpu.kind(),
            crate::ggml::Kind::Cuda,
            "needs the CUDA package"
        );
        let free = || crate::gpu_memory(&device).unwrap().unwrap().0;
        let before = free();
        let spec = StageSpec {
            embed: false,
            head: false,
            ..StageSpec::full(&config)
        };
        let stage = Stage::load(&mut GgufFile::open(&path).unwrap(), spec, &device).unwrap();
        let taken = before.saturating_sub(free());
        println!("the ggml trunk took {} MiB of the GPU", taken >> 20);
        assert!(
            taken > 1 << 30,
            "the meter saw only {} MiB for a trunk of weights",
            taken >> 20
        );
        drop(stage);
    }

    /// Arbitrary token ids; the tests compare two ways of computing the same thing.
    const PROMPT: &[u32] = &[
        785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856, 374,
    ];

    /// The median of `runs` timings of `f`, which gets the run's number.
    fn median_time(runs: usize, mut f: impl FnMut(usize)) -> std::time::Duration {
        let mut times: Vec<_> = (0..runs)
            .map(|i| {
                let started = std::time::Instant::now();
                f(i);
                started.elapsed()
            })
            .collect();
        times.sort();
        times[runs / 2]
    }

    /// Milliseconds the head `weights` (tokens × hidden) takes on one position
    /// with its argmax, whole and cut to its first 40,000 rows: the median of
    /// 40 runs each, after a first call that packs the weights.
    fn head_ms(weights: QTensor) -> (f64, f64) {
        let (_, width) = weights.shape().dims2().unwrap();
        let whole = LmHead::new(weights).unwrap();
        let vocab = DraftVocab::new((0..40_000).collect()).unwrap();
        let cut = whole.cut_to(&vocab).unwrap();
        let x = crate::testing::rows(1, width, 1).unsqueeze(0).unwrap();
        let ms = |head: &LmHead| {
            head.predict(&x).unwrap();
            let time = median_time(40, |_| {
                head.predict(&x).unwrap();
            });
            time.as_secs_f64() * 1e3
        };
        (ms(&whole), ms(&cut))
    }

    /// How much of a draft token of the 0.6B is its LM head on the CPU, and
    /// how much cutting the head to 40,000 rows saves: the numbers that decide
    /// whether a draft vocabulary is worth it (plan 2026-11-21, Task 1).
    #[test]
    #[ignore = "measures; needs the 0.6B draft in IAMULE_TEST_MODEL"]
    fn how_much_of_a_draft_token_is_its_head() {
        let path = model_path();
        let config = ModelConfig::read(&path).unwrap();
        let mut lm = SharedLm::new(Arc::new(load(&path, StageSpec::full(&config))));
        let prompt: Vec<u32> = (0..64).map(|i| PROMPT[i % PROMPT.len()]).collect();
        block_on(lm.argmax(&prompt, 0)).unwrap();
        let step = median_time(40, |i| {
            block_on(lm.argmax(&[PROMPT[i % PROMPT.len()]], prompt.len() + i)).unwrap();
        });
        let step = step.as_secs_f64() * 1e3;
        // The 0.6B ties its head to the token table, as `Stage::load` reads it.
        let mut file = GgufFile::open(&path).unwrap();
        let weights = match file.tensor("output.weight") {
            Ok(w) => w,
            Err(_) => file.tensor("token_embd.weight").unwrap(),
        };
        let (whole, cut) = head_ms(weights);
        eprintln!(
            "0.6B on the CPU: a draft token {step:.2} ms; its head {whole:.2} ms whole, \
             {cut:.2} ms cut to 40,000 rows: {:.1} % of a draft token saved",
            (whole - cut) / step * 100.0
        );
    }

    /// How long a head as big as GLM-4.7-Flash's takes on the CPU, whole and
    /// cut to 40,000 rows: its MTP runs it twice before each call (plan
    /// 2026-11-21, Task 1). GLM is not on this PC: random weights of the same
    /// shape and type.
    #[test]
    #[ignore = "measures; ~2 GB of memory"]
    fn how_long_a_head_as_big_as_glms_takes() {
        // `output.weight` of GLM-4.7-Flash: 154,880 tokens × 2,048, in Q6_K.
        let values = crate::testing::rows(154_880, 2048, 2);
        let weights = QTensor::quantize(&values, GgmlDType::Q6K).unwrap();
        drop(values);
        assert_eq!(weights.storage_size_in_bytes(), 260_198_400);
        let (whole, cut) = head_ms(weights);
        eprintln!(
            "A head as big as GLM's on the CPU: {whole:.2} ms whole, {cut:.2} ms cut to \
             40,000 rows: {:.2} ms saved per call of the MTP (2 proposals)",
            2.0 * (whole - cut)
        );
    }

    /// The token table stays in main memory: the rows a stage on a GPU gets (the
    /// CPU here, without one) have the bits of the table's own.
    #[test]
    fn rows_of_a_table_in_main_memory_reach_the_device_to_the_bit() {
        let table = QTensor::quantize(&rows(64, 512, 3), GgmlDType::Q4K).unwrap();
        let whole = table.dequantize(&Device::Cpu).unwrap();
        let device = Device::cuda_if_available(0).unwrap();
        let tokens = [5, 0, 63, 5];
        let read = TokenTable::new(table, 512)
            .unwrap()
            .rows(&tokens, &device)
            .unwrap();
        assert!(read.device().same_device(&device));
        let read = read.to_device(&Device::Cpu).unwrap();
        for (at, &token) in tokens.iter().enumerate() {
            let row = |t: &Tensor, i| t.get(i).unwrap().to_vec1::<f32>().unwrap();
            let got = row(&read.squeeze(0).unwrap(), at);
            let want = row(&whole, token as usize);
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    /// A Q6_K `Linear` of a shape candle would repack (n a multiple of 16, k of
    /// 256) gives each row the same bits alone and in a batch of up to
    /// `ROWWISE_MAX` rows. It goes through `QMatMul` and candle's
    /// `repack_x86::select`, whose 16 must match `ROWWISE_MAX`.
    #[test]
    fn a_q6k_linear_gives_a_row_the_same_bits_alone_or_in_a_batch() {
        let weights = QTensor::quantize(&rows(64, 512, 3), GgmlDType::Q6K).unwrap();
        let linear = Linear::new(weights).unwrap();
        let x = rows(ROWWISE_MAX, 512, 5);
        let run = |t: &Tensor| bits(&linear.forward(&t.unsqueeze(0).unwrap()).unwrap());
        let width = 64;
        let alone: Vec<Vec<u32>> = (0..ROWWISE_MAX)
            .map(|r| run(&x.narrow(0, r, 1).unwrap()))
            .collect();
        for n in [2, 5, ROWWISE_MAX] {
            let batch = run(&x.narrow(0, 0, n).unwrap());
            for (r, want) in alone.iter().enumerate().take(n) {
                assert_eq!(
                    &batch[r * width..(r + 1) * width],
                    &want[..],
                    "row {r} of {n}"
                );
            }
        }
    }

    /// Every other token of the tiny vocabulary: 16 ids.
    fn even_ids() -> DraftVocab {
        DraftVocab::new((0..TINY_VOCAB as u32).step_by(2).collect()).unwrap()
    }

    /// The tiny dense model's file, the model whole, and with its head cut to `vocab`.
    fn tiny_whole_and_cut(tag: &str, vocab: &DraftVocab) -> (TempFile, Stage, Stage) {
        let file = TempFile::new(tag, &tiny_dense_gguf_of(2));
        let config = ModelConfig::read(&file.0).unwrap();
        let whole = load(&file.0, StageSpec::full(&config));
        let cut = load(&file.0, StageSpec::full(&config))
            .with_draft_vocab(vocab)
            .unwrap();
        (file, whole, cut)
    }

    /// Cutting the head copies the quantized rows as they are: the scores of
    /// the ids it holds are the whole head's, both for a batch and a lone row
    /// (on the CPU, Q6_K with up to 16 rows shares one routine).
    #[test]
    fn a_cut_head_scores_its_ids_as_the_whole_head_does() {
        let vocab = even_ids();
        let (_file, whole, cut) = tiny_whole_and_cut("cut-scores", &vocab);
        let h = rows(5, TINY_HIDDEN, 3).unsqueeze(0).unwrap();
        let ids = Tensor::new(vocab.ids(), &Device::Cpu).unwrap();
        let want = whole.logits(&h).unwrap().index_select(&ids, 2).unwrap();
        assert_eq!(bits(&cut.logits(&h).unwrap()), bits(&want));
        let one = h.narrow(1, 0, 1).unwrap();
        let want = whole.logits(&one).unwrap().index_select(&ids, 2).unwrap();
        assert_eq!(bits(&cut.logits(&one).unwrap()), bits(&want));
    }

    /// The cut head's argmax of its own rows, translated back to token ids.
    #[test]
    fn a_cut_head_predicts_the_best_of_its_ids() {
        let vocab = even_ids();
        let (_file, whole, cut) = tiny_whole_and_cut("cut-predict", &vocab);
        let h = rows(5, TINY_HIDDEN, 3).unsqueeze(0).unwrap();
        let ids = Tensor::new(vocab.ids(), &Device::Cpu).unwrap();
        let want = whole.logits(&h).unwrap().index_select(&ids, 2).unwrap();
        let want: Vec<u32> = argmax_tokens(&want)
            .unwrap()
            .into_iter()
            .map(|i| vocab.ids()[i as usize])
            .collect();
        let got = cut.predict(&h).unwrap();
        assert_eq!(got, want);
        assert!(got.iter().all(|&t| vocab.contains(t)));
    }

    /// Reading tokens outside the vocabulary still works; proposing one never
    /// happens (the prompt has 3 and 31, both odd, so outside `even_ids`).
    #[test]
    fn a_cut_draft_never_proposes_a_token_outside_its_vocabulary_but_reads_any() {
        let vocab = even_ids();
        let (_file, _whole, mut cut) = tiny_whole_and_cut("cut-generate", &vocab);
        let (tokens, _) = block_on(generate(&mut cut, &[1, 3, 31], 24, &[])).unwrap();
        assert_eq!(tokens.len(), 24);
        assert!(tokens.iter().all(|&t| vocab.contains(t)));
    }

    /// The big model checks every draft token, so cutting the draft's head
    /// changes how it proposes, never what the conversation is written.
    #[test]
    fn speculative_with_a_cut_draft_writes_what_plain_generation_writes() {
        let vocab = even_ids();
        let (_file, mut whole, mut cut) = tiny_whole_and_cut("cut-spec", &vocab);
        let (plain, _) = block_on(generate(&mut whole, &[1, 2, 3], 40, &[])).unwrap();
        let (spec, stats) = block_on(generate_speculative(
            &mut whole,
            &mut cut,
            &[1, 2, 3],
            40,
            3,
            &[],
        ))
        .unwrap();
        assert_eq!(spec, plain);
        assert!(stats.drafted > 0);
    }

    /// A draft with linear blocks goes back over several calls once told how far, and
    /// gives what never computing what it drops gives.
    #[test]
    fn a_hybrid_draft_goes_back_over_several_calls() {
        goes_back_over_several_calls("hybrid-rewind", tiny_full);
    }

    /// The same for a conversation of a shared stage, which the client drafts with.
    #[test]
    fn a_shared_hybrid_draft_goes_back_over_several_calls() {
        goes_back_over_several_calls("hybrid-rewind-shared", |file| {
            SharedLm::new(Arc::new(tiny_full(file)))
        });
    }

    fn goes_back_over_several_calls<L: GreedyLm>(name: &str, load: impl Fn(&TempFile) -> L) {
        let file = TempFile::new(name, &crate::testing::tiny_qwen35_dense_gguf());
        let tokens: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % 32).collect();
        // A prompt of 10, then one token per call up to `end`.
        let drafted = |lm: &mut L, end: usize| {
            block_on(lm.argmax(&tokens[..10], 0)).unwrap();
            for at in 10..end {
                block_on(lm.argmax(&tokens[at..=at], at)).unwrap();
            }
        };
        let mut plain = load(&file);
        drafted(&mut plain, 18);
        let err = block_on(plain.argmax(&tokens[12..13], 12))
            .unwrap_err()
            .to_string();
        assert!(err.contains(crate::kv::BEYOND_LAST_CALL), "{err}");

        let mut draft = load(&file);
        draft.keep_from(10);
        // Far enough for the window to slide past the first of them.
        drafted(&mut draft, 30);
        for back in [28, 21, 15] {
            let mut fresh = load(&file);
            let want = block_on(fresh.argmax(&tokens[..=back], 0)).unwrap();
            let got = block_on(draft.argmax(&tokens[back..=back], back)).unwrap();
            assert_eq!(got.last(), want.last(), "back to {back}");
        }
    }

    /// The same with a draft that the target often rejects: speculative generation writes
    /// plain generation's text.
    #[test]
    fn speculative_with_a_hybrid_draft_writes_what_plain_generation_writes() {
        let file = TempFile::new("hybrid-target", &crate::testing::tiny_qwen35_dense_gguf());
        let other = TempFile::new("hybrid-draft", &crate::testing::tiny_qwen35_wide_gguf());
        let mut target = tiny_full(&file);
        let (plain, _) = block_on(generate(&mut target, &[1, 2, 3], 40, &[])).unwrap();
        for k in [2, 4, 8] {
            let (mut target, mut draft) = (tiny_full(&file), tiny_full(&other));
            let (spec, stats) = block_on(generate_speculative(
                &mut target,
                &mut draft,
                &[1, 2, 3],
                40,
                k,
                &[],
            ))
            .unwrap();
            assert_eq!(spec, plain, "k = {k}");
            assert!(stats.accepted < stats.drafted, "k = {k}: nothing rejected");
        }
    }

    fn tiny_full(file: &TempFile) -> Stage {
        let config = ModelConfig::read(&file.0).unwrap();
        Stage::load(
            &mut GgufFile::open(&file.0).unwrap(),
            StageSpec::full(&config),
            &Device::Cpu,
        )
        .unwrap()
    }

    /// A cut stage cannot be cut twice, nor reused to load another stage.
    #[test]
    fn a_cut_stage_is_neither_cut_again_nor_reused() {
        let vocab = even_ids();
        let (file, _whole, cut) = tiny_whole_and_cut("cut-reuse", &vocab);
        let config = ModelConfig::read(&file.0).unwrap();
        let err = Stage::load_reusing(
            &mut GgufFile::open(&file.0).unwrap(),
            StageSpec::full(&config),
            &Device::Cpu,
            Some(&cut),
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("cannot be reused"), "{err}");
        let err = load(&file.0, StageSpec::full(&config))
            .with_draft_vocab(&vocab)
            .unwrap()
            .with_draft_vocab(&even_ids())
            .err()
            .unwrap();
        assert!(err.to_string().contains("cut already"), "{err}");
    }

    /// An id past the head's rows cannot be part of a cut vocabulary.
    #[test]
    fn a_vocabulary_past_the_head_cannot_cut_it() {
        let vocab = DraftVocab::new((24..40).collect()).unwrap();
        let file = TempFile::new("cut-past", &tiny_dense_gguf_of(2));
        let config = ModelConfig::read(&file.0).unwrap();
        let err = load(&file.0, StageSpec::full(&config))
            .with_draft_vocab(&vocab)
            .err()
            .unwrap();
        assert!(err.to_string().contains("past the head"), "{err}");
    }

    fn metadata(arch: &str, experts: Option<(u32, u32)>) -> HashMap<String, gguf_file::Value> {
        use gguf_file::Value;
        let mut m = HashMap::new();
        m.insert("general.architecture".into(), Value::String(arch.into()));
        let mut put = |key: &str, v: Value| {
            m.insert(format!("{arch}.{key}"), v);
        };
        put("block_count", Value::U32(48));
        put("embedding_length", Value::U32(2048));
        put("attention.head_count", Value::U32(32));
        put("attention.head_count_kv", Value::U32(4));
        put("attention.key_length", Value::U32(128));
        put("attention.layer_norm_rms_epsilon", Value::F32(1e-6));
        put("rope.freq_base", Value::F32(1e6));
        put("context_length", Value::U32(4096));
        if let Some((n, used)) = experts {
            put("expert_count", Value::U32(n));
            put("expert_used_count", Value::U32(used));
        }
        if arch == "flint" {
            put("expert_gating_func", Value::U32(2));
            put("expert_weights_norm", Value::Bool(true));
            put("expert_weights_scale", Value::F32(1.0));
            put("expert_shared_count", Value::U32(1));
        }
        m
    }

    #[test]
    fn the_context_comes_from_the_gguf() {
        let config = ModelConfig::from_metadata(&metadata("qwen3", None)).unwrap();
        assert_eq!(config.max_positions(), 4096);
    }

    #[test]
    fn llama_dense_reads_gqa_without_qk_norm() {
        let config = ModelConfig::from_metadata(&metadata("llama", None)).unwrap();
        assert_eq!(config.max_positions(), 4096);
        // The ggml trunk builds QK norm and NEOX RoPE only.
        assert!(config.is_dense());
        assert!(!config.fits_ggml_trunk());
        assert!(config.rope_pairs);
        assert!(!config.qk_norm);
        assert_eq!(config.rope_dims(), config.head_dim());
    }

    /// A tiny `llama` model loads without QK norm tensors, and rotating
    /// neighbors instead of half-head partners changes what it computes.
    #[test]
    fn a_llama_model_rotates_pairs_of_neighbors() {
        let file = TempFile::new("llama-pairs", &tiny_llama_gguf_of(2));
        let config = ModelConfig::read(&file.0).unwrap();
        assert!(config.rope_pairs && !config.qk_norm);
        let pairs = load(&file.0, StageSpec::full(&config));
        let mut neox = load(&file.0, StageSpec::full(&config));
        let Trunk::Candle(blocks) = &mut neox.trunk else {
            panic!("the tiny model runs on candle")
        };
        for block in blocks {
            let Layer::Plain(block) = block else {
                panic!("llama is a plain model")
            };
            let Attention::Gqa(attn) = &mut block.attn else {
                panic!("llama has grouped-query attention")
            };
            attn.rope_pairs = false;
        }
        let run = |stage: &Stage| {
            let h = stage.embed(&[1, 2, 3, 4]).unwrap();
            let mut cache = stage.new_cache();
            let h = stage.forward(&h, 0, &mut cache, &NoExperts).unwrap();
            bits(&stage.logits(&h).unwrap())
        };
        assert_ne!(run(&pairs), run(&neox));
    }

    #[test]
    fn a_yarn_model_keeps_its_original_context() {
        use gguf_file::Value;
        let mut m = metadata("qwen3", None);
        m.insert(
            "qwen3.rope.scaling.type".into(),
            Value::String("yarn".into()),
        );
        m.insert("qwen3.rope.scaling.factor".into(), Value::F32(4.0));
        m.insert(
            "qwen3.rope.scaling.original_context_length".into(),
            Value::U32(1024),
        );
        let config = ModelConfig::from_metadata(&m).unwrap();
        assert_eq!(config.max_positions(), 1024);
    }

    #[test]
    fn a_model_without_a_context_length_is_refused() {
        let mut m = metadata("qwen3", None);
        m.remove("qwen3.context_length");
        let err = ModelConfig::from_metadata(&m).unwrap_err().to_string();
        assert!(err.contains("context_length"), "{err}");
    }

    #[test]
    fn a_swa_config_reads_window_pattern_and_nope_layers() {
        use gguf_file::Value;
        let mut m = metadata("spark2_5", None);
        *m.get_mut("spark2_5.block_count").unwrap() = Value::U32(4);
        m.insert("spark2_5.attention.sliding_window".into(), Value::U32(513));
        m.insert(
            "spark2_5.attention.sliding_window_pattern".into(),
            Value::Array(vec![
                Value::Bool(true),
                Value::Bool(true),
                Value::Bool(false),
                Value::Bool(false),
            ]),
        );
        m.insert(
            "spark2_5.attention.nope".into(),
            Value::Array(vec![
                Value::Bool(false),
                Value::Bool(false),
                Value::Bool(true),
                Value::Bool(true),
            ]),
        );
        let config = ModelConfig::from_metadata(&m).unwrap();
        assert_eq!(config.sliding_window, Some(513));
        assert_eq!(config.swa, [true, true, false, false]);
        assert_eq!(config.nope, [false, false, true, true]);
        assert!(config.is_sliding(0));
        assert!(!config.is_sliding(2));
        assert!(config.uses_rope(0));
        assert!(!config.uses_rope(2));
        // A model without SWA keeps the full conversation everywhere.
        let plain = ModelConfig::from_metadata(&metadata("qwen3", None)).unwrap();
        assert!(plain.sliding_window.is_none());
        assert!(plain.swa.is_empty());
        assert!(plain.nope.is_empty());
        assert!(!plain.is_sliding(0));
        assert!(plain.uses_rope(0));
    }

    /// NoPE layers skip RoPE: `uses_rope` reads the `attention.nope` pattern so
    /// a block flagged `true` returns `false`, and `GqaAttention::forward` sets
    /// its `rope` flag from it (the wiring is covered in `forward`; a
    /// forward-level test needs a Spark fixture in `testing.rs`, outside this
    /// diff, and is left as a documented pending).
    #[test]
    fn nope_layers_skip_rotary() {
        use gguf_file::Value;
        let mut m = metadata("spark2_5", None);
        *m.get_mut("spark2_5.block_count").unwrap() = Value::U32(4);
        m.insert("spark2_5.attention.sliding_window".into(), Value::U32(513));
        m.insert(
            "spark2_5.attention.sliding_window_pattern".into(),
            Value::Array(vec![
                Value::Bool(true),
                Value::Bool(true),
                Value::Bool(false),
                Value::Bool(false),
            ]),
        );
        m.insert(
            "spark2_5.attention.nope".into(),
            Value::Array(vec![
                Value::Bool(false),
                Value::Bool(true),
                Value::Bool(false),
                Value::Bool(true),
            ]),
        );
        let cfg = ModelConfig::from_metadata(&m).unwrap();
        // RoPE is on for the non-NoPE blocks, off for the NoPE ones, and the
        // pattern is per block, not all-or-nothing.
        assert!(cfg.uses_rope(0));
        assert!(!cfg.uses_rope(1));
        assert!(cfg.uses_rope(2));
        assert!(!cfg.uses_rope(3));
        // A block past the pattern keeps the default of its architecture.
        let cfg_short = {
            let mut m = metadata("spark2_5", None);
            *m.get_mut("spark2_5.block_count").unwrap() = Value::U32(2);
            m.insert("spark2_5.attention.sliding_window".into(), Value::U32(513));
            ModelConfig::from_metadata(&m).unwrap()
        };
        assert!(cfg_short.uses_rope(0));
        assert!(cfg_short.uses_rope(1));
    }

    #[test]
    fn a_swa_pattern_with_the_wrong_length_is_refused() {
        use gguf_file::Value;
        let mut m = metadata("flint", None);
        *m.get_mut("flint.block_count").unwrap() = Value::U32(4);
        m.insert("flint.attention.sliding_window".into(), Value::U32(513));
        m.insert(
            "flint.attention.sliding_window_pattern".into(),
            Value::Array(vec![Value::Bool(true), Value::Bool(false)]),
        );
        let err = ModelConfig::from_metadata(&m).unwrap_err().to_string();
        assert!(
            err.contains("sliding window pattern has 2 entries for 4 blocks"),
            "{err}"
        );
    }

    #[test]
    fn a_flint_config_reads_sigmoid_routing_and_leading_dense() {
        use gguf_file::Value;
        let mut m = metadata("flint", Some((256, 6)));
        *m.get_mut("flint.block_count").unwrap() = Value::U32(49);
        m.insert("flint.leading_dense_block_count".into(), Value::U32(2));
        m.insert("flint.attention.sliding_window".into(), Value::U32(513));
        let full = [0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48];
        m.insert(
            "flint.attention.sliding_window_pattern".into(),
            Value::Array((0..49).map(|i| Value::Bool(!full.contains(&i))).collect()),
        );
        m.insert(
            "flint.attention.nope".into(),
            Value::Array((0..49).map(|i| Value::Bool(full.contains(&i))).collect()),
        );
        let cfg = ModelConfig::from_metadata(&m).unwrap();
        assert_eq!(cfg.num_layers, 49);
        assert_eq!(cfg.expert_count, 256);
        assert_eq!(cfg.expert_used_count, 6);
        assert_eq!(cfg.leading_dense, 2);
        assert_eq!(cfg.shared_experts, 1);
        assert_eq!(cfg.sliding_window, Some(513));
        assert_eq!(cfg.nope.iter().filter(|&&n| n).count(), 14);
        assert_eq!(
            cfg.routing,
            Routing::Sigmoid {
                scale: 1.0,
                normalize: true
            }
        );
    }

    #[test]
    fn swa_cache_stops_growing_after_the_window() {
        use gguf_file::Value;
        let mut m = metadata("spark2_5", None);
        *m.get_mut("spark2_5.block_count").unwrap() = Value::U32(4);
        m.insert("spark2_5.attention.sliding_window".into(), Value::U32(513));
        m.insert(
            "spark2_5.attention.sliding_window_pattern".into(),
            Value::Array(vec![
                Value::Bool(true),
                Value::Bool(false),
                Value::Bool(true),
                Value::Bool(false),
            ]),
        );
        let cfg = ModelConfig::from_metadata(&m).unwrap();
        let per = cfg.layer_cache_bytes_per_position();
        let cap = (513 + crate::kv::MAX_MARKS) as u64;
        // Sliding rings are always `cap`; full-attention blocks grow with the conversation.
        assert_eq!(cfg.cache_bytes(0..4, 100), 2 * per * 100 + 2 * per * cap);
        let big = cap + 1000;
        assert_eq!(
            cfg.cache_bytes(0..4, big as usize),
            2 * per * big + 2 * per * cap
        );
    }

    /// The rows `embed` gives for `tokens`, and the same rows of the table
    /// dequantized whole.
    fn embedded_and_table_rows(path: &Path, tokens: &[u32]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let ends = StageSpec {
            layers: 0..0,
            embed: true,
            head: false,
            experts: 0..0,
        };
        let embedded = load(path, ends).embed(tokens).unwrap();
        let table = GgufFile::open(path)
            .unwrap()
            .tensor("token_embd.weight")
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap();
        let ids = Tensor::new(tokens, &Device::Cpu).unwrap();
        let rows = table.index_select(&ids, 0).unwrap();
        (
            embedded.squeeze(0).unwrap().to_vec2().unwrap(),
            rows.to_vec2().unwrap(),
        )
    }

    /// Two conversations on one loaded model, each in its own cache, get what
    /// each would get alone.
    #[test]
    fn shared_lms_keep_their_own_caches() {
        let path = std::env::temp_dir().join(format!("iamule-shared-{}.gguf", std::process::id()));
        std::fs::write(&path, crate::testing::tiny_moe_gguf()).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        let whole = || load(&path, StageSpec::full(&config));
        let mut alone = whole();
        let stage = Arc::new(whole());
        let _ = std::fs::remove_file(&path);

        let want_a = block_on(generate(&mut alone, &[1, 2, 3], 8, &[]))
            .unwrap()
            .0;
        let want_b = block_on(generate(&mut alone, &[4, 5], 8, &[])).unwrap().0;
        assert_ne!(want_a, want_b);

        let (mut a, mut b) = (SharedLm::new(stage.clone()), SharedLm::new(stage));
        // One position each in turn: each cache must stay its own.
        let (mut seq_a, mut seq_b) = (vec![1u32, 2, 3], vec![4u32, 5]);
        let mut next_a = *block_on(a.argmax(&seq_a, 0)).unwrap().last().unwrap();
        let mut next_b = *block_on(b.argmax(&seq_b, 0)).unwrap().last().unwrap();
        let (mut got_a, mut got_b) = (Vec::new(), Vec::new());
        for _ in 0..8 {
            got_a.push(next_a);
            got_b.push(next_b);
            seq_a.push(next_a);
            seq_b.push(next_b);
            next_a = block_on(a.argmax(&[next_a], seq_a.len() - 1)).unwrap()[0];
            next_b = block_on(b.argmax(&[next_b], seq_b.len() - 1)).unwrap()[0];
        }
        assert_eq!(got_a, want_a);
        assert_eq!(got_b, want_b);
        assert!(a.cache_bytes() > 0);
    }

    #[test]
    fn a_cache_costs_its_bytes_per_position_times_its_capacity() {
        let path = std::env::temp_dir().join(format!("iamule-cost-{}.gguf", std::process::id()));
        std::fs::write(&path, crate::testing::tiny_moe_gguf()).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        let stage = load(&path, StageSpec::full(&config));
        let _ = std::fs::remove_file(&path);

        let per_position = stage.cache_bytes_per_position(0..2);
        let (heads, dim) = (config.num_kv_heads as u64, config.head_dim as u64);
        assert_eq!(per_position, 2 * heads * dim * 2 * 2);
        assert_eq!(stage.max_positions(), config.max_positions());

        let mut cache = stage.new_cache();
        let tokens: Vec<u32> = (0..300).map(|i| (i % 32) as u32).collect();
        let h = stage.embed(&tokens).unwrap();
        stage.forward(&h, 0, &mut cache, &NoExperts).unwrap();
        assert_eq!(cache.capacity(), 512);
        assert_eq!(cache.bytes(), per_position * cache.capacity() as u64);
    }

    /// A long call to a shared model goes in chunks, so neither its attention
    /// nor its logits grow with the call, and gives the predictions of its
    /// last chunk only.
    #[test]
    fn a_long_call_goes_in_chunks_and_predicts_its_last_ones() {
        let path = std::env::temp_dir().join(format!("iamule-long-{}.gguf", std::process::id()));
        std::fs::write(&path, crate::testing::tiny_moe_gguf()).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        let whole = load(&path, StageSpec::full(&config));
        let _ = std::fs::remove_file(&path);
        let tokens: Vec<u32> = (0..1200).map(|i| (i * 5 % 32) as u32).collect();

        let mut cache = whole.new_cache();
        let mut want = Vec::new();
        for start in (0..tokens.len()).step_by(CHUNK) {
            let end = (start + CHUNK).min(tokens.len());
            let h = whole.embed(&tokens[start..end]).unwrap();
            let h = whole.forward(&h, start, &mut cache, &NoExperts).unwrap();
            want = whole.predict(&h).unwrap();
        }
        let mut lm = SharedLm::new(Arc::new(whole));
        let got = block_on(lm.argmax(&tokens, 0)).unwrap();
        assert_eq!(got.len(), tokens.len() - 2 * CHUNK);
        assert_eq!(got, want);
    }

    /// Two stages that hold the same layers can run a share each: the result is
    /// that of one stage running them all.
    #[test]
    fn a_stage_runs_some_of_its_layers() {
        let path = std::env::temp_dir().join(format!("iamule-share-{}.gguf", std::process::id()));
        std::fs::write(&path, crate::testing::tiny_moe_gguf()).unwrap();
        let both = StageSpec {
            layers: 0..2,
            embed: false,
            head: false,
            experts: 0..crate::testing::TINY_EXPERTS,
        };
        let (a, b) = (load(&path, both.clone()), load(&path, both));
        let _ = std::fs::remove_file(&path);
        let bits = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let hidden = crate::testing::rows(3, crate::testing::TINY_HIDDEN, 7)
            .unsqueeze(0)
            .unwrap();
        let next = crate::testing::rows(1, crate::testing::TINY_HIDDEN, 8)
            .unsqueeze(0)
            .unwrap();

        let mut whole = a.new_cache();
        let all = a.forward(&hidden, 0, &mut whole, &NoExperts).unwrap();
        let all_next = a.forward(&next, 3, &mut whole, &NoExperts).unwrap();

        let (mut first, mut second) = (a.new_cache(), b.new_cache());
        let mut shared = |h: &Tensor, offset| {
            let h = a
                .forward_layers(h, offset, &mut first, &NoExperts, 0..1)
                .unwrap();
            b.forward_layers(&h, offset, &mut second, &NoExperts, 1..2)
                .unwrap()
        };
        assert_eq!(bits(&shared(&hidden, 0)), bits(&all));
        // The caches go on from where each share left them.
        assert_eq!(bits(&shared(&next, 3)), bits(&all_next));
        assert_eq!((first.len(), second.len()), (4, 4));
        // Layers the stage does not hold are refused.
        assert!(
            a.forward_layers(&hidden, 0, &mut a.new_cache(), &NoExperts, 1..3)
                .is_err()
        );
    }

    #[test]
    fn embedded_rows_match_the_dequantized_table() {
        let path = std::env::temp_dir().join(format!("iamule-embed-{}.gguf", std::process::id()));
        std::fs::write(&path, crate::testing::tiny_moe_gguf()).unwrap();
        // First, last and a repeated row.
        let (embedded, rows) = embedded_and_table_rows(&path, &[0, 31, 7, 7]);
        let _ = std::fs::remove_file(&path);
        assert_eq!(embedded.len(), 4);
        assert_eq!(embedded, rows);
    }

    #[test]
    #[ignore = "needs a Qwen3 GGUF model"]
    fn ends_embed_rows_match_the_dequantized_table() {
        let (embedded, rows) = embedded_and_table_rows(&model_path(), PROMPT);
        assert_eq!(embedded, rows);
    }

    fn config_of(gguf: &[u8]) -> ModelConfig {
        let content = gguf_file::Content::read(&mut std::io::Cursor::new(gguf)).unwrap();
        ModelConfig::from_metadata(&content.metadata).unwrap()
    }

    fn glm5_next_metadata() -> HashMap<String, gguf_file::Value> {
        gguf_file::Content::read(&mut std::io::Cursor::new(
            crate::testing::tiny_glm5_next_gguf(),
        ))
        .unwrap()
        .metadata
    }

    #[test]
    fn situ_matches_its_definition() {
        let t = |v: &[f32]| Tensor::new(v, &Device::Cpu).unwrap();
        let out = situ(
            &t(&[1.0, -3.0]),
            &t(&[2.0, 40.0]),
            Situ {
                beta: 4.0,
                linear_beta: 25.0,
            },
        )
        .unwrap();
        let out: Vec<f32> = out.to_vec1().unwrap();
        assert!(
            (out[0] - 1.429_351).abs() < 1e-5 && (out[1] + 2.776_296).abs() < 1e-5,
            "{out:?}"
        );
    }

    #[test]
    fn a_raon1_dense_mlp_uses_situ() {
        let (_file, mut source, cfg) = crate::testing::open_tiny_raon1("mlp-raon1");
        let mlp = Mlp::load(&mut source, "blk.0", "", false).unwrap();
        let x = crate::testing::rows(3, crate::testing::TINY_RAON_HIDDEN, 7)
            .unsqueeze(0)
            .unwrap();
        let swish = mlp.forward(&x).unwrap();
        let with_situ = mlp.clone().with_situ(cfg.situ);
        let by_hand = with_situ
            .down
            .forward(
                &situ(
                    &with_situ.gate.as_ref().unwrap().forward(&x).unwrap(),
                    &with_situ.up.forward(&x).unwrap(),
                    cfg.situ.unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(
            crate::testing::bits(&with_situ.forward(&x).unwrap()),
            crate::testing::bits(&by_hand)
        );
        assert_ne!(crate::testing::bits(&swish), crate::testing::bits(&by_hand));
    }

    #[test]
    fn a_raon1_config_reads_rda_gated_mla_helmert_and_situ() {
        let cfg = config_of(&crate::testing::tiny_raon1_gguf());
        assert_eq!(
            cfg.hyper,
            Some(HyperDims {
                streams: 4,
                mixing: HyperMixing::Helmert {
                    eps: 1e-5f32 as f64,
                    magnitude: 2.0
                }
            })
        );
        assert_eq!(
            cfg.kda,
            Some(KdaDims {
                conv_kernel: 4,
                head_dim: 32,
                gate_lower_bound: Some(-5.0),
                rda: true
            })
        );
        assert_eq!(
            cfg.mla,
            Some(MlaDims {
                q_lora: 32,
                kv_lora: 4,
                nope: 4,
                rope: 4,
                value: 16,
                rotated: false,
                gated: true
            })
        );
        assert_eq!(
            cfg.situ,
            Some(Situ {
                beta: 4.0,
                linear_beta: 25.0
            })
        );
        assert_eq!(cfg.effort, Some(Effort { alpha: 0.1 }));
        assert_eq!(cfg.latent_norm_eps, Some(1e-6f32 as f64));
        assert!(cfg.indexer.is_none());
        assert_eq!(
            (0..4).map(|l| cfg.is_kda(l)).collect::<Vec<_>>(),
            [true, true, true, false]
        );
        assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1));
        assert!(
            matches!(cfg.routing, Routing::SigmoidBias { scale, normalize } if scale == 1.0 && normalize)
        );
        assert_eq!(cfg.residual_width(), 4 * 32);
    }

    fn raon1_metadata() -> HashMap<String, gguf_file::Value> {
        let (_file, source, _) = crate::testing::open_tiny_raon1("raon1-meta");
        crate::source::TensorSource::metadata(&source).clone()
    }

    #[test]
    fn a_raon1_without_a_gate_lower_bound_or_with_other_streams_is_refused() {
        let mut metadata = raon1_metadata();
        metadata.remove("raon1.kda.gate_lower_bound");
        let err = ModelConfig::from_metadata(&metadata).unwrap_err();
        assert!(err.to_string().contains("kda.gate_lower_bound"), "{err}");
        let mut metadata = raon1_metadata();
        metadata.insert(
            "raon1.hyper_connection.count".into(),
            gguf_file::Value::U32(2),
        );
        let err = ModelConfig::from_metadata(&metadata).unwrap_err();
        assert!(err.to_string().contains("hyper_connection.count"), "{err}");
    }

    #[test]
    fn a_raon1_without_steering_keys_has_no_effort() {
        let mut metadata = raon1_metadata();
        metadata.remove("raon1.reasoning_effort.alpha");
        assert_eq!(ModelConfig::from_metadata(&metadata).unwrap().effort, None);
    }

    #[test]
    fn a_glm5_next_config_reads_kda_dsa_and_hyper_connections() {
        let cfg = config_of(&crate::testing::tiny_glm5_next_gguf());
        assert_eq!(cfg.num_layers, 4);
        assert_eq!(
            cfg.hyper,
            Some(HyperDims {
                streams: 4,
                mixing: HyperMixing::Sinkhorn {
                    iterations: 20,
                    eps: 1e-6_f32 as f64
                }
            })
        );
        assert_eq!(
            cfg.kda,
            Some(KdaDims {
                conv_kernel: 4,
                head_dim: 32,
                gate_lower_bound: Some(-5.0),
                rda: false
            })
        );
        assert_eq!(cfg.indexer.unwrap().kpool, 2);
        assert_eq!(cfg.indexer.unwrap().top_k, 2);
        assert!(cfg.indexer.unwrap().select_tail);
        assert_eq!(
            cfg.mla,
            Some(MlaDims {
                q_lora: 32,
                kv_lora: 4,
                nope: 4,
                rope: 0,
                value: 16,
                rotated: false,
                gated: false
            })
        );
        assert_eq!(
            (0..4).map(|l| cfg.is_kda(l)).collect::<Vec<_>>(),
            [true, true, true, false]
        );
        assert_eq!(
            (0..4).map(|l| cfg.is_moe_layer(l)).collect::<Vec<_>>(),
            [false, false, false, true]
        );
        assert_eq!(
            cfg.routing,
            Routing::SigmoidBias {
                scale: 2.5,
                normalize: true
            }
        );
        assert_eq!(cfg.clamp_exp(3), Some(10.0));
        assert_eq!(cfg.clamp_shexp(0), Some(10.0));
        assert_eq!(cfg.residual_width(), 128);
        assert!(!cfg.fits_ggml_trunk());
    }

    #[test]
    fn a_glm5_next_without_a_gate_lower_bound_uses_softplus() {
        let mut metadata = glm5_next_metadata();
        metadata.remove("glm5-next.kda.gate_lower_bound");
        let cfg = ModelConfig::from_metadata(&metadata).unwrap();
        assert_eq!(cfg.kda.unwrap().gate_lower_bound, None);
    }

    #[test]
    fn hyper_connections_other_than_four_streams_are_refused() {
        let mut metadata = glm5_next_metadata();
        metadata.insert(
            "glm5-next.hyper_connection.count".into(),
            gguf_file::Value::U32(2),
        );
        let err = ModelConfig::from_metadata(&metadata).unwrap_err();
        assert!(err.to_string().contains("hyper_connection.count"), "{err}");
    }

    #[test]
    fn a_glm5_next_head_count_kv_must_cover_every_block() {
        let mut metadata = glm5_next_metadata();
        metadata.insert(
            "glm5-next.attention.head_count_kv".into(),
            gguf_file::Value::Array(vec![gguf_file::Value::U32(0); 3]),
        );
        let err = ModelConfig::from_metadata(&metadata).unwrap_err();
        assert!(err.to_string().contains("head_count_kv"), "{err}");
    }

    #[test]
    fn a_glm5_next_reads_per_block_arrays_stored_as_signed_integers() {
        // The real GGUF writes `head_count_kv` as int32.
        let mut metadata = glm5_next_metadata();
        metadata.insert(
            "glm5-next.attention.head_count_kv".into(),
            gguf_file::Value::Array([0i32, 0, 0, 1].map(gguf_file::Value::I32).to_vec()),
        );
        let cfg = ModelConfig::from_metadata(&metadata).unwrap();
        assert_eq!(
            (0..4).map(|l| cfg.is_kda(l)).collect::<Vec<_>>(),
            [true, true, true, false]
        );
    }

    #[test]
    fn a_glm5_next_with_shared_indexers_is_refused() {
        let mut metadata = glm5_next_metadata();
        metadata.insert(
            "glm5-next.attention.indexer.types".into(),
            gguf_file::Value::Array([1u32, 1, 1, 0].map(gguf_file::Value::U32).to_vec()),
        );
        let err = ModelConfig::from_metadata(&metadata).unwrap_err();
        assert!(err.to_string().contains("indexer.types"), "{err}");
    }

    #[test]
    fn a_glm5_next_with_the_pool_tail_off_or_no_sinkhorn_iterations_is_refused() {
        for (key, value, wanted) in [
            (
                "glm5-next.attention.indexer.kpool_select_tail",
                gguf_file::Value::Bool(false),
                "kpool_select_tail",
            ),
            (
                "glm5-next.hyper_connection.sinkhorn_iterations",
                gguf_file::Value::U32(0),
                "sinkhorn_iterations",
            ),
        ] {
            let mut metadata = glm5_next_metadata();
            metadata.insert(key.into(), value);
            let err = ModelConfig::from_metadata(&metadata).unwrap_err();
            assert!(err.to_string().contains(wanted), "{err}");
        }
    }

    #[test]
    fn a_glm5_next_cache_counts_kda_states_and_dsa_rows() {
        let cfg = config_of(&crate::testing::tiny_glm5_next_gguf());
        // KDA: (3*3*64 + 2*32*32) * 4 = 10496 bytes per block, three blocks.
        assert_eq!(cfg.fixed_state_bytes(0..4), 3 * 10_496);
        // DSA: (4 + 2*4) * 4 + 4*4/2 = 56 bytes per position, one block.
        assert_eq!(cfg.cache_bytes(0..4, 10), 560);
        // The real model: 4 489 216 bytes of state per KDA block, 3 200 per position of a DSA one.
        let real = KdaDims {
            conv_kernel: 4,
            head_dim: 128,
            gate_lower_bound: Some(-5.0),
            rda: false,
        };
        assert_eq!(real.state_bytes(64), 4_489_216);
        let indexer = IndexerDims {
            heads: 32,
            key: 128,
            top_k: 2048,
            kpool: 4,
            select_tail: true,
            norm_eps: 1e-6,
        };
        assert_eq!(indexer.bytes_per_position(512), 3_200);
    }

    #[test]
    fn a_clamped_swiglu_caps_gate_and_up() {
        // 1x1 linears of weight one: the gate and the up projection are the input itself.
        let one = || {
            let w = Tensor::ones((1, 1), DType::F32, &Device::Cpu).unwrap();
            Linear::new(QTensor::quantize(&w, GgmlDType::F32).unwrap()).unwrap()
        };
        let (gate, up, down) = (one(), one(), one());
        let run = |x: f32, clamp| {
            let x = Tensor::new(&[[[x]]], &Device::Cpu).unwrap();
            let y = swiglu(&gate, &up, &down, &x, clamp).unwrap();
            y.flatten_all().unwrap().to_vec1::<f32>().unwrap()[0]
        };
        let silu = |v: f32| v / (1.0 + (-v).exp());
        assert!((run(50.0, Some(10.0)) - silu(10.0) * 10.0).abs() < 1e-3);
        assert!((run(-50.0, Some(10.0)) - silu(-50.0) * -10.0).abs() < 1e-3);
        assert!((run(3.0, Some(10.0)) - silu(3.0) * 3.0).abs() < 1e-6);
        // No limit: the plain feed-forward.
        assert!((run(50.0, None) - silu(50.0) * 50.0).abs() < 1e-2);
    }

    fn gguf_metadata(gguf: &[u8]) -> HashMap<String, gguf_file::Value> {
        gguf_file::Content::read(&mut std::io::Cursor::new(gguf))
            .unwrap()
            .metadata
    }

    #[test]
    fn a_gemma4_dense_config_reads_shared_keys_and_per_layer_embeddings() {
        let cfg = config_of(&crate::testing::tiny_gemma4_dense_gguf());
        let g = cfg.gemma.as_ref().unwrap();
        assert_eq!((cfg.num_layers, cfg.hidden_size, cfg.head_dim), (6, 16, 8));
        assert_eq!((g.swa_head_dim, g.shared_kv_layers, g.ple_dim), (4, 3, 4));
        assert_eq!(g.kv_heads, vec![1; 6]);
        assert_eq!(cfg.swa, vec![true, true, false, true, true, false]);
        assert_eq!((cfg.layer_head_dim(0), cfg.layer_head_dim(2)), (4, 8));
        assert_eq!(cfg.kv_source(2), None);
        assert_eq!(
            (cfg.kv_source(3), cfg.kv_source(4), cfg.kv_source(5)),
            (Some(1), Some(1), Some(2))
        );
        assert_eq!(cfg.shared_tail(), Some(1));
        assert_eq!(cfg.stream_width(), 16 + 4 * 6);
        assert!(!cfg.is_dense(), "gemma4 must not take the ggml qwen3 trunk");
        // Layers 1 and 2 own the keys the tail reads: the whole conversation.
        assert!(cfg.is_kv_source(1) && cfg.is_kv_source(2) && !cfg.is_kv_source(0));
        assert_eq!(cfg.layer_cache_bytes(3), 0);
        assert_eq!(cfg.layer_cache_bytes(2), 2 * 2 * 8);
    }

    #[test]
    fn a_gemma4_moe_config_reads_per_layer_kv_heads_and_softmax_routing() {
        let cfg = config_of(&crate::testing::tiny_gemma4_moe_gguf());
        let g = cfg.gemma.as_ref().unwrap();
        assert_eq!(g.kv_heads, vec![2, 2, 1, 2, 2, 1]);
        assert_eq!((cfg.expert_count, cfg.expert_used_count), (4, 2));
        assert!(matches!(cfg.routing, Routing::Softmax { normalize: true }));
        assert_eq!((g.shared_kv_layers, g.ple_dim), (0, 0));
        assert_eq!((cfg.shared_tail(), cfg.stream_width()), (None, 16));
        assert!((0..6).all(|l| cfg.is_moe_layer(l)));
        assert_eq!(cfg.layer_kv_heads(2), 1);
    }

    #[test]
    fn gemma4_optional_keys_have_the_defaults_of_llama_cpp() {
        let mut m = gguf_metadata(&crate::testing::tiny_gemma4_dense_gguf());
        m.remove("gemma4.attention.shared_kv_layers");
        m.remove("gemma4.final_logit_softcapping");
        m.remove("gemma4.rope.freq_base_swa");
        let g = ModelConfig::from_metadata(&m).unwrap().gemma.unwrap();
        assert_eq!(
            (g.shared_kv_layers, g.logit_softcap, g.swa_rope_theta),
            (0, 30.0, 10000.0)
        );
    }

    #[test]
    fn gemma4_without_a_required_key_is_a_clear_error() {
        for key in [
            "attention.sliding_window",
            "attention.sliding_window_pattern",
            "attention.key_length_swa",
            "embedding_length_per_layer_input",
        ] {
            let mut m = gguf_metadata(&crate::testing::tiny_gemma4_dense_gguf());
            m.remove(&format!("gemma4.{key}"));
            let err = ModelConfig::from_metadata(&m).unwrap_err().to_string();
            assert!(err.contains(key), "{err}");
        }
    }

    #[test]
    fn gemma4_with_too_many_shared_layers_is_refused() {
        let mut m = gguf_metadata(&crate::testing::tiny_gemma4_dense_gguf()); // 6 layers
        m.insert(
            "gemma4.attention.shared_kv_layers".into(),
            gguf_file::Value::U32(5),
        );
        assert!(ModelConfig::from_metadata(&m).is_err());
    }

    /// The block kind of a `nemotron_h_moe` model comes from the per-layer
    /// arrays: key/value heads over zero mark full attention, a feed-forward
    /// length over zero a mixture-of-experts block, both zero a Mamba2 one.
    #[test]
    fn nemotron_h_reads_layer_kinds_from_per_layer_arrays() {
        let cfg = config_of(&crate::testing::tiny_nemotron_h_gguf());
        assert_eq!((cfg.num_layers, cfg.hidden_size), (4, 256));
        assert!(cfg.is_mamba(0));
        assert!(!cfg.is_mamba(1) && !cfg.is_mamba(2) && !cfg.is_mamba(3));
        assert!(!cfg.is_moe_layer(0) && !cfg.is_moe_layer(2));
        assert!(cfg.is_moe_layer(1) && cfg.is_moe_layer(3));
        // MoE blocks hold nothing in the cache, so a call can go on without them.
        assert_eq!(cfg.keyless(0..4), [false, true, false, true]);
        // Only the one attention block counts in the cache budget.
        assert_eq!(cfg.cached_layers(0..4), 1);
        assert_eq!(cfg.cache_bytes(0..4, 1), (2 * 2 * 2 * cfg.head_dim) as u64);
        // The attention blocks take the widest key/value head count.
        assert_eq!(cfg.num_kv_heads, 2);
        // No RoPE anywhere, even if the GGUF declares a rope dimension count.
        assert!((0..4).all(|l| !cfg.uses_rope(l)));
        let mamba = cfg.mamba2.unwrap();
        assert_eq!(
            (
                mamba.inner,
                mamba.state,
                mamba.groups,
                mamba.conv_kernel,
                mamba.heads
            ),
            (256, 32, 2, 4, 4)
        );
        // Sigmoid routing with a bias, a scale and renormalization, read
        // without an `expert_gating_func` key.
        assert!(
            matches!(cfg.routing, Routing::SigmoidBias { scale, normalize } if scale == 2.5 && normalize)
        );
        assert_eq!(
            (cfg.expert_count, cfg.expert_used_count, cfg.shared_experts),
            (8, 4, 1)
        );
    }

    /// A `nemotron_h_moe` GGUF without one of its `ssm.*` keys names the key
    /// it misses.
    #[test]
    fn nemotron_h_rejects_missing_ssm_keys() {
        for name in [
            "ssm.conv_kernel",
            "ssm.state_size",
            "ssm.group_count",
            "ssm.time_step_rank",
            "ssm.inner_size",
        ] {
            let mut m = gguf_metadata(&crate::testing::tiny_nemotron_h_gguf());
            m.remove(&format!("nemotron_h_moe.{name}"));
            let err = ModelConfig::from_metadata(&m).unwrap_err().to_string();
            assert!(
                err.contains(&format!("missing nemotron_h_moe.{name} key")),
                "{err}"
            );
        }
        // A block is attention or MoE, never both.
        let mut m = gguf_metadata(&crate::testing::tiny_nemotron_h_gguf());
        let blocks = m["nemotron_h_moe.block_count"].to_u32().unwrap() as usize;
        use candle_core::quantized::gguf_file::Value;
        let all = |v: i32| Value::Array(vec![Value::I32(v); blocks]);
        m.insert("nemotron_h_moe.attention.head_count_kv".into(), all(1));
        m.insert("nemotron_h_moe.feed_forward_length".into(), all(32));
        let err = ModelConfig::from_metadata(&m).unwrap_err().to_string();
        assert!(
            err.contains("key/value heads and a feed-forward length"),
            "{err}"
        );
    }

    /// The shared expert of a `nemotron_h_moe` block is a relu² MLP with no
    /// gate: down(relu(up(x))²).
    #[test]
    fn nemotron_h_shared_expert_is_a_relu2_mlp_without_a_gate() {
        let file = TempFile::new("nemotron-shexp", &crate::testing::tiny_nemotron_h_gguf());
        let mut source = GgufFile::open(&file.0).unwrap();
        // Layer 1 of the tiny model is a MoE one.
        let mlp = Mlp::load(&mut source, "blk.1", "_shexp", true).unwrap();
        assert!(mlp.gate.is_none());
        let x = rows(3, TINY_HIDDEN, 4).unsqueeze(0).unwrap();
        let got = mlp.forward(&x).unwrap();
        let u = mlp.up.forward(&x).unwrap();
        let want = mlp.down.forward(&u.relu().unwrap().sqr().unwrap()).unwrap();
        assert_eq!(bits(&want), bits(&got));
    }

    /// The tiny `nemotron_h_moe` model runs whole — its Mamba2, full-attention
    /// and MoE blocks in one stage — and answers the same whether the prompt
    /// comes whole, in chunks or one token at a time.
    #[test]
    fn a_nemotron_h_stage_is_the_same_in_chunks_or_one_token_at_a_time() {
        let gguf = crate::testing::tiny_nemotron_h_gguf();
        let file = TempFile::new("nemotron-chunks", &gguf);
        let cfg = config_of(&gguf);
        let stage = load(&file.0, StageSpec::full(&cfg));
        let tokens = [3u32, 1, 4, 1, 5, 9];
        let run = |chunks: &[usize]| {
            let mut cache = stage.new_cache();
            let (mut at, mut predicted, mut states) = (0, Vec::new(), Vec::new());
            for &len in chunks {
                let h = stage.embed(&tokens[at..at + len]).unwrap();
                let out = stage.forward(&h, at, &mut cache, &NoExperts).unwrap();
                predicted.extend(stage.predict(&out).unwrap());
                states.extend(bits(&out));
                at += len;
                // The MoE blocks keep nothing: the next call must still find the cache.
                assert!(cache.reaches(0..4, at));
            }
            (states, predicted)
        };
        let one_by_one = run(&[1; 6]);
        assert_eq!(one_by_one.1.len(), 6);
        assert_eq!(run(&[6]), one_by_one);
        assert_eq!(run(&[2, 4]), one_by_one);
    }

    #[test]
    fn the_config_reads_a_qwen4exp_model() {
        let cfg = ModelConfig::from_metadata(&crate::testing::qwen4exp_metadata()).unwrap();
        assert_eq!((cfg.num_layers, cfg.hidden_size), (40, 2048));
        assert_eq!(
            cfg.hyper,
            Some(HyperDims {
                streams: 4,
                mixing: HyperMixing::LowRank(256)
            })
        );
        let ple = cfg.ple.as_ref().unwrap();
        assert_eq!(
            (ple.layer, ple.heads(), ple.width(), ple.history()),
            (1, 16, 2048, 9)
        );
        assert_eq!(ple.multipliers[0], 23_703_573_157_769);
        assert_eq!(ple.head_offsets[15] + ple.head_vocab_sizes[15], 160_003_086);
        assert_eq!(
            (
                cfg.residual_width(),
                cfg.width_entering(0),
                cfg.width_entering(1),
                cfg.width_entering(2)
            ),
            (8192, 10_240, 10_240, 8192)
        );
        assert!(cfg.is_linear(0) && cfg.is_linear(1) && !cfg.is_linear(3));
        assert_eq!(
            (cfg.expert_count, cfg.expert_used_count, cfg.shared_experts),
            (256, 8, 1)
        );
        assert_eq!(cfg.linear_gate, OutputGate::Sigmoid);
        assert_eq!(
            cfg.layer_cache_bytes_per_position() * cfg.cached_layers(0..40) as u64,
            20_480
        );
        // 30 linear blocks (conv 3 x 8192 + delta 32 x 128 x 128) plus the PLE tail 9 x 8192, in f32.
        assert_eq!(cfg.fixed_state_bytes(0..40), 65_863_680 + 294_912);
        assert_eq!(cfg.fixed_state_bytes(2..40), 65_863_680 - 2 * 548_864 * 4);
    }

    #[test]
    fn qwen4exp_caps_the_context_at_the_indexer_budget() {
        let cfg = ModelConfig::from_metadata(&crate::testing::qwen4exp_metadata()).unwrap();
        assert_eq!(cfg.max_positions(), 2048);
    }

    #[test]
    fn qwen35_keeps_a_plain_residual_and_a_silu_gate() {
        let cfg = config_of(&crate::testing::tiny_qwen35_gguf());
        assert_eq!(
            (cfg.hyper, cfg.ple.is_none(), cfg.linear_gate),
            (None, true, OutputGate::Silu)
        );
        assert_eq!(cfg.width_entering(0), cfg.hidden_size);
    }

    #[test]
    fn mrope_sections_come_from_the_gguf() {
        use gguf_file::Value::{Array, I32};
        let gguf = crate::testing::tiny_qwen35_mrope_gguf();
        assert_eq!(config_of(&gguf).mrope, Some([6, 5, 5]));
        assert_eq!(config_of(&crate::testing::tiny_qwen35_gguf()).mrope, None);
        // Anything else leaves the model without media, never without text.
        for bad in [vec![0, 6, 5, 5], vec![6, 5, 4, 0], vec![6, 5, 5, 1]] {
            let mut m = gguf_metadata(&gguf);
            m.insert(
                "qwen35.rope.dimension_sections".into(),
                Array(bad.iter().map(|&v| I32(v)).collect()),
            );
            let cfg = ModelConfig::from_metadata(&m).unwrap();
            assert_eq!(cfg.mrope, None, "{bad:?}");
        }
        // Without the unused fourth axis.
        let mut m = gguf_metadata(&gguf);
        m.insert(
            "qwen35.rope.dimension_sections".into(),
            Array([6, 5, 5].map(I32).to_vec()),
        );
        let cfg = ModelConfig::from_metadata(&m).unwrap();
        assert_eq!(cfg.mrope, Some([6, 5, 5]));
    }

    #[test]
    fn qwen4exp_refuses_inconsistent_metadata() {
        use gguf_file::Value::{Array, I32, U32};
        let refuse = |key: &str, value: gguf_file::Value, named: &str| {
            let mut m = crate::testing::qwen4exp_metadata();
            m.insert(format!("qwen4exp.{key}"), value);
            let err = ModelConfig::from_metadata(&m).unwrap_err().to_string();
            assert!(err.contains(named), "{key}: {err}");
        };
        refuse("hyper_connection.count", U32(1), "hyper_connection");
        refuse("hyper_connection.low_rank", U32(0), "hyper_connection");
        refuse("ple.layers", Array(vec![I32(1), I32(5)]), "ple.layers");
        // Layer 3 has full attention.
        refuse("ple.layers", Array(vec![I32(3)]), "ple.layers");
        refuse("ple.layers", Array(vec![I32(40)]), "ple.layers");
        refuse("ple.head_offsets", Array(vec![]), "ple.head_offsets");
        refuse(
            "ple.layer_multipliers",
            Array(vec![gguf_file::Value::U64(1)]),
            "ple.layer_multipliers",
        );
        refuse(
            "attention.recurrent_layers",
            Array(vec![gguf_file::Value::Bool(true); 40]),
            "recurrent_layers does not follow full_attention_interval",
        );
        refuse(
            "attention.compress_ratios",
            Array(vec![I32(3); 40]),
            "compress_ratios",
        );
    }

    #[test]
    fn a_sensenova_loop_config_maps_logical_layers_to_blocks() {
        let cfg = ModelConfig::from_metadata(&crate::testing::sensenova_metadata()).unwrap();
        // 57 blocks, one of them NextN: 56 logical layers.
        assert_eq!((cfg.num_layers, cfg.nextn_layers), (56, 1));
        let visits = cfg.visits.as_ref().unwrap();
        assert_eq!((visits.core.clone(), visits.count), (4..28, 2));
        let blocks: Vec<usize> = [0, 3, 4, 27, 28, 51, 52, 55]
            .iter()
            .map(|&layer| visits.block_of(layer))
            .collect();
        assert_eq!(blocks, [0, 3, 4, 27, 4, 27, 52, 55]);
        // YaRN of factor 2 over 262144 positions, with llama.cpp's betas.
        assert_eq!(
            cfg.yarn,
            Some(Yarn {
                factor: 2.0,
                original_context: 262_144,
                beta_fast: 32.0,
                beta_slow: 1.0
            })
        );
        assert_eq!(cfg.max_positions(), 524_288);
        assert!(!visits.is_mhc(3) && visits.is_mhc(4) && visits.is_mhc(51) && !visits.is_mhc(52));
        // Every visit has the attention type of its block.
        assert!((0..56).all(|l| cfg.is_linear(l) == cfg.is_linear(visits.block_of(l))));
        // The tiny model: blocks 1 and 2 run twice.
        let tiny = config_of(&crate::testing::tiny_sensenova_gguf());
        let visits = tiny.visits.as_ref().unwrap();
        let blocks: Vec<usize> = (0..tiny.num_layers).map(|l| visits.block_of(l)).collect();
        assert_eq!(blocks, [0, 1, 2, 1, 2, 5]);
        assert_eq!(
            tiny.hyper, None,
            "the mHC of two streams is not a HyperDims"
        );
        // A stage spans the 4 blocks that hold weights, and runs all 6 layers: the
        // caches and states it takes are the 6 layers'.
        assert_eq!((tiny.trunk_len(), tiny.num_layers), (4, 6));
        let linear = tiny.linear.unwrap();
        assert_eq!(tiny.fixed_state_bytes(0..4), 3 * linear.state_bytes());
        assert_eq!(tiny.fixed_state_bytes(0..0), 0);
        assert_eq!(
            tiny.cache_bytes(0..4, 10),
            3 * 10 * tiny.layer_cache_bytes_per_position()
        );
    }

    #[test]
    fn sensenova_mhc_other_than_two_streams_is_refused() {
        use gguf_file::Value::{Bool, U32};
        let refuse = |key: &str, value: gguf_file::Value, named: &str| {
            let mut m = crate::testing::sensenova_metadata();
            m.insert(format!("sensenova_loop.{key}"), value);
            let err = ModelConfig::from_metadata(&m).unwrap_err().to_string();
            assert!(err.contains(named), "{key}: {err}");
        };
        refuse("hyper_connection.count", U32(4), "mHC configuration");
        refuse("hyper_connection.sinkhorn_iterations", U32(21), "mHC");
        refuse("hyper_connection.sinkhorn_iterations", U32(0), "mHC");
        refuse(
            "hyper_connection.fixed_identity",
            Bool(true),
            "fixed_identity",
        );
        refuse("loop.count", U32(0), "layer range");
        refuse("loop.count", U32(40), "execution plan");
    }

    #[test]
    fn a_sensenova_mhc_range_crossing_the_loop_is_refused() {
        use gguf_file::Value::U32;
        for (start, end) in [(2, 6), (20, 30), (30, 32), (0, 4)] {
            let mut m = crate::testing::sensenova_metadata();
            m.insert("sensenova_loop.hyper_connection.start".into(), U32(start));
            m.insert("sensenova_loop.hyper_connection.end".into(), U32(end));
            let err = ModelConfig::from_metadata(&m).unwrap_err().to_string();
            assert!(err.contains("not inside the loop"), "{start}..{end}: {err}");
        }
    }

    #[test]
    fn the_config_reads_a_deepseek2_model() {
        let cfg = config_of(&crate::testing::tiny_mla_gguf());
        assert_eq!(
            cfg.mla,
            Some(MlaDims {
                q_lora: 64,
                kv_lora: 64,
                nope: 64,
                rope: 32,
                value: 64,
                rotated: true,
                gated: false
            })
        );
        assert_eq!(
            (
                cfg.leading_dense,
                cfg.shared_experts,
                cfg.expert_count,
                cfg.expert_used_count
            ),
            (1, 1, 8, 4)
        );
        assert_eq!(
            cfg.routing,
            Routing::SigmoidBias {
                scale: 1.8,
                normalize: true
            }
        );
        assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1));
    }

    #[test]
    fn the_config_reads_a_glm4moe_model() {
        let cfg = config_of(&crate::testing::tiny_glm4moe_gguf());
        // `block_count` is 3 in the fixture but one of them is the MTP block.
        assert_eq!((cfg.num_layers, cfg.hidden_size), (2, 256));
        assert_eq!((cfg.head_dim, cfg.rope_dim), (64, 32));
        assert!(cfg.mla.is_none() && !cfg.qk_norm && cfg.post_attention_norm);
        assert_eq!(
            cfg.routing,
            Routing::SigmoidBias {
                scale: 1.8,
                normalize: true
            }
        );
        assert_eq!(
            (
                cfg.leading_dense,
                cfg.shared_experts,
                cfg.expert_count,
                cfg.expert_used_count
            ),
            (1, 1, 8, 4)
        );
        assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1));
        assert_eq!(cfg.layer_cache_bytes_per_position(), 2 * 2 * 64 * 2);
        assert_eq!(
            cfg.expert_pieces(0..2, 0..8).collect::<Vec<_>>(),
            (0..8).map(|e| (1, e)).collect::<Vec<_>>()
        );
        assert!(!cfg.is_dense());
    }

    #[test]
    fn glm4moe_loads_biases_prefix_rope_and_the_post_attention_norm() {
        let file = TempFile::new("glm4moe", &crate::testing::tiny_glm4moe_gguf());
        let mut source = GgufFile::open(&file.0).unwrap();
        let cfg = ModelConfig::from_metadata(source.metadata()).unwrap();
        let rotary = Arc::new(Rope::new(cfg.rope_dims(), cfg.rope_theta, &Device::Cpu).unwrap());
        let attn = GqaAttention::load(&mut source, &cfg, &rotary, 1).unwrap();
        assert!(attn.q_bias.is_some() && attn.k_bias.is_some() && attn.v_bias.is_some());
        assert!(attn.q_norm.is_none() && attn.k_norm.is_none());
        let block = Block::load(&mut source, &cfg, &rotary, 1).unwrap();
        assert!(matches!(
            &block.residual,
            Residual::Plain {
                post_attn_norm: Some(_),
                ffn_norm: None,
                ..
            }
        ));

        // Several positions, so RoPE is not the identity as it is at position 0.
        let x = rows(4, cfg.hidden_size, 7).unsqueeze(0).unwrap();
        let with = attn.forward(&x, 0, &Positions::Run(0), &mut None).unwrap();
        let mut no_bias = attn.clone();
        no_bias.q_bias = None;
        no_bias.k_bias = None;
        no_bias.v_bias = None;
        assert_ne!(
            bits(&with),
            bits(
                &no_bias
                    .forward(&x, 0, &Positions::Run(0), &mut None)
                    .unwrap()
            )
        );

        // The same heads rotated whole, instead of only their first 32 values,
        // give a different attention: the prefix width matters.
        let mut whole_head = attn;
        whole_head.rope_dim = cfg.head_dim;
        whole_head.rotary =
            Arc::new(Rope::new(cfg.head_dim, cfg.rope_theta, &Device::Cpu).unwrap());
        let whole = whole_head
            .forward(&x, 0, &Positions::Run(0), &mut None)
            .unwrap();
        let mut prefix = whole_head.clone();
        prefix.rope_dim = cfg.rope_dim;
        prefix.rotary = Arc::new(Rope::new(cfg.rope_dim, cfg.rope_theta, &Device::Cpu).unwrap());
        assert_ne!(
            bits(
                &prefix
                    .forward(&x, 0, &Positions::Run(0), &mut None)
                    .unwrap()
            ),
            bits(&whole)
        );
    }

    #[test]
    fn gpt_oss_reads_its_config() {
        let cfg = config_of(&crate::testing::tiny_gpt_oss_gguf());
        assert!(!cfg.qk_norm && cfg.post_attention_norm && !cfg.rope_pairs);
        assert_eq!(cfg.routing, Routing::Softmax { normalize: true });
        assert!(cfg.expert_bias);
        assert_eq!(
            cfg.yarn,
            Some(Yarn {
                factor: 32.0,
                original_context: 16,
                beta_fast: 32.0,
                beta_slow: 1.0
            })
        );
        assert_eq!(cfg.sliding_window, Some(3));
        assert!(!cfg.is_dense() && !cfg.fits_ggml_trunk());
    }

    /// The GGUF has no pattern: even blocks slide, odd blocks see everything.
    #[test]
    fn gpt_oss_slides_on_even_blocks() {
        let cfg = config_of(&crate::testing::tiny_gpt_oss_gguf());
        assert_eq!(
            (0..4).map(|i| cfg.is_sliding(i)).collect::<Vec<_>>(),
            [true, false, true, false]
        );
    }

    /// With YaRN running, the model takes its whole context, not the original one.
    #[test]
    fn gpt_oss_accepts_its_whole_context() {
        assert_eq!(
            config_of(&crate::testing::tiny_gpt_oss_gguf()).max_positions(),
            64
        );
    }

    /// Dropping the output bias changes the answer: it is loaded and added.
    #[test]
    fn gpt_oss_attention_adds_its_output_bias() {
        let file = TempFile::new("gpt-oss", &crate::testing::tiny_gpt_oss_gguf());
        let mut source = GgufFile::open(&file.0).unwrap();
        let cfg = ModelConfig::from_metadata(source.metadata()).unwrap();
        let rotary = Arc::new(
            Rope::yarn(
                cfg.rope_dims(),
                cfg.rope_theta,
                cfg.yarn.unwrap(),
                &Device::Cpu,
            )
            .unwrap(),
        );
        let attn = GqaAttention::load(&mut source, &cfg, &rotary, 1).unwrap();
        assert!(attn.o_bias.is_some() && attn.sinks.is_some());
        let x = rows(4, cfg.hidden_size, 7).unsqueeze(0).unwrap();
        let with = attn.forward(&x, 0, &Positions::Run(0), &mut None).unwrap();
        let mut without = attn.clone();
        without.o_bias = None;
        assert_ne!(
            bits(&with),
            bits(
                &without
                    .forward(&x, 0, &Positions::Run(0), &mut None)
                    .unwrap()
            )
        );
        // Block 1 is a full-attention block: its sinks still count.
        let mut no_sinks = attn;
        no_sinks.sinks = None;
        assert_ne!(
            bits(&with),
            bits(
                &no_sinks
                    .forward(&x, 0, &Positions::Run(0), &mut None)
                    .unwrap()
            )
        );
    }

    #[test]
    fn muse_glimmer_reads_its_config() {
        let cfg = config_of(&crate::testing::tiny_muse_glimmer_gguf());
        assert!(cfg.qk_norm && cfg.rope_pairs && cfg.attn_gate && !cfg.post_attention_norm);
        assert_eq!(cfg.post_norm_eps, Some(1e-8));
        assert!(cfg.embed_rms);
        assert_eq!(cfg.logit_scale, Some(0.5));
        assert_eq!(cfg.logit_softcap, Some(20.0));
        assert_eq!(cfg.sliding_window, Some(3));
        let per_layer = |f: &dyn Fn(usize) -> bool| (0..4).map(f).collect::<Vec<_>>();
        assert_eq!(per_layer(&|l| cfg.is_sliding(l)), [true, true, true, false]);
        assert_eq!(per_layer(&|l| cfg.uses_rope(l)), [true, true, true, false]);
        assert!(cfg.is_dense() && !cfg.fits_ggml_trunk());
    }

    /// The tiny Muse Glimmer model, open, with its config and RoPE tables.
    fn tiny_glimmer(name: &str) -> (TempFile, GgufFile, ModelConfig, Arc<Rope>) {
        let file = TempFile::new(name, &crate::testing::tiny_muse_glimmer_gguf());
        let source = GgufFile::open(&file.0).unwrap();
        let cfg = ModelConfig::from_metadata(source.metadata()).unwrap();
        let rotary = Arc::new(Rope::new(cfg.rope_dims(), cfg.rope_theta, &Device::Cpu).unwrap());
        (file, source, cfg, rotary)
    }

    /// `x` divided by the root of the mean of its squares (plus `eps`) over the
    /// last dimension, then times `weight`, if any: RMS norm from its definition.
    fn plain_rms(x: &Tensor, weight: Option<&Tensor>, eps: f64) -> Tensor {
        let mean = x.sqr().unwrap().mean_keepdim(D::Minus1).unwrap();
        let out = x
            .broadcast_div(&(mean + eps).unwrap().sqrt().unwrap())
            .unwrap();
        match weight {
            Some(weight) => out.broadcast_mul(weight).unwrap(),
            None => out,
        }
    }

    /// Both blocks of each kind by hand, as llama.cpp builds them: the four norms
    /// in their places, the last two with their own epsilon.
    #[test]
    fn muse_glimmer_block_matches_a_plain_reference() {
        let (_file, mut source, cfg, rotary) = tiny_glimmer("glimmer-block");
        for i in [0, 3] {
            let block = Block::load(&mut source, &cfg, &rotary, i).unwrap();
            let attn = GqaAttention::load(&mut source, &cfg, &rotary, i).unwrap();
            let mlp = Mlp::load(&mut source, &format!("blk.{i}"), "", false).unwrap();
            let mut weight =
                |name: &str| dequantized(&mut source, &format!("blk.{i}.{name}.weight")).unwrap();
            let (attn_norm, post_attn) = (weight("attn_norm"), weight("post_attention_norm"));
            let (ffn_norm, post_ffw) = (weight("ffn_norm"), weight("post_ffw_norm"));

            // Small activations, so that the two epsilons of 1e-8 are not lost
            // against 1e-5.
            let x = crate::testing::values(&[1, 3, cfg.hidden_size], 5, 0.01);
            let h = attn
                .forward(
                    &plain_rms(&x, Some(&attn_norm), 1e-5),
                    0,
                    &Positions::Run(0),
                    &mut None,
                )
                .unwrap();
            let x1 = (&x + plain_rms(&h, Some(&post_attn), 1e-8)).unwrap();
            let f = mlp.forward(&plain_rms(&x1, Some(&ffn_norm), 1e-5)).unwrap();
            let want = (&x1 + plain_rms(&f, Some(&post_ffw), 1e-8)).unwrap();

            let got = block
                .forward(
                    &x,
                    0,
                    &Positions::Run(0),
                    &mut None,
                    &ExpertBank::default(),
                    &NoExperts,
                )
                .unwrap();
            crate::testing::assert_close(
                &got.squeeze(0).unwrap().to_vec2().unwrap(),
                &want.squeeze(0).unwrap().to_vec2().unwrap(),
            );
        }
    }

    /// One token at a time past the window (the ring) gives what one pass over
    /// all of them gives (the window as a mask), up to the f16 of the cached
    /// keys: far less than forgetting the window changes.
    #[test]
    fn muse_glimmer_decodes_past_its_window_as_a_masked_pass() {
        let (file, ..) = tiny_glimmer("glimmer-window");
        let config = ModelConfig::read(&file.0).unwrap();
        let stage = load(&file.0, StageSpec::full(&config));
        let tokens: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 32).collect();
        let apart = |a: &Tensor, b: &Tensor| {
            (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };

        let embedded = stage.embed(&tokens).unwrap();
        let whole = stage
            .forward(&embedded, 0, &mut stage.new_cache(), &NoExperts)
            .unwrap();
        let mut cache = stage.new_cache();
        let stepped: Vec<Tensor> = (0..tokens.len())
            .map(|at| {
                let row = stage.embed(&tokens[at..=at]).unwrap();
                stage.forward(&row, at, &mut cache, &NoExperts).unwrap()
            })
            .collect();
        let stepped = Tensor::cat(&stepped, 1).unwrap();

        // The same model without its window answers otherwise past it.
        let mut unwindowed = load(&file.0, StageSpec::full(&config));
        unwindowed.config.sliding_window = Some(tokens.len() + 1);
        let mut source = GgufFile::open(&file.0).unwrap();
        let ropes = Ropes::load(&mut source, &unwindowed.config, &Device::Cpu).unwrap();
        unwindowed.trunk = Trunk::Candle(
            (0..4)
                .map(|i| Layer::load(&mut source, &unwindowed.config, &ropes, i).unwrap())
                .collect(),
        );
        let all_seen = unwindowed
            .forward(&embedded, 0, &mut unwindowed.new_cache(), &NoExperts)
            .unwrap();

        let (rounding, window) = (apart(&stepped, &whole), apart(&all_seen, &whole));
        assert!(
            rounding < 5e-3 && window > 20.0 * rounding,
            "stepped is {rounding} apart, no window {window}"
        );
    }

    /// RoPE is only in the sliding blocks: another base changes what they give
    /// and not what a global one does.
    #[test]
    fn muse_glimmer_global_blocks_ignore_position() {
        let (_file, mut source, cfg, rotary) = tiny_glimmer("glimmer-rope");
        let other = Arc::new(Rope::new(cfg.rope_dims(), 10.0, &Device::Cpu).unwrap());
        let x = rows(3, cfg.hidden_size, 7).unsqueeze(0).unwrap();
        let mut with = |layer: usize, rotary: &Arc<Rope>| {
            let block = Block::load(&mut source, &cfg, rotary, layer).unwrap();
            let out = block
                .forward(
                    &x,
                    0,
                    &Positions::Run(0),
                    &mut None,
                    &ExpertBank::default(),
                    &NoExperts,
                )
                .unwrap();
            bits(&out)
        };
        assert_eq!(with(3, &rotary), with(3, &other));
        assert_ne!(with(0, &rotary), with(0, &other));
    }

    #[test]
    fn muse_glimmer_embeds_rows_of_unit_rms() {
        let (file, mut source, ..) = tiny_glimmer("glimmer-embed");
        let ends = StageSpec {
            layers: 0..0,
            embed: true,
            head: false,
            experts: 0..0,
        };
        let embedded = load(&file.0, ends).embed(&[0, 7, 31]).unwrap();
        let ids = Tensor::new(&[0u32, 7, 31], &Device::Cpu).unwrap();
        let table = dequantized(&mut source, "token_embd.weight")
            .unwrap()
            .index_select(&ids, 0)
            .unwrap();
        crate::testing::assert_close(
            &embedded.squeeze(0).unwrap().to_vec2().unwrap(),
            &plain_rms(&table, None, 1e-5).to_vec2().unwrap(),
        );
    }

    #[test]
    fn muse_glimmer_scales_and_caps_its_logits() {
        let (file, ..) = tiny_glimmer("glimmer-logits");
        let config = ModelConfig::read(&file.0).unwrap();
        let stage = load(&file.0, StageSpec::full(&config));
        // Large rows, so that the cap bites.
        let h = (rows(3, config.hidden_size, 9).unsqueeze(0).unwrap() * 100.0).unwrap();
        let raw = stage
            .lm_head()
            .unwrap()
            .logits(&stage.normed_hidden(&h).unwrap())
            .unwrap();
        let want = ((raw * (0.5 / 20.0)).unwrap().tanh().unwrap() * 20.0).unwrap();
        crate::testing::assert_close(
            &stage
                .logits(&h)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .to_vec2()
                .unwrap(),
            &want.squeeze(0).unwrap().to_vec2().unwrap(),
        );
    }

    #[test]
    fn a_muse_glimmer_block_without_a_post_norm_is_refused() {
        struct Without(GgufFile);
        impl TensorSource for Without {
            fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
                self.0.metadata()
            }
            fn has(&self, name: &str) -> bool {
                !name.ends_with("post_ffw_norm.weight") && self.0.has(name)
            }
            fn tensor(&mut self, name: &str) -> Result<QTensor> {
                ensure!(self.has(name), "no tensor {name}");
                self.0.tensor(name)
            }
            fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
                self.0.expert(name, expert)
            }
        }
        let (_file, source, cfg, rotary) = tiny_glimmer("glimmer-cut");
        let error = Block::load(&mut Without(source), &cfg, &rotary, 0)
            .map(|_| ())
            .unwrap_err();
        assert!(format!("{error:#}").contains("post_ffw_norm"), "{error:#}");
    }

    #[test]
    fn expert_pieces_skip_the_dense_blocks() {
        let glm = config_of(&crate::testing::tiny_mla_gguf());
        let pieces: Vec<(u32, u32)> = glm.expert_pieces(0..2, 0..8).collect();
        assert_eq!(pieces, (0..8).map(|e| (1, e)).collect::<Vec<_>>());
        assert_eq!(glm.expert_pieces(0..1, 0..8).count(), 0);
        let qwen = config_of(&crate::testing::tiny_moe_gguf());
        assert_eq!(
            qwen.expert_pieces(0..2, 2..4).collect::<Vec<_>>(),
            [(0, 2), (0, 3), (1, 2), (1, 3)]
        );
        let dense = ModelConfig::from_metadata(&metadata("qwen3", None)).unwrap();
        assert_eq!(dense.expert_pieces(0..48, 0..8).count(), 0);
    }

    #[test]
    fn only_dense_models_can_use_the_ggml_trunk() {
        let dense = ModelConfig::from_metadata(&metadata("qwen3", None)).unwrap();
        let moe = ModelConfig::from_metadata(&metadata("qwen3moe", Some((128, 8)))).unwrap();
        let mla = config_of(&crate::testing::tiny_mla_gguf());
        assert!(dense.is_dense() && !moe.is_dense() && !mla.is_dense());
    }

    #[test]
    fn a_latent_layer_caches_one_row_per_position() {
        let mut cfg = config_of(&crate::testing::tiny_mla_gguf());
        assert_eq!(cfg.layer_cache_bytes_per_position(), (64 + 32) * 2);
        // GLM-4.7-Flash: 512 + 64 values per block, 47 blocks.
        cfg.mla = Some(MlaDims {
            q_lora: 768,
            kv_lora: 512,
            nope: 192,
            rope: 64,
            value: 256,
            rotated: true,
            gated: false,
        });
        assert_eq!(cfg.layer_cache_bytes_per_position(), 1152);
        assert_eq!(47 * cfg.layer_cache_bytes_per_position(), 54_144);
    }

    #[test]
    fn qwen35moe_reads_linear_and_full_attention_layers() {
        let cfg = config_of(&crate::testing::tiny_qwen35_gguf());
        assert_eq!(cfg.num_layers, 4);
        assert_eq!((cfg.head_dim, cfg.rope_dim), (64, 32));
        assert!(
            cfg.qk_norm
                && cfg.post_attention_norm
                && !cfg.attn_gate
                && cfg.shared_gate
                && cfg.output_gate == Some(OutputGate::Sigmoid)
        );
        assert_eq!(cfg.routing, Routing::Softmax { normalize: true });
        assert_eq!((cfg.shared_experts, cfg.leading_dense), (1, 0));
        let linear = cfg.linear.unwrap();
        assert_eq!(
            (
                linear.conv_kernel,
                linear.state,
                linear.k_heads,
                linear.v_heads
            ),
            (4, 32, 2, 4)
        );
        assert_eq!((linear.inner, linear.interval), (128, 4));
        // Three linear blocks, then a full one.
        assert_eq!(
            (0..4).map(|i| cfg.is_linear(i)).collect::<Vec<_>>(),
            [true, true, true, false]
        );
        assert_eq!(cfg.cached_layers(0..4), 1);
        assert_eq!(cfg.cached_layers(0..3), 0);
        // Only the full block grows with the conversation.
        assert_eq!(cfg.layer_cache_bytes_per_position(), 2 * 2 * 64 * 2);
        // conv 3 x 256 + delta 4 x 32 x 32, in f32, for each linear block.
        assert_eq!(linear.state_bytes(), (3 * 256 + 4 * 32 * 32) * 4);
        assert_eq!(cfg.fixed_state_bytes(0..4), 3 * linear.state_bytes());
        assert!(!cfg.is_dense());
    }

    /// The real model: 40 blocks, 30 linear and 10 full, as the plan counts.
    #[test]
    fn the_real_qwen35_numbers_add_up() {
        let linear = LinearDims {
            conv_kernel: 4,
            state: 128,
            k_heads: 16,
            v_heads: 32,
            inner: 4096,
            interval: 4,
        };
        let mut cfg = config_of(&crate::testing::tiny_qwen35_gguf());
        cfg.num_layers = 40;
        cfg.linear = Some(linear);
        cfg.num_kv_heads = 2;
        cfg.head_dim = 256;
        assert_eq!(cfg.cached_layers(0..40), 10);
        assert_eq!(cfg.layer_cache_bytes_per_position() * 10, 20_480);
        // About 62 MiB for the 30 linear blocks.
        let fixed = cfg.fixed_state_bytes(0..40);
        assert_eq!(fixed, 30 * (3 * 8192 + 32 * 128 * 128) * 4);
        assert!((62..=63).contains(&(fixed >> 20)), "{} MiB", fixed >> 20);
    }

    #[test]
    fn a_linear_layer_caches_its_recurrent_state() {
        let file = TempFile::new("qwen35-state", &crate::testing::tiny_qwen35_gguf());
        let stage = load(
            &file.0,
            StageSpec::full(&config_of(&crate::testing::tiny_qwen35_gguf())),
        );
        let mut cache = stage.new_cache();
        stage
            .forward_layers(
                &stage.embed(&[3, 1, 4, 1, 5]).unwrap(),
                0,
                &mut cache,
                &NoExperts,
                0..4,
            )
            .unwrap();
        assert_eq!(cache.len(), 5);
        let linear = stage.config().linear.unwrap();
        let state = linear.state_bytes();
        // Marks of a call of `l` positions kept by each linear block: `l + 1`
        // copies of `delta` (the state before the call and after each
        // position), the `conv` before the call, and the `l` conv inputs.
        let marks = |l: u64| {
            let conv = (linear.conv_kernel - 1) as u64 * linear.conv_channels() as u64 * 4;
            let delta = linear.v_heads as u64 * linear.state as u64 * linear.state as u64 * 4;
            let inputs = linear.conv_channels() as u64 * 4;
            (l + 1) * delta + conv + l * inputs
        };
        // Three linear blocks, plus the full block's k and v reserved in f16
        // (one granule of positions, 2 kv heads of 64) and each linear block's
        // marks of the 5-position call.
        assert_eq!(
            cache.bytes(),
            3 * state + 3 * marks(5) + 2 * 2 * crate::kv::GRANULE as u64 * 64 * 2
        );
        // The cache of a longer conversation takes no more of the linear
        // blocks' fixed state; their marks now cover the last call (2
        // positions) instead.
        stage
            .forward_layers(
                &stage.embed(&[2, 7]).unwrap(),
                5,
                &mut cache,
                &NoExperts,
                0..4,
            )
            .unwrap();
        assert_eq!(cache.len(), 7);
        assert_eq!(
            cache.bytes(),
            3 * state + 3 * marks(2) + 2 * 2 * crate::kv::GRANULE as u64 * 64 * 2
        );
        // A linear layer keeps no history: rolling back is refused.
        assert!(cache.truncate(3).is_err());
    }

    /// The tiny model in `gguf` as two stages, cut at every layer, gives what
    /// it gives whole.
    fn assert_split_matches_whole(gguf: &[u8], name: &str) {
        assert_split_at_matches_whole(gguf, name, 2);
    }

    /// The tiny model in `gguf` as two stages, the second starting at layer
    /// `cut`, gives what it gives whole.
    fn assert_split_at_matches_whole(gguf: &[u8], name: &str, cut: usize) {
        let file = TempFile::new(name, gguf);
        let cfg = config_of(gguf);
        let layers = cfg.num_layers;
        let all = 0..cfg.expert_count as u32;
        let part = |layers: Range<usize>| {
            load(
                &file.0,
                StageSpec {
                    layers,
                    embed: false,
                    head: false,
                    experts: all.clone(),
                },
            )
        };
        let whole = load(&file.0, StageSpec::full(&cfg));
        let tokens = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let embedded = whole.embed(&tokens).unwrap();
        let mut one = whole.new_cache();
        let want = whole
            .forward_layers(&embedded, 0, &mut one, &NoExperts, 0..layers)
            .unwrap();
        assert!(
            want.abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
                > 0.0
        );
        // The gemma4 tests name the one cut that works for their shared tail.
        let cuts = if cfg.gemma.is_some() {
            vec![cut]
        } else {
            (1..layers).collect()
        };
        for cut in cuts {
            let (first, second) = (part(0..cut), part(cut..layers));
            let (mut a, mut b) = (first.new_cache(), second.new_cache());
            let mid = first
                .forward_layers(&embedded, 0, &mut a, &NoExperts, 0..cut)
                .unwrap();
            assert_eq!(mid.dim(2).unwrap(), cfg.width_entering(cut), "cut {cut}");
            let got = second
                .forward_layers(&mid, 0, &mut b, &NoExperts, cut..layers)
                .unwrap();
            assert_eq!(bits(&want), bits(&got), "cut at layer {cut}");
        }
    }

    /// The tiny `gemma4` models as two stages give what they give whole: any cut
    /// in the MoE one, and in the dense one only before the shared tail.
    #[test]
    fn split_gemma4_stages_match_the_whole_model() {
        assert_split_at_matches_whole(&crate::testing::tiny_gemma4_moe_gguf(), "gemma4-moe", 3);
        assert_split_at_matches_whole(&crate::testing::tiny_gemma4_dense_gguf(), "gemma4-dense", 1);
    }

    /// A stage with every layer of the tiny dense `gemma4` model, in a file of its own.
    fn gemma_dense() -> (Stage, TempFile) {
        let gguf = crate::testing::tiny_gemma4_dense_gguf();
        let file = TempFile::new(
            &format!("gemma4-stage-{:?}", std::thread::current().id()),
            &gguf,
        );
        let stage = load(&file.0, StageSpec::full(&config_of(&gguf)));
        (stage, file)
    }

    #[test]
    fn a_gemma4_dense_stage_embeds_a_wide_stream_and_predicts_from_it() {
        let (stage, _f) = gemma_dense();
        let stream = stage.embed(&[1, 2, 3]).unwrap();
        assert_eq!(stream.dims(), &[1, 3, 16 + 4 * 6]);
        let out = stage
            .forward(&stream, 0, &mut stage.new_cache(), &NoExperts)
            .unwrap();
        assert_eq!(out.dims(), stream.dims());
        assert_eq!(stage.logits(&out).unwrap().dims(), &[1, 3, 32]);
        assert_eq!(stage.predict(&out).unwrap().len(), 3);
    }

    #[test]
    fn gemma4_embeddings_are_scaled_by_the_square_root_of_the_width() {
        let gguf = crate::testing::tiny_gemma4_dense_gguf();
        let file = TempFile::new("gemma4-embed-scale", &gguf);
        let stage = load(&file.0, StageSpec::full(&config_of(&gguf)));
        let hidden = crate::ple::hidden_of(&stage.embed(&[5]).unwrap(), 16).unwrap();
        let table = GgufFile::open(&file.0)
            .unwrap()
            .tensor("token_embd.weight")
            .unwrap();
        let row = table
            .dequantize(&Device::Cpu)
            .unwrap()
            .narrow(0, 5, 1)
            .unwrap();
        assert_eq!(
            bits(&hidden.squeeze(0).unwrap()),
            bits(&(row * 4.0).unwrap())
        );
    }

    #[test]
    fn gemma4_logits_are_soft_capped_and_keep_their_order() {
        let (stage, _f) = gemma_dense();
        let stream = stage.embed(&[7, 8, 9, 10]).unwrap();
        let out = stage
            .forward(&stream, 0, &mut stage.new_cache(), &NoExperts)
            .unwrap();
        let logits = stage.logits(&out).unwrap();
        let values = logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(values.iter().all(|v| v.abs() < 30.0), "{values:?}");
        assert_eq!(
            argmax_tokens(&logits).unwrap(),
            stage.predict(&out).unwrap()
        );
    }

    #[test]
    fn a_stage_cut_inside_the_shared_tail_is_refused() {
        let gguf = crate::testing::tiny_gemma4_dense_gguf();
        let file = TempFile::new("gemma4-tail", &gguf);
        let spec = |layers: Range<usize>| StageSpec {
            layers,
            embed: false,
            head: false,
            experts: 0..0,
        };
        let mut source = GgufFile::open(&file.0).unwrap();
        let err = Stage::load(&mut source, spec(3..6), &Device::Cpu)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("share the keys of layer"), "{err}");
        assert!(Stage::load(&mut source, spec(1..6), &Device::Cpu).is_ok());
        // Running only part of a stage that holds the tail is refused too.
        let stage = load(&file.0, spec(1..6));
        let stream = Tensor::zeros((1, 2, 16 + 24), DType::F32, &Device::Cpu).unwrap();
        let err = stage
            .forward_layers(&stream, 0, &mut stage.new_cache(), &NoExperts, 3..6)
            .unwrap_err()
            .to_string();
        assert!(err.contains("share the keys of layer"), "{err}");
    }

    #[test]
    fn a_long_prefill_with_shared_keys_equals_token_by_token() {
        // Window 4: twelve positions in one chunk against twelve calls of one. A
        // layer whose keys others read keeps all of them, not a ring.
        let (stage, _f) = gemma_dense();
        let tokens: Vec<u32> = (1..13).collect();
        let stream = stage.embed(&tokens).unwrap();
        let chunk = stage
            .forward(&stream, 0, &mut stage.new_cache(), &NoExperts)
            .unwrap();
        let mut cache = stage.new_cache();
        let mut alone = Vec::new();
        for i in 0..tokens.len() {
            let one = stream.narrow(1, i, 1).unwrap();
            alone.push(stage.forward(&one, i, &mut cache, &NoExperts).unwrap());
        }
        let gap = relative_gap(&chunk, &Tensor::cat(&alone, 1).unwrap());
        assert!(gap < 5e-3, "{gap}");
        assert_eq!(cache.len(), 12);
    }

    #[test]
    fn truncating_a_gemma4_cache_equals_recomputing() {
        let (stage, _f) = gemma_dense();
        let tokens: Vec<u32> = (1..11).collect();
        let stream = stage.embed(&tokens).unwrap();
        let fresh = stage
            .forward(&stream, 0, &mut stage.new_cache(), &NoExperts)
            .unwrap();
        let mut cache = stage.new_cache();
        stage.forward(&stream, 0, &mut cache, &NoExperts).unwrap();
        assert!(cache.reaches(0..6, 10));
        // Back to position 6 on the same cache, and the last four again.
        let redone = stage
            .forward(&stream.narrow(1, 6, 4).unwrap(), 6, &mut cache, &NoExperts)
            .unwrap();
        let gap = relative_gap(&fresh.narrow(1, 6, 4).unwrap(), &redone);
        assert!(gap < 5e-3, "{gap}");
        cache.truncate(3).unwrap();
        assert_eq!(cache.len(), 3);
    }

    #[test]
    fn a_stream_of_the_wrong_width_is_an_error() {
        let (stage, _f) = gemma_dense();
        let narrow = Tensor::zeros((1, 2, 16), DType::F32, &Device::Cpu).unwrap();
        let err = stage
            .forward(&narrow, 0, &mut stage.new_cache(), &NoExperts)
            .unwrap_err()
            .to_string();
        assert!(err.contains("40") && err.contains("16"), "{err}");
    }

    /// The tiny Qwen3.5 as two stages gives what it gives whole.
    #[test]
    fn split_qwen35_stages_match_the_whole_model() {
        assert_split_matches_whole(&crate::testing::tiny_qwen35_gguf(), "qwen35-split");
    }

    /// The tiny Hy3 with its dense block and its MoE block split into two stages.
    #[test]
    fn split_hy_v3_stages_match_the_whole_model() {
        assert_split_matches_whole(&crate::testing::tiny_hy3_gguf(), "hy3-split");
    }

    /// The tiny wide Qwen3.5-122B as two stages gives what it gives whole.
    #[test]
    fn split_qwen35_wide_stages_match_the_whole_model() {
        assert_split_matches_whole(
            &crate::testing::tiny_qwen35_wide_gguf(),
            "qwen35-wide-split",
        );
    }

    /// The tiny 512-expert Qwen3.5-397B (10 used) as two stages gives what it gives
    /// whole: no router index or expert mask assumes at most 256 experts.
    #[test]
    fn tiny_qwen35_512_experts_routes_ten() {
        let gguf = crate::testing::tiny_qwen35_many_experts_gguf();
        let cfg = config_of(&gguf);
        assert_eq!((cfg.expert_count, cfg.expert_used_count), (512, 10));
        assert_split_matches_whole(&gguf, "qwen35-512-experts-split");
    }

    /// Wide Qwen3.5-122B linear state dimensions: 4 v heads per k head,
    /// delta matrix has `v_heads * state * state * 4` bytes.
    #[test]
    fn wide_linear_state_has_v_heads_times_dk_times_dv() {
        let cfg = config_of(&crate::testing::tiny_qwen35_wide_gguf());
        let linear = cfg.linear.unwrap();
        assert_eq!(linear.v_heads, 4 * linear.k_heads);
        assert_eq!(
            linear.state_bytes(),
            ((4 - 1) * (2 * 2 * 32 + 8 * 32) + 8 * 32 * 32) * 4
        );
    }

    /// Marks of a stage's linear blocks live in each block's `Recurrent` state,
    /// so a stage holding layers 0..2 sums marks only of its own 2 linear blocks.
    #[test]
    fn stage_marks_count_only_its_own_linear_blocks() {
        let gguf = crate::testing::tiny_qwen35_wide_gguf();
        let file = TempFile::new("qwen35-wide-marks", &gguf);
        let full_cfg = config_of(&gguf);
        let spec = StageSpec {
            layers: 0..2,
            embed: true,
            head: false,
            experts: 0..full_cfg.expert_count as u32,
        };
        let stage = load(&file.0, spec);
        let mut cache = stage.new_cache();
        stage
            .forward_layers(
                &stage.embed(&[3, 1, 4, 1, 5]).unwrap(),
                0,
                &mut cache,
                &NoExperts,
                0..2,
            )
            .unwrap();
        assert_eq!(cache.len(), 5);
        let linear = stage.config().linear.unwrap();
        let state = linear.state_bytes();
        let marks = |l: u64| {
            let conv_state = (linear.conv_kernel - 1) as u64 * linear.conv_channels() as u64 * 4;
            let delta = state - conv_state;
            let inputs = linear.conv_channels() as u64 * 4;
            (l + 1) * delta + conv_state + l * inputs
        };
        // Stage 0..2 has exactly 2 linear blocks (layers 0 and 1).
        assert_eq!(cache.bytes(), 2 * state + 2 * marks(5));
    }

    #[test]
    fn minicpm5_moe_reads_gqa_gate_and_sigmoid_router() {
        let cfg = config_of(&crate::testing::tiny_minicpm5_gguf());
        assert_eq!((cfg.num_layers, cfg.hidden_size), (2, 256));
        assert_eq!(
            (cfg.num_kv_heads, cfg.head_dim, cfg.rope_dim),
            (2, 128, 128)
        );
        assert!(!cfg.qk_norm && !cfg.post_attention_norm);
        assert!(cfg.attn_gate && !cfg.shared_gate);
        assert_eq!(
            cfg.routing,
            Routing::SigmoidBias {
                scale: 3.66,
                normalize: true
            }
        );
        assert_eq!(cfg.leading_dense, 1);
        assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1));
        assert_eq!(cfg.layer_cache_bytes_per_position(), 2 * 2 * 128 * 2);
    }

    /// The tiny MiniCPM5 model on the GPU gives the same logits as on the CPU.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn minicpm5_forward_matches_cpu_and_gpu() {
        use crate::moe::NoExperts;
        use crate::source::OnDevice;
        use crate::testing::{TempFile, relative_gap, tiny_minicpm5_gguf};

        const LOGITS_TOLERANCE: f32 = 1e-3;

        let gpu = crate::testing::gpu();
        let file = TempFile::new("minicpm5-gpu", &tiny_minicpm5_gguf());
        let cfg = config_of(&tiny_minicpm5_gguf());
        let spec = StageSpec::full(&cfg);
        let on = |device: &Device| {
            let mut gguf = GgufFile::open(&file.0).unwrap();
            let mut source = OnDevice {
                inner: &mut gguf,
                device,
            };
            Stage::load(&mut source, spec.clone(), device).unwrap()
        };
        let (cpu, gpu_stage) = (on(&Device::Cpu), on(&gpu));
        let tokens = [3u32, 1, 4];
        let embedded = cpu.embed(&tokens).unwrap();
        let mut cpu_cache = cpu.new_cache();
        let mut gpu_cache = gpu_stage.new_cache();
        let cpu_h = cpu
            .forward_layers(&embedded, 0, &mut cpu_cache, &NoExperts, 0..cfg.num_layers)
            .unwrap();
        let gpu_h = gpu_stage
            .forward_layers(
                &embedded.to_device(&gpu).unwrap(),
                0,
                &mut gpu_cache,
                &NoExperts,
                0..cfg.num_layers,
            )
            .unwrap();
        let want = cpu.logits(&cpu_h).unwrap();
        let got = gpu_stage.logits(&gpu_h).unwrap();
        assert!(got.device().is_cuda());
        let gap = relative_gap(&want, &got);
        println!("logits relative gap {gap}");
        assert!(gap < LOGITS_TOLERANCE, "{gap}");
    }

    /// The tiny dense `gemma4` model on the GPU gives the same logits as on the CPU.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn gemma4_dense_matches_on_gpu() {
        use crate::source::OnDevice;
        use crate::testing::{TempFile, relative_gap, tiny_gemma4_dense_gguf};

        let gpu = crate::testing::gpu();
        let file = TempFile::new("gemma4-gpu", &tiny_gemma4_dense_gguf());
        let cfg = config_of(&tiny_gemma4_dense_gguf());
        let spec = StageSpec::full(&cfg);
        let on = |device: &Device| {
            let mut gguf = GgufFile::open(&file.0).unwrap();
            let mut source = OnDevice {
                inner: &mut gguf,
                device,
            };
            Stage::load(&mut source, spec.clone(), device).unwrap()
        };
        let (cpu, gpu_stage) = (on(&Device::Cpu), on(&gpu));
        let embedded = cpu.embed(&[3u32, 1, 4]).unwrap();
        let cpu_h = cpu
            .forward(&embedded, 0, &mut cpu.new_cache(), &NoExperts)
            .unwrap();
        let gpu_h = gpu_stage
            .forward(
                &embedded.to_device(&gpu).unwrap(),
                0,
                &mut gpu_stage.new_cache(),
                &NoExperts,
            )
            .unwrap();
        let gap = relative_gap(
            &cpu.logits(&cpu_h).unwrap(),
            &gpu_stage.logits(&gpu_h).unwrap(),
        );
        assert!(gap < 1e-3, "{gap}");
    }

    #[test]
    fn a_qwen_config_routes_by_softmax_and_has_no_leading_dense_blocks() {
        let cfg = config_of(&crate::testing::tiny_moe_gguf());
        assert_eq!(cfg.routing, Routing::Softmax { normalize: true });
        assert_eq!((cfg.leading_dense, cfg.shared_experts), (0, 0));
        assert_eq!(cfg.mla, None);
        assert!(cfg.is_moe_layer(0) && cfg.is_moe_layer(1));
    }

    #[test]
    fn qwen35_dense_reads_a_dense_ffn_and_a_swish_gate() {
        let cfg = config_of(&crate::testing::tiny_qwen35_dense_gguf());
        assert_eq!(cfg.num_layers, 4);
        assert_eq!(cfg.expert_count, 0);
        assert_eq!(cfg.output_gate, Some(OutputGate::Silu));
        assert!((0..4).all(|i| !cfg.is_moe_layer(i)));
        let linear = cfg.linear.unwrap();
        assert_eq!(linear.v_heads, 3 * linear.k_heads);
        // Three linear blocks, then a full one, as in the MoE shape.
        assert_eq!(
            (0..4).map(|i| cfg.is_linear(i)).collect::<Vec<_>>(),
            [true, true, true, false]
        );
        assert!(cfg.qk_norm && cfg.post_attention_norm);
        assert!(!cfg.is_dense());
    }

    /// `qwen35moe` (Qwen3.5) declares no gate type: it keeps its sigmoid gate.
    #[test]
    fn a_qwen35_without_gate_type_keeps_sigmoid() {
        let cfg = config_of(&crate::testing::tiny_qwen35_gguf());
        assert_eq!(cfg.output_gate, Some(OutputGate::Sigmoid));
    }

    #[test]
    fn an_unknown_gate_type_is_rejected() {
        let content = gguf_file::Content::read(&mut std::io::Cursor::new(
            crate::testing::tiny_qwen35_dense_gguf(),
        ))
        .unwrap();
        let mut m = content.metadata;
        m.insert(
            "qwen35.attention.output_gate_type".into(),
            gguf_file::Value::String("gelu".into()),
        );
        let err = ModelConfig::from_metadata(&m).unwrap_err().to_string();
        assert!(err.contains("unsupported output_gate_type"), "{err}");
    }

    /// The tiny dense Qwen3.8 (`qwen35`) as two stages gives what it gives whole.
    #[test]
    fn split_qwen35_dense_stages_match_the_whole_model() {
        assert_split_matches_whole(
            &crate::testing::tiny_qwen35_dense_gguf(),
            "qwen35-dense-split",
        );
    }

    #[test]
    fn hy_v3_reads_gqa_qk_norm_and_sigmoid_bias_router() {
        let cfg = config_of(&crate::testing::tiny_hy3_gguf());
        assert_eq!((cfg.num_layers, cfg.hidden_size), (2, 256));
        assert_eq!(
            (cfg.num_kv_heads, cfg.head_dim, cfg.rope_dim),
            (2, 128, 128)
        );
        assert!(cfg.qk_norm && !cfg.post_attention_norm);
        assert!(!cfg.attn_gate && !cfg.shared_gate && cfg.bare_router_bias);
        assert_eq!(
            cfg.routing,
            Routing::SigmoidBias {
                scale: 2.826,
                normalize: true
            }
        );
        assert_eq!((cfg.leading_dense, cfg.shared_experts), (1, 1));
        assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1));
    }

    /// The values of the real Hy3 header: 81 blocks of which one is the MTP block.
    #[test]
    fn hy_v3_real_header_values_give_80_layers_and_327680_cache_bytes() {
        use gguf_file::Value;
        let mut m = metadata("hy_v3", Some((192, 8)));
        for (key, value) in [
            ("block_count", Value::U32(81)),
            ("nextn_predict_layers", Value::U32(1)),
            ("embedding_length", Value::U32(4096)),
            ("attention.head_count", Value::U32(64)),
            ("attention.head_count_kv", Value::U32(8)),
            ("context_length", Value::U32(262_144)),
            ("expert_gating_func", Value::U32(2)),
            ("expert_weights_scale", Value::F32(2.826)),
            ("expert_weights_norm", Value::Bool(true)),
        ] {
            m.insert(format!("hy_v3.{key}"), value);
        }
        let cfg = ModelConfig::from_metadata(&m).unwrap();
        assert_eq!((cfg.num_layers, cfg.max_positions()), (80, 262_144));
        assert_eq!(cfg.cache_bytes(0..cfg.num_layers, 1), 327_680);
        assert_eq!(cfg.expert_pieces(0..80, 0..192).count(), 79 * 192);
        assert_eq!(cfg.fixed_state_bytes(0..80), 0);
    }

    /// A `hy_v3` file that declares its dense blocks and shared experts is
    /// believed: the defaults are only for the keys the 299B GGUF leaves out.
    #[test]
    fn hy_v3_header_keys_override_the_defaults() {
        use gguf_file::Value;
        let mut m = metadata("hy_v3", Some((128, 8)));
        for (key, value) in [
            ("expert_gating_func", Value::U32(2)),
            ("expert_weights_scale", Value::F32(2.826)),
            ("expert_weights_norm", Value::Bool(true)),
            ("leading_dense_block_count", Value::U32(2)),
            ("expert_shared_count", Value::U32(3)),
        ] {
            m.insert(format!("hy_v3.{key}"), value);
        }
        let cfg = ModelConfig::from_metadata(&m).unwrap();
        assert_eq!((cfg.leading_dense, cfg.shared_experts), (2, 3));
        assert!(!cfg.is_moe_layer(1) && cfg.is_moe_layer(2));
    }

    #[test]
    fn hy_v3_without_sigmoid_gating_is_refused() {
        let mut m = metadata("hy_v3", Some((192, 8)));
        m.insert("hy_v3.expert_gating_func".into(), gguf_file::Value::U32(1));
        let err = ModelConfig::from_metadata(&m).unwrap_err().to_string();
        assert!(err.contains("unsupported expert_gating_func 1"), "{err}");
    }

    #[test]
    fn an_unknown_gating_function_is_refused() {
        let content =
            gguf_file::Content::read(&mut std::io::Cursor::new(crate::testing::tiny_mla_gguf()))
                .unwrap();
        let mut m = content.metadata;
        m.insert(
            "deepseek2.expert_gating_func".into(),
            gguf_file::Value::U32(1),
        );
        let err = ModelConfig::from_metadata(&m).unwrap_err().to_string();
        assert!(err.contains("expert_gating_func"), "{err}");
    }

    #[test]
    fn the_config_reads_dense_and_moe_architectures() {
        let dense = ModelConfig::from_metadata(&metadata("qwen3", None)).unwrap();
        assert_eq!((dense.num_layers, dense.hidden_size), (48, 2048));
        assert_eq!((dense.expert_count, dense.expert_used_count), (0, 0));

        let moe = ModelConfig::from_metadata(&metadata("qwen3moe", Some((128, 8)))).unwrap();
        assert_eq!((moe.num_layers, moe.hidden_size), (48, 2048));
        assert_eq!((moe.expert_count, moe.expert_used_count), (128, 8));
        assert_eq!(moe.head_dim, 128);

        let err = ModelConfig::from_metadata(&metadata("gpt2", None)).unwrap_err();
        assert!(err.to_string().contains("gpt2"), "{err}");
    }

    // ---- The tiny GLM model (`deepseek2`: latent attention, block 0 dense) ----

    /// A stage of the tiny GLM model, loaded from a file of its own.
    fn glm(spec: StageSpec) -> Stage {
        static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("iamule-glm-{}-{n}.gguf", std::process::id()));
        std::fs::write(&path, crate::testing::tiny_mla_gguf()).unwrap();
        let stage = load(&path, spec);
        let _ = std::fs::remove_file(&path);
        stage
    }

    /// The blocks `layers` of the tiny GLM model, with experts `experts`.
    fn glm_blocks(layers: Range<usize>, experts: Range<u32>) -> Stage {
        glm(StageSpec {
            layers,
            embed: false,
            head: false,
            experts,
        })
    }

    /// Arbitrary tokens of the tiny vocabulary.
    const GLM_PROMPT: &[u32] = &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8];

    #[test]
    fn split_glm_stages_match_the_whole_model() {
        let all = 0..crate::testing::TINY_EXPERTS;
        let mut whole = glm(StageSpec {
            layers: 0..2,
            embed: true,
            head: true,
            experts: all.clone(),
        });
        let (first, second) = (glm_blocks(0..1, all.clone()), glm_blocks(1..2, all));
        let (mut whole_cache, mut first_cache, mut second_cache) =
            (whole.new_cache(), first.new_cache(), second.new_cache());

        let (expected, _) = block_on(generate(&mut whole, GLM_PROMPT, 8, &[])).unwrap();

        let mut tokens = GLM_PROMPT.to_vec();
        let mut offset = 0;
        let mut out = Vec::new();
        for _ in 0..8 {
            let embedded = whole.embed(&tokens[offset..]).unwrap();
            let want = whole
                .forward(&embedded, offset, &mut whole_cache, &NoExperts)
                .unwrap();
            let h = first
                .forward(&embedded, offset, &mut first_cache, &NoExperts)
                .unwrap();
            let h = second
                .forward(&h, offset, &mut second_cache, &NoExperts)
                .unwrap();
            assert_eq!(bits(&h), bits(&want), "at {offset}");
            let next = *whole.predict(&h).unwrap().last().unwrap();
            offset = tokens.len();
            tokens.push(next);
            out.push(next);
        }
        assert_eq!(out, expected);
    }

    #[test]
    fn a_glm_position_is_computed_the_same_however_tokens_are_batched() {
        let model = glm(StageSpec {
            layers: 0..2,
            embed: true,
            head: false,
            experts: 0..crate::testing::TINY_EXPERTS,
        });
        let n = GLM_PROMPT.len();
        let next: &[u32] = &[7, 0, 31, 2, 2, 18, 4, 9, 11];
        let run = |chunks: &[usize]| -> Vec<Vec<u32>> {
            let mut cache = model.new_cache();
            let h = model.embed(GLM_PROMPT).unwrap();
            model.forward(&h, 0, &mut cache, &NoExperts).unwrap();
            let mut at = 0;
            let mut rows = Vec::new();
            for &len in chunks {
                let h = model.embed(&next[at..at + len]).unwrap();
                let out = model.forward(&h, n + at, &mut cache, &NoExperts).unwrap();
                for r in 0..len {
                    rows.push(bits(&out.narrow(1, r, 1).unwrap()));
                }
                at += len;
            }
            rows
        };
        let one_by_one = run(&[1; 9]);
        for chunks in [vec![9], vec![1, 8], vec![8, 1], vec![4, 5], vec![2, 3, 4]] {
            assert!(run(&chunks) == one_by_one, "split {chunks:?} differs");
        }
    }

    // ---- The tiny `glm5-next` model (KDA, DSA, hyper-connections) ----

    /// A stage of the tiny `glm5-next` model, loaded from a file of its own.
    fn glm5(spec: StageSpec) -> Stage {
        let (file, ..) = crate::testing::open_tiny_glm5_next("glm5-next");
        load(&file.0, spec)
    }

    fn glm5_whole() -> Stage {
        glm5(StageSpec {
            layers: 0..4,
            embed: true,
            head: true,
            experts: 0..4,
        })
    }

    #[test]
    fn maxwell_moe_config_reads_hyper_and_dense_gqa() {
        let cfg = config_of(&crate::testing::tiny_maxwell_moe_gguf());
        assert_eq!(
            cfg.hyper,
            Some(HyperDims {
                streams: 4,
                mixing: HyperMixing::SinkhornDsv4 {
                    iterations: 20,
                    eps: 1e-6_f32 as f64
                }
            })
        );
        assert!(cfg.mla.is_none() && cfg.indexer.is_none() && cfg.kda.is_none());
        assert_eq!((cfg.head_dim, cfg.rope_dim), (128, 128));
        assert!(cfg.qk_norm && !cfg.post_attention_norm);
        assert_eq!(cfg.shared_experts, 1);
        assert_eq!(cfg.leading_dense, 1);
        assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1));
        assert!(matches!(
            cfg.routing,
            Routing::SigmoidBias {
                normalize: true,
                ..
            }
        ));
        // Attention is dense and the indexer is ignored: the context is the model's own.
        assert_eq!(cfg.max_positions, 4096);
    }

    #[test]
    fn maxwell_moe_context_stops_where_the_maker_turns_sparse() {
        let mut metadata = gguf_file::Content::read(&mut std::io::Cursor::new(
            crate::testing::tiny_maxwell_moe_gguf(),
        ))
        .unwrap()
        .metadata;
        metadata.insert(
            "maxwell-moe.context_length".into(),
            gguf_file::Value::U32(262_144),
        );
        let cfg = ModelConfig::from_metadata(&metadata).unwrap();
        assert_eq!(cfg.max_positions, MAXWELL_DENSE_CONTEXT);
    }

    #[test]
    fn maxwell_moe_with_the_wrong_stream_count_is_refused() {
        let mut metadata = gguf_file::Content::read(&mut std::io::Cursor::new(
            crate::testing::tiny_maxwell_moe_gguf(),
        ))
        .unwrap()
        .metadata;
        metadata.insert(
            "maxwell-moe.hyper_connection.count".into(),
            gguf_file::Value::U32(2),
        );
        let err = ModelConfig::from_metadata(&metadata).unwrap_err();
        assert!(err.to_string().contains("hyper_connection.count"), "{err}");
    }

    #[test]
    fn a_maxwell_moe_stage_generates() {
        let gguf = crate::testing::tiny_maxwell_moe_gguf();
        let file = TempFile::new("maxwell-moe", &gguf);
        let mut stage = load(
            &file.0,
            StageSpec {
                layers: 0..2,
                embed: true,
                head: true,
                experts: 0..8,
            },
        );
        let h = stage.embed(&[3, 5]).unwrap();
        assert_eq!(h.dims(), [1, 2, 4 * 256]);
        let (tokens, _) = block_on(generate(&mut stage, &[3, 1, 4, 1, 5], 4, &[])).unwrap();
        assert_eq!(tokens.len(), 4);
        assert!(
            tokens
                .iter()
                .all(|&t| (t as usize) < crate::testing::TINY_VOCAB)
        );
    }

    #[test]
    fn maxwell_moe_split_stages_match_the_whole() {
        assert_split_matches_whole(&crate::testing::tiny_maxwell_moe_gguf(), "maxwell-split");
    }

    const GLM5_PROMPT: &[u32] = &[3, 1, 4, 1, 5, 9, 2, 6, 5];

    #[test]
    fn a_glm5_next_stage_embeds_four_equal_streams() {
        let stage = glm5_whole();
        let h = stage.embed(&[3, 5]).unwrap();
        assert_eq!(h.dims(), [1, 2, 128]);
        let hidden = stage.config().hidden_size;
        for s in 1..4 {
            assert_eq!(
                bits(&h.narrow(2, s * hidden, hidden).unwrap()),
                bits(&h.narrow(2, 0, hidden).unwrap())
            );
        }
    }

    #[test]
    fn a_glm5_next_stage_generates() {
        let mut stage = glm5_whole();
        let (tokens, _) = block_on(generate(&mut stage, &GLM5_PROMPT[..5], 6, &[])).unwrap();
        assert_eq!(tokens.len(), 6);
        assert!(
            tokens
                .iter()
                .all(|&t| (t as usize) < crate::testing::TINY_VOCAB)
        );
    }

    #[test]
    fn a_glm5_next_position_is_the_same_alone_or_in_a_chunk() {
        let stage = glm5_whole();
        let run = |chunks: &[usize]| -> Vec<Vec<u32>> {
            let mut cache = stage.new_cache();
            let (mut at, mut rows) = (0, Vec::new());
            for &len in chunks {
                let h = stage.embed(&GLM5_PROMPT[at..at + len]).unwrap();
                let out = stage.forward(&h, at, &mut cache, &NoExperts).unwrap();
                let logits = stage.logits(&out).unwrap();
                for r in 0..len {
                    rows.push(bits(&logits.narrow(1, r, 1).unwrap()));
                }
                at += len;
            }
            rows
        };
        let one_by_one = run(&[1; 9]);
        for chunks in [vec![9], vec![4, 5], vec![1, 8], vec![8, 1]] {
            assert!(run(&chunks) == one_by_one, "split {chunks:?} differs");
        }
    }

    #[test]
    fn split_glm5_next_stages_match_the_whole_model() {
        assert_split_matches_whole(&crate::testing::tiny_glm5_next_gguf(), "glm5-next-split");
    }

    #[test]
    fn a_glm5_next_config_counts_the_nextn_block_out_of_the_trunk() {
        let cfg = config_of(&crate::testing::tiny_glm5_next_mtp_gguf());
        assert_eq!((cfg.num_layers, cfg.nextn_layers), (4, 1));
        assert!(!cfg.is_kda(4) && cfg.is_moe_layer(4));
        assert_eq!(
            (cfg.clamp_exp(3), cfg.clamp_exp(4)),
            (Some(10.0), Some(6.0))
        );
        assert_eq!(
            config_of(&crate::testing::tiny_glm5_next_gguf()).nextn_layers,
            0
        );
    }

    #[test]
    fn normed_hidden_is_what_the_head_reads() {
        let stage = glm5_whole();
        let mut cache = stage.new_cache();
        let h = stage
            .forward(
                &stage.embed(GLM5_PROMPT).unwrap(),
                0,
                &mut cache,
                &NoExperts,
            )
            .unwrap();
        let normed = stage.normed_hidden(&h).unwrap();
        assert_eq!(normed.dims(), [1, GLM5_PROMPT.len(), 32]);
        let by_head = stage.lm_head().unwrap().logits(&normed).unwrap();
        assert_eq!(
            crate::testing::bits(&stage.logits(&h).unwrap()),
            crate::testing::bits(&by_head)
        );
    }

    #[test]
    fn a_glm5_next_cache_reports_the_positions_its_sparse_block_reserves() {
        let stage = glm5_whole();
        let mut cache = stage.new_cache();
        stage
            .forward(
                &stage.embed(GLM5_PROMPT).unwrap(),
                0,
                &mut cache,
                &NoExperts,
            )
            .unwrap();
        assert_eq!(cache.capacity(), 64);
    }

    #[test]
    fn truncating_a_glm5_next_cache_equals_recomputing() {
        let stage = glm5_whole();
        let h = stage.embed(GLM5_PROMPT).unwrap();
        let mut cache = stage.new_cache();
        let first = stage.forward(&h, 0, &mut cache, &NoExperts).unwrap();
        // Back to 6, in the middle of a pool and inside the call, then the same positions again.
        let again = stage
            .forward(&h.narrow(1, 6, 3).unwrap(), 6, &mut cache, &NoExperts)
            .unwrap();
        assert_eq!(bits(&again), bits(&first.narrow(1, 6, 3).unwrap()));
        assert_eq!(cache.len(), 9);
    }

    #[test]
    fn warming_up_a_glm5_next_leaves_no_trace() {
        let cold = glm5_whole();
        let warm = glm5_whole();
        warm.warm_up(None).unwrap();
        assert!(
            warm.lm_cache.is_empty(),
            "warming up used the stage's own cache"
        );
        assert!(warm.time_one_position(2).unwrap() > std::time::Duration::ZERO);
        let h = cold.embed(GLM5_PROMPT).unwrap();
        let (mut cold_cache, mut warm_cache) = (cold.new_cache(), warm.new_cache());
        let err = warm
            .forward(&h, 1, &mut warm_cache, &NoExperts)
            .unwrap_err()
            .to_string();
        assert!(err.contains("beyond"), "{err}");
        assert_eq!(
            bits(&warm.forward(&h, 0, &mut warm_cache, &NoExperts).unwrap()),
            bits(&cold.forward(&h, 0, &mut cold_cache, &NoExperts).unwrap())
        );
    }

    // ---- The tiny `raon1` model (RDA, gated NoPE latent attention, Helmert mHC) ----

    fn raon_stage(spec: StageSpec) -> Stage {
        let (file, ..) = crate::testing::open_tiny_raon1("raon1");
        load(&file.0, spec)
    }

    fn raon_whole() -> Stage {
        raon_stage(StageSpec {
            layers: 0..4,
            embed: true,
            head: true,
            experts: 0..4,
        })
    }

    #[test]
    fn a_raon1_stage_generates() {
        let mut stage = raon_whole();
        let (tokens, _) = block_on(generate(&mut stage, &GLM5_PROMPT[..5], 6, &[])).unwrap();
        assert_eq!(tokens.len(), 6);
        assert!(
            tokens
                .iter()
                .all(|&t| (t as usize) < crate::testing::TINY_VOCAB)
        );
    }

    #[test]
    fn a_raon1_position_is_the_same_alone_or_in_a_chunk() {
        let stage = raon_whole();
        let run = |chunks: &[usize]| -> Vec<Vec<u32>> {
            let mut cache = stage.new_cache();
            let (mut at, mut rows) = (0, Vec::new());
            for &len in chunks {
                let h = stage.embed(&GLM5_PROMPT[at..at + len]).unwrap();
                let out = stage.forward(&h, at, &mut cache, &NoExperts).unwrap();
                let logits = stage.logits(&out).unwrap();
                for r in 0..len {
                    rows.push(bits(&logits.narrow(1, r, 1).unwrap()));
                }
                at += len;
            }
            rows
        };
        let one_by_one = run(&[1; 9]);
        for chunks in [vec![9], vec![4, 5], vec![1, 8], vec![8, 1]] {
            assert!(run(&chunks) == one_by_one, "split {chunks:?} differs");
        }
    }

    #[test]
    fn split_raon1_stages_match_the_whole_model() {
        assert_split_matches_whole(&crate::testing::tiny_raon1_gguf(), "raon1-split");
    }

    #[test]
    fn truncating_a_raon1_cache_equals_recomputing() {
        let stage = raon_whole();
        let h = stage.embed(GLM5_PROMPT).unwrap();
        let mut cache = stage.new_cache();
        let first = stage.forward(&h, 0, &mut cache, &NoExperts).unwrap();
        // Back to 6, inside the call (RDA states and latent rows), then the same positions.
        let again = stage
            .forward(&h.narrow(1, 6, 3).unwrap(), 6, &mut cache, &NoExperts)
            .unwrap();
        assert_eq!(bits(&again), bits(&first.narrow(1, 6, 3).unwrap()));
        assert_eq!(cache.len(), 9);
    }

    #[test]
    fn a_raon1_block_adds_its_effort_steering_after_the_feed_forward() {
        let (_file, mut source, cfg) = crate::testing::open_tiny_raon1("raon1-steer");
        let rotary = Arc::new(Rope::new(cfg.rope_dims(), cfg.rope_theta, &Device::Cpu).unwrap());
        let load_block = |source: &mut GgufFile, i| Block::load(source, &cfg, &rotary, i).unwrap();
        assert!(load_block(&mut source, 1).steer.is_none());
        let block = load_block(&mut source, 2);
        let steer = block.steer.clone().expect("block 2 carries steering");
        let raw: Vec<f32> = dequantized_shaped(&mut source, "blk.2.ffn_effort_steer.weight", &[32])
            .unwrap()
            .to_vec1()
            .unwrap();
        let alpha = RAON_DIRECT_ANSWER_ALPHA as f32;
        for (got, raw) in steer.to_vec1::<f32>().unwrap().iter().zip(&raw) {
            assert!((got - alpha * raw).abs() < 1e-7);
        }

        // The same block without the steering, its feed-forward output steered by
        // hand before the merge.
        let mut plain = block.clone();
        plain.steer = None;
        let Residual::Plain {
            mhc: Some(mhc),
            attn_norm,
            ffn_norm: Some(ffn_norm),
            ..
        } = &block.residual
        else {
            panic!("a raon1 block has mHC and a feed-forward norm")
        };
        let (attn_hc, ffn_hc) = &**mhc;
        let pieces = cfg.expert_pieces(2..3, 0..4);
        let bank = ExpertBank::load(&mut source, pieces, &Device::Cpu).unwrap();
        let streams = crate::testing::values(&[1, 3, cfg.residual_width()], 5, 1.0);
        let (cur, mix) = attn_hc.mix(&streams).unwrap();
        let h = block
            .attn
            .forward(
                &attn_norm.forward(&cur).unwrap(),
                0,
                &Positions::Run(0),
                &mut None,
            )
            .unwrap();
        let mid = attn_hc.merge(&h, &streams, &mix).unwrap();
        let (cur, mix) = ffn_hc.mix(&mid).unwrap();
        let h = plain
            .feed_forward(&ffn_norm.forward(&cur).unwrap(), &bank, &NoExperts)
            .unwrap();
        let want = ffn_hc
            .merge(&h.broadcast_add(&steer).unwrap(), &mid, &mix)
            .unwrap();
        let run = |block: &Block| {
            block
                .forward(
                    &streams,
                    0,
                    &Positions::Run(0),
                    &mut None,
                    &bank,
                    &NoExperts,
                )
                .unwrap()
        };
        crate::testing::assert_close(
            &run(&block).squeeze(0).unwrap().to_vec2().unwrap(),
            &want.squeeze(0).unwrap().to_vec2().unwrap(),
        );
        assert_ne!(bits(&run(&block)), bits(&run(&plain)));
    }

    #[test]
    fn a_raon1_cut_without_steering_tensors_loads_without_steering() {
        // The effort keys stay in the metadata, the tensors are gone.
        let gguf = crate::testing::tiny_raon1_gguf();
        let file = TempFile::new("raon1-cut", &gguf);
        struct Without(GgufFile);
        impl TensorSource for Without {
            fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
                self.0.metadata()
            }
            fn has(&self, name: &str) -> bool {
                !name.ends_with("ffn_effort_steer.weight") && self.0.has(name)
            }
            fn tensor(&mut self, name: &str) -> Result<QTensor> {
                self.0.tensor(name)
            }
            fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
                self.0.expert(name, expert)
            }
        }
        let mut source = Without(GgufFile::open(&file.0).unwrap());
        let cfg = ModelConfig::from_metadata(source.metadata()).unwrap();
        assert!(cfg.effort.is_some());
        let rotary = Arc::new(Rope::new(cfg.rope_dims(), cfg.rope_theta, &Device::Cpu).unwrap());
        for i in 0..4 {
            assert!(
                Block::load(&mut source, &cfg, &rotary, i)
                    .unwrap()
                    .steer
                    .is_none()
            );
        }
    }

    #[test]
    fn a_raon1_cache_counts_rda_states_and_latent_rows() {
        let cfg = config_of(&crate::testing::tiny_raon1_gguf());
        // RDA: (3*3*64 + 2*32*32) * 4 = 10496 bytes per block, three blocks.
        assert_eq!(cfg.fixed_state_bytes(0..4), 3 * 10_496);
        // One latent row of (4 + 4) values in f16 per position, one block.
        assert_eq!(cfg.cache_bytes(0..4, 10), 8 * 2 * 10);
        // The real model: 18 RDA blocks of 40 heads of 128.
        let real = KdaDims {
            conv_kernel: 4,
            head_dim: 128,
            gate_lower_bound: Some(-5.0),
            rda: true,
        };
        assert_eq!(18 * real.state_bytes(40), 50_503_680);
    }

    /// Block 0 by hand from its pieces, in the order llama.cpp builds it: mix, norm,
    /// KDA, merge, mix, norm, feed-forward, merge. It guards the wiring of `Block`.
    #[test]
    fn a_glm5_next_block_matches_its_definition() {
        let file = TempFile::new("glm5-next-block", &crate::testing::tiny_glm5_next_gguf());
        let mut source = GgufFile::open(&file.0).unwrap();
        let cfg = ModelConfig::from_metadata(source.metadata()).unwrap();
        let rotary = Arc::new(Rope::new(cfg.rope_dims(), cfg.rope_theta, &Device::Cpu).unwrap());
        let block = Block::load(&mut source, &cfg, &rotary, 0).unwrap();
        let attn_hc = HyperConnection::load(&mut source, &cfg, 0, "attn").unwrap();
        let ffn_hc = HyperConnection::load(&mut source, &cfg, 0, "ffn").unwrap();
        let kda = KdaAttention::load(&mut source, &cfg, 0).unwrap();
        let attn_norm = rms_norm(&mut source, "blk.0.attn_norm.weight", cfg.rms_norm_eps).unwrap();
        let ffn_norm = rms_norm(&mut source, "blk.0.ffn_norm.weight", cfg.rms_norm_eps).unwrap();
        let mlp = Mlp::load(&mut source, "blk.0", "", false)
            .unwrap()
            .with_clamp(cfg.clamp_shexp(0));

        let streams = crate::testing::values(&[1, 3, cfg.residual_width()], 5, 1.0);
        let (cur, mix) = attn_hc.mix(&streams).unwrap();
        let h = kda
            .forward(&attn_norm.forward(&cur).unwrap(), 0, &mut None)
            .unwrap();
        let streams_mid = attn_hc.merge(&h, &streams, &mix).unwrap();
        let (cur, mix) = ffn_hc.mix(&streams_mid).unwrap();
        let h = mlp.forward(&ffn_norm.forward(&cur).unwrap()).unwrap();
        let want = ffn_hc.merge(&h, &streams_mid, &mix).unwrap();

        let got = block
            .forward(
                &streams,
                0,
                &Positions::Run(0),
                &mut None,
                &ExpertBank::default(),
                &NoExperts,
            )
            .unwrap();
        assert_eq!(bits(&got), bits(&want));
    }

    /// A cancellation is seen before the first pass, so stopping a load while
    /// it warms up does not compute anything. The check runs before each pass.
    #[test]
    fn a_cancelled_warm_up_does_not_run_a_pass() {
        let file = TempFile::new("cancel-warm", &tiny_dense_gguf_of(2));
        let stage = load(
            &file.0,
            StageSpec {
                layers: 0..2,
                embed: false,
                head: false,
                experts: 0..0,
            },
        );
        let cancel = AtomicBool::new(true);
        assert_eq!(
            stage.warm_up(Some(&cancel)).unwrap_err().to_string(),
            "cancelled"
        );
        cancel.store(false, std::sync::atomic::Ordering::Relaxed);
        stage.warm_up(Some(&cancel)).unwrap();
    }

    /// A cancellation set after the first pass stops before the second one.
    #[test]
    fn a_warm_up_cancelled_midway_skips_the_rest() {
        let file = TempFile::new("cancel-warm-mid", &tiny_dense_gguf_of(2));
        let stage = load(
            &file.0,
            StageSpec {
                layers: 0..2,
                embed: false,
                head: false,
                experts: 0..0,
            },
        );
        let cancel = AtomicBool::new(false);
        let mut ran = Vec::new();
        let err = stage
            .warm_up_passes(Some(&cancel), |rows| {
                ran.push(rows);
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            })
            .unwrap_err();
        assert_eq!(err.to_string(), "cancelled");
        assert_eq!(ran, [1]);
    }

    #[test]
    fn warming_up_a_glm_leaves_no_trace() {
        let all = 0..crate::testing::TINY_EXPERTS;
        let client = glm(StageSpec {
            layers: 0..0,
            embed: true,
            head: false,
            experts: 0..0,
        });
        let cold = glm_blocks(0..2, all.clone());
        let warm = glm_blocks(0..2, all);
        warm.warm_up(None).unwrap();
        assert!(
            warm.lm_cache.is_empty(),
            "warming up used the stage's own cache"
        );
        assert!(warm.time_one_position(2).unwrap() > std::time::Duration::ZERO);
        let mut cold_cache = cold.new_cache();
        let mut warm_cache = warm.new_cache();

        // The cache is empty again: only a first call can follow.
        let h = client.embed(GLM_PROMPT).unwrap();
        let err = warm
            .forward(&h, 1, &mut warm_cache, &NoExperts)
            .unwrap_err()
            .to_string();
        assert!(err.contains("is beyond the 0 cached positions"), "{err}");
        assert_eq!(
            bits(&warm.forward(&h, 0, &mut warm_cache, &NoExperts).unwrap()),
            bits(&cold.forward(&h, 0, &mut cold_cache, &NoExperts).unwrap())
        );
    }

    /// Records the experts asked for, per layer, and computes them from a bank.
    struct Asked {
        bank: ExpertBank,
        calls: std::sync::Mutex<Vec<(u32, Vec<u32>)>>,
    }

    impl ExpertCompute for Asked {
        fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
            let experts = work.iter().map(|(e, _)| *e).collect();
            self.calls.lock().unwrap().push((layer, experts));
            self.bank.compute(layer, work)
        }
    }

    #[test]
    fn a_glm_stage_with_some_experts_asks_for_the_others() {
        let n = crate::testing::TINY_EXPERTS;
        let half = glm_blocks(0..2, 0..n / 2);
        let whole = glm_blocks(0..2, 0..n);
        // Only block 1 has experts: the dense block 0 holds none.
        assert!(half.experts().has(1, 0) && !half.experts().has(0, 0));
        assert!(!half.experts().has(1, n / 2));
        let others = Asked {
            bank: glm_blocks(1..2, n / 2..n).experts().clone(),
            calls: Default::default(),
        };
        half.warm_up(None).unwrap();

        let h = crate::testing::rows(20, crate::testing::TINY_HIDDEN, 3)
            .unsqueeze(0)
            .unwrap();
        let (mut half_cache, mut whole_cache) = (half.new_cache(), whole.new_cache());
        for (at, len) in [(0, 17), (17, 1), (18, 2)] {
            let x = h.narrow(1, at, len).unwrap();
            let got = half.forward(&x, at, &mut half_cache, &others).unwrap();
            let want = whole.forward(&x, at, &mut whole_cache, &NoExperts).unwrap();
            assert_eq!(bits(&got), bits(&want), "at {at}");
        }
        let calls = others.calls.into_inner().unwrap();
        assert!(!calls.is_empty(), "the other experts were never asked for");
        for (layer, experts) in &calls {
            assert_eq!(*layer, 1, "{calls:?}");
            assert!(experts.iter().all(|e| (n / 2..n).contains(e)), "{calls:?}");
        }
    }

    #[test]
    fn a_qwen4exp_stage_embeds_one_copy_per_stream() {
        let file = TempFile::new("qwen4exp-embed", &crate::testing::tiny_qwen4exp_gguf());
        let cfg = config_of(&crate::testing::tiny_qwen4exp_gguf());
        let stage = load(&file.0, StageSpec::full(&cfg));
        let h = stage.embed(&[3, 1, 4]).unwrap();
        let hidden = crate::testing::TINY_QWEN4_HIDDEN;
        assert_eq!(h.dims(), [1, 3, 2 * hidden]);
        let rows = h.squeeze(0).unwrap().to_vec2::<f32>().unwrap();
        for row in rows {
            assert_eq!(row[..hidden], row[hidden..]);
        }
    }

    #[test]
    fn qwen4exp_without_ple_split_at_any_layer_matches_the_whole_model() {
        assert_split_matches_whole(&crate::testing::tiny_qwen4exp_gguf(), "qwen4exp-split");
    }

    #[test]
    fn qwen4exp_is_the_same_one_token_at_a_time_or_in_a_chunk() {
        let gguf = crate::testing::tiny_qwen4exp_gguf();
        let file = TempFile::new("qwen4exp-chunks", &gguf);
        let cfg = config_of(&gguf);
        let stage = load(&file.0, StageSpec::full(&cfg));
        let tokens = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let run = |chunks: &[usize]| {
            let mut cache = stage.new_cache();
            let (mut at, mut predicted, mut states) = (0, Vec::new(), Vec::new());
            for &len in chunks {
                let h = stage.embed(&tokens[at..at + len]).unwrap();
                let out = stage.forward(&h, at, &mut cache, &NoExperts).unwrap();
                predicted.extend(stage.predict(&out).unwrap());
                states.extend(bits(&out));
                at += len;
            }
            (states, predicted)
        };
        let one_by_one = run(&[1; 8]);
        assert_eq!(one_by_one.1.len(), 8);
        assert_eq!(run(&[8]), one_by_one);
        assert_eq!(run(&[3, 5]), one_by_one);
    }

    #[test]
    fn a_sensenova_stage_runs_every_logical_layer_with_its_own_state() {
        let gguf = crate::testing::tiny_sensenova_gguf();
        let file = TempFile::new("sensenova-chunks", &gguf);
        let cfg = config_of(&gguf);
        let stage = load(&file.0, StageSpec::full(&cfg));
        let tokens = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let run = |chunks: &[usize]| {
            let mut cache = stage.new_cache();
            // One state per logical layer: the visits to a block do not share it.
            assert_eq!(cache.layers.len(), 6);
            let (mut at, mut states) = (0, Vec::new());
            for &len in chunks {
                let h = stage.embed(&tokens[at..at + len]).unwrap();
                let out = stage.forward(&h, at, &mut cache, &NoExperts).unwrap();
                states.extend(out.flatten_all().unwrap().to_vec1::<f32>().unwrap());
                at += len;
            }
            assert!(cache.layers.iter().all(Option::is_some));
            (
                states,
                stage.predict(&stage.embed(&tokens).unwrap()).unwrap(),
            )
        };
        // Token by token against the whole prompt: the last row of each.
        let last_rows = |chunks: &[usize]| {
            let (states, _) = run(chunks);
            let width = cfg.hidden_size;
            states[states.len() - width..].to_vec()
        };
        let (one_by_one, whole) = (last_rows(&[1; 8]), last_rows(&[8]));
        assert!(one_by_one.iter().any(|v| v.abs() > 1e-3));
        for (a, b) in one_by_one.iter().zip(&whole) {
            assert!((a - b).abs() < 1e-4, "{a} against {b}");
        }
    }

    #[test]
    fn sensenova_visits_share_block_weights() {
        let gguf = crate::testing::tiny_sensenova_gguf();
        let file = TempFile::new("sensenova-shared", &gguf);
        let mut source = GgufFile::open(&file.0).unwrap();
        // The file holds blocks 0, 1, 2 and 5 only: layers 3 and 4 run blocks 1 and 2.
        assert!(!source.has("blk.3.attn_norm.weight") && !source.has("blk.4.attn_norm.weight"));
        let cfg = config_of(&gguf);
        let stage = Stage::load(&mut source, StageSpec::full(&cfg), &Device::Cpu).unwrap();
        assert_eq!(stage.trunk.len(), 6);
    }

    #[test]
    fn a_sensenova_trunk_is_indivisible() {
        let gguf = crate::testing::tiny_sensenova_gguf();
        let file = TempFile::new("sensenova-split", &gguf);
        let cfg = config_of(&gguf);
        for layers in [0..2, 2..4, 1..4] {
            let spec = StageSpec {
                layers,
                embed: false,
                head: false,
                experts: 0..0,
            };
            let err = Stage::load(&mut GgufFile::open(&file.0).unwrap(), spec, &Device::Cpu)
                .err()
                .expect("a part of the trunk is refused")
                .to_string();
            assert!(
                err.contains("a sensenova_loop trunk is indivisible"),
                "{err}"
            );
        }
        // The ends alone, and the whole trunk, load.
        let ends = StageSpec {
            layers: 0..0,
            embed: true,
            head: true,
            experts: 0..0,
        };
        Stage::load(&mut GgufFile::open(&file.0).unwrap(), ends, &Device::Cpu).unwrap();
        load(&file.0, StageSpec::full(&cfg));
    }

    #[test]
    fn qwen4exp_remote_experts_give_what_local_ones_give() {
        let gguf = crate::testing::tiny_qwen4exp_gguf();
        let file = TempFile::new("qwen4exp-remote", &gguf);
        let cfg = config_of(&gguf);
        let n = cfg.expert_count as u32;
        let stage = |experts: Range<u32>| {
            load(
                &file.0,
                StageSpec {
                    layers: 0..4,
                    embed: true,
                    head: true,
                    experts,
                },
            )
        };
        let (half, whole) = (stage(0..n / 2), stage(0..n));
        let others = Asked {
            bank: stage(n / 2..n).experts().clone(),
            calls: Default::default(),
        };
        let tokens = [3u32, 1, 4, 1, 5, 9];
        let h = whole.embed(&tokens).unwrap();
        let want = whole
            .forward(&h, 0, &mut whole.new_cache(), &NoExperts)
            .unwrap();
        let got = half.forward(&h, 0, &mut half.new_cache(), &others).unwrap();
        assert_eq!(bits(&got), bits(&want));
        assert!(!others.calls.into_inner().unwrap().is_empty());
    }

    fn ple_stage(tag: &str) -> (TempFile, Stage) {
        let gguf = crate::testing::tiny_qwen4exp_ple_gguf();
        let file = TempFile::new(tag, &gguf);
        let stage = load(&file.0, StageSpec::full(&config_of(&gguf)));
        (file, stage)
    }

    /// Tokens with the PLE's end token (7) among them.
    const PLE_TOKENS: [u32; 9] = [3, 1, 7, 4, 1, 5, 9, 2, 6];

    #[test]
    fn a_ple_stage_embeds_the_residual_and_the_table_rows() {
        let (_file, stage) = ple_stage("ple-embed");
        let cfg = stage.config();
        let h = stage.embed(&PLE_TOKENS).unwrap();
        assert_eq!(h.dims(), [1, 9, cfg.width_entering(0)]);
        // Chunked embedding of the same positions gives the same rows.
        let tail = stage.embed_in(&PLE_TOKENS, 4..9).unwrap();
        assert_eq!(
            bits(&tail),
            bits(&h.narrow(1, 4, 5).unwrap().contiguous().unwrap())
        );
        let err = stage.embed_in(&PLE_TOKENS, 4..12).unwrap_err().to_string();
        assert!(err.contains("out of the 9 tokens"), "{err}");
    }

    #[test]
    fn ple_is_the_same_one_token_at_a_time_or_in_a_chunk() {
        let (_file, stage) = ple_stage("ple-chunks");
        let run = |chunks: &[usize]| {
            let mut cache = stage.new_cache();
            let (mut at, mut states, mut predicted) = (0, Vec::new(), Vec::new());
            for &len in chunks {
                let h = stage.embed_in(&PLE_TOKENS, at..at + len).unwrap();
                let out = stage.forward(&h, at, &mut cache, &NoExperts).unwrap();
                states.extend(bits(&out));
                predicted.extend(stage.predict(&out).unwrap());
                at += len;
            }
            (states, predicted)
        };
        let one_by_one = run(&[1; 9]);
        assert_eq!(run(&[9]), one_by_one);
        assert_eq!(run(&[4, 5]), one_by_one);
        assert_eq!(run(&[2, 1, 6]), one_by_one);
    }

    #[test]
    fn a_ple_layer_rolls_back_inside_its_marks() {
        let (_file, stage) = ple_stage("ple-rollback");
        let step = |cache: &mut KvCache, range: Range<usize>| {
            let h = stage.embed_in(&PLE_TOKENS, range.clone()).unwrap();
            let out = stage.forward(&h, range.start, cache, &NoExperts).unwrap();
            bits(&out)
        };
        // Never ran the three: prefill 6, one more, then the two.
        let mut clean = stage.new_cache();
        step(&mut clean, 0..6);
        step(&mut clean, 6..7);
        let want = step(&mut clean, 7..9);
        // Ran 6..9, then undid back to 7 and ran the two again.
        let mut rolled = stage.new_cache();
        step(&mut rolled, 0..6);
        step(&mut rolled, 6..9);
        rolled.truncate(7).unwrap();
        assert_eq!(step(&mut rolled, 7..9), want);
        // Back further than the last call is refused, not silently wrong.
        let err = rolled.truncate(5).unwrap_err().to_string();
        assert!(err.contains(crate::kv::BEYOND_LAST_CALL), "{err}");
    }

    #[test]
    fn a_ple_call_that_failed_midway_is_redone_from_the_same_offset() {
        let (_file, stage) = ple_stage("ple-failed");
        let run = |cache: &mut KvCache, range: Range<usize>| {
            let h = stage.embed_in(&PLE_TOKENS, range.clone()).unwrap();
            stage.forward(&h, range.start, cache, &NoExperts)
        };
        let mut clean = stage.new_cache();
        run(&mut clean, 0..4).unwrap();
        let want = bits(&run(&mut clean, 4..7).unwrap());
        // A call at 4 that dies after the PLE block (layers 0..2 only) leaves
        // the PLE tail ahead of the delta state; the same call again must match.
        let mut cache = stage.new_cache();
        run(&mut cache, 0..4).unwrap();
        let h = stage.embed_in(&PLE_TOKENS, 4..7).unwrap();
        let mid = stage
            .forward_layers(&h, 4, &mut cache, &NoExperts, 0..1)
            .unwrap();
        let _ = mid;
        assert_eq!(bits(&run(&mut cache, 4..7).unwrap()), want);
    }

    #[test]
    fn qwen4exp_split_at_any_layer_matches_the_whole_model() {
        // Includes the cuts 0..1 | 1..4 and 0..2 | 2..4: the PLE columns cross a stage boundary.
        assert_split_matches_whole(
            &crate::testing::tiny_qwen4exp_ple_gguf(),
            "qwen4exp-ple-split",
        );
    }

    #[test]
    fn a_ple_stage_without_the_table_columns_is_an_error() {
        let (_file, stage) = ple_stage("ple-narrow");
        let cfg = stage.config();
        let narrow = Tensor::zeros((1, 3, cfg.residual_width()), DType::F32, &Device::Cpu).unwrap();
        let err = stage
            .forward_layers(&narrow, 0, &mut stage.new_cache(), &NoExperts, 0..2)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&cfg.width_entering(0).to_string())
                && err.contains(&cfg.residual_width().to_string()),
            "{err}"
        );
    }

    #[test]
    fn greedy_generation_keeps_the_tokens_the_ple_needs() {
        let (_file, mut stage) = ple_stage("ple-greedy");
        let whole = block_on(stage.argmax(&PLE_TOKENS, 0)).unwrap();
        let (_file2, mut piecewise) = ple_stage("ple-greedy-2");
        let mut last = Vec::new();
        for (at, token) in PLE_TOKENS.iter().enumerate() {
            last = block_on(piecewise.argmax(&[*token], at)).unwrap();
        }
        assert_eq!(last, whole.last().map(|t| vec![*t]).unwrap());
        // A conversation cannot resume at a position whose tokens it never saw.
        let (_file3, mut fresh) = ple_stage("ple-greedy-3");
        let err = block_on(fresh.argmax(&[1], 4)).unwrap_err().to_string();
        assert!(err.contains("unknown to the PLE"), "{err}");
    }

    /// The `k` most probable next tokens after the last row of `logits` (1,
    /// tokens, vocabulary), most probable first, with their softmax.
    fn top_k_probs(logits: &Tensor, k: usize) -> Vec<(u32, f32)> {
        let last = match logits.dims() {
            [_vocab] => logits.clone(),
            [rows, _vocab] => logits.get(rows - 1).unwrap().clone(),
            [1, rows, _vocab] => {
                let last = logits.squeeze(0).unwrap();
                last.get(rows - 1).unwrap().clone()
            }
            dims => panic!("unexpected rank, expected 1, 2 or 3, got {dims:?}"),
        };
        let probs: Vec<f32> = candle_nn::ops::softmax_last_dim(&last)
            .unwrap()
            .to_vec1()
            .unwrap();
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        order
            .into_iter()
            .take(k)
            .map(|i| (i as u32, probs[i]))
            .collect()
    }

    /// GLM-4.7-Flash cut to its first four blocks (see `make_glm_fixture` in
    /// the `iamule` crate) reads the file as llama.cpp does. Per prompt: the
    /// same most probable token; the same top five, leaving out tokens below
    /// 0.01 (near ties); probabilities within 0.06; and the same greedy tokens
    /// up to where llama.cpp's own two runs part (all eight if they don't).
    /// llama.cpp's results are in `tests/data/glm-first4-llama.json`, which
    /// says how they were made.
    ///
    /// Why not tighter: four blocks of 47 are very sensitive to rounding in
    /// the attention. llama.cpp with and without flash attention differs by
    /// up to 0.04 and its greedy tokens part at step 4 of one prompt; rounding
    /// only our query to f16 moves us by up to 0.03. Each misreading tried
    /// (RoPE by halves, the router bias left out, no `q_a_norm`, another
    /// attention scale) moved the probabilities by 0.1 to 0.8 and changed the
    /// top token, so these bounds still catch them.
    #[test]
    #[ignore = "needs GLM-4.7-Flash-first4.gguf in IAMULE_TEST_MODEL"]
    fn glm_first4_matches_llama_cpp() {
        let mismatches = first4_matches_llama_cpp("tests/data/glm-first4-llama.json", |cfg| {
            assert!(cfg.mla.is_some() && cfg.num_layers == 4, "{cfg:?}");
        });
        assert!(mismatches.is_empty(), "{mismatches:#?}");
    }

    #[test]
    #[ignore = "needs Flint-v1.1-cut.gguf in IAMULE_TEST_MODEL"]
    fn flint_first4_matches_llama_cpp() {
        let mismatches = first4_matches_llama_cpp("tests/data/flint-first4-llama.json", |cfg| {
            assert!(cfg.num_layers == 4 && cfg.leading_dense == 2, "{cfg:?}");
        });
        // Flint v1.1 is a documented divergence from llama.cpp on these three
        // prompts: keep the comparison as a probe, not as a strict equality.
        assert_eq!(mismatches.len(), 9, "{mismatches:#?}");
    }

    fn first4_matches_llama_cpp(json: &str, check: impl Fn(&ModelConfig)) -> Vec<String> {
        let data =
            std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(json)).unwrap();
        let data: serde_json::Value = serde_json::from_str(&data).unwrap();
        let ids = |v: &serde_json::Value| -> Vec<u32> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_u64().unwrap() as u32)
                .collect()
        };

        let path = model_path();
        let cfg = ModelConfig::read(&path).unwrap();
        check(&cfg);
        let mut model = load(&path, StageSpec::full(&cfg));
        let mut mismatches = Vec::new();
        for prompt in data["prompts"].as_array().unwrap() {
            let name = prompt["name"].as_str().unwrap();
            let tokens = ids(&prompt["ids"]);
            let theirs: Vec<(u32, f32)> = prompt["top5"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap() as f32))
                .collect();
            let mut their_greedy = ids(&prompt["greedy"]);
            // Only the steps where llama.cpp's two runs agree are compared.
            let fa_off = ids(&prompt["flash_attn_off"]["greedy"]);
            let agreed = their_greedy
                .iter()
                .zip(&fa_off)
                .take_while(|(a, b)| a == b)
                .count();
            their_greedy.truncate(agreed);

            let mut cache = model.new_cache();
            let h = model
                .forward(&model.embed(&tokens).unwrap(), 0, &mut cache, &NoExperts)
                .unwrap();
            let logits = match h.dims() {
                [_, _] => model.logits(&h.unsqueeze(0).unwrap()).unwrap(),
                _ => model.logits(&h).unwrap(),
            };
            let ours = top_k_probs(&logits, theirs.len());
            let (our_greedy, _) = block_on(generate(&mut model, &tokens, 8, &[])).unwrap();
            println!("{name}: top-5 ours {ours:?}");
            println!("{name}: top-5 llama.cpp {theirs:?}");
            println!(
                "{name}: greedy ours {our_greedy:?}, llama.cpp {their_greedy:?} (its first {agreed} steps)"
            );

            if ours[0].0 != theirs[0].0 {
                mismatches.push(format!(
                    "{name}: top token {:?} vs {:?}",
                    ours[0], theirs[0]
                ));
            }
            // The top five without the near-tie tail.
            let likely = |top: &[(u32, f32)]| -> Vec<u32> {
                let mut ids: Vec<u32> = top.iter().filter(|p| p.1 >= 0.01).map(|p| p.0).collect();
                ids.sort();
                ids
            };
            if likely(&ours) != likely(&theirs) {
                mismatches.push(format!("{name}: top-5 {ours:?} vs {theirs:?}"));
            }
            for (id, p) in &theirs {
                if let Some((_, q)) = ours.iter().find(|o| o.0 == *id)
                    && (p - q).abs() > 0.06
                {
                    mismatches.push(format!("{name}: token {id} has {q}, llama.cpp {p}"));
                }
            }
            if our_greedy[..their_greedy.len()] != their_greedy[..] {
                mismatches.push(format!("{name}: greedy {our_greedy:?} vs {their_greedy:?}"));
            }
        }
        mismatches
    }

    #[test]
    #[ignore = "needs a Qwen3 GGUF model"]
    fn warming_up_leaves_no_trace() {
        let path = model_path();
        let cfg = ModelConfig::read(&path).unwrap();
        let ends = StageSpec {
            layers: 0..0,
            embed: true,
            head: false,
            experts: 0..0,
        };
        let client = load(&path, ends);
        let blocks = StageSpec {
            layers: 0..cfg.num_layers,
            embed: false,
            head: false,
            experts: 0..0,
        };
        let cold = load(&path, blocks.clone());
        let warm = load(&path, blocks);
        warm.warm_up(None).unwrap();
        assert!(
            warm.lm_cache.is_empty(),
            "warming up used the stage's own cache"
        );
        let mut cold_cache = cold.new_cache();
        let mut warm_cache = warm.new_cache();

        // The cache is empty again: only a first call can follow.
        let h = client.embed(PROMPT).unwrap();
        let err = warm
            .forward(&h, 1, &mut warm_cache, &NoExperts)
            .unwrap_err()
            .to_string();
        assert!(err.contains("is beyond the 0 cached positions"), "{err}");

        let flat = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(
            flat(warm.forward(&h, 0, &mut warm_cache, &NoExperts).unwrap()),
            flat(cold.forward(&h, 0, &mut cold_cache, &NoExperts).unwrap())
        );
    }

    /// A real model asked to go on from a prompt that already holds its answer
    /// (the prompt, its answer, the prompt again): looking up the conversation
    /// gives plain generation's tokens, in fewer calls.
    #[test]
    #[ignore = "needs a Qwen3 GGUF model"]
    fn looking_up_the_conversation_gives_plain_generation() {
        use crate::generate::generate_lookup;
        use crate::lookup::LOOKUP_MAX;
        let path = model_path();
        let cfg = ModelConfig::read(&path).unwrap();
        let mut whole = load(&path, StageSpec::full(&cfg));
        let answer = block_on(generate(&mut whole, PROMPT, 24, &[])).unwrap().0;
        let prompt: Vec<u32> = PROMPT
            .iter()
            .chain(&answer)
            .chain(PROMPT)
            .copied()
            .collect();
        let (want, plain) = block_on(generate(&mut whole, &prompt, 48, &[])).unwrap();
        let (got, looked) =
            block_on(generate_lookup(&mut whole, &prompt, 48, LOOKUP_MAX, &[])).unwrap();
        eprintln!("plain {plain:?}\nlookup {looked:?}");
        assert_eq!(got, want);
        assert!(looked.looked_up > 0, "{looked:?}");
        assert!(looked.target_calls < plain.target_calls, "{looked:?}");
    }

    #[test]
    #[ignore = "needs a Qwen3 GGUF model"]
    fn split_stages_match_the_whole_model() {
        let path = model_path();
        let cfg = ModelConfig::read(&path).unwrap();
        let cut = cfg.num_layers / 2;
        let mut whole = load(&path, StageSpec::full(&cfg));
        let ends = StageSpec {
            layers: 0..0,
            embed: true,
            head: true,
            experts: 0..0,
        };
        let client = load(&path, ends);
        let first = load(
            &path,
            StageSpec {
                layers: 0..cut,
                embed: false,
                head: false,
                experts: 0..0,
            },
        );
        let second = load(
            &path,
            StageSpec {
                layers: cut..cfg.num_layers,
                embed: false,
                head: false,
                experts: 0..0,
            },
        );
        let mut first_cache = first.new_cache();
        let mut second_cache = second.new_cache();

        let (expected, _) = block_on(generate(&mut whole, PROMPT, 8, &[])).unwrap();

        let mut tokens = PROMPT.to_vec();
        let mut offset = 0;
        let mut out = Vec::new();
        for _ in 0..8 {
            let h = client.embed(&tokens[offset..]).unwrap();
            let h = first
                .forward(&h, offset, &mut first_cache, &NoExperts)
                .unwrap();
            let h = second
                .forward(&h, offset, &mut second_cache, &NoExperts)
                .unwrap();
            let next = *client.predict(&h).unwrap().last().unwrap();
            offset = tokens.len();
            tokens.push(next);
            out.push(next);
        }
        assert_eq!(out, expected);
    }

    /// The hidden state of a position must not depend on how the tokens were
    /// split into calls: speculative decoding verifies in batches what plain
    /// decoding feeds one token at a time, and both must reach the same text.
    /// This is a property of candle's trunk: once the process has loaded ggml, every
    /// dense `Stage` runs the ggml trunk instead (its kernels differ with the batch size),
    /// so run it alone.
    #[test]
    #[ignore = "needs a Qwen3 GGUF model; run alone (a process that loaded ggml runs the ggml trunk)"]
    fn a_position_is_computed_the_same_however_tokens_are_batched() {
        assert!(
            crate::ggml::get().is_none(),
            "ggml is already loaded in this process, so the stage runs the ggml trunk: run this test alone"
        );
        let path = model_path();
        let cfg = ModelConfig::read(&path).unwrap();
        let spec = StageSpec {
            layers: 0..cfg.num_layers,
            embed: true,
            head: false,
            experts: 0..0,
        };
        let model = load(&path, spec);
        let mut cache = model.new_cache();
        let n = PROMPT.len();
        let next: &[u32] = &[785, 6722, 315, 15344, 374, 21718, 13, 576, 6722];
        let mut run = |chunks: &[usize]| -> Vec<Vec<f32>> {
            let h = model.embed(PROMPT).unwrap();
            model.forward(&h, 0, &mut cache, &NoExperts).unwrap();
            let mut at = 0;
            let mut rows = Vec::new();
            for &len in chunks {
                let h = model.embed(&next[at..at + len]).unwrap();
                let out = model.forward(&h, n + at, &mut cache, &NoExperts).unwrap();
                rows.extend(out.squeeze(0).unwrap().to_vec2::<f32>().unwrap());
                at += len;
            }
            rows
        };
        let one_by_one = run(&[1; 9]);
        for chunks in [vec![9], vec![1, 8], vec![8, 1], vec![4, 5], vec![2, 3, 4]] {
            assert!(run(&chunks) == one_by_one, "split {chunks:?} differs");
        }
    }

    #[test]
    #[ignore = "needs a Qwen3 GGUF model"]
    fn truncating_the_cache_equals_recomputing() {
        let path = model_path();
        let cfg = ModelConfig::read(&path).unwrap();
        let mut model = load(&path, StageSpec::full(&cfg));
        let n = PROMPT.len();

        // Feed the prompt plus three junk tokens, then roll back and continue.
        let mut with_junk = PROMPT.to_vec();
        with_junk.extend([1, 2, 3]);
        block_on(model.argmax(&with_junk, 0)).unwrap();
        let rolled_back = block_on(model.argmax(&[PROMPT[n - 1]], n - 1)).unwrap();

        let fresh = block_on(model.argmax(PROMPT, 0)).unwrap();
        assert_eq!(rolled_back.last(), fresh.last());
        assert_eq!(model.lm_cache.len(), n);
    }

    /// One stage serves several conversations, each with its own cache: taking
    /// turns must not change what either of them computes.
    #[test]
    #[ignore = "needs a Qwen3 GGUF model"]
    fn two_caches_on_one_stage_do_not_interfere() {
        let path = model_path();
        let cfg = ModelConfig::read(&path).unwrap();
        let model = load(&path, StageSpec::full(&cfg));
        let other: &[u32] = &[785, 6722, 315, 15344, 374, 21718, 13];
        const STEPS: usize = 6;

        // One greedy step: feed tokens[offset..] and append the prediction.
        let step = |cache: &mut KvCache, tokens: &mut Vec<u32>, offset: &mut usize| {
            let h = model.embed(&tokens[*offset..]).unwrap();
            let h = model.forward(&h, *offset, cache, &NoExperts).unwrap();
            let next = *model.predict(&h).unwrap().last().unwrap();
            *offset = tokens.len();
            tokens.push(next);
        };
        let alone = |prompt: &[u32]| {
            let mut cache = model.new_cache();
            let (mut tokens, mut offset) = (prompt.to_vec(), 0);
            for _ in 0..STEPS {
                step(&mut cache, &mut tokens, &mut offset);
            }
            tokens
        };
        let a_alone = alone(PROMPT);
        let b_alone = alone(other);

        let (mut a_cache, mut b_cache) = (model.new_cache(), model.new_cache());
        let (mut a, mut a_offset) = (PROMPT.to_vec(), 0);
        let (mut b, mut b_offset) = (other.to_vec(), 0);
        for _ in 0..STEPS {
            step(&mut a_cache, &mut a, &mut a_offset);
            step(&mut b_cache, &mut b, &mut b_offset);
        }
        assert_eq!(a, a_alone);
        assert_eq!(b, b_alone);
        assert_eq!(a_cache.len(), PROMPT.len() + STEPS - 1);
        assert!(a_cache.bytes() > 0);
    }

    /// A 3x4 picture (12 rows, 4 positions) from row 4.
    fn with_picture() -> PositionMap {
        let mut map = PositionMap::default();
        let grid = (0..12).map(|i| [0, i / 4, i % 4]).collect();
        map.push(4, grid, 4).unwrap();
        map
    }

    /// `gguf` loaded whole, and the embedding of 24 tokens.
    fn whole_with_rows(gguf: &[u8], name: &str) -> (Stage, Tensor, TempFile) {
        let file = TempFile::new(name, gguf);
        let stage = load(&file.0, StageSpec::full(&config_of(gguf)));
        let tokens: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % TINY_VOCAB as u32).collect();
        let embedded = stage.embed(&tokens).unwrap();
        (stage, embedded, file)
    }

    /// Rows `range` of `input` through `layers` at `positions`.
    fn run_at(
        stage: &Stage,
        input: &Tensor,
        range: Range<usize>,
        positions: &Positions,
        cache: &mut KvCache,
        layers: Range<usize>,
    ) -> Tensor {
        let h = input.narrow(1, range.start, range.len()).unwrap();
        stage
            .forward_layers_at(&h, range.start, positions, cache, &NoExperts, layers)
            .unwrap()
    }

    /// A prompt of 5 rows and three steps of one.
    const PROMPT_AND_STEPS: [Range<usize>; 4] = [0..5, 5..6, 6..7, 7..8];

    /// A grid with every axis at the row goes the media way through the blocks,
    /// and must give the bits of plain text.
    #[test]
    fn a_grid_of_equal_axes_gives_the_bits_of_text() {
        let gguf = crate::testing::tiny_qwen35_mrope_gguf();
        let (stage, input, _file) = whole_with_rows(&gguf, "equal-axes");
        let layers = 0..stage.config().num_layers;
        let (mut a, mut b) = (stage.new_cache(), stage.new_cache());
        for rows in PROMPT_AND_STEPS {
            let h = input.narrow(1, rows.start, rows.len()).unwrap();
            let want = stage
                .forward_layers(&h, rows.start, &mut a, &NoExperts, layers.clone())
                .unwrap();
            let grid = Positions::Grid(rows.clone().map(|row| [row as u32; 3]).collect());
            let got = run_at(&stage, &input, rows.clone(), &grid, &mut b, layers.clone());
            assert_eq!(bits(&want), bits(&got), "rows {rows:?}");
        }
    }

    #[test]
    fn mrope_sections_change_no_bit_of_text() {
        use crate::testing::{tiny_qwen35_dense_gguf, tiny_qwen35_mrope_gguf};
        let (with, input, _a) = whole_with_rows(&tiny_qwen35_mrope_gguf(), "sections-with");
        let (without, _, _b) = whole_with_rows(&tiny_qwen35_dense_gguf(), "sections-without");
        let layers = 0..with.config().num_layers;
        let (mut a, mut b) = (with.new_cache(), without.new_cache());
        for rows in PROMPT_AND_STEPS {
            let run = Positions::Run(rows.start as u32);
            let want = run_at(&without, &input, rows.clone(), &run, &mut b, layers.clone());
            let got = run_at(&with, &input, rows.clone(), &run, &mut a, layers.clone());
            assert_eq!(bits(&want), bits(&got), "rows {rows:?}");
        }
    }

    #[test]
    fn linear_blocks_ignore_media_positions() {
        let gguf = crate::testing::tiny_qwen35_mrope_gguf();
        let (stage, input, _file) = whole_with_rows(&gguf, "linear-media");
        let grid = with_picture().of(0..24);
        for (layers, same) in [(0..3, true), (0..4, false)] {
            let out = |positions: &Positions| {
                let mut cache = stage.new_cache();
                bits(&run_at(
                    &stage,
                    &input,
                    0..24,
                    positions,
                    &mut cache,
                    layers.clone(),
                ))
            };
            assert_eq!(out(&Positions::Run(0)) == out(&grid), same, "{layers:?}");
        }
    }

    #[test]
    fn media_positions_split_as_the_whole() {
        let gguf = crate::testing::tiny_qwen35_mrope_gguf();
        let (whole, input, file) = whole_with_rows(&gguf, "split-media");
        let cfg = config_of(&gguf);
        let layers = cfg.num_layers;
        let grid = with_picture().of(0..24);
        let want = run_at(
            &whole,
            &input,
            0..24,
            &grid,
            &mut whole.new_cache(),
            0..layers,
        );
        let part = |layers: Range<usize>| {
            let spec = StageSpec {
                layers,
                embed: false,
                head: false,
                experts: 0..0,
            };
            load(&file.0, spec)
        };
        for cut in 1..layers {
            let (first, second) = (part(0..cut), part(cut..layers));
            let (mut a, mut b) = (first.new_cache(), second.new_cache());
            let mid = run_at(&first, &input, 0..24, &grid, &mut a, 0..cut);
            let got = run_at(&second, &mid, 0..24, &grid, &mut b, cut..layers);
            assert_eq!(bits(&want), bits(&got), "cut at layer {cut}");
        }
    }

    #[test]
    fn a_cache_cut_inside_a_picture_goes_on_the_same() {
        let gguf = crate::testing::tiny_qwen35_mrope_gguf();
        let (stage, input, _file) = whole_with_rows(&gguf, "cut-media");
        let map = with_picture();
        let layers = 0..stage.config().num_layers;
        let mut cache = stage.new_cache();
        let mut call = |rows: Range<usize>| {
            let positions = map.of(rows.clone());
            run_at(&stage, &input, rows, &positions, &mut cache, layers.clone())
        };
        call(0..8);
        let first = call(8..20);
        // Back to row 12, inside the picture.
        let again = call(12..20);
        let gap = relative_gap(&first.narrow(1, 4, 8).unwrap(), &again);
        assert!(gap < 1e-4, "{gap}");
    }

    #[test]
    fn text_after_a_picture_does_not_sit_at_its_row() {
        let gguf = crate::testing::tiny_qwen35_mrope_gguf();
        let (stage, input, _file) = whole_with_rows(&gguf, "after-media");
        let map = with_picture();
        assert_eq!(map.of(16..17), Positions::Run(8));
        let layers = 0..stage.config().num_layers;
        let step = |positions: &Positions| {
            let mut cache = stage.new_cache();
            let held = map.of(0..16);
            run_at(&stage, &input, 0..16, &held, &mut cache, layers.clone());
            bits(&run_at(
                &stage,
                &input,
                16..17,
                positions,
                &mut cache,
                layers.clone(),
            ))
        };
        assert_ne!(step(&map.of(16..17)), step(&Positions::Run(16)));
    }

    #[test]
    fn a_model_without_sections_refuses_media_positions() {
        use crate::testing::{tiny_moe_gguf, tiny_qwen35_dense_gguf};
        for (i, gguf) in [tiny_moe_gguf(), tiny_qwen35_dense_gguf()]
            .into_iter()
            .enumerate()
        {
            let (stage, input, _file) = whole_with_rows(&gguf, &format!("no-media-{i}"));
            let h = input.narrow(1, 0, 3).unwrap();
            let layers = 0..stage.config().num_layers;
            for (offset, positions) in [
                (5, Positions::Run(3)),
                (0, Positions::Grid(vec![[0; 3]; 3])),
            ] {
                let mut cache = stage.new_cache();
                let err = stage
                    .forward_layers_at(
                        &h,
                        offset,
                        &positions,
                        &mut cache,
                        &NoExperts,
                        layers.clone(),
                    )
                    .unwrap_err()
                    .to_string();
                assert!(err.contains("takes no media positions"), "{err}");
                assert_eq!(cache.len(), 0);
            }
        }
    }
}
