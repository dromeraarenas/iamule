//! Inkling-2 (`inkling2_loop`): a prelude, a core that runs several passes, and a coda.
//!
//! Weights are shared across passes. Each visit has its own KV cache slot and its
//! own short-convolution history. Experts stay compressed: on the host, where only
//! the ones a token routes to are expanded, or, when they fit, on the GPU, where
//! they are multiplied as they are. NVFP4 layers also carry one scale per
//! expert (`ffn_*_exps.scale`): the `up` factor multiplies its output before the
//! activation and the `down` factor after it. Without them the token comes out wrong.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::k_quants::{BlockNvfp4, BlockQ5K, BlockQ8_0, BlockQ8K};
use candle_core::quantized::{GgmlDType, GgmlType, QStorage, QTensor, gguf_file};
use candle_core::{D, DType, Device, Module, Tensor};
use candle_transformers::quantized_nn::RmsNorm;
use rayon::prelude::*;
use tracing::{info, warn};

use crate::kv::{BEYOND_LAST_CALL, KvCache, LayerKv, LayerState, cached_len, write_at};
use crate::moe::sigmoid_top_k;
use crate::source::{NO_TENSOR, TensorSource};
use crate::stage::{Linear, ModelConfig, dequantized, rms_norm};

/// Epsilon of the residual-stream norms (the mixes and the plain RMS norms).
const RES_EPS: f64 = 1e-6;

/// Cache slots: one per physical layer, plus one per extra pass of the core.
pub fn cache_slots(layers: usize, core: Range<usize>, passes: usize) -> usize {
    layers + core.len() * passes.saturating_sub(1)
}

/// Cache slot of `layer` on `pass`: the first pass (and every layer outside the
/// core) uses the layer's own slot, each extra pass of the core a slot after them.
pub fn slot_of(layers: usize, core: Range<usize>, layer: usize, pass: usize) -> usize {
    if pass == 0 {
        layer
    } else {
        layers + (pass - 1) * core.len() + (layer - core.start)
    }
}

/// A row quantized to the block type an expert tensor multiplies against.
enum Input {
    Q8_0(Vec<BlockQ8_0>),
    Q8K(Vec<BlockQ8K>),
}

fn quantize_row<T: GgmlType>(x: &[f32]) -> Vec<T> {
    let mut blocks = vec![T::zeros(); x.len() / T::BLCK_SIZE];
    T::from_float(x, &mut blocks);
    blocks
}

/// One expert tensor, still in its GGUF blocks. `bytes` is every expert, and
/// expert `e` starts at `e * stride`.
struct Blob {
    dtype: GgmlDType,
    bytes: Vec<u8>,
    rows: usize,
    cols: usize,
    n: usize,
    stride: usize,
    /// One factor per expert (`*.scale`), applied to that expert's output.
    scale: Vec<f32>,
}

impl Blob {
    /// Reads `experts` experts one by one: a store of pieces holds each in a
    /// piece of its own and cannot hand out the whole `*_exps` tensor.
    fn read(source: &mut dyn TensorSource, name: &str, experts: usize) -> Result<Self> {
        ensure!(experts > 0, "{name} has no experts");
        let mut bytes = Vec::new();
        let mut shape = None;
        for e in 0..experts {
            let tensor = source.expert(name, e as u32)?;
            let dims = tensor.shape().dims().to_vec();
            ensure!(
                dims.len() == 2,
                "{name} expert {e} should be [out, in], found {dims:?}"
            );
            let this = (dims[0], dims[1], tensor.dtype());
            ensure!(
                *shape.get_or_insert(this) == this,
                "{name} expert {e} is {this:?}, not {shape:?}"
            );
            if e == 0 {
                bytes.reserve_exact(
                    experts * dims[0] * dims[1] / this.2.block_size() * this.2.type_size(),
                );
            }
            bytes.extend_from_slice(&tensor.data()?);
        }
        let (rows, cols, dtype) = shape.context("no experts")?;
        ensure!(
            matches!(dtype, GgmlDType::Nvfp4 | GgmlDType::Q8_0 | GgmlDType::Q5K),
            "{name} experts are {dtype:?}, which Inkling does not use"
        );
        let (n, stride) = (experts, bytes.len() / experts);
        ensure!(
            cols % dtype.block_size() == 0
                && stride == rows * cols / dtype.block_size() * dtype.type_size(),
            "{name} experts of {rows}x{cols} {dtype:?} do not fill whole blocks ({stride} bytes each)"
        );
        // Only the NVFP4 layers carry a scale; Q8_0 and Q5_K ones are exact as stored.
        let scale = if dtype == GgmlDType::Nvfp4 {
            let scale_name = name.replace(".weight", ".scale");
            let (_, scale) = host_f32(source, &scale_name)?;
            ensure!(
                scale.len() == n,
                "{scale_name} holds {} factors for {n} experts",
                scale.len()
            );
            scale
        } else {
            vec![1.0; n]
        };
        Ok(Self {
            dtype,
            bytes,
            rows,
            cols,
            n,
            stride,
            scale,
        })
    }

    /// `x` quantized to the block type the weights multiply against (what
    /// llama.cpp does). One input serves every expert of the tensor.
    fn quantize(&self, x: &[f32]) -> Result<Input> {
        ensure!(
            x.len() == self.cols,
            "expert input has {} values, the weights take {}",
            x.len(),
            self.cols
        );
        match self.dtype {
            GgmlDType::Nvfp4 | GgmlDType::Q8_0 => Ok(Input::Q8_0(quantize_row(x))),
            GgmlDType::Q5K => Ok(Input::Q8K(quantize_row(x))),
            other => bail!("expert dtype {other:?} is not used by Inkling"),
        }
    }

    /// `out = expert[index] · x` without expanding the expert: every row is
    /// reduced against the quantized input block by block. Rows are split
    /// across threads.
    fn matvec(&self, index: usize, x: &Input, out: &mut [f32]) -> Result<()> {
        ensure!(index < self.n, "expert {index} of {}", self.n);
        let expert = &self.bytes[index * self.stride..(index + 1) * self.stride];
        let (dtype, rows, cols) = (self.dtype, self.rows, self.cols);
        match (dtype, x) {
            (GgmlDType::Nvfp4, Input::Q8_0(x)) => self.fused::<BlockNvfp4>(expert, x, out),
            (GgmlDType::Q8_0, Input::Q8_0(x)) => self.fused::<BlockQ8_0>(expert, x, out),
            (GgmlDType::Q5K, Input::Q8K(x)) => self.fused::<BlockQ5K>(expert, x, out),
            _ => bail!(
                "expert input is quantized for another block type than the {dtype:?} weights of {rows}x{cols}"
            ),
        }
    }

    fn fused<T: GgmlType>(
        &self,
        expert: &[u8],
        quantized: &[T::VecDotType],
        out: &mut [f32],
    ) -> Result<()> {
        /// Rows per task: enough work to pay for the hand-off between threads.
        const ROWS_PER_TASK: usize = 64;
        ensure!(
            out.len() == self.rows && quantized.len() * T::VecDotType::BLCK_SIZE == self.cols,
            "expert matvec of {}x{} got {} values in and {} out",
            self.rows,
            self.cols,
            quantized.len() * T::VecDotType::BLCK_SIZE,
            out.len()
        );
        let rows = blocks_of::<T>(expert)?;
        let per_row = self.cols / T::BLCK_SIZE;
        out.par_chunks_mut(ROWS_PER_TASK)
            .zip(rows.par_chunks(ROWS_PER_TASK * per_row))
            .for_each(|(out, rows)| {
                for (out, row) in out.iter_mut().zip(rows.chunks_exact(per_row)) {
                    *out = T::vec_dot(self.cols, row, quantized);
                }
            });
        Ok(())
    }
}

/// `bytes` as blocks of `T`.
fn blocks_of<T>(bytes: &[u8]) -> Result<&[T]> {
    let size = std::mem::size_of::<T>();
    ensure!(
        bytes.len().is_multiple_of(size),
        "truncated block of {size} bytes"
    );
    ensure!(
        (bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<T>()),
        "misaligned block of {size} bytes"
    );
    // SAFETY: length and alignment checked above; the blocks are plain old data.
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), bytes.len() / size) })
}

/// Experts of every physical layer, read before the source moves tensors onto a device.
pub struct HostExperts {
    up: Vec<Blob>,
    down: Vec<Blob>,
}

impl HostExperts {
    pub fn read(source: &mut dyn TensorSource, cfg: &ModelConfig) -> Result<Self> {
        let mut up = Vec::with_capacity(cfg.num_layers);
        let mut down = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let name = |tensor: &str| format!("blk.{i}.{tensor}.weight");
            up.push(Blob::read(
                source,
                &name("ffn_gate_up_exps"),
                cfg.expert_count,
            )?);
            down.push(Blob::read(
                source,
                &name("ffn_down_exps"),
                cfg.expert_count,
            )?);
        }
        Ok(Self { up, down })
    }
}

/// Memory kept free on the GPU when the experts are uploaded: the trunk's own
/// buffers, the activations and the allocator's slack.
const VRAM_MARGIN: usize = 1 << 30;

/// Whether `expert_bytes` of experts leave the margin free in `free_vram`.
fn fits_on_device(expert_bytes: usize, free_vram: usize) -> bool {
    expert_bytes
        .checked_add(VRAM_MARGIN)
        .is_some_and(|needed| needed <= free_vram)
}

/// The experts of each layer as one `[experts, rows, cols]` NVFP4 tensor on the
/// GPU: the kernel picks the experts a token routes to by index, all of them in
/// one launch.
struct DeviceExperts {
    up: Vec<QTensor>,
    down: Vec<QTensor>,
    up_scale: Vec<Vec<f32>>,
    down_scale: Vec<Vec<f32>>,
}

impl DeviceExperts {
    /// Whether the GPU has a kernel for every expert tensor of `host`.
    fn supports(host: &HostExperts) -> bool {
        host.up
            .iter()
            .chain(&host.down)
            .all(|blob| blob.dtype == GgmlDType::Nvfp4)
    }

    fn upload(host: &HostExperts, device: &Device) -> Result<Self> {
        let tensors = |blobs: &[Blob]| -> Result<Vec<QTensor>> {
            blobs
                .iter()
                .map(|blob| {
                    let storage =
                        QStorage::from_data(Cow::Borrowed(&blob.bytes), device, blob.dtype)?;
                    Ok(QTensor::new(storage, (blob.n, blob.rows, blob.cols))?)
                })
                .collect()
        };
        let on_device = Self {
            up: tensors(&host.up)?,
            down: tensors(&host.down)?,
            up_scale: host.up.iter().map(|blob| blob.scale.clone()).collect(),
            down_scale: host.down.iter().map(|blob| blob.scale.clone()).collect(),
        };
        on_device.probe(host, device)?;
        Ok(on_device)
    }

    /// Runs the kernels once on a row of zeros: they load lazily, and a GPU that
    /// cannot run them (an older architecture) must fail here, not on the first token.
    fn probe(&self, host: &HostExperts, device: &Device) -> Result<()> {
        let Some(up) = host.up.first() else {
            return Ok(());
        };
        let row = Tensor::zeros((1, up.cols), DType::F32, device)?;
        self.routed_sum(0, &row, &[(0, 1.0)], (1.0, 1.0))?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(())
    }

    /// `routed_sum` for one token `row` (`[1, hidden]`) without leaving the GPU:
    /// two launches for all the experts, and the element-wise work once over them.
    fn routed_sum(
        &self,
        layer: usize,
        row: &Tensor,
        picked: &[(u32, f32)],
        (situ_beta, situ_linear): (f32, f32),
    ) -> Result<Tensor> {
        ensure!(!picked.is_empty(), "a token routed to no experts");
        let (k, device) = (picked.len(), row.device());
        let ids = Tensor::from_vec(
            picked.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            (1, k),
            device,
        )?;
        // Up factor, then down factor times routing weight, one per expert.
        let factors: Vec<f32> = picked
            .iter()
            .map(|&(id, _)| self.up_scale[layer][id as usize])
            .chain(
                picked
                    .iter()
                    .map(|&(id, weight)| weight * self.down_scale[layer][id as usize]),
            )
            .collect();
        let factors = Tensor::from_vec(factors, (2, 1, k, 1), device)?;
        let row = row.reshape((1, 1, ()))?;
        let mid = self.up[layer]
            .indexed_moe_forward(&row, &ids)?
            .broadcast_mul(&factors.get(0)?)?;
        let act = situ_tensor(&mid, situ_beta, situ_linear)?;
        Ok(self.down[layer]
            .indexed_moe_forward(&act, &ids)?
            .broadcast_mul(&factors.get(1)?)?
            .sum(1)?)
    }
}

/// `situ` on a `[.., 2 * width]` tensor: the gate half and the up half in, the activation out.
fn situ_tensor(hidden: &Tensor, beta: f32, linear: f32) -> Result<Tensor> {
    let last = hidden.rank() - 1;
    let width = hidden.dim(last)? / 2;
    let gate = hidden.narrow(last, 0, width)?;
    let up = hidden.narrow(last, width, width)?;
    let gate_act = ((gate.affine(1.0 / f64::from(beta), 0.0)?.tanh()? * f64::from(beta))?
        * candle_nn::ops::sigmoid(&gate)?)?;
    let up_act = (up.affine(1.0 / f64::from(linear), 0.0)?.tanh()? * f64::from(linear))?;
    Ok((gate_act * up_act)?)
}

/// Where the experts of every layer live.
enum Experts {
    Host(Arc<HostExperts>),
    Device(DeviceExperts),
}

impl Experts {
    /// The GPU, when `device` is one, the kernels know their type and they fit with
    /// room to spare; otherwise (or if the upload fails) the host, as before.
    fn place(host: Arc<HostExperts>, device: &Device) -> Self {
        let bytes: usize = host
            .up
            .iter()
            .chain(&host.down)
            .map(|blob| blob.bytes.len())
            .sum();
        if !DeviceExperts::supports(&host) {
            return Self::Host(host);
        }
        let free = crate::gpu_memory(device)
            .ok()
            .flatten()
            .map(|(free, _)| usize::try_from(free).unwrap_or(usize::MAX));
        let Some(free) = free else {
            return Self::Host(host);
        };
        if !fits_on_device(bytes, free) {
            info!(
                "experts stay on the host: they need {} MB plus the margin and {} MB are free",
                bytes >> 20,
                free >> 20
            );
            return Self::Host(host);
        }
        info!(
            "{} MB of experts go to the GPU ({} MB free)",
            bytes >> 20,
            free >> 20
        );
        match DeviceExperts::upload(&host, device) {
            Ok(on_device) => Self::Device(on_device),
            Err(e) => {
                warn!("experts stay on the host: the GPU upload failed: {e:#}");
                Self::Host(host)
            }
        }
    }
}

struct Ctrl {
    down: Linear,
    gain: Linear,
    forget: Linear,
}

struct Layer {
    swa: bool,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    rel: Linear,
    sink: Linear,
    q_clip: Vec<f32>,
    rel_clip: Vec<f32>,
    rel_bias: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    post_conv: Vec<f32>,
    ffn_conv: Vec<f32>,
    k_proj: Option<Linear>,
    v_proj: Option<Linear>,
    attn_norm: Option<RmsNorm>,
    /// Input norms of q, k and v (full-attention layers only).
    qkv_norms: Option<[RmsNorm; 3]>,
    attn_query: Option<Tensor>,
    ffn_query: Tensor,
    ffn_norm: RmsNorm,
    router: Linear,
    bias: Vec<f32>,
    msg_query: Option<Tensor>,
    ctrl: Option<[Ctrl; 4]>,
}

/// What an `inkling2_loop` head does after the LM head: soft cap, then drop
/// the padded vocabulary rows.
pub struct LogitFinish {
    softcap: f32,
    unpadded: usize,
}

impl LogitFinish {
    /// `None` for every other architecture.
    pub fn from_metadata(metadata: &HashMap<String, gguf_file::Value>) -> Result<Option<Self>> {
        let is_loop = metadata
            .get("general.architecture")
            .and_then(|value| value.to_string().ok())
            .is_some_and(|arch| arch == "inkling2_loop");
        if !is_loop {
            return Ok(None);
        }
        let softcap = match metadata.get("inkling2_loop.final_logit_softcapping") {
            Some(value) => value.to_f32()?,
            None => 0.0,
        };
        let unpadded = metadata
            .get("inkling2_loop.vocab_size_unpadded")
            .context("GGUF metadata has no inkling2_loop.vocab_size_unpadded")?
            .to_u32()? as usize;
        Ok(Some(Self { softcap, unpadded }))
    }

    pub fn apply(&self, logits: &Tensor) -> Result<Tensor> {
        let z = if self.softcap == 0.0 {
            logits.clone()
        } else {
            let cap = self.softcap as f64;
            ((logits / cap)?.tanh()? * cap)?
        };
        let width = z.dim(D::Minus1)?;
        if width == self.unpadded {
            return Ok(z);
        }
        ensure!(
            self.unpadded < width,
            "unpadded vocab {} is past the head's {width}",
            self.unpadded
        );
        Ok(z.narrow(D::Minus1, 0, self.unpadded)?.contiguous()?)
    }
}

/// The whole Inkling trunk. `forward` returns the mixed residual, before the
/// final norm: the stage's own head applies that norm, the soft cap and the
/// unpadded vocabulary.
pub struct Inkling {
    layers: Vec<Layer>,
    experts: Experts,
    tok_norm: Tensor,
    output_query: Tensor,
    device: Device,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    n_rel: usize,
    extent: usize,
    qk_clip: f32,
    rel_clip: f32,
    eps: f64,
    swa: usize,
    n_conv: usize,
    block_size: usize,
    core: Range<usize>,
    passes: usize,
    situ_beta: f32,
    situ_linear: f32,
    top_k: usize,
    route_scale: f32,
    log_floor: f32,
    log_alpha: f32,
    channels: usize,
    limit: usize,
}

impl Inkling {
    /// The host experts, shared with a stage made from this one; `None` once
    /// they live on the GPU (the new stage reads them again).
    pub fn host_experts(&self) -> Option<Arc<HostExperts>> {
        match &self.experts {
            Experts::Host(host) => Some(host.clone()),
            Experts::Device(_) => None,
        }
    }

    pub fn slots(&self) -> usize {
        cache_slots(self.layers.len(), self.core.clone(), self.passes)
    }

    pub fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        experts: Arc<HostExperts>,
        device: &Device,
    ) -> Result<Self> {
        let (core, passes) = cfg
            .loop_core
            .clone()
            .context("Inkling requires loop.start, loop.end and loop.count")?;
        let (
            qk_clip,
            rel_clip,
            situ_beta,
            situ_linear,
            log_floor,
            log_alpha,
            n_rel,
            extent,
            n_conv,
            block_size,
        ) = {
            // Copy the scalars out before any tensor load: a closure that
            // holds `source` blocks the mutable reads that follow.
            let meta = source.metadata();
            let get = |name: &str| -> Result<&gguf_file::Value> {
                let key = format!("inkling2_loop.{name}");
                meta.get(&key)
                    .with_context(|| format!("GGUF metadata has no {key}"))
            };
            // Whole numbers are sometimes stored as U32 (log_scale_floor is 8192).
            let f32_key = |name: &str| -> Result<f32> {
                let value = get(name)?;
                if let Ok(value) = value.to_f32() {
                    return Ok(value);
                }
                if let Ok(value) = value.to_u32() {
                    return Ok(value as f32);
                }
                if let Ok(value) = value.to_i32() {
                    return Ok(value as f32);
                }
                bail!("inkling2_loop.{name} is not a number")
            };
            let u_key = |name: &str| -> Result<usize> { Ok(get(name)?.to_u32()? as usize) };
            (
                f32_key("attention.qk_clip")?,
                f32_key("attention.relative_clip")?,
                f32_key("activation.situ_beta")?,
                f32_key("activation.situ_linear_beta")?,
                f32_key("attention.log_scale_floor")?,
                f32_key("attention.log_scale_alpha")?,
                u_key("attention.relative_length")?,
                u_key("attention.relative_extent")?,
                u_key("shortconv.l_cache")?,
                u_key("attn_res.block_size")?,
            )
        };
        let (_, tok_norm) = host_f32(source, "token_embd_norm.weight")?;
        let tok_norm = Tensor::from_vec(tok_norm, cfg.hidden_size, device)?;
        let output_query = queries(source, "output_res_query.weight", cfg.hidden_size, device)?;
        ensure!(n_conv >= 2, "short conv length {n_conv}");
        let kv_width = cfg.num_kv_heads() * cfg.head_dim();
        let channels = 2 * kv_width + 2 * cfg.hidden_size;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(Layer::load(
                source,
                cfg,
                i,
                n_rel,
                extent,
                n_conv,
                device,
                core.contains(&i),
            )?);
        }
        let scale = match cfg.routing {
            crate::stage::Routing::SigmoidBias { scale, .. } => scale,
            other => bail!("Inkling routing is sigmoid-with-bias, found {other:?}"),
        };
        Ok(Self {
            layers,
            experts: Experts::place(experts, device),
            tok_norm,
            output_query,
            device: device.clone(),
            hidden: cfg.hidden_size,
            heads: cfg.num_heads(),
            kv_heads: cfg.num_kv_heads(),
            head_dim: cfg.head_dim(),
            n_rel,
            extent,
            qk_clip,
            rel_clip,
            eps: cfg.rms_norm_eps() as f64,
            swa: cfg.sliding_window.unwrap_or(0),
            n_conv,
            block_size,
            core,
            passes,
            situ_beta,
            situ_linear,
            top_k: cfg.expert_used_count,
            route_scale: scale,
            log_floor,
            log_alpha,
            channels,
            limit: cfg.max_positions(),
        })
    }

    pub fn forward(&self, hidden: &Tensor, offset: usize, cache: &mut KvCache) -> Result<Tensor> {
        let (_, tokens, width) = hidden.dims3()?;
        ensure!(
            width == self.hidden,
            "hidden {width} is not {}",
            self.hidden
        );
        resume(cache, offset)?;
        // A visit that fails leaves the earlier slots advanced and its own
        // history gone: drop everything so the next call replays from zero.
        self.run(hidden, tokens, offset, cache)
            .inspect_err(|_| clear(cache))
    }

    fn run(
        &self,
        hidden: &Tensor,
        tokens: usize,
        offset: usize,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        let mut cur = rms_weight(
            &hidden.reshape((tokens, self.hidden))?,
            &self.tok_norm,
            self.eps,
        )?;
        let mut blocks: Vec<Tensor> = Vec::new();
        let start = self.core.start;
        let end = self.core.end;
        for layer in 0..start {
            cur = self.visit(&cur, layer, layer, &mut blocks, None, offset, cache)?;
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..self.passes {
            let bank = if pass == 0 {
                None
            } else {
                let from = prelude_blocks.len() + 1;
                let bank = blocks.get(from..).map(<[_]>::to_vec).unwrap_or_default();
                let bank_out = cur.clone();
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
                Some((bank, bank_out))
            };
            for ip in start..end {
                let slot = slot_of(self.layers.len(), self.core.clone(), ip, pass);
                let messages = bank
                    .as_ref()
                    .map(|(bank, bank_out)| {
                        let query = self.layers[ip].msg_query.as_ref().with_context(|| {
                            format!("core layer {ip} has no loop message query")
                        })?;
                        mix(bank, bank_out, query, RES_EPS)
                    })
                    .transpose()?;
                cur = self.visit(
                    &cur,
                    ip,
                    slot,
                    &mut blocks,
                    messages.as_ref(),
                    offset,
                    cache,
                )?;
            }
        }
        for layer in end..self.layers.len() {
            cur = self.visit(&cur, layer, layer, &mut blocks, None, offset, cache)?;
        }
        let mixed = mix(&blocks, &cur, &self.output_query, RES_EPS)?;
        Ok(mixed.reshape((1, tokens, self.hidden))?)
    }

    #[allow(clippy::too_many_arguments)]
    fn visit(
        &self,
        cur: &Tensor,
        weights: usize,
        slot: usize,
        blocks: &mut Vec<Tensor>,
        messages: Option<&Tensor>,
        offset: usize,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        let layer = &self.layers[weights];
        let tokens = cur.dim(0)?;
        let mixed = layer
            .attn_query
            .as_ref()
            .map(|query| mix(blocks, cur, query, RES_EPS))
            .transpose()?;
        let mut inputs = [cur.clone(), cur.clone(), cur.clone()];
        if let Some(mixed) = &mixed {
            let swa = layer.swa;
            for (j, input) in inputs.iter_mut().enumerate() {
                let row = if swa { 0 } else { j };
                *input = mixed.narrow(0, row, 1)?.squeeze(0)?;
            }
        }
        if let Some(messages) = messages {
            for (j, input) in inputs.iter_mut().enumerate() {
                let msg = messages.narrow(0, j, 1)?.squeeze(0)?;
                let ctrl = &layer.ctrl.as_ref().context("loop controller")?[j];
                *input = control(input, &msg, ctrl)?;
            }
        }
        if layer.swa {
            let norm = layer.attn_norm.as_ref().context("sliding-window norm")?;
            if messages.is_some() {
                for input in &mut inputs {
                    *input = norm.forward(input)?;
                }
            } else {
                inputs[0] = norm.forward(&inputs[0])?;
                inputs[1] = inputs[0].clone();
                inputs[2] = inputs[0].clone();
            }
        } else {
            let norms = layer.qkv_norms.as_ref().context("q, k and v norms")?;
            for (input, norm) in inputs.iter_mut().zip(norms) {
                *input = norm.forward(input)?;
            }
        }

        let q = project(&layer.q, &inputs[0])?;
        let k = project(&layer.k, &inputs[1])?;
        let v = project(&layer.v, &inputs[2])?;
        let k_dyn = layer
            .k_proj
            .as_ref()
            .map(|proj| project(proj, &inputs[1]))
            .transpose()?;
        let v_dyn = layer
            .v_proj
            .as_ref()
            .map(|proj| project(proj, &inputs[2]))
            .transpose()?;
        let rel = project(&layer.rel, &inputs[0])?;
        let sink = project(&layer.sink, &inputs[0])?;
        // Everything the attention reads goes to the host in one transfer.
        let mut wanted = vec![&q, &k, &v];
        wanted.extend(&k_dyn);
        wanted.extend(&v_dyn);
        wanted.push(&rel);
        wanted.push(&sink);
        let mut host = download_all(&wanted)?.into_iter();
        let mut next = || {
            host.next()
                .context("a part of the attention input is missing")
        };
        let mut q = next()?;
        let k_raw = next()?;
        let v_raw = next()?;
        let k_dyn = k_dyn.map(|_| next()).transpose()?;
        let v_dyn = v_dyn.map(|_| next()).transpose()?;
        let mut rel = next()?;
        let sink = next()?;
        let mut history = cache.conv[slot]
            .take()
            .unwrap_or_else(|| vec![0.0; (self.n_conv - 1) * self.channels]);
        let kv_width = self.kv_heads * self.head_dim;
        let mut k_rows = convolve(
            &k_raw,
            tokens,
            kv_width,
            &layer.k_conv,
            k_dyn.as_deref(),
            &mut history,
            0,
            self.channels,
            self.n_conv,
            self.kv_heads,
        );
        let mut v_rows = convolve(
            &v_raw,
            tokens,
            kv_width,
            &layer.v_conv,
            v_dyn.as_deref(),
            &mut history,
            kv_width,
            self.channels,
            self.n_conv,
            self.kv_heads,
        );
        clip_heads(
            &mut q,
            tokens,
            self.heads,
            self.head_dim,
            Some(&layer.q_clip),
            self.qk_clip,
        );
        clip_heads(
            &mut k_rows,
            tokens,
            self.kv_heads,
            self.head_dim,
            None,
            self.qk_clip,
        );
        rms_heads(
            &mut v_rows,
            tokens,
            self.kv_heads,
            self.head_dim,
            self.eps as f32,
        );
        clip_heads(
            &mut rel,
            tokens,
            self.heads,
            self.n_rel,
            Some(&layer.rel_clip),
            self.rel_clip,
        );
        if !layer.swa {
            for i in 0..tokens {
                let tau = log_tau(offset + i, self.log_floor, self.log_alpha);
                scale_row(
                    &mut q[i * self.heads * self.head_dim..(i + 1) * self.heads * self.head_dim],
                    tau,
                );
                scale_row(
                    &mut rel[i * self.heads * self.n_rel..(i + 1) * self.heads * self.n_rel],
                    tau,
                );
            }
        }
        // The attention runs on the host, so the keys and values live there: a
        // cache on the device would be downloaded whole on every visit.
        let host_device = Device::Cpu;
        let k4 = as_cache(k_rows, tokens, self.kv_heads, self.head_dim, &host_device)?;
        let v4 = as_cache(v_rows, tokens, self.kv_heads, self.head_dim, &host_device)?;
        let swa = layer.swa;
        let (k_all, v_all, key0) = if swa {
            match &cache.layers[slot] {
                Some(LayerState::Attention(kv)) => {
                    let (k_old, v_old) = kv.keys_values()?;
                    (
                        Tensor::cat(&[&k_old.to_dtype(DType::F32)?, &k4], 2)?,
                        Tensor::cat(&[&v_old.to_dtype(DType::F32)?, &v4], 2)?,
                        kv.key_start(),
                    )
                }
                _ => (k4.clone(), v4.clone(), 0),
            }
        } else {
            let held = write_at(
                &mut cache.layers[slot],
                offset,
                |kv| kv.append(&k4, &v4),
                || LayerKv::new(&k4, &v4, self.limit),
            )?;
            let key0 = held.key_start();
            let (k_all, v_all) = held.keys_values()?;
            (k_all, v_all, key0)
        };
        let n_keys = k_all.dim(2)?;
        let ctx = attend(
            &q,
            &pack_kv(&k_all)?,
            &pack_kv(&v_all)?,
            &rel,
            &layer.rel_bias,
            &sink,
            tokens,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.n_rel,
            self.extent,
            n_keys,
            key0,
            offset,
            if swa { Some(self.swa) } else { None },
            1.0 / (self.head_dim as f32).sqrt(),
        );
        if swa {
            match &mut cache.layers[slot] {
                Some(LayerState::Attention(kv)) => kv.append(&k4, &v4)?,
                other => {
                    *other = Some(LayerState::Attention(LayerKv::new_ring(
                        &k4, &v4, self.swa,
                    )?));
                }
            }
        }
        // Q, the gate and `attn_output` are wide: 24 heads × 128, not `hidden`.
        let q_width = self.heads * self.head_dim;
        let ctx = Tensor::from_vec(ctx, (tokens, q_width), &self.device)?;
        let gate = candle_nn::ops::sigmoid(&project(&layer.gate, &inputs[0])?)?;
        let ctx = project(&layer.o, &(ctx * gate)?)?;
        let attn = conv_tensor(
            &ctx,
            &layer.post_conv,
            None,
            &mut history,
            2 * kv_width,
            self.hidden,
            self.channels,
            self.n_conv,
            1,
            &self.device,
        )?;
        let stream = if weights.is_multiple_of(self.block_size) {
            blocks.push(rms_plain(cur, RES_EPS)?);
            attn
        } else {
            (cur + attn)?
        };
        let mut ffn = mix(blocks, &stream, &layer.ffn_query, RES_EPS)?.squeeze(0)?;
        if let Some(messages) = messages {
            let msg = messages.narrow(0, 3, 1)?.squeeze(0)?;
            let ctrl = &layer.ctrl.as_ref().context("loop controller")?[3];
            ffn = control(&ffn, &msg, ctrl)?;
        }
        ffn = layer.ffn_norm.forward(&ffn)?;
        ffn = self.experts_at(weights, &ffn)?;
        let ffn = conv_tensor(
            &ffn,
            &layer.ffn_conv,
            None,
            &mut history,
            2 * kv_width + self.hidden,
            self.hidden,
            self.channels,
            self.n_conv,
            1,
            &self.device,
        )?;
        cache.conv[slot] = Some(history);
        Ok((stream + ffn)?)
    }

    fn experts_at(&self, layer: usize, x: &Tensor) -> Result<Tensor> {
        let logits = project(&self.layers[layer].router, x)?;
        let tokens = x.dim(0)?;
        let situ = (self.situ_beta, self.situ_linear);
        let route = |logits: &[f32]| {
            let mut picked = sigmoid_top_k(
                logits,
                Some(&self.layers[layer].bias),
                self.top_k,
                true,
                self.route_scale,
            );
            picked.sort_by_key(|item| item.0);
            picked
        };
        match &self.experts {
            Experts::Device(experts) => {
                // Only the router's logits come down; the rows stay on the GPU.
                let logits = host_rows(&logits)?;
                let width = logits.len() / tokens;
                ensure!(width > 0, "router produced no logits");
                let x = x.to_dtype(DType::F32)?.contiguous()?;
                let rows = (0..tokens)
                    .map(|t| {
                        let picked = route(&logits[t * width..(t + 1) * width]);
                        experts.routed_sum(layer, &x.narrow(0, t, 1)?, &picked, situ)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Tensor::cat(&rows, 0)?)
            }
            Experts::Host(experts) => {
                let mut host = download_all(&[&logits, x])?.into_iter();
                let logits = host.next().context("router logits missing")?;
                let rows = host.next().context("expert inputs missing")?;
                let width = logits.len() / tokens;
                ensure!(width > 0, "router produced no logits");
                let (up, down) = (&experts.up[layer], &experts.down[layer]);
                let mut out = vec![0f32; tokens * self.hidden];
                for (t, row) in rows.chunks_exact(self.hidden).enumerate() {
                    let picked = route(&logits[t * width..(t + 1) * width]);
                    let sum = routed_sum(up, down, row, &picked, situ, self.hidden)?;
                    out[t * self.hidden..(t + 1) * self.hidden].copy_from_slice(&sum);
                }
                Tensor::from_vec(out, (tokens, self.hidden), x.device()).map_err(Into::into)
            }
        }
    }
}

/// The weighted sum of the `picked` experts' outputs for one token `row`. The
/// row is quantized once for all of them; they are independent, so they run in
/// parallel, and their results are summed in routing order to give the same
/// bits on every run.
fn routed_sum(
    up: &Blob,
    down: &Blob,
    row: &[f32],
    picked: &[(u32, f32)],
    (situ_beta, situ_linear): (f32, f32),
    hidden: usize,
) -> Result<Vec<f32>> {
    let input = up.quantize(row)?;
    let parts = picked
        .par_iter()
        .map_init(
            || (vec![0f32; up.rows], vec![0f32; up.rows / 2]),
            |(mid, act), &(id, weight)| -> Result<Vec<f32>> {
                let id = id as usize;
                up.matvec(id, &input, mid)?;
                scale_row(mid, up.scale[id]);
                situ(mid, situ_beta, situ_linear, act);
                let mut y = vec![0f32; hidden];
                down.matvec(id, &down.quantize(act)?, &mut y)?;
                scale_row(&mut y, weight * down.scale[id]);
                Ok(y)
            },
        )
        .collect::<Result<Vec<_>>>()?;
    let mut sum = vec![0f32; hidden];
    for part in &parts {
        for (acc, y) in sum.iter_mut().zip(part) {
            *acc += y;
        }
    }
    Ok(sum)
}

/// Drops every slot: the convolution history and the keys of each visit.
fn clear(cache: &mut KvCache) {
    cache.conv.fill(None);
    cache.layers.fill_with(|| None);
}

/// Readies `cache` for a call that starts at `offset`: a new prompt (0) drops
/// every slot, a continuation must start exactly where the cache ends.
fn resume(cache: &mut KvCache, offset: usize) -> Result<()> {
    if offset == 0 {
        // A new prompt reuses the stage cache. Drop every slot, not only the
        // convolution: a sliding-window ring would otherwise keep the previous
        // prompt and the next chunk would refuse to continue.
        clear(cache);
        return Ok(());
    }
    let len = cached_len(&cache.layers[0]);
    // The short convolution keeps three rows per slot and no history, so it
    // cannot go back. The error carries `BEYOND_LAST_CALL`: a conversation that
    // sees it replays the prompt from zero.
    ensure!(
        offset == len,
        "inkling offset {offset} is {BEYOND_LAST_CALL} (the cache holds {len})"
    );
    Ok(())
}

fn project(linear: &Linear, x: &Tensor) -> Result<Tensor> {
    Ok(linear.forward(&x.unsqueeze(0)?)?.squeeze(0)?)
}

fn control(cur: &Tensor, msg: &Tensor, ctrl: &Ctrl) -> Result<Tensor> {
    let joined = Tensor::cat(&[&rms_plain(cur, RES_EPS)?, &rms_plain(msg, RES_EPS)?], 1)?;
    let gate = project(&ctrl.down, &joined)?;
    let gain = project(&ctrl.gain, &gate)?.tanh()?;
    let forget = project(&ctrl.forget, &gate)?.tanh()?;
    let keep = (cur * (Tensor::ones_like(&forget)? - forget)?)?;
    Ok((keep + msg.broadcast_mul(&gain)?)?)
}

/// Downloads `tensors` (`[tokens, width]` each) in one transfer and cuts the
/// rows apart again: one `Vec` per tensor, in the order given.
fn download_all(tensors: &[&Tensor]) -> Result<Vec<Vec<f32>>> {
    let tokens = tensors.first().context("nothing to download")?.dim(0)?;
    let widths = tensors
        .iter()
        .map(|tensor| tensor.dim(1))
        .collect::<candle_core::Result<Vec<_>>>()?;
    let joined = match tensors {
        [only] => host_rows(only)?,
        _ => {
            let wide = tensors
                .iter()
                .map(|tensor| tensor.to_dtype(DType::F32))
                .collect::<candle_core::Result<Vec<_>>>()?;
            host_rows(&Tensor::cat(&wide, 1)?)?
        }
    };
    let total: usize = widths.iter().sum();
    let mut parts: Vec<Vec<f32>> = widths
        .iter()
        .map(|width| Vec::with_capacity(tokens * width))
        .collect();
    for row in joined.chunks_exact(total) {
        let mut at = 0;
        for (part, width) in parts.iter_mut().zip(&widths) {
            part.extend_from_slice(&row[at..at + width]);
            at += width;
        }
    }
    Ok(parts)
}

fn host_rows(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1()?)
}

fn scale_row(row: &mut [f32], factor: f32) {
    for value in row {
        *value *= factor;
    }
}

fn log_tau(pos: usize, floor: f32, alpha: f32) -> f32 {
    let scaled = (pos as f32 + 1.0) / floor;
    1.0 + alpha * scaled.max(1.0).ln()
}

fn clip_heads(
    data: &mut [f32],
    tokens: usize,
    heads: usize,
    dim: usize,
    scale: Option<&[f32]>,
    threshold: f32,
) {
    for token in 0..tokens {
        for head in 0..heads {
            let row = &mut data[(token * heads + head) * dim..(token * heads + head + 1) * dim];
            if let Some(scale) = scale {
                for (value, factor) in row.iter_mut().zip(&scale[head * dim..(head + 1) * dim]) {
                    *value *= factor;
                }
            }
            let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
            let mul = threshold / norm.max(threshold);
            for value in row {
                *value *= mul;
            }
        }
    }
}

fn rms_heads(data: &mut [f32], tokens: usize, heads: usize, dim: usize, eps: f32) {
    for token in 0..tokens {
        for head in 0..heads {
            let row = &mut data[(token * heads + head) * dim..(token * heads + head + 1) * dim];
            let mean = row.iter().map(|value| value * value).sum::<f32>() / dim as f32;
            let inv = 1.0 / (mean + eps).sqrt();
            for value in row {
                *value *= inv;
            }
        }
    }
}

fn as_cache(
    data: Vec<f32>,
    tokens: usize,
    heads: usize,
    dim: usize,
    device: &Device,
) -> Result<Tensor> {
    Tensor::from_vec(data, (tokens, heads, dim), device)?
        .permute((1, 0, 2))?
        .unsqueeze(0)?
        .contiguous()
        .map_err(Into::into)
}

/// `[1, kv_heads, len, dim]` flattened as the cache holds it: `(kv * len + key) * dim`.
fn pack_kv(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
}

#[allow(clippy::too_many_arguments)]
fn conv_tensor(
    cur: &Tensor,
    weight: &[f32],
    dynamic: Option<&Tensor>,
    history: &mut [f32],
    chan_off: usize,
    channels: usize,
    total: usize,
    k: usize,
    heads: usize,
    device: &Device,
) -> Result<Tensor> {
    let tokens = cur.dim(0)?;
    let values = host_rows(cur)?;
    let dynamic = dynamic.map(host_rows).transpose()?;
    let out = convolve(
        &values,
        tokens,
        channels,
        weight,
        dynamic.as_deref(),
        history,
        chan_off,
        total,
        k,
        heads,
    );
    Tensor::from_vec(out, (tokens, channels), device).map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
fn convolve(
    cur: &[f32],
    tokens: usize,
    channels: usize,
    weight: &[f32],
    dynamic: Option<&[f32]>,
    history: &mut [f32],
    chan_off: usize,
    total: usize,
    k: usize,
    heads: usize,
) -> Vec<f32> {
    let past = k - 1;
    let mut x = vec![0f32; (past + tokens) * channels];
    for row in 0..past {
        let src = &history[row * total + chan_off..row * total + chan_off + channels];
        x[row * channels..(row + 1) * channels].copy_from_slice(src);
    }
    x[past * channels..].copy_from_slice(cur);
    let mut out = vec![0f32; tokens * channels];
    for token in 0..tokens {
        for channel in 0..channels {
            let mut acc = 0f32;
            for tap in 0..k {
                acc += weight[channel * k + tap] * x[(token + tap) * channels + channel];
            }
            out[token * channels + channel] = acc;
        }
    }
    if let Some(dynamic) = dynamic {
        let head_dim = channels / heads;
        for token in 0..tokens {
            for lag in 0..k {
                let row = token + (k - 1 - lag);
                for head in 0..heads {
                    let tap = dynamic[(token * heads + head) * k + lag];
                    for dim in 0..head_dim {
                        let channel = head * head_dim + dim;
                        out[token * channels + channel] += x[row * channels + channel] * tap;
                    }
                }
            }
        }
    }
    let divisor = ((if dynamic.is_some() { 2 } else { 1 }) * k + 1) as f32;
    let scale = 1.0 / divisor.sqrt();
    for (out, cur) in out.iter_mut().zip(cur) {
        *out = (*cur + *out) * scale;
    }
    let start = tokens;
    for row in 0..past {
        let src = &x[(start + row) * channels..(start + row + 1) * channels];
        history[row * total + chan_off..row * total + chan_off + channels].copy_from_slice(src);
    }
    out
}

/// `out` holds the activation of the gate (first half) and up (second half) rows.
fn situ(hidden: &[f32], beta: f32, linear: f32, out: &mut [f32]) {
    let width = hidden.len() / 2;
    for i in 0..width {
        let gate = hidden[i];
        let up = hidden[width + i];
        let sigmoid = 1.0 / (1.0 + (-gate).exp());
        out[i] = beta * (gate / beta).tanh() * sigmoid * (linear * (up / linear).tanh());
    }
}

#[allow(clippy::too_many_arguments)]
fn attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rel: &[f32],
    bias: &[f32],
    sink: &[f32],
    tokens: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    n_rel: usize,
    extent: usize,
    n_keys: usize,
    key0: usize,
    query0: usize,
    window: Option<usize>,
    scale: f32,
) -> Vec<f32> {
    let group = heads / kv_heads;
    let mut out = vec![0f32; tokens * heads * dim];
    // One task per (token, head): each owns its `dim` output values.
    out.par_chunks_mut(dim).enumerate().for_each(|(i, dst)| {
        let (token, head) = (i / heads, i % heads);
        let qpos = query0 + token;
        let kv = head / group;
        let query = &q[i * dim..(i + 1) * dim];
        let relative = &rel[i * n_rel..(i + 1) * n_rel];
        let shift = sink[i];
        let mut scores = Vec::new();
        for key in 0..n_keys {
            let kpos = key0 + key;
            if kpos > qpos {
                continue;
            }
            if window.is_some_and(|window| qpos - kpos >= window) {
                continue;
            }
            let at = (kv * n_keys + key) * dim;
            let key_row = &k[at..at + dim];
            let dot: f32 = query.iter().zip(key_row).map(|(a, b)| a * b).sum();
            let distance = qpos - kpos;
            let row = if distance < extent { distance } else { extent };
            let column = &bias[row * n_rel..(row + 1) * n_rel];
            let rel_dot: f32 = relative.iter().zip(column).map(|(a, b)| a * b).sum();
            scores.push((key, scale * dot + rel_dot - shift));
        }
        let max = scores.iter().map(|&(_, s)| s).fold(0.0, f32::max);
        let mut denom = (-max).exp();
        for (_, score) in &mut scores {
            *score = (*score - max).exp();
            denom += *score;
        }
        for (key, exp) in scores {
            let at = (kv * n_keys + key) * dim;
            let value = &v[at..at + dim];
            let prob = exp / denom;
            for (dst, value) in dst.iter_mut().zip(value) {
                *dst += prob * value;
            }
        }
    });
    out
}

fn host_f32(source: &mut dyn TensorSource, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let tensor = dequantized(source, name)?;
    let dims = tensor.dims().to_vec();
    let data = tensor.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    Ok((dims, data))
}

fn queries(
    source: &mut dyn TensorSource,
    name: &str,
    hidden: usize,
    device: &Device,
) -> Result<Tensor> {
    let (dims, data) = host_f32(source, name)?;
    let queries = match dims.as_slice() {
        [h] if *h == hidden => 1,
        [q, h] if *h == hidden => *q,
        other => bail!("{name} has shape {other:?}, expected rows of {hidden}"),
    };
    // Stored as `[hidden, queries]`, the way `mix` multiplies them.
    Tensor::from_vec(data, (queries, hidden), device)?
        .transpose(0, 1)?
        .contiguous()
        .map_err(Into::into)
}

fn rms_weight(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(rms_plain(x, eps)?.broadcast_mul(weight)?)
}

fn rms_plain(x: &Tensor, eps: f64) -> Result<Tensor> {
    // The fused kernel with a weight of ones: one launch instead of five.
    let ones = Tensor::ones(x.dim(D::Minus1)?, x.dtype(), x.device())?;
    Ok(candle_nn::ops::rms_norm(
        &x.contiguous()?,
        &ones,
        eps as f32,
    )?)
}

/// Mixes the stored `states` (already RMS-normalized, oldest first) and `cur`
/// (normalized here) with attention over them: scores are the query (given transposed, `[hidden, queries]`) against the
/// states, last to first and then `cur`; the result mixes those states.
/// `[queries, tokens, hidden]`.
fn mix(states: &[Tensor], cur: &Tensor, query_t: &Tensor, eps: f64) -> Result<Tensor> {
    let mut parts = Vec::with_capacity(states.len() + 1);
    for state in states.iter().rev() {
        parts.push(state.unsqueeze(0)?);
    }
    parts.push(rms_plain(cur, eps)?.unsqueeze(0)?);
    let stacked = Tensor::cat(&parts, 0)?; // [n, tokens, hidden]
    let scale = (cur.dim(1)? as f64).sqrt();
    let scores = (stacked.broadcast_matmul(query_t)?.permute((1, 2, 0))? / scale)?; // [tokens, queries, n]
    let scores = candle_nn::ops::softmax_last_dim(&scores.contiguous()?)?;
    let ordered = stacked.permute((1, 0, 2))?.contiguous()?; // [tokens, n, hidden]
    let mixed = scores.matmul(&ordered)?;
    Ok(mixed.permute((1, 0, 2))?.contiguous()?)
}

impl Layer {
    #[allow(clippy::too_many_arguments)]
    fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        i: usize,
        n_rel: usize,
        extent: usize,
        n_conv: usize,
        device: &Device,
        in_core: bool,
    ) -> Result<Self> {
        let swa = cfg.is_sliding(i);
        let name = |suffix: &str| format!("blk.{i}.{suffix}");
        let eps = cfg.rms_norm_eps() as f64;
        let (attn_norm, qkv_norms, k_proj, v_proj) = if swa {
            (
                Some(rms_norm(source, &name("attn_norm.weight"), eps)?),
                None,
                None,
                None,
            )
        } else {
            (
                None,
                Some([
                    rms_norm(source, &name("attn_q_inp_norm.weight"), eps)?,
                    rms_norm(source, &name("attn_k_inp_norm.weight"), eps)?,
                    rms_norm(source, &name("attn_v_inp_norm.weight"), eps)?,
                ]),
                Some(Linear::load(source, &name("attn_k_conv_proj.weight"))?),
                Some(Linear::load(source, &name("attn_v_conv_proj.weight"))?),
            )
        };
        let attn_query = if i == 0 {
            None
        } else {
            Some(queries(
                source,
                &name("attn_res_query.weight"),
                cfg.hidden_size,
                device,
            )?)
        };
        let (q_clip_dims, q_clip) = host_f32(source, &name("attn_q_clip.weight"))?;
        ensure!(
            q_clip_dims == [cfg.num_heads(), cfg.head_dim()],
            "q clip {q_clip_dims:?}"
        );
        let (rel_clip_dims, rel_clip) = host_f32(source, &name("attn_rel_clip.weight"))?;
        ensure!(
            rel_clip_dims == [cfg.num_heads(), n_rel],
            "rel clip {rel_clip_dims:?}"
        );
        let (bias_dims, mut rel_bias) = host_f32(source, &name("attn_rel_bias.weight"))?;
        ensure!(bias_dims == [extent, n_rel], "rel bias {bias_dims:?}");
        rel_bias.extend(std::iter::repeat_n(0.0, n_rel));
        let kv = cfg.num_kv_heads() * cfg.head_dim();
        let (k_dims, k_conv) = host_f32(source, &name("attn_k_conv.weight"))?;
        ensure!(k_dims == [kv, n_conv], "k conv {k_dims:?}");
        let (_, v_conv) = host_f32(source, &name("attn_v_conv.weight"))?;
        let (post_dims, post_conv) = host_f32(source, &name("attn_post_conv.weight"))?;
        ensure!(
            post_dims == [cfg.hidden_size, n_conv],
            "post conv {post_dims:?}"
        );
        let (_, ffn_conv) = host_f32(source, &name("ffn_post_conv.weight"))?;
        let bias = match host_f32(source, &name("exp_probs_b.bias")) {
            Ok((_, bias)) => bias,
            Err(err) if format!("{err:#}").contains(NO_TENSOR) => vec![0.0; cfg.expert_count],
            Err(err) => return Err(err),
        };
        let (msg_query, ctrl) = if in_core {
            let msg = queries(
                source,
                &name("loop_msg_query.weight"),
                cfg.hidden_size,
                device,
            )?;
            let ctrl = {
                let mut one = |which: &str| -> Result<Ctrl> {
                    Ok(Ctrl {
                        down: Linear::load(
                            source,
                            &name(&format!("loop_{which}_ctrl_down.weight")),
                        )?,
                        gain: Linear::load(
                            source,
                            &name(&format!("loop_{which}_ctrl_gain.weight")),
                        )?,
                        forget: Linear::load(
                            source,
                            &name(&format!("loop_{which}_ctrl_forget.weight")),
                        )?,
                    })
                };
                Some([one("q")?, one("k")?, one("v")?, one("ffn")?])
            };
            (Some(msg), ctrl)
        } else {
            (None, None)
        };
        Ok(Self {
            swa,
            q: Linear::load(source, &name("attn_q.weight"))?,
            k: Linear::load(source, &name("attn_k.weight"))?,
            v: Linear::load(source, &name("attn_v.weight"))?,
            o: Linear::load(source, &name("attn_output.weight"))?,
            gate: Linear::load(source, &name("attn_gate.weight"))?,
            rel: Linear::load(source, &name("attn_rel.weight"))?,
            sink: Linear::load(source, &name("attn_sink_proj.weight"))?,
            q_clip,
            rel_clip,
            rel_bias,
            k_conv,
            v_conv,
            post_conv,
            ffn_conv,
            k_proj,
            v_proj,
            attn_norm,
            qkv_norms,
            attn_query,
            ffn_query: queries(
                source,
                &name("ffn_res_query.weight"),
                cfg.hidden_size,
                device,
            )?,
            ffn_norm: rms_norm(source, &name("ffn_norm.weight"), eps)?,
            router: Linear::load(source, &name("ffn_gate_inp.weight"))?,
            bias,
            msg_query,
            ctrl,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use candle_core::quantized::k_quants::{BlockNvfp4, QK_NVFP4};

    #[test]
    fn cache_slots_are_one_per_visit() {
        assert_eq!(cache_slots(24, 6..18, 3), 48);
        // The first pass and every layer outside the core keep the layer's own slot.
        for layer in 0..24 {
            assert_eq!(slot_of(24, 6..18, layer, 0), layer);
        }
        // Each extra pass of the core takes a block of slots after the layers.
        assert_eq!(slot_of(24, 6..18, 6, 1), 24);
        assert_eq!(slot_of(24, 6..18, 17, 1), 35);
        assert_eq!(slot_of(24, 6..18, 6, 2), 36);
        assert_eq!(slot_of(24, 6..18, 17, 2), 47);
        // Every visit has its own slot, and together they fill the cache.
        let mut seen: Vec<usize> = (0..3)
            .flat_map(|pass| {
                let layers = if pass == 0 { 0..24 } else { 6..18 };
                layers.map(move |layer| slot_of(24, 6..18, layer, pass))
            })
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..cache_slots(24, 6..18, 3)).collect::<Vec<_>>());
    }

    fn inkling_metadata() -> HashMap<String, gguf_file::Value> {
        use gguf_file::Value;
        let mut m = HashMap::new();
        m.insert(
            "general.architecture".into(),
            Value::String("inkling2_loop".into()),
        );
        let mut put = |key: &str, v: Value| {
            m.insert(format!("inkling2_loop.{key}"), v);
        };
        put("block_count", Value::U32(24));
        put("embedding_length", Value::U32(2304));
        put(
            "attention.head_count",
            Value::Array(vec![Value::I32(24); 24]),
        );
        put(
            "attention.head_count_kv",
            Value::Array(vec![Value::U32(8); 24]),
        );
        put("attention.key_length", Value::U32(128));
        put("attention.layer_norm_rms_epsilon", Value::F32(1e-6));
        put("context_length", Value::U32(1024));
        put("expert_count", Value::U32(128));
        put("expert_used_count", Value::U32(8));
        put("expert_weights_scale", Value::F32(8.0));
        put("loop.start", Value::U32(6));
        put("loop.end", Value::U32(18));
        put("loop.count", Value::U32(3));
        put("vocab_size_unpadded", Value::U32(3));
        m
    }

    #[test]
    fn config_reads_the_loop_from_gguf_metadata() -> Result<()> {
        let config = ModelConfig::from_metadata(&inkling_metadata())?;
        assert_eq!(config.loop_core, Some((6..18, 3)));
        assert_eq!(config.num_layers, 24);
        assert_eq!(config.num_heads, 24);
        assert!(matches!(
            config.routing,
            crate::stage::Routing::SigmoidBias {
                scale: s,
                normalize: true
            } if s == 8.0
        ));
        Ok(())
    }

    fn qwen3_metadata() -> HashMap<String, gguf_file::Value> {
        use gguf_file::Value;
        let mut m = HashMap::new();
        m.insert("general.architecture".into(), Value::String("qwen3".into()));
        for (key, value) in [
            ("block_count", Value::U32(2)),
            ("embedding_length", Value::U32(32)),
            ("attention.head_count", Value::U32(4)),
            ("attention.head_count_kv", Value::U32(2)),
            ("attention.key_length", Value::U32(8)),
            ("context_length", Value::U32(16)),
        ] {
            m.insert(format!("qwen3.{key}"), value);
        }
        m.insert(
            "qwen3.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-6),
        );
        m.insert("qwen3.rope.freq_base".into(), Value::F32(10000.0));
        m
    }

    #[test]
    fn a_qwen3_config_has_no_loop() -> Result<()> {
        let config = ModelConfig::from_metadata(&qwen3_metadata())?;
        assert_eq!(config.loop_core, None);
        Ok(())
    }

    fn ramp(len: usize, salt: f32) -> Vec<f32> {
        (0..len).map(|i| ((i as f32 + salt) * 0.37).sin()).collect()
    }

    /// Two queries over six keys, the second one beyond a window of three.
    fn run_attend(keys: std::ops::Range<usize>, window: Option<usize>) -> Vec<f32> {
        let (dim, n_rel, extent) = (2, 2, 4);
        let (k, v) = (ramp(6 * dim, 1.0), ramp(6 * dim, 7.0));
        let (q, rel) = (ramp(2 * dim, 3.0), ramp(2 * n_rel, 5.0));
        let bias = ramp((extent + 1) * n_rel, 9.0);
        attend(
            &q,
            &k[keys.start * dim..keys.end * dim],
            &v[keys.start * dim..keys.end * dim],
            &rel,
            &bias,
            &[0.1, 0.2],
            2,
            1,
            1,
            dim,
            n_rel,
            extent,
            keys.len(),
            keys.start,
            4,
            window,
            0.7,
        )
    }

    /// A prompt longer than the sliding window: keys older than the window
    /// carry no weight, so attending over all of them equals attending over
    /// only the ones inside it (what the ring keeps).
    #[test]
    fn a_sliding_window_ignores_keys_older_than_the_window() {
        // Queries at positions 4 and 5, window 3: they see keys 2..=4 and 3..=5.
        let windowed = run_attend(0..6, Some(3));
        let kept = run_attend(2..6, Some(3));
        assert_eq!(windowed, kept);
        let unbounded = run_attend(0..6, None);
        assert_ne!(windowed, unbounded);
    }

    #[test]
    fn a_call_that_goes_back_inside_the_cache_is_refused_for_replay() -> Result<()> {
        let device = Device::Cpu;
        let rows = Tensor::zeros((1, 1, 5, 2), DType::F32, &device)?;
        let mut cache = KvCache::new(2);
        cache.layers[0] = Some(LayerState::Attention(LayerKv::new(&rows, &rows, 16)?));
        cache.conv[0] = Some(vec![0.0; 3]);
        // A continuation must start where the cache ends.
        resume(&mut cache, 5)?;
        let err = resume(&mut cache, 3).unwrap_err().to_string();
        assert!(err.contains(BEYOND_LAST_CALL), "{err}");
        let err = resume(&mut cache, 9).unwrap_err().to_string();
        assert!(err.contains(BEYOND_LAST_CALL), "{err}");
        // Replaying from zero drops the history of every slot, convolution too.
        resume(&mut cache, 0)?;
        assert!(cache.layers.iter().all(Option::is_none));
        assert!(cache.conv.iter().all(Option::is_none));
        Ok(())
    }

    #[test]
    fn clearing_after_a_failed_visit_forces_a_replay() -> Result<()> {
        let rows = Tensor::zeros((1, 1, 5, 2), DType::F32, &Device::Cpu)?;
        let mut cache = KvCache::new(2);
        cache.layers[0] = Some(LayerState::Attention(LayerKv::new(&rows, &rows, 16)?));
        cache.conv[0] = Some(vec![0.0; 3]);
        clear(&mut cache);
        // Slot 0 is empty now, so a retry that continues at 5 is refused.
        let err = resume(&mut cache, 5).unwrap_err().to_string();
        assert!(err.contains(BEYOND_LAST_CALL), "{err}");
        Ok(())
    }

    #[test]
    fn logit_finish_caps_and_drops_the_padding() -> Result<()> {
        let finish = LogitFinish {
            softcap: 2.0,
            unpadded: 2,
        };
        let z = Tensor::new(&[[0.0f32, 100.0, 7.0]], &Device::Cpu)?;
        let out = finish.apply(&z)?.to_vec2::<f32>()?;
        assert_eq!(out[0].len(), 2);
        assert_eq!(out[0][0], 0.0);
        assert!((out[0][1] - 2.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn logit_finish_is_only_for_the_loop_architecture() -> Result<()> {
        assert!(LogitFinish::from_metadata(&inkling_metadata())?.is_some());
        assert!(LogitFinish::from_metadata(&qwen3_metadata())?.is_none());
        Ok(())
    }

    use candle_core::quantized::QTensor;

    /// Experts of `blob` as a source that serves them one at a time only,
    /// like a store of pieces.
    struct PerExpertSource {
        experts: Vec<QTensor>,
        scale: Vec<f32>,
        metadata: HashMap<String, gguf_file::Value>,
    }

    impl TensorSource for PerExpertSource {
        fn tensor(&mut self, name: &str) -> Result<QTensor> {
            if name.ends_with(".scale") {
                let scale = Tensor::from_vec(self.scale.clone(), self.scale.len(), &Device::Cpu)?;
                return Ok(QTensor::quantize(&scale, GgmlDType::F32)?);
            }
            bail!("whole expert tensors are not served: {name}")
        }

        fn expert(&mut self, _name: &str, expert: u32) -> Result<QTensor> {
            let tensor = &self.experts[expert as usize];
            Ok(QTensor::quantize(
                &tensor.dequantize(&Device::Cpu)?,
                tensor.dtype(),
            )?)
        }

        fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
            &self.metadata
        }
    }

    /// `experts` experts of `rows x cols` weights of `dtype`, filled with a
    /// deterministic pattern, and the same experts expanded to `f32`.
    fn per_expert_source(
        dtype: GgmlDType,
        experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(PerExpertSource, Vec<Vec<f32>>)> {
        let mut quantized = Vec::new();
        let mut wide = Vec::new();
        for e in 0..experts {
            let values: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 31 + e * 17 + 5) % 97) as f32 - 48.0) / 40.0)
                .collect();
            let tensor = QTensor::quantize(
                &Tensor::from_vec(values, (rows, cols), &Device::Cpu)?,
                dtype,
            )?;
            wide.push(tensor.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1()?);
            quantized.push(tensor);
        }
        let source = PerExpertSource {
            experts: quantized,
            scale: (0..experts).map(|e| 1.0 + e as f32).collect(),
            metadata: HashMap::new(),
        };
        Ok((source, wide))
    }

    #[test]
    fn host_experts_are_read_one_expert_at_a_time() -> Result<()> {
        let (mut source, wide) = per_expert_source(GgmlDType::Q8_0, 3, 2, 64)?;
        let blob = Blob::read(&mut source, "blk.0.ffn_down_exps.weight", 3)?;
        assert_eq!((blob.n, blob.rows, blob.cols), (3, 2, 64));
        let x = vec![1.0f32; 64];
        let mut out = vec![0f32; 2];
        blob.matvec(2, &blob.quantize(&x)?, &mut out)?;
        let want: f32 = wide[2][..64].iter().sum();
        assert!(
            (out[0] - want).abs() <= 0.02 * want.abs() + 1e-3,
            "{} vs {want}",
            out[0]
        );
        Ok(())
    }

    #[test]
    fn nvfp4_experts_carry_their_scale_read_per_expert() -> Result<()> {
        let (mut source, _) = per_expert_source(GgmlDType::Nvfp4, 3, 2, 64)?;
        let blob = Blob::read(&mut source, "blk.0.ffn_down_exps.weight", 3)?;
        assert_eq!(blob.scale, vec![1.0, 2.0, 3.0]);
        Ok(())
    }

    /// Row-wise reduction against the expanded expert, for the three block
    /// types an Inkling GGUF uses.
    #[test]
    fn fused_matvec_matches_the_expanded_expert() -> Result<()> {
        for (dtype, cols) in [
            (GgmlDType::Nvfp4, 128),
            (GgmlDType::Q8_0, 128),
            (GgmlDType::Q5K, 512),
        ] {
            let (mut source, wide) = per_expert_source(dtype, 3, 5, cols)?;
            let blob = Blob::read(&mut source, "blk.0.ffn_gate_up_exps.weight", 3)?;
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            let input = blob.quantize(&x)?;
            for (expert, wide) in wide.iter().enumerate() {
                let mut got = vec![0f32; 5];
                blob.matvec(expert, &input, &mut got)?;
                for (row, got) in got.iter().enumerate() {
                    let want: f32 = wide[row * cols..(row + 1) * cols]
                        .iter()
                        .zip(&x)
                        .map(|(w, x)| w * x)
                        .sum();
                    // `x` is quantized to 8 bits like llama.cpp does.
                    let scale: f32 = wide[row * cols..(row + 1) * cols]
                        .iter()
                        .zip(&x)
                        .map(|(w, x)| (w * x).abs())
                        .sum();
                    assert!(
                        (got - want).abs() <= 0.02 * scale + 1e-3,
                        "{dtype:?}: {got} vs {want}"
                    );
                }
            }
        }
        Ok(())
    }

    /// `experts` experts of 4 rows of the narrowest width `dtype` allows.
    fn tiny_blob(dtype: GgmlDType, experts: usize) -> Result<Blob> {
        let cols = if dtype == GgmlDType::Q5K { 256 } else { 64 };
        let (mut source, _) = per_expert_source(dtype, experts, 4, cols)?;
        Blob::read(&mut source, "blk.0.ffn_down_exps.weight", experts)
    }

    #[test]
    fn one_quantized_input_serves_every_expert() -> Result<()> {
        // Same bits whether the row is quantized once or once per expert.
        let blob = tiny_blob(GgmlDType::Q8_0, 3)?;
        let x = ramp(blob.cols, 0.3);
        let shared = blob.quantize(&x)?;
        for e in 0..3 {
            let (mut a, mut b) = (vec![0f32; 4], vec![0f32; 4]);
            blob.matvec(e, &shared, &mut a)?;
            blob.matvec(e, &blob.quantize(&x)?, &mut b)?;
            assert_eq!(a, b);
        }
        Ok(())
    }

    #[test]
    fn an_input_quantized_for_another_type_is_refused() -> Result<()> {
        let q5k = tiny_blob(GgmlDType::Q5K, 1)?;
        let q8 = tiny_blob(GgmlDType::Q8_0, 1)?;
        let wrong = q8.quantize(&ramp(q8.cols, 0.1))?;
        let err = q5k.matvec(0, &wrong, &mut [0f32; 4]).unwrap_err();
        assert!(err.to_string().contains("another block type"), "{err}");
        // A row of the wrong length never gets as far as a matvec.
        assert!(q8.quantize(&ramp(q8.cols + 32, 0.1)).is_err());
        Ok(())
    }

    #[test]
    fn experts_stay_on_the_host_when_they_do_not_fit() {
        // A gigabyte is kept free for the trunk's own buffers and the activations.
        assert!(!fits_on_device(8 << 30, 8 << 30));
        assert!(!fits_on_device((7 << 30) + 1, 8 << 30));
        assert!(fits_on_device(3 << 30, 7 << 30));
    }

    #[test]
    fn situ_tensor_matches_the_host_situ() -> Result<()> {
        let hidden: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.9).collect();
        let mut want = vec![0f32; 8];
        situ(&hidden, 2.0, 1.5, &mut want);
        let x = Tensor::from_vec(hidden, (1, 16), &Device::Cpu)?;
        let got = situ_tensor(&x, 2.0, 1.5)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got.len(), 8);
        for (got, want) in got.iter().zip(&want) {
            assert!((got - want).abs() <= 1e-5, "{got} vs {want}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn device_experts_match_host_experts() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (mut source, _) = per_expert_source(GgmlDType::Nvfp4, 4, 128, 64)?;
        let up = Blob::read(&mut source, "blk.0.ffn_gate_up_exps.weight", 4)?;
        let (mut source, _) = per_expert_source(GgmlDType::Nvfp4, 4, 64, 64)?;
        let down = Blob::read(&mut source, "blk.0.ffn_down_exps.weight", 4)?;
        let host = HostExperts {
            up: vec![up],
            down: vec![down],
        };
        let on_device = DeviceExperts::upload(&host, &device)?;
        let picked = [(1u32, 0.6f32), (3, 0.4)];
        let situ = (1.5f32, 1.2f32);
        // Three rows of one tensor, taken the way `experts_at` does: a view with an
        // offset, driven one row at a time.
        let rows: Vec<Vec<f32>> = (0..3).map(|t| ramp(64, 0.3 + t as f32 * 7.3)).collect();
        let all = Tensor::from_vec(rows.concat(), (3, 64), &device)?;
        for (t, row) in rows.iter().enumerate() {
            let want = routed_sum(&host.up[0], &host.down[0], row, &picked, situ, 64)?;
            let got = on_device
                .routed_sum(0, &all.narrow(0, t, 1)?, &picked, situ)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let top = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            for (got, want) in got.iter().zip(&want) {
                assert!((got - want).abs() <= 2e-2 * top, "row {t}: {got} vs {want}");
            }
        }
        Ok(())
    }

    #[test]
    fn experts_give_the_same_bits_on_every_run() -> Result<()> {
        // Parallel experts, summed in routing order: two runs agree bit for bit.
        let (mut source, _) = per_expert_source(GgmlDType::Q8_0, 4, 64, 64)?;
        let up = Blob::read(&mut source, "blk.0.ffn_gate_up_exps.weight", 4)?;
        let (mut source, _) = per_expert_source(GgmlDType::Q8_0, 4, 64, 32)?;
        let down = Blob::read(&mut source, "blk.0.ffn_down_exps.weight", 4)?;
        let row = ramp(64, 0.9);
        let picked = [(0u32, 0.5f32), (2, 0.3), (3, 0.2)];
        let run = || routed_sum(&up, &down, &row, &picked, (1.0, 1.0), 64);
        let (first, second) = (run()?, run()?);
        assert!(first.iter().any(|v| *v != 0.0));
        assert_eq!(first, second);
        Ok(())
    }

    /// `mix` by plain loops: states last to first, then `cur`, all normalized.
    fn reference_mix(blocks: &[Tensor], cur: &Tensor, query: &Tensor) -> Result<Tensor> {
        let rows = |t: &Tensor| t.to_vec2::<f32>();
        let norm = |row: &[f32]| -> Vec<f32> {
            let var = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
            row.iter().map(|v| v / (var + 1e-6).sqrt()).collect()
        };
        let (cur, query) = (rows(cur)?, rows(query)?);
        let blocks: Vec<Vec<Vec<f32>>> = blocks.iter().map(rows).collect::<Result<_, _>>()?;
        let hidden = cur[0].len();
        let (tokens, queries) = (cur.len(), query.len());
        let mut out = vec![0f32; queries * tokens * hidden];
        for t in 0..tokens {
            let mut states: Vec<Vec<f32>> = blocks.iter().rev().map(|b| norm(&b[t])).collect();
            states.push(norm(&cur[t]));
            for (q, query) in query.iter().enumerate() {
                let scores: Vec<f32> = states
                    .iter()
                    .map(|s| {
                        s.iter().zip(query).map(|(a, b)| a * b).sum::<f32>()
                            / (hidden as f32).sqrt()
                    })
                    .collect();
                let top = scores.iter().cloned().fold(f32::MIN, f32::max);
                let exp: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
                let sum: f32 = exp.iter().sum();
                for (w, state) in exp.iter().zip(&states) {
                    for (h, v) in state.iter().enumerate() {
                        out[(q * tokens + t) * hidden + h] += w / sum * v;
                    }
                }
            }
        }
        Ok(Tensor::from_vec(
            out,
            (queries, tokens, hidden),
            &Device::Cpu,
        )?)
    }

    #[test]
    fn mix_takes_blocks_already_normalized() -> Result<()> {
        // Two tokens, hidden 4, one stored block, two queries.
        let dev = Device::Cpu;
        let block = Tensor::new(&[[1f32, 2., 3., 4.], [0., -1., 0., 1.]], &dev)?;
        let cur = Tensor::new(&[[4f32, 3., 2., 1.], [1., 1., 1., 1.]], &dev)?;
        let query = Tensor::new(&[[0.5f32, 0., 0., 0.], [0., 0., 0.25, 0.]], &dev)?;
        let got = mix(
            &[rms_plain(&block, 1e-6)?],
            &cur,
            &query.t()?.contiguous()?,
            1e-6,
        )?;
        let want = reference_mix(&[block], &cur, &query)?;
        assert_eq!(got.dims(), &[2, 2, 4]);
        let diff = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-6, "{diff}");
        Ok(())
    }

    /// Experts past the first start at `index * stride` inside one byte buffer:
    /// that offset has to stay on a block boundary for the cast in `blocks_of`.
    #[test]
    fn matvec_reads_an_expert_past_the_first_at_its_own_offset() -> Result<()> {
        const EXPERTS: usize = 4;
        // An odd number of rows, so the stride is not a multiple of a wider alignment.
        const ROWS: usize = 3;
        for (dtype, cols) in [(GgmlDType::Q8_0, 96), (GgmlDType::Q5K, 256)] {
            let (mut source, wide) = per_expert_source(dtype, EXPERTS, ROWS, cols)?;
            let blob = Blob::read(&mut source, "blk.0.ffn_down_exps.weight", EXPERTS)?;
            assert_eq!(
                blob.stride,
                ROWS * cols / dtype.block_size() * dtype.type_size(),
                "{dtype:?}"
            );
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i * 29 % 67) as f32 - 33.0) / 33.0)
                .collect();
            let mut input = blob.quantize(&x)?;
            let mut first = vec![0f32; ROWS];
            blob.matvec(0, &input, &mut first)?;
            for (expert, wide) in wide.iter().enumerate().skip(1) {
                let mut got = vec![0f32; ROWS];
                blob.matvec(expert, &input, &mut got)?;
                for (row, got) in got.iter().enumerate() {
                    let products = wide[row * cols..(row + 1) * cols]
                        .iter()
                        .zip(&x)
                        .map(|(w, x)| w * x);
                    let want: f32 = products.clone().sum();
                    // `x` is quantized to 8 bits like llama.cpp does.
                    let scale: f32 = products.map(f32::abs).sum();
                    assert!(
                        (got - want).abs() <= 0.02 * scale + 1e-3,
                        "{dtype:?} expert {expert} row {row}: {got} vs {want}"
                    );
                }
                assert_ne!(got, first, "{dtype:?}: expert {expert} read expert 0");
            }
            let mut out = vec![0f32; ROWS];
            assert!(blob.matvec(EXPERTS, &input, &mut out).is_err(), "{dtype:?}");
            match &mut input {
                Input::Q8_0(blocks) => blocks.truncate(blocks.len() - 1),
                Input::Q8K(blocks) => blocks.truncate(blocks.len() - 1),
            }
            assert!(blob.matvec(1, &input, &mut out).is_err(), "{dtype:?}");
        }
        Ok(())
    }

    #[test]
    fn experts_that_split_a_block_are_refused() -> Result<()> {
        let (mut source, _) = per_expert_source(GgmlDType::Q8_0, 2, 2, 64)?;
        let wrong = Tensor::from_vec(vec![0f32; 2 * 100], (2, 100), &Device::Cpu)?;
        source.experts[1] = QTensor::quantize(&wrong, GgmlDType::F32)?;
        let err = Blob::read(&mut source, "blk.0.ffn_down_exps.weight", 2)
            .err()
            .context("mixed experts must fail")?;
        assert!(err.to_string().contains("expert 1"), "{err}");
        Ok(())
    }

    #[test]
    fn nvfp4_block_matches_the_ue4m3_e2m1_product() {
        let mut qs = [0u8; 32];
        qs[0] = 0x71;
        let block = BlockNvfp4 {
            d: [0x38, 0, 0, 0],
            qs,
        };
        let mut ys = [0f32; QK_NVFP4];
        BlockNvfp4::to_float(std::slice::from_ref(&block), &mut ys);
        assert_eq!(ys[0], 0.5);
        assert_eq!(ys[8], 6.0);
        assert_eq!(ys[16], 0.0);
    }
}
