//! Dense Qwen3 and Qwen3.5 (linear and full attention) trunk run with ggml on Vulkan or CUDA.
//!
//! The blocks are built on the GPU with the GGUF weights as they are (Q4_K, Q6_K...), the
//! K/V cache is f16 and the hidden states are handed back on the host. The graph is compiled
//! once and reused from token to token (see `graph.rs`). The order of the
//! operations follows `qwen3.cpp` and `qwen35.cpp` from the pinned tag `b12835`. A linear block
//! keeps a fixed state (the delta rule's matrix, the window of its convolution and the inputs
//! of the last call, if it had at most `MAX_MARKS` positions) in a buffer of its own. That
//! call stays pending, as in `delta-net-base.cpp`: the next one replays the positions it
//! keeps, so a cache goes back inside the last call and no further. The whole pass runs under
//! `Gpu::lock()` and is split between the GPU and the ggml CPU backend through its
//! scheduler, so an operation the driver does not support does not stop the answer.

use std::collections::HashSet;
use std::ffi::CString;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Tensor};
use tracing::{debug, info, warn};

use super::Gpu;
use super::graph::{self, Compiled, Key, KvWrite};
use super::sys::{self, Buffer, Context as GgmlContext, Graph, Scheduler, Tensor as GgmlTensor};
use crate::kv::{BEYOND_LAST_CALL, MAX_MARKS, capacity_to};
use crate::positions::Positions;
use crate::source::TensorSource;
use crate::stage::{LinearDims, ModelConfig, OutputGate};

/// Frees a half-built context (and its buffer, if already reserved) before returning an
/// error: ggml has no RAII and a `bail!` must not leave GPU memory dangling.
unsafe fn free_partial(api: &sys::Api, ctx: GgmlContext, buffer: Option<Buffer>) {
    unsafe {
        if let Some(buffer) = buffer.filter(|b| !b.is_null()) {
            (api.buffer_free)(buffer);
        }
        if !ctx.is_null() {
            (api.free)(ctx);
        }
    }
}

/// Node slack per layer when building a graph (a layer has ~35 nodes).
pub(super) const NODES_PER_LAYER: usize = 96;
/// Extra tensors and nodes for inputs, copies and output.
pub(super) const EXTRA: usize = 96;
/// Positions reserved when a conversation starts.
const INITIAL_KV: usize = 256;

/// Geometry and RoPE parameters that the trunk and its cache need from the model.
#[derive(Clone, Copy)]
pub(super) struct Geometry {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub max_positions: usize,
    pub layers: usize,
    pub rope_dim: usize,
    /// The M-RoPE sections `[t, h, w]` of a model that takes a position per axis.
    pub mrope: Option<[usize; 3]>,
    /// The number in the model of the first layer of the trunk.
    pub first_layer: usize,
    /// The linear blocks of the model; `None` when every block has full attention.
    pub linear: Option<LinearDims>,
    /// The gate full attention applies to its answer, carried by the q projection.
    pub output_gate: Option<OutputGate>,
    /// The gate a linear block applies to its normed answer.
    pub linear_gate: OutputGate,
}

impl Geometry {
    fn of(cfg: &ModelConfig, range: &Range<usize>) -> Self {
        Self {
            hidden: cfg.hidden_size,
            heads: cfg.num_heads(),
            kv_heads: cfg.num_kv_heads(),
            head_dim: cfg.head_dim(),
            eps: cfg.rms_norm_eps(),
            rope_theta: cfg.rope_theta() as f32,
            max_positions: cfg.max_positions(),
            layers: range.len(),
            rope_dim: cfg.rope_dims(),
            mrope: cfg.mrope,
            first_layer: range.start,
            linear: cfg.linear,
            output_gate: cfg.output_gate,
            linear_gate: cfg.linear_gate,
        }
    }

    /// Whether the `i`th layer of the trunk is a linear block.
    fn is_linear(&self, i: usize) -> bool {
        self.linear
            .is_some_and(|l| !(self.first_layer + i + 1).is_multiple_of(l.interval))
    }

    /// Whether any layer of the trunk keeps a fixed state.
    #[cfg(test)]
    fn recurrent(&self) -> bool {
        (0..self.layers).any(|i| self.is_linear(i))
    }

    pub(super) fn bytes_per_key(&self) -> usize {
        self.head_dim * self.kv_heads * 2
    }
}

/// How the last graph ended up split between the GPU and the ggml CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placement {
    pub on_gpu: usize,
    pub on_cpu: usize,
    pub splits: i32,
}

/// What `Trunk::report` found in an allocated graph.
struct Placed {
    placement: Placement,
    /// Each operation that runs off the graphics device, with the backend that runs it.
    fallbacks: Vec<(String, String)>,
}

impl Placed {
    /// Whether a K/V write is one of the fallbacks (the backend lacks `set_rows`).
    fn lacks_set_rows(&self) -> bool {
        let kv_write = graph::KV_WRITE.to_bytes();
        self.fallbacks
            .iter()
            .any(|(name, _)| name.as_bytes() == kv_write)
    }
}

/// Time of each phase of `Trunk::forward`, summed over `calls` one-row calls (the build,
/// schedule and report phases only happen when a graph is compiled).
#[derive(Debug, Clone, Copy, Default)]
pub struct Phases {
    /// Graphs compiled (a reused graph adds none).
    pub builds: u32,
    /// Writing the inputs of the call (host to device).
    pub prepare: Duration,
    /// Building the nodes of the blocks and the graph.
    pub build: Duration,
    /// Allocating the graph in the scheduler.
    pub schedule: Duration,
    /// Walking the nodes through the FFI to count them per backend.
    pub report: Duration,
    pub compute: Duration,
    pub read_back: Duration,
    pub calls: u32,
}

impl Phases {
    /// Adds the time of one call's phases (not its counters).
    fn add(&mut self, other: &Phases) {
        self.prepare += other.prepare;
        self.build += other.build;
        self.schedule += other.schedule;
        self.report += other.report;
        self.compute += other.compute;
        self.read_back += other.read_back;
    }

    /// Milliseconds per call, in the order of the fields.
    fn per_call_ms(&self) -> [f64; 6] {
        let n = f64::from(self.calls.max(1));
        [
            self.prepare,
            self.build,
            self.schedule,
            self.report,
            self.compute,
            self.read_back,
        ]
        .map(|d| d.as_secs_f64() * 1e3 / n)
    }
}

/// A block of weights in its own device buffer: uploaded only once, and shared (`Arc`) by
/// every trunk that holds the layer, so a trunk rebuilt over overlapping layers does not
/// upload them again.
pub(super) struct LayerWeights {
    _ctx: GgmlContext,
    _buffer: Buffer,
    pub attn_norm: GgmlTensor,
    /// The norm before the MLP (`post_attention_norm` in Qwen3.5).
    pub ffn_norm: GgmlTensor,
    pub gate: GgmlTensor,
    pub up: GgmlTensor,
    pub down: GgmlTensor,
    pub mixer: Mixer,
    gpu: &'static Gpu,
}

/// What a block does between its two norms.
pub(super) enum Mixer {
    Full(FullWeights),
    Linear(LinearWeights),
}

pub(super) struct FullWeights {
    pub wq: GgmlTensor,
    pub wk: GgmlTensor,
    pub wv: GgmlTensor,
    pub wo: GgmlTensor,
    pub q_norm: GgmlTensor,
    pub k_norm: GgmlTensor,
    /// Per-head attention sinks (Flint's `blk.N.attn_sinks.weight`); `None` when the
    /// block has no sinks, so the trunk does not call `flash_attn_ext_add_sinks`.
    pub sinks: Option<GgmlTensor>,
    /// Whether this block applies RoPE. `false` for a NoPE layer (Flint), so the trunk
    /// passes the normed projections straight to the attention.
    pub rope: bool,
}

/// A linear (gated delta net) block; the vectors and the filters are f32.
pub(super) struct LinearWeights {
    pub qkv: GgmlTensor,
    pub z: GgmlTensor,
    pub beta: GgmlTensor,
    pub alpha: GgmlTensor,
    pub conv: GgmlTensor,
    pub dt_bias: GgmlTensor,
    pub a: GgmlTensor,
    pub norm: GgmlTensor,
    pub out: GgmlTensor,
}

// SAFETY: the weights are written once at load and then only read by graphs, always under
// the `Gpu` lock (as the trunks that hold them).
unsafe impl Send for LayerWeights {}
unsafe impl Sync for LayerWeights {}

impl Drop for LayerWeights {
    fn drop(&mut self) {
        let _turn = self.gpu.lock();
        let api = &self.gpu.ggml.api;
        // SAFETY: the buffer and the context were created together, are freed once and no
        // graph is using them (we hold the device lock).
        unsafe {
            (api.buffer_free)(self._buffer);
            (api.free)(self._ctx);
        }
    }
}

/// Data to create the cache of a conversation on demand. Held by `KvCache`.
#[derive(Clone, Copy)]
pub struct Spec {
    gpu: &'static Gpu,
    geom: Geometry,
}

impl Spec {
    /// An empty cache on the GPU, without touching any other conversation.
    pub fn cache(&self) -> Result<Cache> {
        Cache::new(
            self.gpu,
            self.geom,
            INITIAL_KV.min(self.geom.max_positions.max(1)),
        )
    }
}

/// What a layer keeps of a conversation, in the buffers of its `Cache`.
#[derive(Clone, Copy)]
pub(super) struct CacheLayer {
    /// K and V of a full-attention block.
    pub kv: Option<(GgmlTensor, GgmlTensor)>,
    pub rs: Option<Recurrent>,
}

/// The fixed state of a linear block.
#[derive(Clone, Copy)]
pub(super) struct Recurrent {
    /// `[channels, kernel - 1 + MAX_MARKS]`: the window of the convolution before the
    /// pending positions, then their inputs.
    pub conv: GgmlTensor,
    /// `[width, width, v heads]`: the delta rule's matrix before the pending positions.
    pub state: GgmlTensor,
    /// `[width, k heads, MAX_MARKS]`: the keys of the pending positions.
    pub pend_k: GgmlTensor,
    /// `[width, v heads, MAX_MARKS]`: their values.
    pub pend_v: GgmlTensor,
    /// `[1, v heads, 2 * MAX_MARKS]`: their decays, then their betas.
    pub pend_gb: GgmlTensor,
}

/// Tensors in one device buffer.
#[derive(Clone, Copy)]
struct Store {
    ctx: GgmlContext,
    buffer: Buffer,
    bytes: u64,
}

impl Store {
    /// Creates one tensor of each `(type, dimensions)` and reserves their buffer, whose
    /// content is undefined; `None` without any.
    fn new(gpu: &Gpu, shapes: &[(i32, [usize; 3])]) -> Result<Option<(Self, Vec<GgmlTensor>)>> {
        if shapes.is_empty() {
            return Ok(None);
        }
        let api = &gpu.ggml.api;
        // SAFETY: parameters by value with the signature from the header of the pinned version.
        let ctx = unsafe {
            (api.init)(sys::InitParams {
                mem_size: (api.tensor_overhead)() * (shapes.len() + EXTRA),
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        ensure!(!ctx.is_null(), "ggml could not create a cache context");
        let mut bytes = 0;
        // SAFETY: the dimensions come from the model configuration and are positive.
        let tensors: Vec<GgmlTensor> = shapes
            .iter()
            .map(|&(dtype, [a, b, c])| {
                let width = if dtype == sys::TYPE_F32 { 4 } else { 2 };
                bytes += (a * b * c * width) as u64;
                unsafe { (api.new_tensor_3d)(ctx, dtype, a as i64, b as i64, c as i64) }
            })
            .collect();
        if tensors.iter().any(|t| t.is_null()) {
            unsafe { free_partial(api, ctx, None) };
            bail!("ggml could not create the cache tensors");
        }
        // SAFETY: the tensors belong to the context and the backend is alive.
        let buffer = unsafe { (api.alloc_ctx_tensors)(ctx, gpu.backend) };
        if buffer.is_null() {
            unsafe { free_partial(api, ctx, None) };
            bail!("ggml could not allocate a cache buffer");
        }
        Ok(Some((Self { ctx, buffer, bytes }, tensors)))
    }
}

/// Source of `Cache::id`: never reused, so a graph compiled for a cache that is gone can
/// never match the key of a new one.
static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Cache of the ggml trunk: `capacity` contiguous positions of K/V in dimension 2 for the
/// full-attention layers, and the fixed state of the linear ones.
pub struct Cache {
    id: u64,
    layers: Vec<CacheLayer>,
    /// Moves whole when the conversation grows.
    kv: Option<Store>,
    /// Never moves; zeroed by the call at offset 0.
    state: Option<Store>,
    len: usize,
    /// With linear blocks, the positions their state holds: from there to `len` they are
    /// pending, and a call can go back to any of them.
    base: usize,
    /// The layers (positions in the trunk) the last call ran: with linear blocks, the ones
    /// whose state a call can go on from.
    ran: Range<usize>,
    /// The oldest position a later call may go back to, however many calls from now
    /// (`KvCache::keep_from`).
    pub(crate) keep_from: Option<usize>,
    /// With linear blocks and `keep_from`, the hidden states of the pending positions.
    pending: Vec<f32>,
    capacity: usize,
    geom: Geometry,
    gpu: &'static Gpu,
}

impl Cache {
    fn new(gpu: &'static Gpu, geom: Geometry, capacity: usize) -> Result<Self> {
        let mut layers = vec![CacheLayer { kv: None, rs: None }; geom.layers];
        let mut shapes = Vec::new();
        if let Some(dims) = geom.linear {
            for _ in (0..geom.layers).filter(|&i| geom.is_linear(i)) {
                let channels = dims.conv_channels();
                let history = dims.conv_kernel - 1 + MAX_MARKS;
                shapes.push((sys::TYPE_F32, [channels, history, 1]));
                shapes.push((sys::TYPE_F32, [dims.state, dims.state, dims.v_heads]));
                shapes.push((sys::TYPE_F32, [dims.state, dims.k_heads, MAX_MARKS]));
                shapes.push((sys::TYPE_F32, [dims.state, dims.v_heads, MAX_MARKS]));
                shapes.push((sys::TYPE_F32, [1, dims.v_heads, 2 * MAX_MARKS]));
            }
        }
        let mut state = None;
        if let Some((store, tensors)) = Store::new(gpu, &shapes)? {
            state = Some(store);
            let linear = layers
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| geom.is_linear(*i));
            for ((_, layer), five) in linear.zip(tensors.as_chunks::<5>().0) {
                let &[conv, state, pend_k, pend_v, pend_gb] = five;
                layer.rs = Some(Recurrent {
                    conv,
                    state,
                    pend_k,
                    pend_v,
                    pend_gb,
                });
            }
        }
        // From here `cache` owns the buffers: an error frees them.
        let mut cache = Self {
            id: 0,
            layers,
            kv: None,
            state,
            len: 0,
            base: 0,
            ran: 0..0,
            keep_from: None,
            pending: Vec::new(),
            capacity,
            geom,
            gpu,
        };
        if let Some((store, tensors)) = cache.new_kv(capacity)? {
            cache.set_kv(store, &tensors);
        }
        cache.id = NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed);
        Ok(cache)
    }

    /// Zeroed K and V of `capacity` positions for the full-attention layers.
    fn new_kv(&self, capacity: usize) -> Result<Option<(Store, Vec<GgmlTensor>)>> {
        let geom = self.geom;
        let shape = (sys::TYPE_F16, [geom.head_dim, geom.kv_heads, capacity]);
        let full = (0..geom.layers).filter(|&i| !geom.is_linear(i)).count();
        let made = Store::new(self.gpu, &vec![shape; full * 2])?;
        if let Some((store, _)) = &made {
            // SAFETY: the buffer is alive and holds only these tensors.
            unsafe { (self.gpu.ggml.api.buffer_clear)(store.buffer, 0) };
        }
        Ok(made)
    }

    fn set_kv(&mut self, store: Store, tensors: &[GgmlTensor]) {
        self.kv = Some(store);
        let geom = self.geom;
        let full = self
            .layers
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| !geom.is_linear(*i));
        for ((_, layer), pair) in full.zip(tensors.as_chunks::<2>().0) {
            layer.kv = Some((pair[0], pair[1]));
        }
    }

    /// Grows with the same rule as the candle cache, copying the positions
    /// already computed. It must be called without the device lock.
    fn grow(&mut self, needed: usize) -> Result<()> {
        let capacity = capacity_to(self.capacity, needed, self.geom.max_positions);
        ensure!(
            capacity >= needed,
            "the conversation needs {needed} positions, the model allows {}",
            self.geom.max_positions
        );
        if let Some((store, tensors)) = self.new_kv(capacity)? {
            let api = &self.gpu.ggml.api;
            // Each position takes `bytes_per_key` contiguous bytes, so the first `len`
            // positions are read and written without views: `ggml_backend_tensor_copy` needs
            // `src->buffer` (views have none) and views stay in the context forever,
            // exhausting its memory after a few growths.
            let bytes = self.geom.bytes_per_key() * self.len;
            let mut staging = vec![0u8; bytes];
            let _turn = self.gpu.lock();
            let before = self.layers.iter().filter_map(|l| l.kv);
            // SAFETY: the tensors are alive, the lock is held and no graph is running;
            // `bytes` fits both tensors because `len <= capacity` of both, and the old
            // buffer is freed once, after its last read.
            unsafe {
                for (src, &dst) in before.flat_map(|(k, v)| [k, v]).zip(&tensors) {
                    (api.tensor_get)(src, staging.as_mut_ptr().cast(), 0, bytes);
                    (api.tensor_set)(dst, staging.as_ptr().cast(), 0, bytes);
                }
                if let Some(old) = self.kv {
                    free_partial(api, old.ctx, Some(old.buffer));
                }
            }
            self.set_kv(store, &tensors);
        }
        self.capacity = capacity;
        self.id = NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Discards the positions at or after `offset`: the next calls
    /// overwrite those positions, so shortening the length is enough. An offset
    /// beyond what is stored would leave uncomputed gaps in the cache. With linear
    /// blocks only the pending positions of the last call, or 0 (start again), can be
    /// gone back to: their state holds the earlier ones folded in.
    pub fn truncate(&mut self, offset: usize) -> Result<()> {
        if self.state.is_none() {
            ensure!(
                offset <= self.len,
                "offset {offset} is beyond the {} cached positions",
                self.len
            );
        } else if offset == 0 {
            self.base = 0;
            self.pending.clear();
        } else {
            ensure!(
                self.base <= offset && offset <= self.len,
                "offset {offset} is {BEYOND_LAST_CALL} ({}..={})",
                self.base,
                self.len
            );
            self.pending
                .truncate((offset - self.base) * self.geom.hidden);
        }
        self.len = offset;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether a call past position 0 can run `layers` (positions in the trunk). With
    /// linear blocks only if the call before ran them: any of its range, at any cut.
    pub fn covers(&self, layers: &Range<usize>) -> bool {
        self.state.is_none() || (self.ran.start <= layers.start && layers.end <= self.ran.end)
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Of `bytes`, those of the fixed state of the linear blocks, pending inputs
    /// included.
    pub fn state_bytes(&self) -> u64 {
        self.state.map_or(0, |s| s.bytes)
    }

    pub fn bytes(&self) -> u64 {
        [self.kv, self.state]
            .iter()
            .flatten()
            .map(|s| s.bytes)
            .sum()
    }
}

// SAFETY: the buffers and tensors belong to this process and are only used with `Gpu::lock`.
unsafe impl Send for Cache {}
unsafe impl Sync for Cache {}

impl Drop for Cache {
    fn drop(&mut self) {
        let _turn = self.gpu.lock();
        let api = &self.gpu.ggml.api;
        // SAFETY: each buffer and context is freed once, with no graphs running.
        unsafe {
            for store in [self.kv, self.state].into_iter().flatten() {
                free_partial(api, store.ctx, Some(store.buffer));
            }
        }
    }
}

/// Trunk engine. The ggml pointers are opaque, belong to this process and
/// are only used with `Gpu::lock()` held.
pub struct Trunk {
    gpu: &'static Gpu,
    geom: Geometry,
    range: Range<usize>,
    weights: Vec<Arc<LayerWeights>>,
    /// The attention window of each layer in `range` (`None` for full attention), so the
    /// compiled graph masks keys outside the window for a SWA layer (Spark, Flint).
    windows: Vec<Option<usize>>,
    /// One scheduler for the trunk's whole life: each graph is allocated in it in turn.
    scheduler: Scheduler,
    /// The graph of the last call, reused while its key does not change.
    compiled: Mutex<Option<Compiled>>,
    /// Set once the backend is seen to lack `set_rows`: K/V are written through views.
    views: AtomicBool,
    placement: Mutex<Placement>,
    phases: Mutex<Phases>,
    logged_shapes: Mutex<HashSet<usize>>,
    warned: Mutex<HashSet<String>>,
    /// Makes the next call fail after its graph has run.
    #[cfg(test)]
    fail_next: AtomicBool,
}

// SAFETY: all resources live as long as the trunk and are used under the `Gpu` lock.
unsafe impl Send for Trunk {}
unsafe impl Sync for Trunk {}

impl Trunk {
    /// Runs one row through every layer with a cache that is thrown away: what would make
    /// the first question fail (a graph that does not fit or compute) fails here.
    pub(crate) fn probe(&self) -> Result<()> {
        if self.range.is_empty() {
            return Ok(());
        }
        let row = Tensor::zeros((1, 1, self.geom.hidden), DType::F32, &Device::Cpu)?;
        let mut cache = self.spec().cache()?;
        self.forward(&row, 0, &mut cache, self.range.clone())?;
        Ok(())
    }

    /// Reads the weights of the range and uploads them to the device. `cfg` must be dense
    /// Qwen3 or dense Qwen3.5; `source` should hand out tensors in main memory, so that the
    /// weights are not in the device twice.
    pub fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        range: Range<usize>,
        gpu: &'static Gpu,
    ) -> Result<Self> {
        Self::load_reusing(source, cfg, range, gpu, None)
    }

    /// Like `load`, but the layers `reuse` already holds share its device buffers (nothing
    /// read nor uploaded): only the others are. So rebuilding a stage over the same or
    /// overlapping layers, while the old one still serves its turns, does not need a second
    /// copy of them in VRAM. `reuse` must be a trunk of the same model on the same device.
    pub fn load_reusing(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        range: Range<usize>,
        gpu: &'static Gpu,
        reuse: Option<&Trunk>,
    ) -> Result<Self> {
        ensure!(range.end <= cfg.num_layers, "layers {range:?} out of range");
        ensure!(
            cfg.mla.is_none() && (0..cfg.num_layers).all(|i| !cfg.is_moe_layer(i)),
            "the ggml trunk only runs dense layers (no MoE, no MLA)"
        );
        ensure!(
            cfg.linear.is_none() || cfg.fits_ggml_hybrid(),
            "the ggml trunk cannot run this model's linear blocks"
        );
        let geom = Geometry::of(cfg, &range);
        if let Some(old) = reuse {
            ensure!(
                std::ptr::eq(old.gpu, gpu),
                "a ggml trunk on another device cannot be reused"
            );
            ensure!(
                old.geom.hidden == geom.hidden,
                "a ggml trunk of another model cannot be reused"
            );
        }
        let mut weights = Vec::with_capacity(range.len());
        for layer in range.clone() {
            let shared = reuse
                .and_then(|old| index_in(&old.range, layer).map(|i| Arc::clone(&old.weights[i])));
            weights.push(match shared {
                Some(w) => w,
                None => Arc::new(Self::load_layer(source, gpu, layer, cfg)?),
            });
        }
        // The window each layer's mask applies: a SWA layer caps at its sliding window,
        // a full-attention layer keeps `None`. Read from the model's SWA pattern.
        let windows: Vec<Option<usize>> = range
            .clone()
            .map(|layer| {
                cfg.is_sliding(layer)
                    .then_some(cfg.sliding_window)
                    .flatten()
            })
            .collect();
        let scheduler = {
            let _turn = gpu.lock();
            let n = range.len() * NODES_PER_LAYER + EXTRA;
            // SAFETY: the two backends are the device one and the fallback one, which live
            // as long as the process; the scheduler is freed in `Drop`, before them.
            unsafe {
                let backends = [gpu.backend, gpu.cpu];
                (gpu.ggml.api.sched_new)(backends.as_ptr(), std::ptr::null(), 2, n, false, false)
            }
        };
        ensure!(
            !scheduler.is_null(),
            "ggml could not create the backend scheduler"
        );
        Ok(Self {
            gpu,
            geom,
            range,
            weights,
            windows,
            scheduler,
            compiled: Mutex::new(None),
            views: AtomicBool::new(false),
            placement: Mutex::new(Placement {
                on_gpu: 0,
                on_cpu: 0,
                splits: 0,
            }),
            phases: Mutex::new(Phases::default()),
            logged_shapes: Mutex::new(HashSet::new()),
            warned: Mutex::new(HashSet::new()),
            #[cfg(test)]
            fail_next: AtomicBool::new(false),
        })
    }

    /// Uploads the block's weights to their own device buffer, reading each one once. The
    /// attention sinks (`blk.{layer}.attn_sinks.weight`) are optional: Flint ships them,
    /// Spark and Qwen3 do not, so `sinks` is `None` and the trunk skips `add_sinks`.
    fn load_layer(
        source: &mut dyn TensorSource,
        gpu: &'static Gpu,
        layer: usize,
        cfg: &ModelConfig,
    ) -> Result<LayerWeights> {
        let api = &gpu.ggml.api;
        let linear = cfg.is_linear(layer);
        let ffn_norm = if cfg.has_post_attention_norm() {
            "post_attention_norm.weight"
        } else {
            "ffn_norm.weight"
        };
        let mut parts = vec![
            "attn_norm.weight",
            ffn_norm,
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ];
        let own: &[&str] = if linear {
            &[
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_beta.weight",
                "ssm_alpha.weight",
                "ssm_out.weight",
            ]
        } else {
            &[
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
            ]
        };
        parts.extend_from_slice(own);
        // What the kernels read as f32, after the rest of a linear block.
        const F32_ONLY: [&str; 4] = [
            "ssm_conv1d.weight",
            "ssm_dt.bias",
            "ssm_a",
            "ssm_norm.weight",
        ];
        if linear {
            parts.extend_from_slice(&F32_ONLY);
        }
        // Reading the GGUF can fetch a file from disk or the network: do it before taking
        // the device lock, so another conversation can keep computing meanwhile.
        let mut weights = parts
            .into_iter()
            .map(|part| {
                let key = format!("blk.{layer}.{part}");
                let mut q = source.tensor(&key)?;
                if F32_ONLY.contains(&part) && q.dtype() != GgmlDType::F32 {
                    q = QTensor::quantize(&q.dequantize(&Device::Cpu)?, GgmlDType::F32)?;
                }
                Ok((key, q))
            })
            .collect::<Result<Vec<_>>>()?;
        // The attention sinks are optional: a block without `attn_sinks.weight` (Qwen3,
        // Spark) keeps `sinks = None` and the trunk does not call `add_sinks`.
        let key = format!("blk.{layer}.attn_sinks.weight");
        let sinks = !linear && source.tensor(&key).map(|q| weights.push((key, q))).is_ok();
        let _turn = gpu.lock();
        // SAFETY: parameters by value with the signature from the header of the pinned version.
        let ctx = unsafe {
            (api.init)(sys::InitParams {
                mem_size: (api.tensor_overhead)() * (weights.len() + EXTRA),
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        if ctx.is_null() {
            bail!("ggml could not create a weights context");
        }
        // SAFETY: the dimensions and the type come from the GGUF; `new_tensor_*` creates the
        // tensor description in the live context, with no data yet (`no_alloc`).
        let t = weights
            .iter()
            .map(|(key, q)| unsafe { upload_weight(api, ctx, key, q) })
            .collect::<Result<Vec<_>>>()
            .inspect_err(|_| unsafe { free_partial(api, ctx, None) })?;
        // SAFETY: the tensors belong to the context and the backend is alive.
        let buffer = unsafe { (api.alloc_ctx_tensors)(ctx, gpu.backend) };
        if buffer.is_null() {
            unsafe { free_partial(api, ctx, None) };
            bail!("ggml could not allocate the weights buffer");
        }
        // SAFETY: the reserved buffer has the exact size of each tensor; the GGUF bytes
        // have the type and shape the tensor was created with.
        let set = t.iter().zip(&weights).try_for_each(|(&t, (_, q))| {
            let bytes = q.data()?;
            unsafe { (api.tensor_set)(t, bytes.as_ptr().cast(), 0, bytes.len()) };
            Ok::<_, anyhow::Error>(())
        });
        if let Err(e) = set {
            unsafe { free_partial(api, ctx, Some(buffer)) };
            return Err(e);
        }
        let mixer = if linear {
            Mixer::Linear(LinearWeights {
                qkv: t[5],
                z: t[6],
                beta: t[7],
                alpha: t[8],
                out: t[9],
                conv: t[10],
                dt_bias: t[11],
                a: t[12],
                norm: t[13],
            })
        } else {
            Mixer::Full(FullWeights {
                wq: t[5],
                wk: t[6],
                wv: t[7],
                wo: t[8],
                q_norm: t[9],
                k_norm: t[10],
                sinks: sinks.then(|| t[11]),
                rope: cfg.uses_rope(layer),
            })
        };
        Ok(LayerWeights {
            _ctx: ctx,
            _buffer: buffer,
            attn_norm: t[0],
            ffn_norm: t[1],
            gate: t[2],
            up: t[3],
            down: t[4],
            mixer,
            gpu,
        })
    }

    pub fn len(&self) -> usize {
        self.range.len()
    }

    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    /// What `KvCache` needs to create the cache of a new conversation.
    pub fn spec(&self) -> Spec {
        Spec {
            gpu: self.gpu,
            geom: self.geom,
        }
    }

    /// Where the last graph ended up: (GPU nodes, ggml-CPU nodes, splits).
    pub fn placement(&self) -> Placement {
        *self.placement.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Time per phase since the last dump (every 48 one-row calls it is logged and cleared;
    /// `builds` is never cleared).
    pub fn phases(&self) -> Phases {
        *self.phases.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn add_phases(&self, rows: usize, spent: &Phases) {
        let mut phases = self.phases.lock().unwrap_or_else(|e| e.into_inner());
        phases.add(spent);
        if rows == 1 {
            phases.calls += 1;
            if phases.calls == 48 {
                let [a, b, c, d, e, f] = phases.per_call_ms();
                debug!(
                    "ggml trunk per call (ms): prepare {a:.3}, build {b:.3}, schedule {c:.3}, report {d:.3}, compute {e:.3}, read back {f:.3}"
                );
                *phases = Phases {
                    builds: phases.builds,
                    ..Phases::default()
                };
            }
        }
    }

    /// Runs the requested layers with the hidden states already on the CPU, as plain text.
    pub fn forward(
        &self,
        hidden: &Tensor,
        offset: usize,
        cache: &mut Cache,
        layers: Range<usize>,
    ) -> Result<Tensor> {
        let positions = Positions::Run(offset as u32);
        self.forward_at(hidden, offset, &positions, cache, layers)
    }

    /// Like `forward`, the rows at `positions` for the rotary embedding: `offset` only
    /// says how many rows the cache holds.
    pub fn forward_at(
        &self,
        hidden: &Tensor,
        offset: usize,
        positions: &Positions,
        cache: &mut Cache,
        layers: Range<usize>,
    ) -> Result<Tensor> {
        ensure!(
            self.range.start <= layers.start && layers.end <= self.range.end,
            "layers {layers:?} are not part of this ggml trunk"
        );
        let (batch, rows, width) = hidden.dims3()?;
        ensure!(
            batch == 1 && rows > 0 && width == self.geom.hidden,
            "hidden states must be (1, rows, {}), got {hidden:?}",
            self.geom.hidden
        );
        let end = offset
            .checked_add(rows)
            .context("the position range overflows")?;
        positions.check(rows, self.geom.max_positions)?;
        ensure!(
            self.geom.mrope.is_some() || positions.is_plain(offset),
            "this model takes no media positions"
        );
        let mut values = hidden.flatten_all()?.to_vec1::<f32>()?;
        // A draft's cache may have to go back past this call. The pending rows since that
        // position run again here, so that they stay pending with these and the state
        // stays before them.
        let mut start = offset;
        if let Some(keep_from) = cache.keep_from
            && cache.state.is_some()
            && positions.is_plain(offset)
            && (cache.base..=cache.len).contains(&offset)
        {
            let from = keep_from
                .max(end.saturating_sub(MAX_MARKS))
                .clamp(cache.base, offset);
            let held = (offset - cache.base) * width;
            if from < offset && cache.pending.len() >= held {
                let again = &cache.pending[(from - cache.base) * width..held];
                values = [again, &values].concat();
                start = from;
            }
        }
        // The rows of the answer come after the ones run again.
        let again = offset - start;
        let run_again;
        let positions = if again == 0 {
            positions
        } else {
            run_again = Positions::Run(start as u32);
            &run_again
        };
        let (offset, rows) = (start, rows + again);
        let run = layers.start - self.range.start..layers.end - self.range.start;
        // A layer the call before left out holds nothing of what came since.
        ensure!(
            offset == 0 || cache.covers(&run),
            "layers {layers:?} did not run in the calls before this one"
        );
        // Speculation may have computed more positions than are kept:
        // discarding them before masking and writing the K/V avoids reading stale states.
        cache.truncate(offset)?;
        if end > cache.capacity() {
            cache.grow(end)?;
        }
        let _turn = self.gpu.lock();
        let api = &self.gpu.ggml.api;
        let mut spent = Phases::default();
        let started = Instant::now();
        let mut slot = self.compiled.lock().unwrap_or_else(|e| e.into_inner());
        // A graph that fails is dropped, not put back: its state is unknown.
        let key = self.key_for(cache, &layers, rows, offset);
        let compiled = match slot.take() {
            Some(compiled) if compiled.key == key => compiled,
            old => {
                // SAFETY: the lock is held; the scheduler forgets the old graph before its
                // context is freed.
                unsafe { (api.sched_reset)(self.scheduler) };
                drop(old);
                self.compile(cache, &layers, rows, offset, &mut spent)?
            }
        };
        let compiling = spent.build + spent.schedule + spent.report;
        let mut replay = 0;
        if let Some(state) = cache.state {
            replay = offset - cache.base;
            if offset == 0 {
                // SAFETY: the buffer is alive, the lock is held and no graph is running.
                unsafe { (api.buffer_clear)(state.buffer, 0) };
            }
            // The graph writes the state in place: if it fails, only 0 is accepted again.
            cache.len = 0;
            cache.base = 0;
        }
        // SAFETY: the graph is allocated, `values` has `rows * hidden` elements and
        // `positions` were checked to be `rows`.
        unsafe { compiled.set_inputs(&values, offset, positions, replay) };
        let prepared = Instant::now();
        // SAFETY: the graph and the scheduler belong to this trunk, under the device lock.
        let status = unsafe { (api.sched_graph_compute)(self.scheduler, compiled.graph) };
        if status != 0 {
            // SAFETY: as above; the scheduler forgets the graph before `compiled` frees it.
            unsafe { (api.sched_reset)(self.scheduler) };
            bail!("ggml graph computation failed with status {status}");
        }
        #[cfg(test)]
        if self.fail_next.swap(false, Ordering::Relaxed) {
            // SAFETY: as above; the scheduler forgets the graph before it is freed.
            unsafe { (api.sched_reset)(self.scheduler) };
            bail!("the test made this call fail");
        }
        let computed = Instant::now();
        let mut out = vec![0f32; rows * self.geom.hidden];
        // SAFETY: `out` has the elements of the output tensor.
        unsafe { (api.tensor_get)(compiled.output, out.as_mut_ptr().cast(), 0, out.len() * 4) };
        let done = Instant::now();
        spent.prepare = (prepared - started).saturating_sub(compiling);
        spent.compute = computed - prepared;
        spent.read_back = done - computed;
        self.add_phases(rows, &spent);
        // A short call stays pending; a longer one is folded into the state.
        cache.base = if rows <= MAX_MARKS { offset } else { end };
        cache.len = end;
        cache.ran = run;
        *slot = Some(compiled);
        if cache.keep_from.is_some() && rows <= MAX_MARKS {
            cache.pending = values;
        } else {
            cache.pending.clear();
        }
        out.drain(..again * width);
        Tensor::from_vec(out, (1, rows - again, width), &Device::Cpu)
            .context("building the hidden states returned by ggml")
    }

    /// What the graph of this call depends on.
    fn key_for(&self, cache: &Cache, layers: &Range<usize>, rows: usize, offset: usize) -> Key {
        Key {
            cache: cache.id,
            layers: layers.clone(),
            rows,
            window: graph::window(offset + rows, cache.capacity()),
            write: if self.views.load(Ordering::Relaxed) {
                KvWrite::ViewCopy { offset }
            } else {
                KvWrite::SetRows
            },
        }
    }

    /// Builds and allocates the graph of this call in the scheduler (already reset). If the
    /// backend turns out to reject `set_rows`, switches the trunk to views and builds again.
    fn compile(
        &self,
        cache: &Cache,
        layers: &Range<usize>,
        rows: usize,
        offset: usize,
        spent: &mut Phases,
    ) -> Result<Compiled> {
        let api = &self.gpu.ggml.api;
        let first = layers.start - self.range.start;
        let last = layers.end - self.range.start;
        // Twice at most: the second turn is the one after `views` is set.
        loop {
            let key = self.key_for(cache, layers, rows, offset);
            let write = key.write;
            let started = Instant::now();
            // SAFETY: the device lock is held by the caller; the weights live as long as the
            // trunk, and the graph is dropped before the cache it reads (it is replaced by the
            // first call that finds another cache, and a cache id is never reused).
            let compiled = unsafe {
                Compiled::build(
                    self.gpu,
                    self.geom,
                    &self.weights[first..last],
                    &cache.layers[first..last],
                    cache.capacity(),
                    key,
                    self.windows[first..last].to_vec(),
                )
            }?;
            let built = Instant::now();
            // SAFETY: the graph was just built in a live context, for this scheduler's backends.
            if !unsafe { (api.sched_alloc_graph)(self.scheduler, compiled.graph) } {
                // SAFETY: as in `forward`; the scheduler forgets the graph before it is freed.
                unsafe { (api.sched_reset)(self.scheduler) };
                bail!("ggml could not allocate the graph");
            }
            let scheduled = Instant::now();
            let placed = self.report(compiled.graph);
            spent.build += built - started;
            spent.schedule += scheduled - built;
            spent.report += scheduled.elapsed();
            if write == KvWrite::SetRows && placed.lacks_set_rows() {
                warn!(
                    "{}: this backend lacks set_rows; writing the K/V cache through views",
                    self.gpu.kind().name()
                );
                self.views.store(true, Ordering::Relaxed);
                // SAFETY: as in `forward`; the scheduler forgets the graph before it is freed.
                unsafe { (api.sched_reset)(self.scheduler) };
                drop(compiled);
                continue;
            }
            self.announce(&placed, rows, layers);
            self.phases.lock().unwrap_or_else(|e| e.into_inner()).builds += 1;
            return Ok(compiled);
        }
    }

    /// Counts the nodes assigned to each backend and which operations fall back to the CPU.
    /// Only looks: what is said about it waits for the graph that is kept.
    fn report(&self, graph: Graph) -> Placed {
        let api = &self.gpu.ggml.api;
        let sched = self.scheduler;
        let (mut on_gpu, mut on_cpu) = (0, 0);
        let mut fallbacks: Vec<(String, String)> = Vec::new();
        // SAFETY: the graph and the scheduler are alive and belong to the same device.
        unsafe {
            for i in 0..(api.graph_n_nodes)(graph).max(0) {
                let node = (api.graph_node)(graph, i);
                let backend = (api.sched_tensor_backend)(sched, node);
                if backend == self.gpu.backend {
                    on_gpu += 1;
                } else {
                    on_cpu += 1;
                    let name = super::text_of((api.get_name)(node));
                    if !fallbacks.iter().any(|(seen, _)| *seen == name) {
                        let backend = super::text_of((api.backend_name)(backend));
                        fallbacks.push((name, backend));
                    }
                }
            }
        }
        // SAFETY: the scheduler is alive.
        let splits = unsafe { (api.sched_n_splits)(sched) };
        Placed {
            placement: Placement {
                on_gpu,
                on_cpu,
                splits,
            },
            fallbacks,
        }
    }

    /// Records where the kept graph runs, warns once per operation that falls back to the CPU
    /// and logs the placement once per shape (one row or several).
    fn announce(&self, placed: &Placed, rows: usize, layers: &Range<usize>) {
        let kind = self.gpu.kind().name();
        let Placement { on_gpu, on_cpu, .. } = placed.placement;
        *self.placement.lock().unwrap_or_else(|e| e.into_inner()) = placed.placement;
        let mut warned = self.warned.lock().unwrap_or_else(|e| e.into_inner());
        for (name, fallback) in &placed.fallbacks {
            if warned.insert(name.clone()) {
                warn!("{kind}: the operation '{name}' runs on ggml's {fallback} backend");
            }
        }
        let shape = usize::from(rows > 1);
        let first = self
            .logged_shapes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(shape);
        if first {
            info!(
                "computing layers {}..{} on {kind} ({}): {} graph nodes, {} on the GPU, {} on the CPU",
                layers.start,
                layers.end,
                self.gpu.name(),
                on_gpu + on_cpu,
                on_gpu,
                on_cpu
            );
        }
    }

    /// Forgets the compiled graph, so the next call builds it again.
    #[cfg(test)]
    pub(crate) fn forget_graph(&self) {
        let _turn = self.gpu.lock();
        let mut slot = self.compiled.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the lock is held and nothing else uses the scheduler.
        unsafe { (self.gpu.ggml.api.sched_reset)(self.scheduler) };
        *slot = None;
    }

    /// Makes the K/V writes go through views, as on a backend without `set_rows`.
    #[cfg(test)]
    pub(crate) fn write_through_views(&self) {
        self.views.store(true, Ordering::Relaxed);
    }
}

impl Drop for Trunk {
    fn drop(&mut self) {
        let _turn = self.gpu.lock();
        let graph = self
            .compiled
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        // SAFETY: the scheduler is freed once, before the context of the graph it allocated,
        // while the device is still loaded.
        unsafe { (self.gpu.ggml.api.sched_free)(self.scheduler) };
        drop(graph);
    }
}

/// Where `layer` sits among the weights of a trunk over `range`, if it holds it.
fn index_in(range: &Range<usize>, layer: usize) -> Option<usize> {
    range.contains(&layer).then(|| layer - range.start)
}

/// Creates the description of a weight keeping its quantized blocks as they are.
unsafe fn upload_weight(
    api: &sys::Api,
    ctx: GgmlContext,
    name: &str,
    q: &QTensor,
) -> Result<GgmlTensor> {
    let dims = q.shape().dims();
    let dtype = ggml_type(q.dtype())?;
    // SAFETY: the context is alive and the dimensions come from the GGUF. ggml puts the
    // contiguous dimension first (the opposite of candle).
    let t = unsafe {
        match dims {
            [n] => (api.new_tensor_1d)(ctx, dtype, *n as i64),
            [out, input] => (api.new_tensor_2d)(ctx, dtype, *input as i64, *out as i64),
            other => bail!("the weight {name} has {other:?}, expected 1 or 2 dimensions"),
        }
    };
    ensure!(!t.is_null(), "ggml could not create the weight {name}");
    let c_name = CString::new(name).unwrap_or_default();
    // SAFETY: the name is a valid CString for the duration of the call.
    unsafe { (api.set_name)(t, c_name.as_ptr()) };
    Ok(t)
}

fn ggml_type(dtype: GgmlDType) -> Result<i32> {
    Ok(match dtype {
        GgmlDType::F32 => sys::TYPE_F32,
        GgmlDType::F16 => sys::TYPE_F16,
        GgmlDType::Q4K => sys::TYPE_Q4_K,
        GgmlDType::Q5K => sys::TYPE_Q5_K,
        GgmlDType::Q6K => sys::TYPE_Q6_K,
        GgmlDType::Q8_0 => sys::TYPE_Q8_0,
        GgmlDType::Q2K => sys::TYPE_Q2_K,
        GgmlDType::Q3K => sys::TYPE_Q3_K,
        other => bail!("unsupported ggml weight type {other:?} in the ggml trunk"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn a_rejected_kv_write_means_the_backend_lacks_set_rows() {
        let placed = |fallbacks: &[(&str, &str)]| Placed {
            placement: Placement {
                on_gpu: 1,
                on_cpu: 1,
                splits: 2,
            },
            fallbacks: fallbacks
                .iter()
                .map(|(name, backend)| (name.to_string(), backend.to_string()))
                .collect(),
        };
        assert!(placed(&[("kv_write", "CPU")]).lacks_set_rows());
        assert!(placed(&[("norm", "CPU"), ("kv_write", "CPU")]).lacks_set_rows());
        assert!(!placed(&[("norm", "CPU")]).lacks_set_rows());
        assert!(!placed(&[]).lacks_set_rows());
    }

    #[test]
    fn the_supported_quantizations_are_the_qwen_gguf_ones() {
        assert_eq!(ggml_type(GgmlDType::F32).unwrap(), sys::TYPE_F32);
        assert_eq!(ggml_type(GgmlDType::F16).unwrap(), sys::TYPE_F16);
        assert_eq!(ggml_type(GgmlDType::Q4K).unwrap(), sys::TYPE_Q4_K);
        assert_eq!(ggml_type(GgmlDType::Q6K).unwrap(), sys::TYPE_Q6_K);
        assert!(ggml_type(GgmlDType::BF16).is_err());
    }

    /// The ggml cache must not be able to advance beyond what was computed: it would leave gaps.
    #[test]
    #[ignore = "needs the ggml DLLs and a ggml graphics device (IAMULE_GGML_DIR)"]
    fn truncating_the_kv_cache_rejects_offsets_beyond_it() {
        let gpu = crate::ggml::test_gpu();
        let geom = Geometry {
            hidden: 32,
            heads: 4,
            kv_heads: 2,
            head_dim: 8,
            eps: 1e-5,
            rope_theta: 10_000.0,
            max_positions: 128,
            layers: 1,
            rope_dim: 8,
            mrope: None,
            first_layer: 0,
            linear: None,
            output_gate: None,
            linear_gate: OutputGate::Silu,
        };
        let mut cache = Cache::new(gpu, geom, 8).unwrap();
        cache.len = 4;
        cache.truncate(2).unwrap();
        assert_eq!(cache.len(), 2);
        assert!(cache.truncate(3).is_err());
    }

    /// Growing the cache many times must keep the computed positions and never exhaust the
    /// ggml context (views used to pile up there and abort the process on the second growth).
    #[test]
    #[ignore = "needs the ggml DLLs and a ggml graphics device (IAMULE_GGML_DIR)"]
    fn growing_the_kv_cache_keeps_the_computed_positions() {
        let gpu = crate::ggml::test_gpu();
        let geom = Geometry {
            hidden: 32,
            heads: 4,
            kv_heads: 2,
            head_dim: 8,
            eps: 1e-5,
            rope_theta: 10_000.0,
            max_positions: 65_536,
            layers: 36,
            rope_dim: 8,
            mrope: None,
            first_layer: 0,
            linear: None,
            output_gate: None,
            linear_gate: OutputGate::Silu,
        };
        let mut cache = Cache::new(gpu, geom, 8).unwrap();
        let bytes = geom.bytes_per_key() * 8;
        // A different pattern per tensor, so a K/V or layer swap is detected.
        let pattern = |index: usize| -> Vec<u8> {
            (0..bytes)
                .map(|i| ((i + index * 37) % 251) as u8 + 1)
                .collect()
        };
        let api = &gpu.ggml.api;
        // SAFETY: the tensors are alive, the lock is held and each pattern has `bytes` bytes.
        unsafe {
            let _turn = gpu.lock();
            for (index, t) in cache
                .layers
                .iter()
                .filter_map(|layer| layer.kv)
                .flat_map(|(k, v)| [k, v])
                .enumerate()
            {
                (api.tensor_set)(t, pattern(index).as_ptr().cast(), 0, bytes);
            }
        }
        cache.len = 8;
        for _ in 0..20 {
            let before = cache.capacity;
            cache.grow(before + 1).unwrap();
            assert!(cache.capacity > before);
            assert_eq!(cache.len(), 8);
            let mut back = vec![0u8; bytes];
            // SAFETY: as above; `back` has `bytes` bytes.
            unsafe {
                let _turn = gpu.lock();
                for (index, t) in cache
                    .layers
                    .iter()
                    .filter_map(|layer| layer.kv)
                    .flat_map(|(k, v)| [k, v])
                    .enumerate()
                {
                    back.fill(0);
                    (api.tensor_get)(t, back.as_mut_ptr().cast(), 0, bytes);
                    assert_eq!(back, pattern(index), "tensor {index}");
                }
            }
        }
    }

    /// A deterministic hidden state of one row.
    fn one_row(hidden: usize, seed: f32) -> Tensor {
        let row: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32 + seed) * 0.01).sin())
            .collect();
        Tensor::from_vec(row, (1, 1, hidden), &Device::Cpu).unwrap()
    }

    /// The model of the real tests, and a trunk of its first two layers.
    fn two_layer_trunk() -> (ModelConfig, Trunk, Range<usize>) {
        let gpu = crate::ggml::test_gpu();
        let path = PathBuf::from(std::env::var("IAMULE_TEST_MODEL").expect("IAMULE_TEST_MODEL"));
        let cfg = ModelConfig::read(&path).unwrap();
        let mut file = crate::source::GgufFile::open(&path).unwrap();
        let layers = 0..cfg.num_layers.min(2);
        let trunk = Trunk::load(&mut file, &cfg, layers.clone(), gpu).unwrap();
        (cfg, trunk, layers)
    }

    /// `count` one-row calls (seeds 1, 2, ...) on a fresh cache: the hidden state of each.
    fn run_rows(
        trunk: &Trunk,
        cfg: &ModelConfig,
        layers: &Range<usize>,
        count: usize,
        before_each: impl Fn(&Trunk),
    ) -> Vec<Tensor> {
        let mut cache = trunk.spec().cache().unwrap();
        (0..count)
            .map(|i| {
                before_each(trunk);
                trunk
                    .forward(
                        &one_row(cfg.hidden_size, 1.0 + i as f32),
                        i,
                        &mut cache,
                        layers.clone(),
                    )
                    .unwrap()
            })
            .collect()
    }

    #[test]
    fn a_trunk_reuses_the_layers_the_old_one_holds() {
        let old = 4..10;
        assert_eq!(index_in(&old, 4), Some(0));
        assert_eq!(index_in(&old, 9), Some(5));
        assert_eq!(index_in(&old, 3), None);
        assert_eq!(index_in(&old, 10), None);
        assert_eq!(index_in(&(0..0), 0), None);
    }

    /// A trunk rebuilt over overlapping layers shares the old one's buffers for the layers
    /// both hold (no second copy in VRAM), loads the others, and computes the same states.
    #[test]
    #[ignore = "needs the ggml DLLs and a dense Qwen3 GGUF (IAMULE_TEST_MODEL)"]
    fn a_trunk_loaded_from_another_shares_its_layers() {
        let (cfg, old, layers) = two_layer_trunk();
        let gpu = crate::ggml::test_gpu();
        let path = PathBuf::from(std::env::var("IAMULE_TEST_MODEL").expect("IAMULE_TEST_MODEL"));
        let mut file = crate::source::GgufFile::open(&path).unwrap();
        let wider = 0..cfg.num_layers.min(3);
        let new = Trunk::load_reusing(&mut file, &cfg, wider.clone(), gpu, Some(&old)).unwrap();
        for layer in layers.clone() {
            assert!(Arc::ptr_eq(&old.weights[layer], &new.weights[layer]));
        }
        if wider.len() > layers.len() {
            assert_eq!(Arc::strong_count(&new.weights[layers.len()]), 1);
        }
        let want = run_rows(&old, &cfg, &layers, 3, |_| {});
        drop(old);
        let got = run_rows(&new, &cfg, &layers, 3, |_| {});
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            let gap = crate::testing::relative_gap(a, b);
            assert!(gap < 1e-5, "call {i}: {gap}");
        }
    }

    /// Six one-row calls on one cache: the first builds the graph, the rest reuse it. The same
    /// six forgetting the graph before each call must give the same states.
    #[test]
    #[ignore = "needs the ggml DLLs and a dense Qwen3 GGUF (IAMULE_TEST_MODEL)"]
    fn a_reused_graph_gives_the_same_hidden_states_as_a_fresh_one() {
        let (cfg, trunk, layers) = two_layer_trunk();
        let before = trunk.phases().builds;
        let reused = run_rows(&trunk, &cfg, &layers, 6, |_| {});
        assert_eq!(trunk.phases().builds - before, 1, "one graph for six calls");
        let before = trunk.phases().builds;
        let fresh = run_rows(&trunk, &cfg, &layers, 6, Trunk::forget_graph);
        assert_eq!(trunk.phases().builds - before, 6);
        for (i, (a, b)) in reused.iter().zip(&fresh).enumerate() {
            let gap = crate::testing::relative_gap(a, b);
            assert!(gap < 1e-5, "call {i}: {gap}");
        }
    }

    /// A conversation that passes the 256-position window and grows its cache: the graph is
    /// rebuilt on the new cache, and the state of the last position matches a cache filled in
    /// blocks of 16 rows.
    #[test]
    #[ignore = "needs the ggml DLLs and a dense Qwen3 GGUF (IAMULE_TEST_MODEL)"]
    fn crossing_the_kv_window_keeps_the_hidden_states() {
        let (cfg, trunk, layers) = two_layer_trunk();
        let mut one_by_one = trunk.spec().cache().unwrap();
        let mut blocks = trunk.spec().cache().unwrap();
        let row = |p: usize| one_row(cfg.hidden_size, p as f32);
        for p in 0..260 {
            trunk
                .forward(&row(p), p, &mut one_by_one, layers.clone())
                .unwrap();
        }
        assert!(one_by_one.capacity() > 256, "the cache did not grow");
        for start in (0..256).step_by(16) {
            let rows: Vec<Tensor> = (start..start + 16).map(row).collect();
            let rows = Tensor::cat(&rows, 1).unwrap();
            trunk
                .forward(&rows, start, &mut blocks, layers.clone())
                .unwrap();
        }
        for p in 256..260 {
            trunk
                .forward(&row(p), p, &mut blocks, layers.clone())
                .unwrap();
        }
        let a = trunk
            .forward(&row(260), 260, &mut one_by_one, layers.clone())
            .unwrap();
        let b = trunk
            .forward(&row(260), 260, &mut blocks, layers.clone())
            .unwrap();
        // The kernels are not bit-identical across batch sizes.
        let gap = crate::testing::relative_gap(&a, &b);
        assert!(gap < 0.01, "states differ by {gap}");
    }

    /// A backend that lacks `set_rows` writes the cache through views: same states.
    #[test]
    #[ignore = "needs the ggml DLLs and a dense Qwen3 GGUF (IAMULE_TEST_MODEL)"]
    fn a_backend_without_set_rows_writes_through_views() {
        let (cfg, trunk, layers) = two_layer_trunk();
        let with_set_rows = run_rows(&trunk, &cfg, &layers, 6, |_| {});
        trunk.forget_graph();
        trunk.write_through_views();
        let through_views = run_rows(&trunk, &cfg, &layers, 6, |_| {});
        assert_eq!(trunk.placement().on_cpu, 0);
        for (i, (a, b)) in with_set_rows.iter().zip(&through_views).enumerate() {
            let gap = crate::testing::relative_gap(a, b);
            assert!(gap < 1e-5, "call {i}: {gap}");
        }
    }

    /// Discarding the speculative tail must give the same state as never having computed it,
    /// and a jump above the cache must be an error and not a gap.
    #[test]
    #[ignore = "needs the ggml DLLs and a dense Qwen3 GGUF (IAMULE_TEST_MODEL)"]
    fn rewinding_speculation_gives_the_same_hidden_states() {
        let (cfg, trunk, layers) = two_layer_trunk();
        let one = |seed: f32| one_row(cfg.hidden_size, seed);
        let mut skipped = trunk.spec().cache().unwrap();
        assert!(
            trunk
                .forward(&one(1.0), 3, &mut skipped, layers.clone())
                .is_err()
        );

        let mut fresh = trunk.spec().cache().unwrap();
        trunk
            .forward(&one(1.0), 0, &mut fresh, layers.clone())
            .unwrap();
        let want = trunk
            .forward(&one(2.0), 1, &mut fresh, layers.clone())
            .unwrap();

        let mut rewound = trunk.spec().cache().unwrap();
        let prefix = Tensor::cat(&[one(1.0), one(3.0)], 1).unwrap();
        trunk
            .forward(&prefix, 0, &mut rewound, layers.clone())
            .unwrap();
        rewound.truncate(1).unwrap();
        let got = trunk
            .forward(&one(2.0), 1, &mut rewound, layers.clone())
            .unwrap();
        // The prefix had two rows in one run and one in the other, and the kernels are not
        // bit-identical across batch sizes.
        let gap = crate::testing::relative_gap(&want, &got);
        assert!(gap < 0.01, "rewound states differ by {gap}");
    }

    /// The tiny dense Qwen3.5 (`qwen35`) in ggml against candle: a linear block alone, a
    /// full-attention one alone and the four together, over prompts and single rows. It
    /// passes without doing anything when `IAMULE_GGML_DIR` is not set.
    #[test]
    fn a_tiny_qwen35_computes_what_candle_computes() {
        use crate::NoExperts;
        use crate::stage::{Stage, StageSpec};
        use crate::testing::{TinyGguf, relative_gap, rows, tiny_qwen35_dense_gguf};
        let Some(gpu) = crate::ggml::private_test_gpu() else {
            eprintln!("IAMULE_GGML_DIR is not set: nothing to compare");
            return;
        };
        let tiny = TinyGguf::new("ggml-qwen35", &tiny_qwen35_dense_gguf());
        for (layers, tolerance) in [(0..1, 0.05), (3..4, 0.05), (0..4, 0.12)] {
            let trunk = Trunk::load(&mut tiny.source(), &tiny.cfg, layers.clone(), gpu).unwrap();
            let spec = StageSpec {
                layers: layers.clone(),
                embed: false,
                head: false,
                ..StageSpec::full(&tiny.cfg)
            };
            let stage = Stage::load(&mut tiny.source(), spec, &Device::Cpu).unwrap();
            let mut ours = trunk.spec().cache().unwrap();
            // What the node charges for the state is what the buffer takes.
            assert_eq!(
                ours.state_bytes(),
                tiny.cfg.ggml_state_bytes(layers.clone())
            );
            let mut theirs = stage.new_cache();
            let mut offset = 0;
            for (call, count) in [12, 1, 1, 20].into_iter().enumerate() {
                let input = rows(count, tiny.cfg.hidden_size, call as u64 + 1)
                    .unsqueeze(0)
                    .unwrap();
                let want = stage
                    .forward(&input, offset, &mut theirs, &NoExperts)
                    .unwrap();
                let got = trunk
                    .forward(&input, offset, &mut ours, layers.clone())
                    .unwrap();
                let gap = relative_gap(&want, &got);
                assert!(gap < tolerance, "layers {layers:?}, call {call}: {gap}");
                offset += count;
            }
            if trunk.geom.recurrent() {
                // The last call was longer than what stays pending.
                let err = ours.truncate(offset - 1).unwrap_err().to_string();
                assert!(err.contains(BEYOND_LAST_CALL), "{err}");
                ours.truncate(0).unwrap();
            }
        }
    }

    /// Tiny ranges of one, two, three and four blocks, with and without the full one.
    const TINY_RANGES: [Range<usize>; 7] = [0..1, 3..4, 0..2, 2..4, 0..3, 1..4, 0..4];

    /// Rows `range` of `input`, at the position `range.start` of `cache`.
    fn step(trunk: &Trunk, input: &Tensor, range: Range<usize>, cache: &mut Cache) -> Tensor {
        let rows = input.narrow(1, range.start, range.len()).unwrap();
        trunk
            .forward(&rows, range.start, cache, trunk.range.clone())
            .unwrap()
    }

    /// `count` rows for the tiny model, (1, count, hidden).
    fn tiny_rows(count: usize, hidden: usize, seed: u64) -> Tensor {
        crate::testing::rows(count, hidden, seed)
            .unsqueeze(0)
            .unwrap()
    }

    /// The largest gap of a row of `got` against the same row of `want`, both
    /// (1, rows, hidden): each row is measured against its own largest value.
    fn worst_row_gap(want: &Tensor, got: &Tensor) -> f32 {
        (0..want.dim(1).unwrap())
            .map(|row| {
                crate::testing::relative_gap(
                    &want.narrow(1, row, 1).unwrap(),
                    &got.narrow(1, row, 1).unwrap(),
                )
            })
            .fold(0.0, f32::max)
    }

    /// Going back 1 to 16 positions of the last call must give what never computing them
    /// gives, over the calls that follow. The kernels are not bit-identical across call
    /// sizes (CUDA multiplies up to 8 rows another way than more), so each case is bounded
    /// by three times what the sizes alone change in it, measured in the same run without
    /// going back. Discarded rows must not count at all: two calls of 16 that only differ
    /// in them give the same after going back. Further back than the last call is an error
    /// with linear blocks. Passes without doing anything when `IAMULE_GGML_DIR` is not set.
    #[test]
    fn a_rewound_tiny_trunk_gives_what_never_computing_gives() {
        use crate::testing::{TinyGguf, tiny_qwen35_dense_gguf};
        let Some(gpu) = crate::ggml::private_test_gpu() else {
            eprintln!("IAMULE_GGML_DIR is not set: nothing to compare");
            return;
        };
        let tiny = TinyGguf::new("ggml-qwen35-rewind", &tiny_qwen35_dense_gguf());
        // A prompt of 20, the call of 16 that is partly undone, and what follows it.
        let input = tiny_rows(64, tiny.cfg.hidden_size, 7);
        // Other contents for the positions that are discarded.
        let other = tiny_rows(16, tiny.cfg.hidden_size, 23);
        // (gap over its bound, what it was): over 1 fails.
        let mut cases: Vec<(f32, String)> = Vec::new();
        for layers in TINY_RANGES {
            let trunk = Trunk::load(&mut tiny.source(), &tiny.cfg, layers.clone(), gpu).unwrap();
            let after_prompt = || {
                let mut cache = trunk.spec().cache().unwrap();
                step(&trunk, &input, 0..20, &mut cache);
                cache
            };
            for n in 1..=16 {
                for follow in [&[1, 1, 5][..], &[24, 1]] {
                    let kept = 36 - n;
                    let mut rewound = after_prompt();
                    let long = step(&trunk, &input, 20..36, &mut rewound);
                    // The same 16 rows but for the discarded ones.
                    let mut changed = after_prompt();
                    let tail = other.narrow(1, 0, n).unwrap();
                    let rows = if n == 16 {
                        tail
                    } else {
                        let head = input.narrow(1, 20, 16 - n).unwrap();
                        Tensor::cat(&[&head, &tail], 1).unwrap()
                    };
                    trunk
                        .forward(&rows, 20, &mut changed, layers.clone())
                        .unwrap();
                    // Never computed: the kept rows at once, and one by one.
                    let mut fresh = after_prompt();
                    let mut single = after_prompt();
                    // What the call sizes alone change in the kept rows.
                    let mut control = 0.0f32;
                    if kept > 20 {
                        let at_once = step(&trunk, &input, 20..kept, &mut fresh);
                        let long = long.narrow(1, 0, kept - 20).unwrap();
                        control = worst_row_gap(&long, &at_once);
                        for at in 20..kept {
                            let one = step(&trunk, &input, at..at + 1, &mut single);
                            for whole in [&long, &at_once] {
                                let row = whole.narrow(1, at - 20, 1).unwrap();
                                control = control.max(worst_row_gap(&row, &one));
                            }
                        }
                    }
                    rewound.truncate(kept).unwrap();
                    changed.truncate(kept).unwrap();
                    let mut at = kept;
                    for &count in follow {
                        let range = at..at + count;
                        let got = step(&trunk, &input, range.clone(), &mut rewound);
                        let same = step(&trunk, &input, range.clone(), &mut changed);
                        let want = step(&trunk, &input, range.clone(), &mut fresh);
                        let apart = step(&trunk, &input, range, &mut single);
                        control = control.max(worst_row_gap(&want, &apart));
                        let gap = worst_row_gap(&want, &got);
                        let bound = (3.0 * control).clamp(1e-2, 0.05);
                        let leak = worst_row_gap(&got, &same);
                        let case = format!("layers {layers:?}, back {n}, at {at}");
                        cases.push((
                            gap / bound,
                            format!("{case}: gap {gap}, control {control}, bound {bound}"),
                        ));
                        cases.push((leak / 1e-5, format!("{case}: discarded rows leak {leak}")));
                        at += count;
                    }
                }
            }
            if trunk.geom.recurrent() {
                let mut cache = after_prompt();
                // A long call cannot be undone at all.
                let err = cache.truncate(19).unwrap_err().to_string();
                assert!(err.contains(BEYOND_LAST_CALL), "{err}");
                step(&trunk, &input, 20..36, &mut cache);
                let err = cache.truncate(19).unwrap_err().to_string();
                assert!(err.contains(BEYOND_LAST_CALL), "{err}");
                // What was discarded is gone.
                cache.truncate(30).unwrap();
                assert!(cache.truncate(31).is_err());
                cache.truncate(20).unwrap();
            }
        }
        cases.sort_by(|a, b| b.0.total_cmp(&a.0));
        let failed = cases
            .iter()
            .filter(|(over, _)| *over >= 1.0 || over.is_nan())
            .count();
        let worst: Vec<&str> = cases
            .iter()
            .take(5)
            .map(|(_, what)| what.as_str())
            .collect();
        let report = worst.join("\n");
        eprintln!("the 5 worst of {} cases:\n{report}", cases.len());
        assert_eq!(failed, 0, "{failed} cases over their bound:\n{report}");
    }

    /// A chain cut anywhere, one side in ggml and the other in candle on the CPU, in both
    /// orders, going back inside its last call, gives what candle gives whole. Passes
    /// without doing anything when `IAMULE_GGML_DIR` is not set.
    #[test]
    fn a_tiny_chain_of_ggml_and_candle_computes_what_candle_computes() {
        use crate::NoExperts;
        use crate::stage::{Stage, StageSpec};
        use crate::testing::{TinyGguf, relative_gap, tiny_qwen35_dense_gguf};
        let Some(gpu) = crate::ggml::private_test_gpu() else {
            eprintln!("IAMULE_GGML_DIR is not set: nothing to compare");
            return;
        };
        let tiny = TinyGguf::new("ggml-qwen35-chain", &tiny_qwen35_dense_gguf());
        let candle = |layers: Range<usize>| {
            let spec = StageSpec {
                layers,
                embed: false,
                head: false,
                ..StageSpec::full(&tiny.cfg)
            };
            Stage::load_in_ram(&mut tiny.source(), spec, None).unwrap()
        };
        let whole = candle(0..4);
        let input = tiny_rows(40, tiny.cfg.hidden_size, 17);
        for (cut, ggml_first) in (1..4).flat_map(|cut| [(cut, true), (cut, false)]) {
            let (ours, theirs) = if ggml_first {
                (0..cut, cut..4)
            } else {
                (cut..4, 0..cut)
            };
            let trunk = Trunk::load(&mut tiny.source(), &tiny.cfg, ours.clone(), gpu).unwrap();
            let other = candle(theirs);
            let mut ours_cache = trunk.spec().cache().unwrap();
            let mut other_cache = other.new_cache();
            let mut want_cache = whole.new_cache();
            // The call at 20 goes back inside the one before it.
            for (offset, count) in [(0, 12), (12, 1), (13, 16), (20, 1), (21, 19)] {
                let rows = input.narrow(1, offset, count).unwrap();
                other_cache.truncate(offset).unwrap();
                want_cache.truncate(offset).unwrap();
                let mut in_ggml = |h: &Tensor| {
                    trunk
                        .forward(h, offset, &mut ours_cache, ours.clone())
                        .unwrap()
                };
                let mut in_candle = |h: &Tensor| {
                    other
                        .forward(h, offset, &mut other_cache, &NoExperts)
                        .unwrap()
                };
                let got = if ggml_first {
                    in_candle(&in_ggml(&rows))
                } else {
                    in_ggml(&in_candle(&rows))
                };
                let want = whole
                    .forward(&rows, offset, &mut want_cache, &NoExperts)
                    .unwrap();
                let gap = relative_gap(&want, &got);
                assert!(
                    gap < 0.12,
                    "cut {cut}, ggml first {ggml_first}, at {offset}: {gap}"
                );
            }
        }
    }

    /// A call can run part of a trunk with linear blocks; a later one of the same
    /// conversation only layers that ran. Passes without doing anything when
    /// `IAMULE_GGML_DIR` is not set.
    #[test]
    fn a_tiny_trunk_goes_on_only_through_the_layers_that_ran() {
        use crate::testing::{TinyGguf, tiny_qwen35_dense_gguf};
        let Some(gpu) = crate::ggml::private_test_gpu() else {
            eprintln!("IAMULE_GGML_DIR is not set: nothing to compare");
            return;
        };
        let tiny = TinyGguf::new("ggml-qwen35-part", &tiny_qwen35_dense_gguf());
        let trunk = Trunk::load(&mut tiny.source(), &tiny.cfg, 0..4, gpu).unwrap();
        let mut cache = trunk.spec().cache().unwrap();
        let row = tiny_rows(1, tiny.cfg.hidden_size, 5);
        trunk.forward(&row, 0, &mut cache, 0..3).unwrap();
        assert!(cache.covers(&(1..3)) && !cache.covers(&(0..4)));
        assert!(trunk.forward(&row, 1, &mut cache, 0..4).is_err());
        trunk.forward(&row, 1, &mut cache, 1..3).unwrap();
        assert!(trunk.forward(&row, 2, &mut cache, 0..3).is_err());
        // From 0 any layers can start.
        trunk.forward(&row, 0, &mut cache, 0..4).unwrap();
    }

    /// Full attention without rotary embedding reads no positions: an input no node uses
    /// would abort inside the DLL. Passes without doing anything when `IAMULE_GGML_DIR`
    /// is not set.
    #[test]
    fn a_tiny_block_without_rotary_embedding_takes_no_positions() {
        use crate::testing::{TinyGguf, tiny_qwen35_dense_gguf};
        let Some(gpu) = crate::ggml::private_test_gpu() else {
            eprintln!("IAMULE_GGML_DIR is not set: nothing to compare");
            return;
        };
        let tiny = TinyGguf::new("ggml-qwen35-nope", &tiny_qwen35_dense_gguf());
        let mut cfg = tiny.cfg.clone();
        cfg.nope = vec![true; 4];
        let trunk = Trunk::load(&mut tiny.source(), &cfg, 3..4, gpu).unwrap();
        let mut cache = trunk.spec().cache().unwrap();
        let rows = tiny_rows(3, cfg.hidden_size, 5);
        trunk.forward(&rows, 0, &mut cache, 3..4).unwrap();
    }

    /// A draft's cache goes back over several calls, within the pending window, and gives
    /// what never computing what it drops gives. Passes without doing anything when
    /// `IAMULE_GGML_DIR` is not set.
    #[test]
    fn a_tiny_draft_cache_goes_back_over_several_calls() {
        use crate::testing::{TinyGguf, tiny_qwen35_dense_gguf};
        let Some(gpu) = crate::ggml::private_test_gpu() else {
            eprintln!("IAMULE_GGML_DIR is not set: nothing to compare");
            return;
        };
        let tiny = TinyGguf::new("ggml-qwen35-draft", &tiny_qwen35_dense_gguf());
        let input = tiny_rows(48, tiny.cfg.hidden_size, 31);
        let trunk = Trunk::load(&mut tiny.source(), &tiny.cfg, 0..4, gpu).unwrap();
        let mut cache = trunk.spec().cache().unwrap();
        cache.keep_from = Some(20);
        step(&trunk, &input, 0..20, &mut cache);
        // One row per call, far enough for the window to slide past the first of them.
        for at in 20..40 {
            step(&trunk, &input, at..at + 1, &mut cache);
        }
        for back in [37, 30, 25] {
            let mut fresh = trunk.spec().cache().unwrap();
            step(&trunk, &input, 0..20, &mut fresh);
            step(&trunk, &input, 20..back, &mut fresh);
            let want = step(&trunk, &input, back..back + 1, &mut fresh);
            let got = step(&trunk, &input, back..back + 1, &mut cache);
            let gap = worst_row_gap(&want, &got);
            assert!(gap < 0.05, "back to {back}: {gap}");
        }
    }

    /// A call that fails after writing the state leaves a cache that only starts again
    /// at 0.
    #[test]
    fn a_failed_call_leaves_a_tiny_cache_that_only_starts_again() {
        use crate::testing::{TinyGguf, relative_gap, tiny_qwen35_dense_gguf};
        let Some(gpu) = crate::ggml::private_test_gpu() else {
            eprintln!("IAMULE_GGML_DIR is not set: nothing to compare");
            return;
        };
        let tiny = TinyGguf::new("ggml-qwen35-failed", &tiny_qwen35_dense_gguf());
        let input = tiny_rows(16, tiny.cfg.hidden_size, 11);
        let trunk = Trunk::load(&mut tiny.source(), &tiny.cfg, 0..4, gpu).unwrap();
        let mut cache = trunk.spec().cache().unwrap();
        let want = step(&trunk, &input, 0..5, &mut cache);
        trunk.fail_next.store(true, Ordering::Relaxed);
        let row = input.narrow(1, 5, 1).unwrap();
        assert!(trunk.forward(&row, 5, &mut cache, 0..4).is_err());
        assert_eq!(cache.len(), 0);
        let err = trunk
            .forward(&row, 5, &mut cache, 0..4)
            .unwrap_err()
            .to_string();
        assert!(err.contains(BEYOND_LAST_CALL), "{err}");
        let got = step(&trunk, &input, 0..5, &mut cache);
        let gap = relative_gap(&want, &got);
        assert!(gap < 1e-5, "{gap}");
    }

    /// Conversations taking turns on one trunk, each going back now and then, give what
    /// each gives alone.
    #[test]
    fn tiny_conversations_taking_turns_do_not_mix() {
        use crate::testing::{TinyGguf, relative_gap, tiny_qwen35_dense_gguf};
        let Some(gpu) = crate::ggml::private_test_gpu() else {
            eprintln!("IAMULE_GGML_DIR is not set: nothing to compare");
            return;
        };
        let tiny = TinyGguf::new("ggml-qwen35-turns", &tiny_qwen35_dense_gguf());
        let trunk = Trunk::load(&mut tiny.source(), &tiny.cfg, 0..4, gpu).unwrap();
        let inputs = [13, 17].map(|seed| tiny_rows(16, tiny.cfg.hidden_size, seed));
        // The second call of each goes back one position.
        let calls = [0..5, 5..8, 7..8, 8..9];
        let alone: Vec<Vec<Tensor>> = inputs
            .iter()
            .map(|input| {
                let mut cache = trunk.spec().cache().unwrap();
                calls
                    .iter()
                    .map(|range| step(&trunk, input, range.clone(), &mut cache))
                    .collect()
            })
            .collect();
        let mut caches = [(); 2].map(|_| trunk.spec().cache().unwrap());
        for (call, range) in calls.iter().enumerate() {
            for (who, cache) in caches.iter_mut().enumerate() {
                let got = step(&trunk, &inputs[who], range.clone(), cache);
                let gap = relative_gap(&alone[who][call], &got);
                assert!(gap < 1e-5, "conversation {who}, call {call}: {gap}");
            }
        }
    }

    /// The tiny `qwen35` with M-RoPE at the positions of a picture and of the text around
    /// it: ggml computes what candle computes, and not what plain text gives.
    #[test]
    fn a_tiny_qwen35_takes_picture_positions_like_candle() {
        use crate::NoExperts;
        use crate::stage::{Stage, StageSpec};
        use crate::testing::{TinyGguf, relative_gap, tiny_qwen35_mrope_gguf};
        let Some(gpu) = crate::ggml::private_test_gpu() else {
            eprintln!("IAMULE_GGML_DIR is not set: nothing to compare");
            return;
        };
        let tiny = TinyGguf::new("ggml-qwen35-mrope", &tiny_qwen35_mrope_gguf());
        let input = tiny_rows(24, tiny.cfg.hidden_size, 19);
        // Four rows of text, a picture of 3 by 4, and the text after it, which starts
        // at the position after the picture's longest side.
        let prompt: Vec<[u32; 3]> = (0..4)
            .map(|p| [p; 3])
            .chain((0..12).map(|i| [4, 4 + i / 4, 4 + i % 4]))
            .chain((8..12).map(|p| [p; 3]))
            .collect();
        let calls = [
            (0..20, Positions::Grid(prompt)),
            (20..21, Positions::Run(12)),
            (
                21..24,
                Positions::Grid(vec![[13, 2, 1], [13, 2, 2], [14; 3]]),
            ),
        ];
        for (layers, tolerance) in [(3..4, 0.05), (0..4, 0.12)] {
            let trunk = Trunk::load(&mut tiny.source(), &tiny.cfg, layers.clone(), gpu).unwrap();
            let spec = StageSpec {
                layers: layers.clone(),
                embed: false,
                head: false,
                ..StageSpec::full(&tiny.cfg)
            };
            let stage = Stage::load(&mut tiny.source(), spec, &Device::Cpu).unwrap();
            let mut ours = trunk.spec().cache().unwrap();
            let mut theirs = stage.new_cache();
            for (range, positions) in &calls {
                let rows = input.narrow(1, range.start, range.len()).unwrap();
                let want = stage
                    .forward_layers_at(
                        &rows,
                        range.start,
                        positions,
                        &mut theirs,
                        &NoExperts,
                        layers.clone(),
                    )
                    .unwrap();
                let got = trunk
                    .forward_at(&rows, range.start, positions, &mut ours, layers.clone())
                    .unwrap();
                let gap = relative_gap(&want, &got);
                assert!(gap < tolerance, "layers {layers:?}, rows {range:?}: {gap}");
            }
            let rows = input.narrow(1, 0, 20).unwrap();
            let run = |positions: &Positions| {
                let mut cache = trunk.spec().cache().unwrap();
                trunk
                    .forward_at(&rows, 0, positions, &mut cache, layers.clone())
                    .unwrap()
            };
            let plain = run(&Positions::Run(0));
            let equal = run(&Positions::Grid((0..20).map(|p| [p; 3]).collect()));
            let gap = relative_gap(&plain, &equal);
            assert!(gap < 1e-5, "three equal axes, layers {layers:?}: {gap}");
            assert!(relative_gap(&plain, &run(&calls[0].1)) > 1e-3);
        }
    }
}
