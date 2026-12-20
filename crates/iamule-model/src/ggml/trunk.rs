//! Dense Qwen3 trunk run with ggml on Vulkan or CUDA.
//!
//! The blocks are built on the GPU with the GGUF weights as they are (Q4_K, Q6_K...), the
//! K/V cache is f16 and the hidden states are handed back on the host. The graph is compiled
//! once and reused from token to token (see `graph.rs`). The order of the
//! operations follows `qwen3.cpp` from the pinned tag `b12835`. The whole pass runs under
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
use candle_core::{Device, Tensor};
use tracing::{debug, info, warn};

use super::Gpu;
use super::graph::{self, Compiled, Key, KvWrite};
use super::sys::{self, Buffer, Context as GgmlContext, Graph, Scheduler, Tensor as GgmlTensor};
use crate::kv::capacity_after;
use crate::source::TensorSource;
use crate::stage::ModelConfig;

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
}

impl Geometry {
    fn of(cfg: &ModelConfig, layers: usize) -> Self {
        Self {
            hidden: cfg.hidden_size,
            heads: cfg.num_heads(),
            kv_heads: cfg.num_kv_heads(),
            head_dim: cfg.head_dim(),
            eps: cfg.rms_norm_eps(),
            rope_theta: cfg.rope_theta() as f32,
            max_positions: cfg.max_positions(),
            layers,
        }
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
    pub wq: GgmlTensor,
    pub wk: GgmlTensor,
    pub wv: GgmlTensor,
    pub wo: GgmlTensor,
    pub q_norm: GgmlTensor,
    pub k_norm: GgmlTensor,
    pub ffn_norm: GgmlTensor,
    pub gate: GgmlTensor,
    pub up: GgmlTensor,
    pub down: GgmlTensor,
    /// Per-head attention sinks (Flint's `blk.N.attn_sinks.weight`); `None` when the
    /// block has no sinks, so the trunk does not call `flash_attn_ext_add_sinks`.
    pub sinks: Option<GgmlTensor>,
    /// Whether this block applies RoPE. `false` for a NoPE layer (Flint), so the trunk
    /// passes the normed projections straight to the attention.
    pub rope: bool,
    gpu: &'static Gpu,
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

/// K and V of a layer in their GPU buffer.
pub(super) struct CacheLayer {
    pub k: GgmlTensor,
    pub v: GgmlTensor,
}

/// Source of `Cache::id`: never reused, so a graph compiled for a cache that is gone can
/// never match the key of a new one.
static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// KV cache of the ggml trunk: `capacity` contiguous positions in dimension 2.
pub struct Cache {
    id: u64,
    layers: Vec<CacheLayer>,
    _ctx: GgmlContext,
    _buffer: Buffer,
    len: usize,
    capacity: usize,
    geom: Geometry,
    gpu: &'static Gpu,
}

impl Cache {
    fn new(gpu: &'static Gpu, geom: Geometry, capacity: usize) -> Result<Self> {
        let api = &gpu.ggml.api;
        let count = geom.layers * 2;
        // SAFETY: parameters by value with the signature from the header of the pinned version.
        let ctx = unsafe {
            (api.init)(sys::InitParams {
                mem_size: (api.tensor_overhead)() * (count + EXTRA),
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        ensure!(!ctx.is_null(), "ggml could not create the KV context");
        // SAFETY: the dimensions come from the model configuration and are positive.
        let tensors: Vec<GgmlTensor> = unsafe {
            (0..count)
                .map(|_| {
                    (api.new_tensor_3d)(
                        ctx,
                        sys::TYPE_F16,
                        geom.head_dim as i64,
                        geom.kv_heads as i64,
                        capacity as i64,
                    )
                })
                .collect()
        };
        if tensors.iter().any(|t| t.is_null()) {
            unsafe { free_partial(api, ctx, None) };
            bail!("ggml could not create the KV tensors");
        }
        // SAFETY: the tensors belong to the context and the backend is alive.
        let buffer = unsafe { (api.alloc_ctx_tensors)(ctx, gpu.backend) };
        if buffer.is_null() {
            unsafe { free_partial(api, ctx, None) };
            bail!("ggml could not allocate the KV buffer");
        }
        let zero = vec![0u8; geom.bytes_per_key() * capacity];
        // SAFETY: the buffer has room for all the tensors of the context.
        unsafe {
            for &t in &tensors {
                (api.tensor_set)(t, zero.as_ptr().cast(), 0, zero.len());
            }
        }
        let layers = tensors
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| CacheLayer {
                k: pair[0],
                v: pair[1],
            })
            .collect();
        Ok(Self {
            id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            layers,
            _ctx: ctx,
            _buffer: buffer,
            len: 0,
            capacity,
            geom,
            gpu,
        })
    }

    /// Grows with the same rule as the candle cache, copying the positions
    /// already computed. It must be called without the device lock.
    fn grow(&mut self, needed: usize) -> Result<()> {
        let capacity = capacity_after(self.capacity, needed, self.geom.max_positions);
        ensure!(
            capacity >= needed,
            "the conversation needs {needed} positions, the model allows {}",
            self.geom.max_positions
        );
        let mut bigger = Self::new(self.gpu, self.geom, capacity)?;
        let api = &self.gpu.ggml.api;
        // Each position takes `bytes_per_key` contiguous bytes, so the first `len` positions
        // are read and written without views: `ggml_backend_tensor_copy` needs
        // `src->buffer` (views have none) and views stay in the context forever, exhausting
        // its memory after a few growths.
        let bytes = self.geom.bytes_per_key() * self.len;
        let mut staging = vec![0u8; bytes];
        let turn = self.gpu.lock();
        // SAFETY: the tensors are alive, the lock is held and no graph is running; `bytes`
        // fits both tensors because `len <= capacity <= bigger.capacity`.
        unsafe {
            for (before, after) in self.layers.iter().zip(&bigger.layers) {
                for (src, dst) in [(before.k, after.k), (before.v, after.v)] {
                    (api.tensor_get)(src, staging.as_mut_ptr().cast(), 0, bytes);
                    (api.tensor_set)(dst, staging.as_ptr().cast(), 0, bytes);
                }
            }
        }
        bigger.len = self.len;
        // The old cache is freed on replacement; its `Drop` takes the lock, so release it
        // first to avoid deadlocking on ourselves.
        drop(turn);
        *self = bigger;
        Ok(())
    }

    /// Discards the positions at or after `offset`: the next calls
    /// overwrite those positions, so shortening the length is enough. An offset
    /// beyond what is stored would leave uncomputed gaps in the cache.
    pub fn truncate(&mut self, offset: usize) -> Result<()> {
        ensure!(
            offset <= self.len,
            "offset {offset} is beyond the {} cached positions",
            self.len
        );
        self.len = offset;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn bytes(&self) -> u64 {
        (self.layers.len() * 2 * self.geom.bytes_per_key() * self.capacity) as u64
    }
}

// SAFETY: the buffers and tensors belong to this process and are only used with `Gpu::lock`.
unsafe impl Send for Cache {}
unsafe impl Sync for Cache {}

impl Drop for Cache {
    fn drop(&mut self) {
        let _turn = self.gpu.lock();
        let api = &self.gpu.ggml.api;
        // SAFETY: the buffer and the context are freed once, with no graphs running.
        unsafe {
            (api.buffer_free)(self._buffer);
            (api.free)(self._ctx);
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
}

// SAFETY: all resources live as long as the trunk and are used under the `Gpu` lock.
unsafe impl Send for Trunk {}
unsafe impl Sync for Trunk {}

impl Trunk {
    /// Reads the weights of the range and uploads them to the device. `cfg` must be dense and Qwen3.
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
            "the ggml trunk only runs dense Qwen3 layers (no MoE, no MLA)"
        );
        let geom = Geometry::of(cfg, range.len());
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
        let p = format!("blk.{layer}");
        let name = |part: &str| format!("{p}.{part}.weight");
        // Reading the GGUF can fetch a file from disk or the network: do it before taking
        // the device lock, so another conversation can keep computing meanwhile.
        let weights = [
            "attn_norm",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "attn_q_norm",
            "attn_k_norm",
            "ffn_norm",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ]
        .into_iter()
        .map(|part| {
            let key = name(part);
            let q = source.tensor(&key)?;
            Ok((key, q))
        })
        .collect::<Result<Vec<_>>>()?;
        // The attention sinks are optional: a block without `attn_sinks.weight` (Qwen3,
        // Spark) keeps `sinks = None` and the trunk does not call `add_sinks`.
        let sinks_q = source.tensor(&name("attn_sinks")).ok();
        let extra = usize::from(sinks_q.is_some());
        let _turn = gpu.lock();
        // SAFETY: parameters by value with the signature from the header of the pinned version.
        let ctx = unsafe {
            (api.init)(sys::InitParams {
                mem_size: (api.tensor_overhead)() * (11 + extra + EXTRA),
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        if ctx.is_null() {
            bail!("ggml could not create a weights context");
        }
        // SAFETY: the dimensions and the type come from the GGUF; `new_tensor_*` creates the
        // tensor description in the live context, with no data yet (`no_alloc`).
        let created = weights
            .iter()
            .map(|(key, q)| Ok((unsafe { upload_weight(api, ctx, key, q) }?, q)))
            .collect::<Result<Vec<_>>>()
            .inspect_err(|_| unsafe { free_partial(api, ctx, None) })?;
        let sinks = sinks_q
            .as_ref()
            .map(|q| {
                let key = name("attn_sinks");
                unsafe { upload_weight(api, ctx, &key, q) }
            })
            .transpose()
            .inspect_err(|_| unsafe { free_partial(api, ctx, None) })?;
        // SAFETY: the tensors belong to the context and the backend is alive.
        let buffer = unsafe { (api.alloc_ctx_tensors)(ctx, gpu.backend) };
        if buffer.is_null() {
            unsafe { free_partial(api, ctx, None) };
            bail!("ggml could not allocate the weights buffer");
        }
        // SAFETY: the reserved buffer has the exact size of each tensor; the GGUF bytes
        // have the type and shape the tensor was created with.
        let set = created.iter().try_for_each(|(t, q)| {
            let bytes = q.data()?;
            unsafe { (api.tensor_set)(*t, bytes.as_ptr().cast(), 0, bytes.len()) };
            Ok::<_, anyhow::Error>(())
        });
        if let Err(e) = set {
            unsafe { free_partial(api, ctx, Some(buffer)) };
            return Err(e);
        }
        if let (Some(t), Some(q)) = (sinks, &sinks_q) {
            let bytes = q.data()?;
            unsafe { (api.tensor_set)(t, bytes.as_ptr().cast(), 0, bytes.len()) };
        }
        let t: Vec<GgmlTensor> = created.into_iter().map(|(t, _)| t).collect();
        Ok(LayerWeights {
            _ctx: ctx,
            _buffer: buffer,
            attn_norm: t[0],
            wq: t[1],
            wk: t[2],
            wv: t[3],
            wo: t[4],
            q_norm: t[5],
            k_norm: t[6],
            ffn_norm: t[7],
            gate: t[8],
            up: t[9],
            down: t[10],
            sinks,
            rope: cfg.uses_rope(layer),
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

    /// Runs the requested layers with the hidden states already on the CPU.
    pub fn forward(
        &self,
        hidden: &Tensor,
        offset: usize,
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
        // Speculation may have computed more positions than are kept:
        // discarding them before masking and writing the K/V avoids reading stale states.
        cache.truncate(offset)?;
        if end > cache.capacity() {
            cache.grow(end)?;
        }
        let values = hidden.flatten_all()?.to_vec1::<f32>()?;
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
        // SAFETY: the graph is allocated and `values` has `rows * hidden` elements.
        unsafe { compiled.set_inputs(&values, offset) };
        let prepared = Instant::now();
        // SAFETY: the graph and the scheduler belong to this trunk, under the device lock.
        let status = unsafe { (api.sched_graph_compute)(self.scheduler, compiled.graph) };
        if status != 0 {
            // SAFETY: as above; the scheduler forgets the graph before `compiled` frees it.
            unsafe { (api.sched_reset)(self.scheduler) };
            bail!("ggml graph computation failed with status {status}");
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
        cache.len = end;
        *slot = Some(compiled);
        Tensor::from_vec(out, (1, rows, self.geom.hidden), &Device::Cpu)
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
                .flat_map(|layer| [layer.k, layer.v])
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
                    .flat_map(|layer| [layer.k, layer.v])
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
}
