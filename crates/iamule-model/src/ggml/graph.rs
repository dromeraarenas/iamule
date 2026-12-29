//! The compiled graph of the ggml trunk: the blocks of a layer range, built once and reused.
//!
//! A graph depends on the cache it reads, the layers, the number of rows and the window of
//! K/V positions the attention reads, never on the position it starts at: the position, the
//! rows' K/V slots and the causal mask are inputs written before each run, as llama.cpp does
//! (`process_ubatch`). K and V are written with `ggml_set_rows` (the slots are an input), and
//! the attention reads a window padded to 256 positions so its shape rarely changes. A
//! backend that lacks `set_rows` writes through views at the offset instead, and then the
//! offset is part of the key.

use std::ffi::{CStr, c_int};
use std::ops::Range;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};

use super::Gpu;
use super::sys::{self, Context as GgmlContext, Graph, Tensor as GgmlTensor};
use super::trunk::{
    CacheLayer, EXTRA, FullWeights, Geometry, LayerWeights, LinearWeights, Mixer, NODES_PER_LAYER,
    Recurrent,
};
use crate::kv::MAX_MARKS;
use crate::positions::Positions;
use crate::stage::{LinearDims, OutputGate};

/// The name of the K/V writes: the trunk finds there the ones a backend rejects.
pub(super) const KV_WRITE: &CStr = c"kv_write";

/// Positions the attention window is padded to, like llama.cpp's `n_kv`.
const WINDOW_PAD: usize = 256;

/// How the rows' K and V reach the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum KvWrite {
    /// `ggml_set_rows` with the slots as an input: the graph does not depend on the offset.
    SetRows,
    /// A copy into a view at `offset`: for a backend without `set_rows`.
    ViewCopy { offset: usize },
}

/// What a compiled graph depends on: another value means another graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Key {
    /// `Cache::id`, unique per allocation (a grown cache is a new one).
    pub cache: u64,
    pub layers: Range<usize>,
    pub rows: usize,
    /// K/V positions the attention reads.
    pub window: usize,
    pub write: KvWrite,
}

/// Positions the attention reads: `needed` rounded up to 256, within `capacity`.
pub(super) fn window(needed: usize, capacity: usize) -> usize {
    needed
        .div_ceil(WINDOW_PAD)
        .max(1)
        .saturating_mul(WINDOW_PAD)
        .min(capacity)
}

/// A graph built once, with its inputs; owned by the trunk and used under `Gpu::lock`.
pub(super) struct Compiled {
    pub key: Key,
    pub graph: Graph,
    pub output: GgmlTensor,
    hidden: GgmlTensor,
    positions: GgmlTensor,
    /// The axis each block of `positions` takes its values from: one block for plain
    /// RoPE, t, h, w and a fourth for the pairs no axis takes (t again) with M-RoPE.
    axes: &'static [usize],
    /// How many pending positions the linear blocks replay first; null without them.
    n_rep: GgmlTensor,
    /// The columns of the convolution history that hold the window after them.
    window_cols: GgmlTensor,
    /// The inputs that window holds: the convolution's kernel minus 1.
    history: usize,
    /// One mask per distinct window among the full-attention layers, shared by the layers
    /// that have it: a SWA layer hides keys outside its window, `None` keeps the plain
    /// causal mask.
    masks: Vec<(Option<usize>, GgmlTensor)>,
    /// The attention window of each layer in `key.layers`: `None` for full.
    windows: Vec<Option<usize>>,
    slots: Option<GgmlTensor>,
    ctx: GgmlContext,
    gpu: &'static Gpu,
}

impl Drop for Compiled {
    fn drop(&mut self) {
        // SAFETY: the context is freed once; the owner holds the device lock and has
        // already reset the scheduler that allocated this graph.
        unsafe { (self.gpu.ggml.api.free)(self.ctx) };
    }
}

/// A ggml NULL (exhausted context, unsupported operation) is an error, never the start of
/// a later call that aborts inside the DLL.
fn checked(t: GgmlTensor, what: &str) -> Result<GgmlTensor> {
    ensure!(!t.is_null(), "ggml could not build {what}");
    Ok(t)
}

impl Compiled {
    /// Builds the graph of `key` over the weights and cache layers of its range (`weights`
    /// and `kv` are those slices), whose cache holds `capacity` positions. `windows` is the
    /// attention window of each layer in `key.layers` (`None` for full attention), in the same
    /// order.
    ///
    /// # Safety
    /// The caller holds `Gpu::lock()` and keeps the weights and the cache alive as long as
    /// the graph.
    pub(super) unsafe fn build(
        gpu: &'static Gpu,
        geom: Geometry,
        weights: &[Arc<LayerWeights>],
        kv: &[CacheLayer],
        capacity: usize,
        key: Key,
        windows: Vec<Option<usize>>,
    ) -> Result<Self> {
        ensure!(
            windows.len() == key.layers.len(),
            "the trunk got {} windows for {} layers",
            windows.len(),
            key.layers.len()
        );
        let api = &gpu.ggml.api;
        let n = key.layers.len() * NODES_PER_LAYER + EXTRA;
        // SAFETY: parameters by value with the signature from the header of the pinned version.
        let ctx = unsafe {
            (api.init)(sys::InitParams {
                mem_size: (api.tensor_overhead)() * n + (api.graph_overhead_custom)(n, false),
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        ensure!(!ctx.is_null(), "ggml could not create the graph context");
        let mut compiled = Self {
            graph: std::ptr::null_mut(),
            output: std::ptr::null_mut(),
            hidden: std::ptr::null_mut(),
            positions: std::ptr::null_mut(),
            axes: if geom.mrope.is_some() {
                &[0, 1, 2, 0]
            } else {
                &[0]
            },
            n_rep: std::ptr::null_mut(),
            window_cols: std::ptr::null_mut(),
            history: geom.linear.map_or(0, |dims| dims.conv_kernel - 1),
            masks: Vec::new(),
            windows,
            slots: None,
            key,
            ctx,
            gpu,
        };
        // From here `compiled` owns the context: any error frees it.
        // SAFETY: all the nodes are created in the live context; each result is checked.
        unsafe { compiled.fill(geom, weights, kv, capacity, n)? };
        Ok(compiled)
    }

    /// # Safety
    /// As [`Compiled::build`].
    unsafe fn fill(
        &mut self,
        geom: Geometry,
        weights: &[Arc<LayerWeights>],
        kv: &[CacheLayer],
        capacity: usize,
        n: usize,
    ) -> Result<()> {
        let api = &self.gpu.ggml.api;
        let ctx = self.ctx;
        let rows = self.key.rows;
        let window = self.key.window;
        // SAFETY: the inputs live in `ctx`; `set_input` only labels them, so that the
        // scheduler keeps them alive and allocates them before the first node.
        unsafe {
            let input = |t: GgmlTensor, what: &str| -> Result<GgmlTensor> {
                let t = checked(t, what)?;
                (api.set_input)(t);
                Ok(t)
            };
            self.hidden = input(
                (api.new_tensor_2d)(ctx, sys::TYPE_F32, geom.hidden as i64, rows as i64),
                "the hidden input",
            )?;
            // A range of linear blocks alone reads no positions, mask nor slots: an input no
            // node uses gets no memory, and writing it would abort inside the DLL.
            if (weights.iter()).any(|w| matches!(&w.mixer, Mixer::Full(f) if f.rope)) {
                self.positions = input(
                    (api.new_tensor_1d)(ctx, sys::TYPE_I32, (self.axes.len() * rows) as i64),
                    "the positions input",
                )?;
            }
            // One mask input per distinct window. All share the same padded width (the
            // K/V view reads the whole cache); the mask does the hiding.
            for (i, w) in weights.iter().enumerate() {
                let span = self.windows[i];
                if matches!(w.mixer, Mixer::Full(_))
                    && !self.masks.iter().any(|(seen, _)| *seen == span)
                {
                    let mask = input(
                        (api.new_tensor_4d)(ctx, sys::TYPE_F16, window as i64, rows as i64, 1, 1),
                        "the mask input",
                    )?;
                    self.masks.push((span, mask));
                }
            }
            // A mask means some layer attends, and so writes K/V.
            if !self.masks.is_empty() && self.key.write == KvWrite::SetRows {
                self.slots = Some(input(
                    (api.new_tensor_1d)(ctx, sys::TYPE_I64, rows as i64),
                    "the K/V slots input",
                )?);
            }
            if let Some(dims) = geom.linear
                && weights.iter().any(|w| matches!(w.mixer, Mixer::Linear(_)))
            {
                self.n_rep = input(
                    (api.new_tensor_1d)(ctx, sys::TYPE_I32, 1),
                    "the replay count input",
                )?;
                self.window_cols = input(
                    (api.new_tensor_1d)(ctx, sys::TYPE_I32, (dims.conv_kernel - 1) as i64),
                    "the window columns input",
                )?;
            }
            let mut writes = Vec::new();
            let mut current = self.hidden;
            for (i, (w, kv)) in weights.iter().zip(kv).enumerate() {
                current = self.block(geom, current, w, kv, capacity, &mut writes, i)?;
            }
            let graph = checked((api.new_graph_custom)(ctx, n, false), "the graph")?;
            (api.set_output)(current);
            // The writes go first: the attention of each layer reads what they leave.
            for write in &writes {
                (api.build_forward_expand)(graph, *write);
            }
            (api.build_forward_expand)(graph, current);
            self.graph = graph;
            self.output = current;
        }
        Ok(())
    }

    /// Writes the inputs of a run starting at `offset`: the hidden states, the rows'
    /// `positions`, the causal mask, with `set_rows` the K/V slots, and for the linear
    /// blocks how many pending positions to replay first (`replay`). The graph must be
    /// allocated.
    ///
    /// # Safety
    /// The caller holds `Gpu::lock()`; `hidden` has `rows * hidden` values and a grid in
    /// `positions` one entry per row.
    pub(super) unsafe fn set_inputs(
        &self,
        hidden: &[f32],
        offset: usize,
        positions: &Positions,
        replay: usize,
    ) {
        let api = &self.gpu.ggml.api;
        let rows = self.key.rows;
        let positions: Vec<i32> = self
            .axes
            .iter()
            .flat_map(|&axis| {
                (0..rows).map(move |row| match positions {
                    Positions::Run(base) => (*base as usize + row) as i32,
                    Positions::Grid(grid) => grid[row][axis] as i32,
                })
            })
            .collect();
        // SAFETY: each tensor has the number of elements of its vector (see `fill`).
        unsafe {
            (api.tensor_set)(self.hidden, hidden.as_ptr().cast(), 0, hidden.len() * 4);
            if !self.positions.is_null() {
                (api.tensor_set)(
                    self.positions,
                    positions.as_ptr().cast(),
                    0,
                    positions.len() * 4,
                );
            }
            if !self.n_rep.is_null() {
                let count = replay as i32;
                (api.tensor_set)(self.n_rep, (&raw const count).cast(), 0, 4);
                let cols: Vec<i32> = (replay..replay + self.history).map(|c| c as i32).collect();
                (api.tensor_set)(self.window_cols, cols.as_ptr().cast(), 0, cols.len() * 4);
            }
            for &(window, tensor) in &self.masks {
                let mask = mask_values(self.key.window, offset, rows, window);
                (api.tensor_set)(tensor, mask.as_ptr().cast(), 0, mask.len() * 2);
            }
            if let Some(slots) = self.slots {
                let slots_data: Vec<i64> = (offset..offset + rows).map(|p| p as i64).collect();
                (api.tensor_set)(slots, slots_data.as_ptr().cast(), 0, slots_data.len() * 8);
            }
        }
    }

    /// A block: norm, attention (full or linear), residual, norm, SwiGLU MLP and residual.
    /// `i` is the index of this layer in `key.layers`.
    ///
    /// # Safety
    /// As [`Compiled::build`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn block(
        &self,
        geom: Geometry,
        input: GgmlTensor,
        w: &LayerWeights,
        cache: &CacheLayer,
        capacity: usize,
        writes: &mut Vec<GgmlTensor>,
        i: usize,
    ) -> Result<GgmlTensor> {
        let api = &self.gpu.ggml.api;
        let ctx = self.ctx;
        let eps = geom.eps;
        // SAFETY: all the nodes are created in the live context; each result is checked
        // before the next node.
        unsafe {
            let norm = checked((api.rms_norm)(ctx, input, eps), "the attention norm")?;
            let normed = checked(
                (api.mul)(ctx, norm, w.attn_norm),
                "the attention norm weight",
            )?;
            let attn = match (&w.mixer, cache.kv, cache.rs) {
                (Mixer::Full(f), Some((k, v)), _) => {
                    self.attention(geom, normed, f, (k, v), capacity, writes, i)?
                }
                (Mixer::Linear(l), _, Some(rs)) => {
                    let dims = geom
                        .linear
                        .context("a linear block in a model without them")?;
                    self.linear(geom, dims, normed, l, rs, writes)?
                }
                _ => bail!("the cache does not match the layers of the ggml trunk"),
            };
            let residual = checked((api.add)(ctx, input, attn), "the attention residual")?;
            let n2 = checked((api.rms_norm)(ctx, residual, eps), "the MLP norm")?;
            let normed2 = checked((api.mul)(ctx, n2, w.ffn_norm), "the MLP norm weight")?;
            let gate = checked((api.mul_mat)(ctx, w.gate, normed2), "the gate projection")?;
            let up = checked((api.mul_mat)(ctx, w.up, normed2), "the up projection")?;
            let silu = checked((api.silu)(ctx, gate), "the gate activation")?;
            let activated = checked((api.mul)(ctx, silu, up), "the SwiGLU product")?;
            let down = checked((api.mul_mat)(ctx, w.down, activated), "the down projection")?;
            checked((api.add)(ctx, residual, down), "the MLP residual")
        }
    }

    /// # Safety
    /// As [`Compiled::build`].
    unsafe fn activation(&self, kind: OutputGate, t: GgmlTensor) -> Result<GgmlTensor> {
        let api = &self.gpu.ggml.api;
        // SAFETY: as the caller promises.
        unsafe {
            let t = match kind {
                OutputGate::Sigmoid => (api.sigmoid)(self.ctx, t),
                OutputGate::Silu => (api.silu)(self.ctx, t),
            };
            checked(t, "the output gate")
        }
    }

    /// Full (GQA) attention with RoPE over the normed hidden states, up to its output
    /// projection. A layer with sinks adds them; a NoPE layer skips RoPE.
    ///
    /// # Safety
    /// As [`Compiled::build`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn attention(
        &self,
        geom: Geometry,
        normed: GgmlTensor,
        f: &FullWeights,
        (kv_k, kv_v): (GgmlTensor, GgmlTensor),
        capacity: usize,
        writes: &mut Vec<GgmlTensor>,
        i: usize,
    ) -> Result<GgmlTensor> {
        let api = &self.gpu.ggml.api;
        let ctx = self.ctx;
        let rows = self.key.rows;
        let Geometry {
            heads,
            kv_heads,
            head_dim,
            eps,
            ..
        } = geom;
        let kv_dim = head_dim * kv_heads;
        // SAFETY: all the nodes are created in the live context; the views use the strides
        // of the tensors they derive from. Each result is checked before the next node.
        unsafe {
            let q = checked((api.mul_mat)(ctx, f.wq, normed), "the query projection")?;
            let k = checked((api.mul_mat)(ctx, f.wk, normed), "the key projection")?;
            let v = checked((api.mul_mat)(ctx, f.wv, normed), "the value projection")?;
            let row = head_dim * 4;
            let head = head_dim * heads * 4;
            let kv_head = kv_dim * 4;
            // A f32 projection seen as [dim, heads, rows]; RoPE reads `positions` in dimension 2.
            let heads_view = |t: GgmlTensor,
                              n_heads: usize,
                              [head_stride, row_stride]: [usize; 2],
                              offset: usize,
                              what: &str| {
                checked(
                    (api.view_3d)(
                        ctx,
                        t,
                        head_dim as i64,
                        n_heads as i64,
                        rows as i64,
                        head_stride,
                        row_stride,
                        offset,
                    ),
                    what,
                )
            };
            // With an output gate the q projection holds each head's query and then its gate.
            let gated = if geom.output_gate.is_some() { 2 } else { 1 };
            let q_strides = [row * gated, head * gated];
            let q_view = heads_view(q, heads, q_strides, 0, "the query view")?;
            let k_view = heads_view(k, kv_heads, [row, kv_head], 0, "the key view")?;
            let q_n = checked((api.rms_norm)(ctx, q_view, eps), "the query norm")?;
            let q_norm = checked((api.mul)(ctx, q_n, f.q_norm), "the query norm weight")?;
            let k_n = checked((api.rms_norm)(ctx, k_view, eps), "the key norm")?;
            let k_norm = checked((api.mul)(ctx, k_n, f.k_norm), "the key norm weight")?;
            // A NoPE layer applies no rotary embedding: the normed projections go straight in.
            let (q_rope, k_rope) = if f.rope {
                (rope(self, q_norm, geom)?, rope(self, k_norm, geom)?)
            } else {
                (q_norm, k_norm)
            };
            // `flash_attn_ext` wants [dim, positions, heads]; the cache and RoPE use
            // [dim, heads, positions]. K and V are stored in f16.
            let q_attn = checked(
                (api.permute)(ctx, q_rope, 0, 2, 1, 3),
                "the query permutation",
            )?;
            match self.key.write {
                KvWrite::SetRows => {
                    // The cache as [kv_dim, capacity]: one row per position, written where
                    // the slots say; the source rows are f32 and `set_rows` converts them.
                    let slots = self.slots.expect("created with SetRows");
                    // `v` already is [kv_dim, rows]; RoPE's output is [dim, heads, rows].
                    let k_src = checked(
                        (api.reshape_2d)(ctx, k_rope, kv_dim as i64, rows as i64),
                        "the K source",
                    )?;
                    for (src, dst) in [(k_src, kv_k), (v, kv_v)] {
                        let dst = checked(
                            (api.reshape_2d)(ctx, dst, kv_dim as i64, capacity as i64),
                            "the K/V destination",
                        )?;
                        let write = checked((api.set_rows)(ctx, dst, src, slots), "the K/V write")?;
                        (api.set_name)(write, KV_WRITE.as_ptr());
                        writes.push(write);
                    }
                }
                KvWrite::ViewCopy { offset } => {
                    let v_view = heads_view(v, kv_heads, [row, kv_head], 0, "the value view")?;
                    let k_f16 = checked((api.cast)(ctx, k_rope, sys::TYPE_F16), "the key cast")?;
                    let v_f16 = checked((api.cast)(ctx, v_view, sys::TYPE_F16), "the value cast")?;
                    let row_f16 = head_dim * 2;
                    let key_f16 = geom.bytes_per_key();
                    for (src, dst) in [(k_f16, kv_k), (v_f16, kv_v)] {
                        let view = checked(
                            (api.view_3d)(
                                ctx,
                                dst,
                                head_dim as i64,
                                kv_heads as i64,
                                rows as i64,
                                row_f16,
                                key_f16,
                                offset * key_f16,
                            ),
                            "a cache view",
                        )?;
                        let write = checked((api.cpy)(ctx, src, view), "the K/V copy")?;
                        (api.set_name)(write, KV_WRITE.as_ptr());
                        writes.push(write);
                    }
                }
            }
            let read_k = attention_view(self, kv_k, geom)?;
            let read_v = attention_view(self, kv_v, geom)?;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mask = self
                .masks
                .iter()
                .find(|(window, _)| *window == self.windows[i])
                .map(|(_, mask)| *mask)
                .context("no mask for this layer's window")?;
            let attn = checked(
                (api.flash_attn_ext)(ctx, q_attn, read_k, read_v, mask, scale, 0.0, 0.0),
                "attention",
            )?;
            // Attention sinks (Flint): add the per-head sink to the softmax denominator.
            // The GGUF ships `blk.N.attn_sinks.weight`; `add_sinks` folds it into `attn`.
            // It returns void (validated against `ggml.h` of b12835), so it is not `checked`.
            if let Some(sinks) = f.sinks {
                ensure!(!sinks.is_null(), "ggml could not load the attention sinks");
                (api.flash_attn_ext_add_sinks)(attn, sinks);
            }
            let cont = checked((api.cont)(ctx, attn), "the attention contiguity")?;
            let flat = checked(
                (api.reshape_2d)(ctx, cont, (head_dim * heads) as i64, rows as i64),
                "the attention reshape",
            )?;
            let flat = match geom.output_gate {
                Some(kind) => {
                    let part = heads_view(q, heads, q_strides, head_dim * 4, "the gate view")?;
                    let part = checked((api.cont)(ctx, part), "the gate contiguity")?;
                    let part = checked(
                        (api.reshape_2d)(ctx, part, (head_dim * heads) as i64, rows as i64),
                        "the gate reshape",
                    )?;
                    let act = self.activation(kind, part)?;
                    checked((api.mul)(ctx, flat, act), "the gated attention")?
                }
                None => flat,
            };
            checked((api.mul_mat)(ctx, f.wo, flat), "the output projection")
        }
    }

    /// The gated delta net of a linear block over the normed hidden states, up to its
    /// output projection, in the order of `qwen35.cpp` (`build_layer_attn_linear`), with the
    /// replay of `delta-net-base.cpp`: the pending positions the cache keeps run first, the
    /// state after them is committed and a call of up to `MAX_MARKS` rows stays pending; a
    /// longer one commits the state after its last row. The writes go to `writes`.
    ///
    /// # Safety
    /// As [`Compiled::build`].
    unsafe fn linear(
        &self,
        geom: Geometry,
        dims: LinearDims,
        normed: GgmlTensor,
        w: &LinearWeights,
        rs: Recurrent,
        writes: &mut Vec<GgmlTensor>,
    ) -> Result<GgmlTensor> {
        let api = &self.gpu.ggml.api;
        let ctx = self.ctx;
        let rows = self.key.rows;
        let (s, kh, vh) = (dims.state, dims.k_heads, dims.v_heads);
        let channels = dims.conv_channels();
        let history = dims.conv_kernel - 1;
        // Whether the rows stay pending, so that the next call can go back inside them.
        let keep = rows <= MAX_MARKS;
        let eps = geom.eps;
        // SAFETY: all the nodes are created in the live context; the shapes follow the
        // model's dimensions and the views stay inside their tensors.
        unsafe {
            let project = |m: GgmlTensor, what: &str| checked((api.mul_mat)(ctx, m, normed), what);
            let qkv = project(w.qkv, "the qkv projection")?;
            let z = project(w.z, "the output gate projection")?;
            let beta = project(w.beta, "the beta projection")?;
            let alpha = project(w.alpha, "the alpha projection")?;

            // [channels, history + rows]: the window after the kept pending inputs, then the
            // new ones.
            let window = checked(
                (api.get_rows)(ctx, rs.conv, self.window_cols),
                "the convolution history",
            )?;
            let cols = checked((api.concat)(ctx, window, qkv, 1), "the convolution window")?;
            // Keeping the rows pending writes window and rows; otherwise the new window.
            let written = if keep { history + rows } else { history };
            let tail = checked(
                (api.view_2d)(
                    ctx,
                    cols,
                    channels as i64,
                    written as i64,
                    channels * 4,
                    (history + rows - written) * channels * 4,
                ),
                "the new window",
            )?;
            let dst = checked(
                (api.view_2d)(
                    ctx,
                    rs.conv,
                    channels as i64,
                    written as i64,
                    channels * 4,
                    0,
                ),
                "the history view",
            )?;
            writes.push(checked((api.cpy)(ctx, tail, dst), "the window write")?);
            let x = checked((api.transpose)(ctx, cols), "the convolution transpose")?;
            let x = checked((api.cont)(ctx, x), "the convolution contiguity")?;
            let x = checked(
                (api.reshape_3d)(ctx, x, (history + rows) as i64, channels as i64, 1),
                "the convolution input",
            )?;
            let conv = checked((api.ssm_conv)(ctx, x, w.conv), "the convolution")?;
            let conv = checked((api.silu)(ctx, conv), "the convolution activation")?;

            // q, k and v side by side in each row of `conv`: [width, heads, rows].
            let part = |heads: usize, offset: usize| {
                checked(
                    (api.view_3d)(
                        ctx,
                        conv,
                        s as i64,
                        heads as i64,
                        rows as i64,
                        s * 4,
                        channels * 4,
                        offset * 4,
                    ),
                    "a q, k or v view",
                )
            };
            // `x / sqrt(|x|^2 + eps)`; the op below divides by `sqrt(s)` and repeats the
            // q and k heads over the v heads by itself.
            let l2_norm = |t: GgmlTensor| -> Result<GgmlTensor> {
                let t = checked((api.rms_norm)(ctx, t, eps / s as f32), "a q or k norm")?;
                checked(
                    (api.scale)(ctx, t, 1.0 / (s as f32).sqrt()),
                    "a q or k scale",
                )
            };
            let q = l2_norm(part(kh, 0)?)?;
            let k = l2_norm(part(kh, s * kh)?)?;
            let v = part(vh, 2 * s * kh)?;

            let per_head = |t: GgmlTensor, what: &str| {
                checked((api.reshape_4d)(ctx, t, 1, vh as i64, rows as i64, 1), what)
            };
            let beta = per_head(beta, "the beta reshape")?;
            let beta = checked((api.sigmoid)(ctx, beta), "beta")?;
            let g = checked((api.add)(ctx, alpha, w.dt_bias), "the alpha bias")?;
            let g = checked((api.softplus)(ctx, g), "the alpha softplus")?;
            // `a` already is negative in the GGUF.
            let g = checked((api.mul)(ctx, g, w.a), "the decay")?;
            let g = per_head(g, "the decay reshape")?;

            // Copies: CUDA stores the new inputs from the kernel that replays the old ones.
            let pend_k = checked((api.cont)(ctx, rs.pend_k), "the pending keys")?;
            let pend_v = checked((api.cont)(ctx, rs.pend_v), "the pending values")?;
            let pend_gb = checked((api.cont)(ctx, rs.pend_gb), "the pending gates")?;
            // The answers of the rows and then a state: after the replay if the rows stay
            // pending, else after them.
            let result = checked(
                (api.gated_delta_net_ext)(
                    ctx, q, k, v, g, beta, rs.state, pend_k, pend_v, pend_gb, self.n_rep, keep,
                ),
                "the gated delta net",
            )?;
            // One-dimension views, so that CUDA writes the state from the kernel itself.
            let floats = s * s * vh;
            let after = checked(
                (api.view_1d)(ctx, result, floats as i64, s * vh * rows * 4),
                "the new state",
            )?;
            let dst = checked(
                (api.view_1d)(ctx, rs.state, floats as i64, 0),
                "the state view",
            )?;
            writes.push(checked((api.cpy)(ctx, after, dst), "the state write")?);
            // The inputs of the rows, in the order CUDA needs to fuse the writes into the
            // delta net: k, v, g, beta, right after the state's.
            if keep {
                // The betas follow the gates of all the pending positions.
                let betas = MAX_MARKS * vh * 4;
                for (src, dst, width, heads, at) in [
                    (k, rs.pend_k, s, kh, 0),
                    (v, rs.pend_v, s, vh, 0),
                    (g, rs.pend_gb, 1, vh, 0),
                    (beta, rs.pend_gb, 1, vh, betas),
                ] {
                    let view = checked(
                        (api.view_3d)(
                            ctx,
                            dst,
                            width as i64,
                            heads as i64,
                            rows as i64,
                            width * 4,
                            width * heads * 4,
                            at,
                        ),
                        "a pending view",
                    )?;
                    writes.push(checked((api.cpy)(ctx, src, view), "a pending write")?);
                }
            }

            let out = checked(
                (api.view_3d)(
                    ctx,
                    result,
                    s as i64,
                    vh as i64,
                    rows as i64,
                    s * 4,
                    s * vh * 4,
                    0,
                ),
                "the answers",
            )?;
            let out = checked((api.rms_norm)(ctx, out, eps), "the output norm")?;
            let out = checked((api.mul)(ctx, out, w.norm), "the output norm weight")?;
            let z = checked(
                (api.reshape_3d)(ctx, z, s as i64, vh as i64, rows as i64),
                "the gate reshape",
            )?;
            let gate = self.activation(geom.linear_gate, z)?;
            let out = checked((api.mul)(ctx, out, gate), "the gated output")?;
            let out = checked(
                (api.reshape_2d)(ctx, out, (s * vh) as i64, rows as i64),
                "the output reshape",
            )?;
            checked((api.mul_mat)(ctx, w.out, out), "the linear output")
        }
    }
}

/// RoPE over `[dim, heads, positions]`, with the model geometry: NeoX, or M-RoPE with a
/// position per axis (`positions` then holds four blocks) in the models that have it.
///
/// # Safety
/// The context and the tensors live as long as the graph that uses them.
unsafe fn rope(graph: &Compiled, a: GgmlTensor, geom: Geometry) -> Result<GgmlTensor> {
    // SAFETY: as the caller promises.
    unsafe {
        let api = &graph.gpu.ggml.api;
        let none = std::ptr::null_mut();
        let rotated = geom.rope_dim as i32;
        let max = geom.max_positions as i32;
        let theta = geom.rope_theta;
        let t = match geom.mrope {
            Some([t, h, w]) => {
                let mut sections = [t as c_int, h as c_int, w as c_int, 0];
                (api.rope_multi)(
                    graph.ctx,
                    a,
                    graph.positions,
                    none,
                    rotated,
                    sections.as_mut_ptr(),
                    sys::ROPE_IMROPE,
                    max,
                    theta,
                    1.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                )
            }
            None => (api.rope_ext)(
                graph.ctx,
                a,
                graph.positions,
                none,
                rotated,
                sys::ROPE_NEOX,
                max,
                theta,
                1.0,
                0.0,
                1.0,
                0.0,
                0.0,
            ),
        };
        checked(t, "RoPE")
    }
}

/// `[dim, window, heads]` view of a K/V cache tensor for `flash_attn_ext`.
///
/// # Safety
/// The view points at the cache tensor, which outlives the graph.
unsafe fn attention_view(graph: &Compiled, t: GgmlTensor, geom: Geometry) -> Result<GgmlTensor> {
    // SAFETY: as the caller promises.
    unsafe {
        checked(
            (graph.gpu.ggml.api.view_4d)(
                graph.ctx,
                t,
                geom.head_dim as i64,
                graph.key.window as i64,
                geom.kv_heads as i64,
                1,
                geom.bytes_per_key(),
                geom.head_dim * 2,
                geom.bytes_per_key(),
                0,
            ),
            "a KV attention view",
        )
    }
}

/// Causal mask in f16: 0 allowed, `-infinity` (0xfc00) forbidden. What is past the last
/// row (not computed, or rewound) is masked too. When `window` is `Some(w)`, a SWA layer
/// also hides keys older than `w` positions before this row's absolute position, so only
/// the last `w` keys (causally) stay visible.
pub(super) fn mask_values(
    n_kv: usize,
    offset: usize,
    rows: usize,
    window: Option<usize>,
) -> Vec<u16> {
    let mut bits = vec![0u16; n_kv * rows];
    for (row, line) in bits.chunks_exact_mut(n_kv).enumerate() {
        let p = offset + row;
        // Everything after the last position this row may see is -inf (f16 0xfc00).
        let from = (p + 1).min(n_kv);
        line[from..].fill(0xfc00);
        // A sliding window also hides keys before `p + 1 - window`.
        if let Some(w) = window {
            // Allowed: k in [p + 1 - w, p] when w <= p + 1, else [0, p].
            let first_allowed = p.saturating_sub(w.saturating_sub(1));
            if first_allowed > 0 {
                line[..first_allowed.min(n_kv)].fill(0xfc00);
            }
        }
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_causal_mask_blocks_only_the_future() {
        assert_eq!(
            mask_values(4, 2, 2, None),
            vec![0, 0, 0, 0xfc00, 0, 0, 0, 0]
        );
    }

    #[test]
    fn the_mask_hides_keys_outside_the_window() {
        // A window of 3 over 8 cached positions: row p sees only keys in [p + 1 - 3, p].
        let m = mask_values(8, 0, 6, Some(3));
        // Row 0 (p=0): sees only k=0 -> [allow, forbid x7].
        assert_eq!(
            &m[..8],
            &[0, 0xfc00, 0xfc00, 0xfc00, 0xfc00, 0xfc00, 0xfc00, 0xfc00]
        );
        // Row 2 (p=2): sees k in [0, 2] -> allow 0,1,2; forbid 3..7.
        assert_eq!(
            &m[16..24],
            &[0, 0, 0, 0xfc00, 0xfc00, 0xfc00, 0xfc00, 0xfc00]
        );
        // Row 5 (p=5): sees k in [3, 5] -> forbid 0,1,2; allow 3,4,5; forbid 6,7.
        assert_eq!(
            &m[40..48],
            &[0xfc00, 0xfc00, 0xfc00, 0, 0, 0, 0xfc00, 0xfc00]
        );
    }

    #[test]
    fn the_window_with_an_offset_still_uses_absolute_positions() {
        // offset 4, window 3: row 0 (p=4) sees k in [2, 4]; keys 0,1 are hidden.
        let m = mask_values(8, 4, 2, Some(3));
        assert_eq!(&m[..8], &[0xfc00, 0xfc00, 0, 0, 0, 0xfc00, 0xfc00, 0xfc00]);
    }

    #[test]
    fn the_window_is_padded_to_256_within_the_capacity() {
        assert_eq!(window(1, 256), 256);
        assert_eq!(window(256, 256), 256);
        assert_eq!(window(257, 1024), 512);
        assert_eq!(window(300, 400), 400);
        assert_eq!(window(8, 8), 8);
    }

    #[test]
    fn a_key_changes_with_the_cache_the_rows_and_the_window() {
        let key = Key {
            cache: 1,
            layers: 0..36,
            rows: 1,
            window: 256,
            write: KvWrite::SetRows,
        };
        assert_eq!(key, key.clone());
        assert_ne!(
            key,
            Key {
                cache: 2,
                ..key.clone()
            }
        );
        assert_ne!(
            key,
            Key {
                rows: 16,
                ..key.clone()
            }
        );
        assert_ne!(
            key,
            Key {
                window: 512,
                ..key.clone()
            }
        );
        assert_ne!(
            key,
            Key {
                layers: 0..18,
                ..key.clone()
            }
        );
        // With `SetRows` the offset is an input, not part of the graph.
        assert_ne!(
            key,
            Key {
                write: KvWrite::ViewCopy { offset: 3 },
                ..key.clone()
            }
        );
    }
}
