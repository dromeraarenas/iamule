//! The compiled graph of the ggml trunk: the blocks of a layer range, built once and reused.
//!
//! A graph depends on the cache it reads, the layers, the number of rows and the window of
//! K/V positions the attention reads, never on the position it starts at: the position, the
//! rows' K/V slots and the causal mask are inputs written before each run, as llama.cpp does
//! (`process_ubatch`). K and V are written with `ggml_set_rows` (the slots are an input), and
//! the attention reads a window padded to 256 positions so its shape rarely changes. A
//! backend that lacks `set_rows` writes through views at the offset instead, and then the
//! offset is part of the key.

use std::ffi::CStr;
use std::ops::Range;
use std::sync::Arc;

use anyhow::{Result, ensure};

use super::Gpu;
use super::sys::{self, Context as GgmlContext, Graph, Tensor as GgmlTensor};
use super::trunk::{CacheLayer, EXTRA, Geometry, LayerWeights, NODES_PER_LAYER};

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
    /// One mask per layer in `key.layers`: a SWA layer hides keys outside its window,
    /// a full-attention layer keeps the plain causal mask.
    masks: Vec<GgmlTensor>,
    /// The window each layer's mask applies, in absolute positions: `None` for full.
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
            self.positions = input(
                (api.new_tensor_1d)(ctx, sys::TYPE_I32, rows as i64),
                "the positions input",
            )?;
            // One mask input per layer: a SWA layer hides keys outside its window, a
            // full-attention layer keeps the plain causal mask. All share the same padded
            // width (the K/V view reads the whole cache); the mask does the hiding.
            self.masks = Vec::with_capacity(weights.len());
            for _ in weights.iter() {
                self.masks.push(input(
                    (api.new_tensor_4d)(ctx, sys::TYPE_F16, window as i64, rows as i64, 1, 1),
                    "the mask input",
                )?);
            }
            if self.key.write == KvWrite::SetRows {
                self.slots = Some(input(
                    (api.new_tensor_1d)(ctx, sys::TYPE_I64, rows as i64),
                    "the K/V slots input",
                )?);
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

    /// Writes the inputs of a run starting at `offset`: the hidden states, the positions, the
    /// causal mask and, with `set_rows`, the K/V slots. The graph must be allocated.
    ///
    /// # Safety
    /// The caller holds `Gpu::lock()`; `hidden` has `rows * hidden` values.
    pub(super) unsafe fn set_inputs(&self, hidden: &[f32], offset: usize) {
        let api = &self.gpu.ggml.api;
        let rows = self.key.rows;
        let positions: Vec<i32> = (offset..offset + rows).map(|p| p as i32).collect();
        // SAFETY: each tensor has the number of elements of its vector (see `fill`).
        unsafe {
            (api.tensor_set)(self.hidden, hidden.as_ptr().cast(), 0, hidden.len() * 4);
            (api.tensor_set)(
                self.positions,
                positions.as_ptr().cast(),
                0,
                positions.len() * 4,
            );
            for i in 0..self.masks.len() {
                let window = self.windows.get(i).copied().flatten();
                let mask = mask_values(self.key.window, offset, rows, window);
                (api.tensor_set)(self.masks[i], mask.as_ptr().cast(), 0, mask.len() * 2);
            }
            if let Some(slots) = self.slots {
                let slots_data: Vec<i64> = (offset..offset + rows).map(|p| p as i64).collect();
                (api.tensor_set)(slots, slots_data.as_ptr().cast(), 0, slots_data.len() * 8);
            }
        }
    }

    /// A block: norm, GQA attention with RoPE, residual, SwiGLU MLP and residual. `i` is the
    /// index of this layer in `key.layers`, so it picks its own mask (SWA or full) and its
    /// sinks; a NoPE layer skips RoPE.
    ///
    /// # Safety
    /// As [`Compiled::build`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn block(
        &self,
        geom: Geometry,
        input: GgmlTensor,
        w: &LayerWeights,
        kv: &CacheLayer,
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
            let norm = checked((api.rms_norm)(ctx, input, eps), "the attention norm")?;
            let normed = checked(
                (api.mul)(ctx, norm, w.attn_norm),
                "the attention norm weight",
            )?;
            let q = checked((api.mul_mat)(ctx, w.wq, normed), "the query projection")?;
            let k = checked((api.mul_mat)(ctx, w.wk, normed), "the key projection")?;
            let v = checked((api.mul_mat)(ctx, w.wv, normed), "the value projection")?;
            let row = head_dim * 4;
            let head = head_dim * heads * 4;
            let kv_head = kv_dim * 4;
            // A f32 projection seen as [dim, heads, rows]; RoPE reads `positions` in dimension 2.
            let heads_view = |t: GgmlTensor, n_heads: usize, stride: usize, what: &str| {
                checked(
                    (api.view_3d)(
                        ctx,
                        t,
                        head_dim as i64,
                        n_heads as i64,
                        rows as i64,
                        row,
                        stride,
                        0,
                    ),
                    what,
                )
            };
            let q_view = heads_view(q, heads, head, "the query view")?;
            let k_view = heads_view(k, kv_heads, kv_head, "the key view")?;
            let q_n = checked((api.rms_norm)(ctx, q_view, eps), "the query norm")?;
            let q_norm = checked((api.mul)(ctx, q_n, w.q_norm), "the query norm weight")?;
            let k_n = checked((api.rms_norm)(ctx, k_view, eps), "the key norm")?;
            let k_norm = checked((api.mul)(ctx, k_n, w.k_norm), "the key norm weight")?;
            // A NoPE layer applies no rotary embedding: the normed projections go straight in.
            let (q_rope, k_rope) = if w.rope {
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
                    for (src, dst) in [(k_src, kv.k), (v, kv.v)] {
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
                    let v_view = heads_view(v, kv_heads, kv_head, "the value view")?;
                    let k_f16 = checked((api.cast)(ctx, k_rope, sys::TYPE_F16), "the key cast")?;
                    let v_f16 = checked((api.cast)(ctx, v_view, sys::TYPE_F16), "the value cast")?;
                    let row_f16 = head_dim * 2;
                    let key_f16 = geom.bytes_per_key();
                    for (src, dst) in [(k_f16, kv.k), (v_f16, kv.v)] {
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
            let read_k = attention_view(self, kv.k, geom)?;
            let read_v = attention_view(self, kv.v, geom)?;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mask = self.masks[i];
            let attn = checked(
                (api.flash_attn_ext)(ctx, q_attn, read_k, read_v, mask, scale, 0.0, 0.0),
                "attention",
            )?;
            // Attention sinks (Flint): add the per-head sink to the softmax denominator.
            // The GGUF ships `blk.N.attn_sinks.weight`; `add_sinks` folds it into `attn`.
            // It returns void (validated against `ggml.h` of b12835), so it is not `checked`.
            if let Some(sinks) = w.sinks {
                ensure!(!sinks.is_null(), "ggml could not load the attention sinks");
                (api.flash_attn_ext_add_sinks)(attn, sinks);
            }
            let cont = checked((api.cont)(ctx, attn), "the attention contiguity")?;
            let flat = checked(
                (api.reshape_2d)(ctx, cont, (head_dim * heads) as i64, rows as i64),
                "the attention reshape",
            )?;
            let wo = checked((api.mul_mat)(ctx, w.wo, flat), "the output projection")?;
            let residual = checked((api.add)(ctx, input, wo), "the attention residual")?;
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
}

/// Neox RoPE over `[dim, heads, positions]`, with the model geometry.
///
/// # Safety
/// The context and the tensors live as long as the graph that uses them.
unsafe fn rope(graph: &Compiled, a: GgmlTensor, geom: Geometry) -> Result<GgmlTensor> {
    // SAFETY: as the caller promises.
    unsafe {
        checked(
            (graph.gpu.ggml.api.rope_ext)(
                graph.ctx,
                a,
                graph.positions,
                std::ptr::null_mut(),
                geom.head_dim as i32,
                sys::ROPE_NEOX,
                geom.max_positions as i32,
                geom.rope_theta,
                1.0,
                0.0,
                1.0,
                0.0,
                0.0,
            ),
            "RoPE",
        )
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
