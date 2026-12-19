//! The KV cache of one conversation on a stage, kept outside the stage so that
//! one stage can serve several conversations, each with its own cache.
//!
//! Keys and values are kept in f16, half the memory of f32, in buffers that
//! grow when they fill: a call writes only its own positions, never a copy
//! of all the conversation.

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Tensor};

/// Positions in which a layer's buffers are reserved.
pub const GRANULE: usize = 256;

/// Keys and values of one layer: buffers of (batch, kv_heads, capacity,
/// head_dim) in f16, of which the first `len` positions hold the conversation.
/// A latent attention layer has a single buffer, its values inside the keys.
pub(crate) struct LayerKv {
    k: Tensor,
    v: Values,
    len: usize,
    /// Positions the model admits: the buffers do not grow past it.
    limit: usize,
    /// Sliding-window ring: when set, the layer is a ring buffer of fixed
    /// capacity `window + MAX_MARKS` that keeps only the last `window`
    /// positions. `None` is an ordinary cache that grows with the conversation.
    window: Option<usize>,
}

/// Where the values of a layer are.
enum Values {
    /// A buffer of their own, like the keys'.
    Separate(Tensor),
    /// The first `width` of each key row: in latent attention a position keeps
    /// one row, the latent (the values) followed by the RoPE key part.
    KeyPrefix(usize),
}

impl LayerKv {
    /// A layer with `k` and `v` (batch, kv_heads, positions, head_dim), for a
    /// model of `limit` positions.
    pub(crate) fn new(k: &Tensor, v: &Tensor, limit: usize) -> Result<Self> {
        let room = capacity_after(0, k.dim(2)?, limit);
        let values = Values::Separate(buffer(v, room)?);
        let mut layer = Self::empty(k, room, values, limit)?;
        layer.append(k, v)?;
        Ok(layer)
    }

    /// A latent attention layer with `rows` (batch, 1, positions, width): one
    /// row per position, whose first `value_width` are also its values.
    pub(crate) fn new_latent(rows: &Tensor, value_width: usize, limit: usize) -> Result<Self> {
        ensure!(
            value_width <= rows.dim(3)?,
            "values of {value_width} do not fit in rows of {}",
            rows.dim(3)?
        );
        let room = capacity_after(0, rows.dim(2)?, limit);
        let mut layer = Self::empty(rows, room, Values::KeyPrefix(value_width), limit)?;
        layer.append_latent(rows)?;
        Ok(layer)
    }

    /// A sliding-window layer: a ring buffer of fixed capacity `window` plus
    /// [`MAX_MARKS`] of headroom for rollback inside the last call. Writes
    /// wrap around (`pos % cap`), so only the last `window` positions stay;
    /// [`keys_values`](Self::keys_values) returns them in order.
    pub(crate) fn new_ring(k: &Tensor, v: &Tensor, window: usize) -> Result<Self> {
        let cap = window + MAX_MARKS;
        let mut layer = Self {
            k: buffer(k, cap)?,
            v: Values::Separate(buffer(v, cap)?),
            len: 0,
            limit: cap,
            window: Some(window),
        };
        layer.append(k, v)?;
        Ok(layer)
    }

    fn empty(k: &Tensor, room: usize, v: Values, limit: usize) -> Result<Self> {
        Ok(Self {
            k: buffer(k, room)?,
            v,
            len: 0,
            limit,
            window: None,
        })
    }

    /// Writes `k` and `v` after the cached positions, making room if needed:
    /// half as much again, so a long conversation reserves at most half more
    /// than it holds.
    pub(crate) fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<()> {
        ensure!(
            matches!(self.v, Values::Separate(_)),
            "a latent layer takes rows, not keys and values"
        );
        self.write(k, Some(v))
    }

    /// Writes the latent rows `rows` after the cached positions, as `append`
    /// does.
    pub(crate) fn append_latent(&mut self, rows: &Tensor) -> Result<()> {
        ensure!(
            matches!(self.v, Values::KeyPrefix(_)),
            "a layer of keys and values takes both, not latent rows"
        );
        self.write(rows, None)
    }

    /// `v` is `Some` exactly when the values have a buffer of their own.
    fn write(&mut self, k: &Tensor, v: Option<&Tensor>) -> Result<()> {
        if self.window.is_some() {
            return self.write_ring(k, v);
        }
        let needed = self.len + k.dim(2)?;
        if needed > self.capacity() {
            let room = capacity_after(self.capacity(), needed, self.limit);
            grow(&mut self.k, room)?;
            if let Values::Separate(old) = &mut self.v {
                grow(old, room)?;
            }
        }
        self.k
            .slice_set(&k.to_dtype(DType::F16)?.contiguous()?, 2, self.len)?;
        if let (Values::Separate(buf), Some(v)) = (&self.v, v) {
            buf.slice_set(&v.to_dtype(DType::F16)?.contiguous()?, 2, self.len)?;
        }
        self.len = needed;
        Ok(())
    }

    /// Writes a ring-buffer call: position `i` of the conversation lands at
    /// `i % cap`, so a call that crosses the end of the buffer is split. A
    /// call longer than the ring keeps only its last `cap` positions, written
    /// at the slots their absolute positions map to (`(len + drop) % cap`), so
    /// the `pos % cap` invariant and `keys_values` keep holding. The caller
    /// attends over `[old ++ new]` before this, so dropping the leading keys
    /// here loses nothing the rows needed. The buffer is rebuilt in flat-vec
    /// space because candle's strided copy for 4-D `(b, h, n, d)` views mixes
    /// heads when a write wraps.
    fn write_ring(&mut self, k: &Tensor, v: Option<&Tensor>) -> Result<()> {
        let cap = self.capacity();
        let m = k.dim(2)?;
        let offset_before = self.len;
        // A call longer than the ring keeps only its last `cap` positions,
        // written at the slots their absolute positions map to. `len` advances
        // by the full `m`: it is the absolute position count `keys_values` and
        // `key_start` need.
        let (drop, start) = if m > cap {
            (m - cap, (offset_before + (m - cap)) % cap)
        } else {
            (0, offset_before % cap)
        };
        ring_assign(&mut self.k, k, start, cap, drop, m)?;
        if let (Values::Separate(buf), Some(v)) = (&mut self.v, v) {
            ring_assign(buf, v, start, cap, drop, m)?;
        }
        self.len += m;
        Ok(())
    }

    /// The keys and values held, as views of the cache. In a latent layer the
    /// values are the first columns of the key rows. A sliding-window ring
    /// returns only the last `window` positions, gathered in order even when
    /// they wrap around the buffer.
    pub(crate) fn keys_values(&self) -> Result<(Tensor, Tensor)> {
        if let Some(window) = self.window {
            let cap = self.capacity();
            let n = self.len.min(window);
            let start_buf = self.len.saturating_sub(n) % cap;
            let k = ring_gather(&self.k, start_buf, n, cap)?;
            let v = match &self.v {
                Values::Separate(v) => ring_gather(v, start_buf, n, cap)?,
                Values::KeyPrefix(width) => k.narrow(3, 0, *width)?,
            };
            return Ok((k, v));
        }
        let k = self.k.narrow(2, 0, self.len)?;
        let v = match &self.v {
            Values::Separate(v) => v.narrow(2, 0, self.len)?,
            Values::KeyPrefix(width) => k.narrow(3, 0, *width)?,
        };
        Ok((k, v))
    }

    /// The absolute position of the first key returned by `keys_values`, so a
    /// windowed view (the ring) is indexed correctly: `0` for a cache that
    /// keeps the whole conversation, `len - n` for a ring that keeps the last
    /// `n` positions.
    pub(crate) fn key_start(&self) -> usize {
        let Some(window) = self.window else {
            return 0;
        };
        let n = self.len.min(window);
        self.len - n
    }

    /// Forgets the positions at or after `offset`; the reserved room stays.
    /// A sliding-window ring keeps [`MAX_MARKS`] of headroom for rollback
    /// inside the last call; an offset further back than that is refused.
    pub(crate) fn truncate(&mut self, offset: usize) -> Result<()> {
        if self.window.is_some() {
            ensure!(
                offset <= self.len && self.len - offset <= MAX_MARKS,
                "offset {offset} fell out of the sliding window ring"
            );
            self.len = offset;
            return Ok(());
        }
        ensure!(
            offset <= self.len,
            "offset {offset} is beyond the {} cached positions",
            self.len
        );
        self.len = offset;
        Ok(())
    }

    pub(crate) fn capacity(&self) -> usize {
        self.k.dim(2).unwrap_or(0)
    }

    /// Reserved bytes, whether in use or not.
    pub(crate) fn bytes(&self) -> u64 {
        match &self.v {
            Values::Separate(v) => tensor_bytes(&self.k) + tensor_bytes(v),
            Values::KeyPrefix(_) => tensor_bytes(&self.k),
        }
    }
}

/// How many positions of the last call a linear layer keeps marks for: one
/// `delta` copy per position (plus the state before the call), and the
/// convolution inputs. A call longer than this keeps no marks (the layer
/// cannot roll back inside it). The worst case (lookup only, no draft:
/// `LOOKUP_MAX + 1 = 16`) reaches 16 × ~2 MiB × 30 blocks ≈ 960 MiB; the
/// practical window with the MTP draft (`max(k, lookup) + 1` ≤ 9) is ≤ 540 MiB.
pub(crate) const MAX_MARKS: usize = 16;

/// Substring shared by every "offset is beyond the last call" error and by
/// the tests and the conversation's replay-from-zero retry that look for it,
/// so a change of wording cannot silently break the retry.
pub const BEYOND_LAST_CALL: &str = "beyond the last call";

/// The marks a linear layer keeps of its last call so it can roll back to any
/// position of it: `delta` before the call and after each position, the `conv`
/// before the call, and the convolution inputs of the call. None for a call
/// longer than [`MAX_MARKS`] (or no call yet): the layer cannot roll back.
pub(crate) struct Marks {
    /// `delta` before and after the call: `deltas[0]` is the state before it,
    /// `deltas[i]` (for `i` in `1..=l`) is the state after position `i - 1`;
    /// `len == l + 1`.
    pub(crate) deltas: Vec<Tensor>,
    /// `conv` before the call.
    pub(crate) pre_conv: Tensor,
    /// The convolution inputs of the call, `(l, channels)` f32.
    pub(crate) inputs: Tensor,
}

/// The inputs of the PLE convolution a conversation keeps (`qwen4exp`): the
/// `history` rows the next call still reads, plus the rows of the last call (at
/// most [`MAX_MARKS`]) so that call can be undone.
pub(crate) struct ConvTail {
    /// The last inputs, (n, channels) f32, `n >= history`.
    rows: Tensor,
    history: usize,
    /// Positions folded in: the next call must start here.
    pub(crate) len: usize,
}

impl ConvTail {
    /// An empty conversation: the history reads as zeros.
    pub(crate) fn new(history: usize, channels: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            rows: Tensor::zeros((history, channels), DType::F32, device)?,
            history,
            len: 0,
        })
    }

    /// The last `n` rows, `n <= history`.
    pub(crate) fn last(&self, n: usize) -> Result<Tensor> {
        let total = self.rows.dim(0)?;
        Ok(self.rows.narrow(0, total - n, n)?)
    }

    /// Folds in the inputs `(l, channels)` of a call: keeps the last `history`
    /// rows and the last `min(l, MAX_MARKS)` rows of the call.
    pub(crate) fn push(&mut self, inputs: &Tensor) -> Result<()> {
        let l = inputs.dim(0)?;
        let rows = Tensor::cat(&[&self.rows, inputs], 0)?;
        let keep = self.history + l.min(MAX_MARKS);
        self.rows = rows.narrow(0, rows.dim(0)? - keep, keep)?.contiguous()?;
        self.len += l;
        Ok(())
    }

    /// Forgets the last `positions` positions; the history before them must
    /// still be there.
    pub(crate) fn drop_last(&mut self, positions: usize) -> Result<()> {
        let n = self.rows.dim(0)?;
        ensure!(
            positions <= self.len && n >= self.history + positions,
            "dropping {positions} positions of the PLE convolution is {BEYOND_LAST_CALL}"
        );
        self.rows = self.rows.narrow(0, 0, n - positions)?.contiguous()?;
        self.len -= positions;
        Ok(())
    }

    pub(crate) fn bytes(&self) -> u64 {
        (self.rows.elem_count() * self.rows.dtype().size_in_bytes()) as u64
    }
}

/// The fixed state of a linear-attention (gated delta net) or Mamba2 layer: the
/// inputs its convolution still needs and the matrix the recurrence updates. It
/// does not grow with the conversation: a position updates it and is
/// forgotten. The last call's marks let [`Recurrent::truncate`] roll back to
/// any position of it; a call longer than [`MAX_MARKS`] keeps none, and a
/// Mamba2 layer never keeps any.
pub(crate) struct Recurrent {
    /// The last `conv_kernel - 1` convolution inputs, (those, channels) f32.
    pub(crate) conv: Tensor,
    /// The recurrence's state f32: (value heads, state, state) in linear
    /// attention, (heads, head_dim, state) in Mamba2.
    pub(crate) delta: Tensor,
    /// Positions folded into the state: the next call must start here.
    pub(crate) len: usize,
    /// Marks of the last call, kept when it had at most [`MAX_MARKS`]
    /// positions. `None` means the layer cannot roll back.
    pub(crate) marks: Option<Marks>,
    /// The PLE convolution's inputs, in the one block of `qwen4exp` that has it.
    pub(crate) ple: Option<ConvTail>,
}

/// Bytes a tensor occupies.
fn tensor_bytes(t: &Tensor) -> u64 {
    (t.elem_count() * t.dtype().size_in_bytes()) as u64
}

impl Recurrent {
    pub(crate) fn bytes(&self) -> u64 {
        let mut total = tensor_bytes(&self.conv) + tensor_bytes(&self.delta);
        total += self.ple.as_ref().map_or(0, ConvTail::bytes);
        if let Some(marks) = &self.marks {
            total += marks.deltas.iter().map(tensor_bytes).sum::<u64>();
            total += tensor_bytes(&marks.pre_conv);
            total += tensor_bytes(&marks.inputs);
        }
        total
    }

    /// Rolls back to `offset` positions. `offset` must be inside the last
    /// call (between the position it started at and its end): the marks
    /// restore `delta` to what it was just before `offset`, recompute `conv`
    /// from the saved inputs, and are then dropped — the layer has no history
    /// to roll back to again until the next call.
    fn truncate(&mut self, offset: usize) -> Result<()> {
        if offset == self.len {
            // Nothing changes: keep the marks for a later rollback in the same
            // call (taking them would drop the only record of the call).
            return Ok(());
        }
        let Some(marks) = self.marks.as_ref() else {
            bail!(
                "offset {offset} is {BEYOND_LAST_CALL} ({}..={})",
                self.len,
                self.len
            );
        };
        let start = self.len - (marks.deltas.len() - 1);
        ensure!(
            start <= offset && offset <= self.len,
            "offset {offset} is {BEYOND_LAST_CALL} ({start}..={})",
            self.len
        );
        if let Some(ple) = &mut self.ple {
            ple.drop_last(self.len - offset)?;
        }
        let marks = self.marks.take().expect("checked above");
        let i = offset - start;
        self.delta = marks.deltas[i].clone();
        // `conv` at `offset`: the last `kernel - 1` rows of the inputs seen so
        // far — the ones before the call (`pre_conv`) plus the call's first
        // `i` inputs. `pre_conv` already has `kernel - 1` rows.
        let kernel = marks.pre_conv.dim(0)? + 1;
        let seen = marks.inputs.narrow(0, 0, i)?;
        let seq = Tensor::cat(&[&marks.pre_conv, &seen], 0)?;
        self.conv = seq
            .narrow(0, seq.dim(0)? - (kernel - 1), kernel - 1)?
            .contiguous()?;
        self.len = offset;
        Ok(())
    }
}

/// Rows a sparse layer keeps: a buffer of (capacity, width) whose first `len` rows
/// hold the conversation. It grows as `LayerKv` does; a call writes its own rows.
pub(crate) struct Rows {
    buf: Tensor,
    len: usize,
}

impl Rows {
    /// An empty buffer shaped like `rows` (n, width) with room for `capacity` rows.
    pub(crate) fn with_capacity(rows: &Tensor, capacity: usize) -> Result<Self> {
        Ok(Self {
            buf: Tensor::zeros((capacity, rows.dim(1)?), rows.dtype(), rows.device())?,
            len: 0,
        })
    }

    /// Writes `rows` after the held ones; the caller has made room (`reserve`).
    pub(crate) fn append(&mut self, rows: &Tensor) -> Result<()> {
        let end = self.len + rows.dim(0)?;
        ensure!(
            end <= self.capacity(),
            "{end} rows do not fit in a buffer of {}",
            self.capacity()
        );
        self.buf.slice_set(&rows.contiguous()?, 0, self.len)?;
        self.len = end;
        Ok(())
    }

    /// Moves to a buffer of `capacity` rows if the current one is smaller.
    pub(crate) fn reserve(&mut self, capacity: usize) -> Result<()> {
        if capacity > self.capacity() {
            let new = Tensor::zeros(
                (capacity, self.buf.dim(1)?),
                self.buf.dtype(),
                self.buf.device(),
            )?;
            new.slice_set(&self.held()?, 0, 0)?;
            self.buf = new;
        }
        Ok(())
    }

    /// The held rows, (len, width): a view, no copy.
    pub(crate) fn held(&self) -> Result<Tensor> {
        Ok(self.buf.narrow(0, 0, self.len)?)
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn capacity(&self) -> usize {
        self.buf.dim(0).unwrap_or(0)
    }

    /// Bytes reserved, held or not.
    pub(crate) fn bytes(&self) -> u64 {
        tensor_bytes(&self.buf)
    }
}

/// What a sparse-attention block (DSA, `glm5-next`) keeps of a conversation, all
/// f32: a row per position, and a pooled key per complete pool of `kpool`
/// positions, which the indexer scores.
pub(crate) struct DsaState {
    /// (len, kv_lora): the latent of each position.
    pub(crate) latent: Rows,
    /// (len, key) each: the indexer's key and pool-gate logits of each position.
    pub(crate) keys: Rows,
    pub(crate) gates: Rows,
    /// (len / kpool, key): the pooled key of each complete pool. It reserves
    /// `capacity / kpool` rows, so the layer costs exactly
    /// `IndexerDims::bytes_per_position` per reserved position.
    pub(crate) pooled: Rows,
    pub(crate) kpool: usize,
}

impl DsaState {
    /// An empty state with room for `capacity` positions, its rows shaped like
    /// those of one call.
    pub(crate) fn new(
        latent: &Tensor,
        keys: &Tensor,
        gates: &Tensor,
        kpool: usize,
        capacity: usize,
    ) -> Result<Self> {
        Ok(Self {
            latent: Rows::with_capacity(latent, capacity)?,
            keys: Rows::with_capacity(keys, capacity)?,
            gates: Rows::with_capacity(gates, capacity)?,
            pooled: Rows::with_capacity(keys, capacity / kpool)?,
            kpool,
        })
    }

    /// Positions held.
    pub(crate) fn len(&self) -> usize {
        self.latent.len()
    }

    /// Positions reserved.
    pub(crate) fn capacity(&self) -> usize {
        self.latent.capacity()
    }

    /// Makes room for `capacity` positions.
    pub(crate) fn reserve(&mut self, capacity: usize) -> Result<()> {
        self.latent.reserve(capacity)?;
        self.keys.reserve(capacity)?;
        self.gates.reserve(capacity)?;
        self.pooled.reserve(capacity / self.kpool)
    }

    /// Writes the rows of a call after the cached positions.
    pub(crate) fn append(&mut self, latent: &Tensor, keys: &Tensor, gates: &Tensor) -> Result<()> {
        self.latent.append(latent)?;
        self.keys.append(keys)?;
        self.gates.append(gates)?;
        Ok(())
    }

    /// Reserved bytes, whether in use or not.
    pub(crate) fn bytes(&self) -> u64 {
        [&self.latent, &self.keys, &self.gates, &self.pooled]
            .iter()
            .map(|rows| rows.bytes())
            .sum()
    }

    /// Drops the positions at or after `offset`, and the pools they completed or
    /// belonged to; the reserved room stays.
    fn truncate(&mut self, offset: usize) -> Result<()> {
        ensure!(
            offset <= self.len(),
            "offset {offset} is beyond the {} cached positions",
            self.len()
        );
        self.latent.truncate(offset);
        self.keys.truncate(offset);
        self.gates.truncate(offset);
        self.pooled.truncate(offset / self.kpool);
        Ok(())
    }
}

/// What a layer keeps of a conversation: keys and values in an attention
/// layer, a fixed state in a linear one, rows and pooled keys in a sparse one.
pub(crate) enum LayerState {
    Attention(LayerKv),
    Recurrent(Recurrent),
    Sparse(DsaState),
}

impl LayerState {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Attention(kv) => kv.len,
            Self::Recurrent(state) => state.len,
            Self::Sparse(state) => state.len(),
        }
    }

    /// Positions reserved in an attention or sparse layer; a linear layer reserves
    /// none.
    pub(crate) fn capacity(&self) -> usize {
        match self {
            Self::Attention(kv) => kv.capacity(),
            Self::Sparse(state) => state.capacity(),
            Self::Recurrent(_) => 0,
        }
    }

    /// The keys and values of an attention layer, ready to be read.
    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn keys_values(&self) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Attention(kv) => kv.keys_values(),
            Self::Recurrent(_) | Self::Sparse(_) => {
                bail!("only an attention layer has keys and values")
            }
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        match self {
            Self::Attention(kv) => kv.bytes(),
            Self::Recurrent(state) => state.bytes(),
            Self::Sparse(state) => state.bytes(),
        }
    }
}

impl From<LayerKv> for LayerState {
    fn from(kv: LayerKv) -> Self {
        Self::Attention(kv)
    }
}

/// Writes the last `m - drop` positions of `src` into `buf` at slots
/// `(start..start + m - drop) % cap` of a ring buffer of `cap` positions. A
/// write that crosses the end is split into runs that do not wrap, each one a
/// plain `slice_set` like the one of a linear layer: only the positions
/// written are copied, not the whole ring.
fn ring_assign(
    buf: &mut Tensor,
    src: &Tensor,
    start: usize,
    cap: usize,
    drop: usize,
    m: usize,
) -> Result<()> {
    debug_assert_eq!(buf.dim(2)?, cap);
    let src = src.to_dtype(DType::F16)?;
    let write = m - drop;
    let mut done = 0;
    while done < write {
        let slot = (start + done) % cap;
        let run = (write - done).min(cap - slot);
        let part = src.narrow(2, drop + done, run)?.contiguous()?;
        buf.slice_set(&part, 2, slot)?;
        done += run;
    }
    Ok(())
}

/// Reads `n` positions out of a ring buffer of `cap`, starting at `start`: a
/// view when they do not wrap around the end, a copy of the two runs in order
/// when they do.
fn ring_gather(buf: &Tensor, start: usize, n: usize, cap: usize) -> Result<Tensor> {
    if start + n <= cap {
        return Ok(buf.narrow(2, start, n)?);
    }
    let (b, h, _, d) = buf.dims4()?;
    let tail = cap - start;
    let out = Tensor::zeros((b, h, n, d), buf.dtype(), buf.device())?;
    out.slice_set(&buf.narrow(2, start, tail)?.contiguous()?, 2, 0)?;
    out.slice_set(&buf.narrow(2, 0, n - tail)?.contiguous()?, 2, tail)?;
    Ok(out)
}
/// Replaces `old` with a buffer of `room` positions that starts with what
/// `old` held.
fn grow(old: &mut Tensor, room: usize) -> Result<()> {
    let new = buffer(old, room)?;
    // The whole old buffer: a part of it is not contiguous.
    new.slice_set(old, 2, 0)?;
    *old = new;
    Ok(())
}

/// Positions to reserve when `wanted` would do and `needed` must fit:
/// `wanted` rounded up to [`GRANULE`], but not past what the model admits.
fn reserved(wanted: usize, needed: usize, limit: usize) -> usize {
    (wanted.div_ceil(GRANULE).max(1) * GRANULE)
        .min(limit)
        .max(needed)
}

/// Positions a layer's buffers may have reserved when it holds `needed`, with
/// `current` reserved now: `current` if `needed` fits (the buffers do not grow
/// then), otherwise at most `needed` × 1.5 rounded up to GRANULE, not past
/// `limit` nor below `needed`. An upper bound of what `LayerKv` reserves
/// however the positions arrive across calls.
pub fn capacity_bound(current: usize, needed: usize, limit: usize) -> usize {
    if needed <= current {
        return current;
    }
    reserved(needed * 3 / 2, needed, limit)
}

/// Positions a layer's buffers have reserved when it holds `needed`, with
/// `current` reserved now and the positions arriving in a single call: what is
/// reserved if they fit, otherwise `needed` rounded up to [`GRANULE`] for a new
/// layer and half as much again as `current` for one that grows, not past
/// `limit` nor below `needed`. Exactly what `LayerKv` does.
pub fn capacity_after(current: usize, needed: usize, limit: usize) -> usize {
    match current {
        _ if needed <= current => current,
        0 => reserved(needed, needed, limit),
        _ => reserved(current * 3 / 2, needed, limit),
    }
}

/// A buffer shaped like `like` with room for `positions`.
fn buffer(like: &Tensor, positions: usize) -> Result<Tensor> {
    let (batch, heads, _, dim) = like.dims4()?;
    Ok(Tensor::zeros(
        (batch, heads, positions, dim),
        DType::F16,
        like.device(),
    )?)
}

/// One entry per block of the stage it was created for (`Stage::new_cache`).
/// If the trunk is in ggml, the keys and values live in a buffer on the GPU
/// instead of these candle tensors.
pub struct KvCache {
    pub(crate) layers: Vec<Option<LayerState>>,
    /// Layers that read another layer's keys: they never hold state, and the
    /// positions the cache holds are those of the others.
    keyless: Vec<bool>,
    /// Short-convolution history of an Inkling slot: three rows, oldest first.
    /// `None` until that slot runs. Unused by every other architecture.
    pub(crate) conv: Vec<Option<Vec<f32>>>,
    ggml: Option<crate::ggml::trunk::Cache>,
    ggml_spec: Option<crate::ggml::trunk::Spec>,
}

impl KvCache {
    /// An empty cache for a stage of `layers` blocks.
    pub fn new(layers: usize) -> Self {
        Self::with_keyless(vec![false; layers])
    }

    /// An empty cache with one entry per element of `keyless`, which marks the
    /// layers that read another layer's keys and keep none.
    pub(crate) fn with_keyless(keyless: Vec<bool>) -> Self {
        Self {
            layers: keyless.iter().map(|_| None).collect(),
            conv: keyless.iter().map(|_| None).collect(),
            keyless,
            ggml: None,
            ggml_spec: None,
        }
    }

    /// A cache for a ggml trunk: the GPU cache is created on the first call, not
    /// when the cache is built.
    pub(crate) fn for_ggml(layers: usize, spec: crate::ggml::trunk::Spec) -> Self {
        Self {
            layers: (0..layers).map(|_| None).collect(),
            keyless: vec![false; layers],
            conv: (0..layers).map(|_| None).collect(),
            ggml: None,
            ggml_spec: Some(spec),
        }
    }

    /// The cache on the GPU, created on demand so an error can be returned if the
    /// device memory is not enough.
    pub(crate) fn ggml_cache(&mut self) -> Result<&mut crate::ggml::trunk::Cache> {
        if self.ggml.is_none() {
            let spec = self
                .ggml_spec
                .context("this cache does not belong to a ggml trunk")?;
            self.ggml = Some(spec.cache()?);
        }
        Ok(self.ggml.as_mut().expect("just created"))
    }

    /// Cached positions. All the layers a conversation goes through hold the
    /// same ones; a layer it never uses (a client may ask a stage for only some
    /// of its layers) holds none.
    pub fn len(&self) -> usize {
        self.ggml.as_ref().map_or_else(
            || self.layers.iter().map(cached_len).max().unwrap_or(0),
            |c| c.len(),
        )
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Positions reserved now, 0 if empty. The layers a conversation goes
    /// through grow together and reserve the same; one it never used reserves
    /// nothing, so the largest of them is taken.
    pub fn capacity(&self) -> usize {
        self.ggml.as_ref().map_or_else(
            || {
                self.layers
                    .iter()
                    .flatten()
                    .map(LayerState::capacity)
                    .max()
                    .unwrap_or(0)
            },
            |c| c.capacity(),
        )
    }

    /// Bytes of memory the cache takes: its reserved buffers and the fixed
    /// state of its linear layers.
    pub fn bytes(&self) -> u64 {
        self.ggml.as_ref().map_or_else(
            || self.layers.iter().flatten().map(LayerState::bytes).sum(),
            |c| c.bytes(),
        )
    }

    /// Whether each of `layers` (positions in the stage) holds at least
    /// `offset` positions: a call at `offset` can go on from them.
    pub fn reaches(&self, layers: std::ops::Range<usize>, offset: usize) -> bool {
        match &self.ggml {
            Some(cache) => layers.end <= self.layers.len() && offset <= cache.len(),
            None => self.layers.get(layers.clone()).is_some_and(|run| {
                run.iter()
                    .zip(&self.keyless[layers])
                    .all(|(layer, &keyless)| keyless || cached_len(layer) >= offset)
            }),
        }
    }

    /// Drops all the cached positions at or after `offset`.
    pub fn truncate(&mut self, offset: usize) -> Result<()> {
        if let Some(cache) = &mut self.ggml {
            cache.truncate(offset)?;
            return Ok(());
        }
        for (layer, &keyless) in self.layers.iter_mut().zip(&self.keyless) {
            if !keyless {
                truncate_layer(layer, offset)?;
            }
        }
        Ok(())
    }
}

pub(crate) fn cached_len(layer: &Option<LayerState>) -> usize {
    layer.as_ref().map_or(0, LayerState::len)
}

/// Drops a layer's positions at or after `offset`; an offset beyond the cached
/// ones is an error (the positions in between were never seen). At 0 the
/// layer's memory is given back. A linear layer keeps no history, so its
/// offset can only be its current length.
pub(crate) fn truncate_layer(layer: &mut Option<LayerState>, offset: usize) -> Result<()> {
    match layer {
        Some(state) if offset > 0 => match state {
            LayerState::Attention(kv) => kv.truncate(offset),
            LayerState::Recurrent(state) => state.truncate(offset),
            LayerState::Sparse(state) => state.truncate(offset),
        },
        _ => {
            ensure!(
                offset <= cached_len(layer),
                "offset {offset} is beyond the {} cached positions",
                cached_len(layer)
            );
            *layer = None;
            Ok(())
        }
    }
}

/// What an attention layer does with its cache on each call: drops the
/// positions at or after `offset` and adds its own, with `append` on the
/// layer already held or with `new` on a new one. Returns the layer, ready to
/// be read.
pub(crate) fn write_at(
    layer: &mut Option<LayerState>,
    offset: usize,
    append: impl FnOnce(&mut LayerKv) -> Result<()>,
    new: impl FnOnce() -> Result<LayerKv>,
) -> Result<&LayerKv> {
    truncate_layer(layer, offset)?;
    match layer {
        Some(LayerState::Attention(kv)) => {
            append(kv)?;
            Ok(kv)
        }
        Some(_) => bail!("this layer has no keys and values"),
        None => {
            *layer = Some(LayerState::Attention(new()?));
            let Some(LayerState::Attention(kv)) = layer else {
                unreachable!("just created")
            };
            Ok(kv)
        }
    }
}

/// What a recurrent layer does with its cache on each call: rolls it back to
/// `offset` positions, or creates it empty with `fresh`. Returns the state a
/// call at `offset` starts from.
pub(crate) fn recurrent_at(
    layer: &mut Option<LayerState>,
    offset: usize,
    fresh: impl FnOnce() -> Result<Recurrent>,
) -> Result<&mut Recurrent> {
    truncate_layer(layer, offset)?;
    match layer {
        Some(LayerState::Recurrent(state)) => Ok(state),
        Some(_) => bail!("a recurrent layer found another kind of state in its cache"),
        None => {
            let LayerState::Recurrent(state) = layer.insert(LayerState::Recurrent(fresh()?)) else {
                unreachable!("just created")
            };
            Ok(state)
        }
    }
}

/// The causal convolution of `inputs` (l, channels) over the positions, before
/// bias and activation: row `t` takes the `kernel` rows ending at `t`, the
/// first ones from `held_conv`. `filters` is (channels, kernel). Returns the
/// sum of the taps and the new state (the last `kernel - 1` inputs), which the
/// caller keeps only once the whole call has succeeded.
pub(crate) fn causal_conv(
    held_conv: &Tensor,
    inputs: &Tensor,
    filters: &Tensor,
    kernel: usize,
) -> Result<(Tensor, Tensor)> {
    let l = inputs.dim(0)?;
    let seq = Tensor::cat(&[held_conv, inputs], 0)?;
    let mut sum: Option<Tensor> = None;
    for j in 0..kernel {
        let tap = seq
            .narrow(0, j, l)?
            .broadcast_mul(&filters.narrow(1, j, 1)?.t()?)?;
        sum = Some(match sum {
            Some(sum) => (sum + tap)?,
            None => tap,
        });
    }
    let conv = seq.narrow(0, l, kernel - 1)?.contiguous()?;
    Ok((sum.expect("a kernel has taps"), conv))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    /// `n` positions of (batch, kv_heads, n, head_dim) = (1, 2, n, 4), f32,
    /// numbered from `from`.
    fn rows(from: usize, n: usize) -> Tensor {
        let data: Vec<f32> = (0..2 * n * 4)
            .map(|i| (from * 8 + i) as f32 * 0.37)
            .collect();
        Tensor::from_vec(data, (1, 2, n, 4), &Device::Cpu).unwrap()
    }

    /// No model limit.
    const NO_LIMIT: usize = usize::MAX;

    fn values(t: &Tensor) -> Vec<f32> {
        let t = t.to_dtype(DType::F32).unwrap();
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    fn as_f16(t: &Tensor) -> Vec<f32> {
        values(
            &t.to_dtype(DType::F16)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap(),
        )
    }

    #[test]
    fn a_later_append_much_larger_than_the_first_reads_back_exactly() {
        // A scale fixed by the first write would clip the second one: its values
        // are about a thousand times larger. f16 keeps both.
        let small = (rows(0, 2) * 0.001).unwrap();
        let large = rows(1000, 2);
        let mut layer = LayerKv::new(&small, &small, NO_LIMIT).unwrap();
        layer.append(&large, &large).unwrap();
        let want = Tensor::cat(&[small, large], 2).unwrap();
        let (k, v) = layer.keys_values().unwrap();
        assert_eq!(k.dtype(), DType::F16);
        assert_eq!(values(&k), as_f16(&want));
        assert_eq!(values(&v), as_f16(&want));
    }

    #[test]
    fn a_layer_grows_by_half_and_keeps_what_it_held() {
        let first = rows(0, 300);
        let mut layer = LayerKv::new(&first, &first, NO_LIMIT).unwrap();
        assert_eq!(layer.capacity(), 512);
        let mut all = vec![first];
        for p in 300..600 {
            let one = rows(p, 1);
            layer.append(&one, &one).unwrap();
            all.push(one);
        }
        assert_eq!(layer.len, 600);
        assert_eq!(layer.capacity(), 768);
        let want = Tensor::cat(&all, 2).unwrap();
        let (k, v) = layer.keys_values().unwrap();
        assert_eq!(k.dtype(), DType::F16);
        assert_eq!(values(&k), as_f16(&want));
        assert_eq!(values(&v), as_f16(&want));
    }

    #[test]
    fn a_layer_grows_from_a_buffer_partly_full() {
        // 300 positions in a buffer of 512, then 300 more in a single call.
        let mut layer = LayerKv::new(&rows(0, 300), &rows(0, 300), NO_LIMIT).unwrap();
        layer.append(&rows(300, 300), &rows(300, 300)).unwrap();
        assert_eq!(layer.len, 600);
        let want = Tensor::cat(&[rows(0, 300), rows(300, 300)], 2).unwrap();
        assert_eq!(values(&layer.keys_values().unwrap().0), as_f16(&want));
        // Shorter again, then past its room: what was kept stays.
        layer.truncate(250).unwrap();
        layer.append(&rows(900, 700), &rows(900, 700)).unwrap();
        let kept = Tensor::cat(&[rows(0, 300), rows(300, 300)], 2)
            .unwrap()
            .narrow(2, 0, 250)
            .unwrap();
        let want = Tensor::cat(&[kept, rows(900, 700)], 2).unwrap();
        assert_eq!(values(&layer.keys_values().unwrap().0), as_f16(&want));
    }

    #[test]
    fn a_layer_never_reserves_past_the_model() {
        let mut layer = LayerKv::new(&rows(0, 300), &rows(0, 300), 700).unwrap();
        assert_eq!(layer.capacity(), 512);
        layer.append(&rows(300, 300), &rows(300, 300)).unwrap();
        assert_eq!(layer.capacity(), 700);
    }

    #[test]
    fn truncating_then_growing_again_overwrites_the_tail() {
        let mut layer = LayerKv::new(&rows(0, 10), &rows(0, 10), NO_LIMIT).unwrap();
        layer.truncate(6).unwrap();
        layer.append(&rows(100, 3), &rows(100, 3)).unwrap();
        assert_eq!(layer.len, 9);
        let kept = rows(0, 10).narrow(2, 0, 6).unwrap();
        let want = Tensor::cat(&[kept, rows(100, 3)], 2).unwrap();
        assert_eq!(values(&layer.keys_values().unwrap().0), as_f16(&want));
        assert!(layer.truncate(10).is_err());
    }

    #[test]
    fn a_conv_tail_refuses_to_drop_past_its_history() {
        let mut tail = ConvTail::new(3, 2, &Device::Cpu).unwrap();
        let inputs = Tensor::ones((4, 2), DType::F32, &Device::Cpu).unwrap();
        tail.push(&inputs).unwrap();
        assert_eq!(tail.len, 4);
        tail.drop_last(4).unwrap();
        assert_eq!(tail.len, 0);
        // Nothing but the zeros of the start is left: no more to drop.
        let err = tail.drop_last(1).unwrap_err().to_string();
        assert!(err.contains(BEYOND_LAST_CALL), "{err}");
        // A call longer than the marks keeps only the last MAX_MARKS to undo.
        let long = Tensor::ones((MAX_MARKS + 5, 2), DType::F32, &Device::Cpu).unwrap();
        tail.push(&long).unwrap();
        assert!(tail.drop_last(MAX_MARKS).is_ok());
        assert!(
            tail.drop_last(1)
                .unwrap_err()
                .to_string()
                .contains(BEYOND_LAST_CALL)
        );
    }

    #[test]
    fn bytes_count_the_reserved_f16_buffers() {
        let mut cache = KvCache::new(2);
        cache.layers[0] = Some(
            LayerKv::new(&rows(0, 300), &rows(0, 300), NO_LIMIT)
                .unwrap()
                .into(),
        );
        // k and v, 2 kv heads, 512 reserved positions, head_dim 4, 2 bytes each.
        assert_eq!(cache.bytes(), 2 * 2 * 512 * 4 * 2);
        assert_eq!(cache.len(), 300);
    }

    #[test]
    fn a_cache_counts_and_truncates_its_positions() {
        let mut cache = KvCache::new(2);
        assert!(cache.is_empty());
        assert_eq!(cache.bytes(), 0);
        let err = cache.truncate(1).unwrap_err().to_string();
        assert!(err.contains("is beyond the 0 cached positions"), "{err}");

        for layer in &mut cache.layers {
            *layer = Some(
                LayerKv::new(&rows(0, 5), &rows(0, 5), NO_LIMIT)
                    .unwrap()
                    .into(),
            );
        }
        assert_eq!(cache.len(), 5);
        cache.truncate(3).unwrap();
        assert_eq!(cache.len(), 3);
        assert!(cache.truncate(4).is_err());
        cache.truncate(0).unwrap();
        assert!(cache.is_empty());
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn the_bound_holds_however_the_positions_arrive() {
        let limit = 40960;
        let bound = capacity_bound(0, 4329, limit);
        for step in [512, 1, 4329] {
            let mut layer = LayerKv::new(&rows(0, step), &rows(0, step), limit).unwrap();
            let mut held = step;
            while held < 4329 {
                let n = step.min(4329 - held);
                layer.append(&rows(held, n), &rows(held, n)).unwrap();
                held += n;
            }
            assert_eq!(layer.len, 4329);
            assert!(bound >= layer.capacity(), "step {step}");
        }
    }

    #[test]
    fn the_bound_keeps_what_is_reserved_and_the_limit() {
        assert_eq!(capacity_bound(6144, 4000, 40960), 6144);
        assert_eq!(capacity_bound(0, 100, 40960), 256);
        assert_eq!(capacity_bound(0, 50000, 40960), 50000);
        assert_eq!(capacity_bound(0, 700, 700), 700);
        assert_eq!(capacity_bound(512, 600, 700), 700);
    }

    #[test]
    fn the_bound_below_what_is_reserved_is_what_is_reserved() {
        // 2100 held in 2304 reserved, regenerated up to 2200: no new memory.
        assert_eq!(capacity_bound(2304, 2200, 40960), 2304);
        assert_eq!(capacity_bound(2304, 2304, 40960), 2304);
        // Beyond that, growth is bounded to half as much again as needed.
        assert_eq!(capacity_bound(2304, 2305, 40960), 3584);
    }

    #[test]
    fn capacity_after_is_what_a_layer_reserves() {
        let limit = 40960;
        let mut layer = LayerKv::new(&rows(0, 300), &rows(0, 300), limit).unwrap();
        assert_eq!(layer.capacity(), capacity_after(0, 300, limit));
        for n in [100, 112, 1, 400, 2000] {
            let (current, needed) = (layer.capacity(), layer.len + n);
            layer.append(&rows(0, n), &rows(0, n)).unwrap();
            assert_eq!(
                layer.capacity(),
                capacity_after(current, needed, limit),
                "{n}"
            );
            assert!(layer.capacity() <= capacity_bound(current, needed, limit));
        }
    }

    #[test]
    fn a_latent_layer_keeps_one_row_and_reads_its_values_from_it() {
        // Rows with 2 latent values and 2 of position: (1, 1, n, 4).
        let latent = |from, n| rows(from, n).narrow(1, 0, 1).unwrap();
        let mut layer = LayerKv::new_latent(&latent(0, 300), 2, NO_LIMIT).unwrap();
        assert_eq!(layer.capacity(), 512);
        layer.append_latent(&latent(300, 300)).unwrap();
        assert_eq!((layer.len, layer.capacity()), (600, 768));
        // A buffer of 768 rows of 4, in f16.
        assert_eq!(layer.bytes(), 768 * 4 * 2);

        layer.truncate(250).unwrap();
        layer.append_latent(&latent(900, 5)).unwrap();
        let kept = Tensor::cat(&[latent(0, 300), latent(300, 300)], 2)
            .unwrap()
            .narrow(2, 0, 250)
            .unwrap();
        let want = Tensor::cat(&[kept, latent(900, 5)], 2).unwrap();
        let (k, v) = layer.keys_values().unwrap();
        assert_eq!(values(&k), as_f16(&want));
        assert_eq!(v.dims4().unwrap(), (1, 1, 255, 2));
        assert_eq!(values(&v), as_f16(&want.narrow(3, 0, 2).unwrap()));
        // A latent layer takes no separate values, and the other way round neither.
        assert!(layer.append(&latent(0, 1), &latent(0, 1)).is_err());
        let mut plain = LayerKv::new(&rows(0, 1), &rows(0, 1), NO_LIMIT).unwrap();
        assert!(plain.append_latent(&rows(1, 1)).is_err());
    }

    #[test]
    fn a_cache_reports_the_positions_it_reserves() {
        let mut cache = KvCache::new(2);
        assert_eq!(cache.capacity(), 0);
        cache.layers[1] = Some(
            LayerKv::new(&rows(0, 300), &rows(0, 300), NO_LIMIT)
                .unwrap()
                .into(),
        );
        assert_eq!(cache.capacity(), 512);
    }

    #[test]
    fn a_call_can_go_on_only_from_layers_that_hold_its_positions() {
        let layer = || {
            Some(
                LayerKv::new(&rows(0, 5), &rows(0, 5), NO_LIMIT)
                    .unwrap()
                    .into(),
            )
        };
        let mut cache = KvCache::new(3);
        cache.layers[0] = layer();
        cache.layers[1] = layer();
        assert_eq!(cache.len(), 5);
        assert!(cache.reaches(0..2, 5));
        assert!(!cache.reaches(0..2, 6));
        // Layer 2 holds nothing and there is no layer 3.
        assert!(!cache.reaches(1..3, 1));
        assert!(cache.reaches(1..3, 0));
        assert!(!cache.reaches(2..4, 0));
    }

    #[test]
    fn a_ring_keeps_only_the_last_window_positions() {
        let window = 4;
        let mut layer = LayerKv::new_ring(&rows(0, 2), &rows(0, 2), window).unwrap();
        // Fixed capacity: window + MAX_MARKS.
        assert_eq!(layer.capacity(), window + MAX_MARKS);
        layer.append(&rows(2, 4), &rows(2, 4)).unwrap();
        // 6 written, only the last 4 stay.
        assert_eq!(layer.len, 6);
        let (k, v) = layer.keys_values().unwrap();
        let want = rows(2, 4);
        assert_eq!(values(&k), as_f16(&want));
        assert_eq!(values(&v), as_f16(&want));
        // Wrap once more: 10 written, last 4 (positions 6..10) stay.
        layer.append(&rows(6, 4), &rows(6, 4)).unwrap();
        assert_eq!(layer.len, 10);
        let (k, _v) = layer.keys_values().unwrap();
        assert_eq!(values(&k), as_f16(&rows(6, 4)));
    }

    #[test]
    fn a_ring_rolls_back_up_to_max_marks() {
        let window = 4;
        // Fill the ring (cap = window + MAX_MARKS = 20) exactly once.
        let written = rows(0, 20);
        let mut layer = LayerKv::new_ring(&written, &written, window).unwrap();
        assert_eq!(layer.len, 20);
        // Roll back inside the last call (MAX_MARKS positions back).
        let back = MAX_MARKS;
        let at = 20 - back;
        layer.truncate(at).unwrap();
        assert_eq!(layer.len, at);
        // The window reads the last `window` (here `at`) positions written.
        let n = at.min(window);
        let want = written.narrow(2, at - n, n).unwrap();
        let (k, _v) = layer.keys_values().unwrap();
        assert_eq!(values(&k), as_f16(&want));
    }

    #[test]
    fn a_ring_refuses_rollback_past_its_marks() {
        let window = 4;
        let mut layer = LayerKv::new_ring(&rows(0, 20), &rows(0, 20), window).unwrap();
        // MAX_MARKS + 1 back: out of the ring.
        let err = layer.truncate(20 - MAX_MARKS - 1).unwrap_err().to_string();
        assert!(err.contains("fell out of the sliding window ring"), "{err}");
    }

    #[test]
    fn a_ring_takes_prefill_blocks_and_decode() {
        // The Spark case: 700 positions, window 513, prefilled in blocks of 256
        // (256 + 256 + 188) then decoded one at a time, as `GqaAttention` would.
        let window = 513;
        let cap = window + MAX_MARKS;
        let total_positions = 705;
        let src = rows(0, total_positions);
        let mut layer = LayerKv::new_ring(
            &src.narrow(2, 0, 256).unwrap(),
            &src.narrow(2, 0, 256).unwrap(),
            window,
        )
        .unwrap();
        let mut total = 256;
        let blocks = [256, 188];
        for &block in &blocks {
            layer
                .append(
                    &src.narrow(2, total, block).unwrap(),
                    &src.narrow(2, total, block).unwrap(),
                )
                .unwrap();
            total += block;
            assert_eq!(layer.capacity(), cap);
        }
        assert_eq!(total, 700);
        // The window view is the last `window` positions, in order.
        let (k, _v) = layer.keys_values().unwrap();
        let n = 700.min(window);
        assert_eq!(k.dim(2).unwrap(), n);
        assert_eq!(values(&k), as_f16(&src.narrow(2, 700 - n, n).unwrap()));
        assert_eq!(layer.key_start(), 700 - n);
        // Decode a few steps: the view keeps the last `window`.
        for step in 0..5 {
            let p = 700 + step;
            layer
                .append(&src.narrow(2, p, 1).unwrap(), &src.narrow(2, p, 1).unwrap())
                .unwrap();
            let (k, _v) = layer.keys_values().unwrap();
            assert_eq!(
                values(&k),
                as_f16(&src.narrow(2, p + 1 - window, window).unwrap())
            );
            assert_eq!(layer.key_start(), p + 1 - window);
        }
    }

    #[test]
    fn a_ring_keeps_only_the_tail_of_a_call_longer_than_itself() {
        // A single call longer than `cap` (window + MAX_MARKS): the ring keeps
        // only its last `cap` positions, so the leading ones are dropped and
        // the view stays the last `window`.
        let window = 4;
        let cap = window + MAX_MARKS;
        let long = cap + 5;
        let src = rows(0, long);
        let layer = LayerKv::new_ring(&src, &src, window).unwrap();
        assert_eq!(layer.len, long);
        let (k, _v) = layer.keys_values().unwrap();
        assert_eq!(
            values(&k),
            as_f16(&src.narrow(2, long - window, window).unwrap())
        );
    }
}
