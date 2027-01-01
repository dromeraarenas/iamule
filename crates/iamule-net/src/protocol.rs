//! `/iamule/stage/0.6.0`: run a range of transformer layers on a peer.
//!
//! The client sends the hidden states entering a stage and gets back the hidden
//! states leaving it. Every message is length-prefixed little-endian binary:
//!
//! ```text
//! request:  session u64 | visit u8 | offset u32 | until u32
//!           | model_len u16 | model utf-8
//!           | layers_start u32 | layers_end u32 | rows u32 | cols u32 | rows*cols f32
//!           | positions: 0u8 | base u32                        (text)
//!           |            1u8 | rows × (t u32 | h u32 | w u32)  (media)
//!           | scope (see `scope.rs`)
//! response: 0u8 | rows u32 | cols u32 | rows*cols f32 | compute_micros u32   (ok)
//!           1u8 | len u32 | utf-8 message                 (error)
//! ```
//!
//! `model` and `layers` say what the client expects the node to run: a node that
//! serves anything else (its holdings changed since the client last heard) answers
//! an error starting with `CACHE_LOST`, never hidden states of other layers.
//!
//! `visit` tells apart the visits of one chain to one node (0 the first): a chain
//! that runs a node's trunk and, apart, a disk tramo of it detached from the trunk
//! visits it twice, and each visit keeps its own caches there.
//!
//! A request does not say whose question it is: a node charges its quota, and
//! keeps its caches, to the peer whose connection brought the call (a
//! coordinator's calls for several PCs share its quota).
//!
//! `offset` is only how many positions of `session` the stage must already hold
//! in its KV cache. The stage drops anything beyond it before running, which is
//! how a client rolls back tokens a draft model proposed and the target rejected.
//!
//! `positions` say where each row sits for the rotary embedding, which after a
//! picture is no longer its place in the cache. Text is `0u8` and the position of
//! the first row. A node older than this format would ignore them and compute
//! wrong, hence the protocol's name. A request is read to its last byte.
//!
//! `scope` are the PCs the question behind the call may reach: the node asks no
//! other for anything the call needs (experts).
//!
//! A request with `rows == 0` and no values tells the node a turn is over (the client
//! finished it, or cut it), its positions a run from 0: `offset == 0` means nothing
//! of the session is wanted any more and the node forgets it; `offset > 0` means the
//! conversation goes on, and the node only gives back the room reserved for the turn.
//! The node answers it with an empty `Activations`. A node that predates it answers
//! `bad activations: no rows`, which the client ignores.
//!
//! `until` is the position the conversation will reach in this turn (prompt plus
//! requested answer). The client sends it with the first call of a turn to each
//! stage, so the node can refuse a turn it has no room for before computing it;
//! it is 0 in the other calls.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{fmt, io};

use futures::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use libp2p::request_response;
use libp2p::{PeerId, StreamProtocol};

use crate::scope::{Scope, put_scope, read_scope};

pub const STAGE_PROTOCOL: StreamProtocol = StreamProtocol::new("/iamule/stage/0.6.0");

/// Prefix of the stage error that says the session's KV cache is gone (the
/// node restarted, or dropped it after `SESSION_TTL`). A client that sees it
/// knows the stage must be fed the whole session again, unlike any other error.
pub const CACHE_LOST: &str = "cache-lost";

/// Whether a stage error message says the session's cache was lost.
pub fn is_cache_lost(message: &str) -> bool {
    message.starts_with(CACHE_LOST)
}

/// Prefix of the stage error that says the node cannot hold the turn's KV cache
/// in its memory, even after dropping every cache it may drop.
pub const NO_ROOM_MEMORY: &str = "no-room-memory";

/// Prefix of the stage error that says the turn does not fit in the share of
/// the node's memory its PC is allowed.
pub const NO_ROOM_QUOTA: &str = "no-room-quota";

/// Whether a stage error message says the node has no memory for the turn.
pub fn is_no_room_memory(message: &str) -> bool {
    message.starts_with(NO_ROOM_MEMORY)
}

/// Whether a stage error message says the turn exceeds the PC's quota.
pub fn is_no_room_quota(message: &str) -> bool {
    message.starts_with(NO_ROOM_QUOTA)
}

/// A stage call that failed, and what came back instead of hidden states:
/// the node's own error (see the prefixes above), or why the call did not
/// reach it.
#[derive(Debug)]
pub struct StageFailed {
    pub peer: PeerId,
    pub said: String,
}

impl fmt::Display for StageFailed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "stage on {} failed: {}", self.peer, self.said)
    }
}

impl std::error::Error for StageFailed {}

/// The error a stage call to `peer` fails with, `said` being what came back.
pub(crate) fn stage_failed(peer: PeerId, said: String) -> anyhow::Error {
    StageFailed { peer, said }.into()
}

/// What came back for the failed stage call behind `err`, if it is one,
/// however the error was wrapped since: the text to try `is_cache_lost` and
/// the other prefixes on.
pub fn node_said(err: &anyhow::Error) -> Option<&str> {
    err.downcast_ref::<StageFailed>()
        .map(|failed| failed.said.as_str())
}

/// Far more than a message carries: a client sends a prefill in chunks of a
/// few hundred positions (`iamule_model::CHUNK`, 512 × 8192 dims × f32 = 16 MiB).
pub const MAX_MESSAGE_BYTES: usize = 40 * 1024 * 1024;
/// A model's name is a file name: anything longer is garbage.
pub const MAX_MODEL_BYTES: usize = 256;

/// A row-major `rows × cols` matrix of hidden states, one row per position.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Activations {
    pub rows: u32,
    pub cols: u32,
    pub data: Vec<f32>,
    /// In a response, how long the stage spent computing it, in microseconds.
    /// Zero when unknown: requests, and answers from nodes that do not say.
    pub compute_micros: u32,
}

/// Rows a grid of positions may have. Our clients send `iamule_model::CHUNK` at
/// most; a longer grid is refused before any memory is set apart for it.
pub const MAX_GRID_ROWS: usize = 4096;

/// Where the rows of a stage call sit for the rotary embedding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StagePositions {
    /// Row `i` at `base + i` on every axis: text.
    Run(u32),
    /// One `[t, h, w]` per row.
    Grid(Vec<[u32; 3]>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct StageRequest {
    /// The PC the node charges and keeps the cache for. Never sent: whoever
    /// receives a call takes it from its connection, and only this node's own
    /// work loop is told it by its coordinator.
    pub asker: PeerId,
    /// The model the client runs, as nodes announce it.
    pub model: String,
    /// The layers the client expects this node to run (never empty).
    pub layers: std::ops::Range<u32>,
    pub session: u64,
    /// Which visit of the chain to this node the call is (0 the first).
    pub visit: u8,
    pub offset: u32,
    /// Position the conversation will reach in this turn (prompt + requested
    /// answer), sent with the first call of a turn to each stage; 0 in the others.
    pub until: u32,
    pub hidden: Activations,
    /// As many as `hidden` has rows, when they are a grid.
    pub positions: StagePositions,
    /// The PCs the question may reach.
    pub scope: Scope,
}

pub type StageResponse = Result<Activations, String>;

#[derive(Debug, Clone, Default)]
pub struct StageCodec(Share);

impl request_response::Codec for StageCodec {
    type Protocol = StreamProtocol;
    type Request = StageRequest;
    type Response = StageResponse;

    async fn read_request<T>(&mut self, _: &StreamProtocol, io: &mut T) -> io::Result<StageRequest>
    where
        T: AsyncRead + Unpin + Send,
    {
        let buf = read_request_frame(&self.0, io, MAX_MESSAGE_BYTES).await?;
        let mut r = Reader(&buf);
        let request = r.stage_request()?;
        whole(&r)?;
        Ok(request)
    }

    async fn read_response<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
    ) -> io::Result<StageResponse>
    where
        T: AsyncRead + Unpin + Send,
    {
        let buf = read_answer_frame(io, MAX_MESSAGE_BYTES).await?;
        Reader(&buf).stage_response()
    }

    async fn write_request<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
        req: StageRequest,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let mut buf = Vec::with_capacity(32 + req.model.len() + req.hidden.data.len() * 4);
        put_stage_request(&mut buf, &req)?;
        write_frame(io, &buf).await
    }

    async fn write_response<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
        res: StageResponse,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let mut buf = Vec::new();
        put_stage_response(&mut buf, &res);
        write_frame(io, &buf).await
    }
}

/// The `asker` of a request just decoded, until its receiver puts the peer that
/// sent it: nobody's identity.
pub(crate) fn no_asker() -> PeerId {
    PeerId::from_bytes(&[0, 0]).expect("an empty identity multihash")
}

/// A stage request as it travels, without the frame around it.
pub(crate) fn put_stage_request(buf: &mut Vec<u8>, req: &StageRequest) -> io::Result<()> {
    buf.extend_from_slice(&req.session.to_le_bytes());
    buf.push(req.visit);
    buf.extend_from_slice(&req.offset.to_le_bytes());
    buf.extend_from_slice(&req.until.to_le_bytes());
    put_model(buf, &req.model)?;
    put_layers(buf, &req.layers)?;
    put_activations(buf, &req.hidden);
    put_positions(buf, &req.positions, req.hidden.rows)?;
    put_scope(buf, &req.scope)
}

/// The positions of the `rows` rows just written, which the grid does not repeat.
fn put_positions(buf: &mut Vec<u8>, positions: &StagePositions, rows: u32) -> io::Result<()> {
    match positions {
        StagePositions::Run(base) => {
            buf.push(0);
            buf.extend_from_slice(&base.to_le_bytes());
        }
        StagePositions::Grid(grid) => {
            if grid.len() != rows as usize {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{} positions for {rows} rows", grid.len()),
                ));
            }
            buf.push(1);
            for x in grid.iter().flatten() {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    Ok(())
}

/// A stage response as it travels, without the frame around it.
pub(crate) fn put_stage_response(buf: &mut Vec<u8>, res: &StageResponse) {
    match res {
        Ok(hidden) => {
            buf.push(0);
            put_activations(buf, hidden);
            buf.extend_from_slice(&hidden.compute_micros.to_le_bytes());
        }
        Err(message) => {
            buf.push(1);
            buf.extend_from_slice(&(message.len() as u32).to_le_bytes());
            buf.extend_from_slice(message.as_bytes());
        }
    }
}

/// A peer's id, as a length and its bytes (the same shape as `model`).
pub(crate) fn put_peer(buf: &mut Vec<u8>, peer: &PeerId) -> io::Result<()> {
    let bytes = peer.to_bytes();
    buf.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
    buf.extend_from_slice(&bytes);
    Ok(())
}

pub(crate) fn put_model(buf: &mut Vec<u8>, model: &str) -> io::Result<()> {
    if model.len() > MAX_MODEL_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("a model name of {} bytes is too long", model.len()),
        ));
    }
    buf.extend_from_slice(&(model.len() as u16).to_le_bytes());
    buf.extend_from_slice(model.as_bytes());
    Ok(())
}

fn put_layers(buf: &mut Vec<u8>, layers: &std::ops::Range<u32>) -> io::Result<()> {
    if layers.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("no layers in {layers:?}"),
        ));
    }
    buf.extend_from_slice(&layers.start.to_le_bytes());
    buf.extend_from_slice(&layers.end.to_le_bytes());
    Ok(())
}

pub(crate) fn put_activations(buf: &mut Vec<u8>, a: &Activations) {
    buf.extend_from_slice(&a.rows.to_le_bytes());
    buf.extend_from_slice(&a.cols.to_le_bytes());
    for x in &a.data {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

/// What a frame takes before it counts against any budget: announcing a length
/// costs no more than this, and a small message never waits for room.
const FREE_BYTES: usize = 64 * 1024;
/// The most a frame is made room for at once.
const FRAME_STEP: usize = 4 * 1024 * 1024;

/// The bytes all the frames arriving at once may take.
#[derive(Debug)]
pub(crate) struct Budget {
    limit: AtomicUsize,
    used: AtomicUsize,
}

impl Budget {
    pub(crate) const fn new(limit: usize) -> Self {
        Self {
            limit: AtomicUsize::new(limit),
            used: AtomicUsize::new(0),
        }
    }

    #[cfg(test)]
    fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }
}

/// The most [`limit_frame_memory`] gives, and what holds before it is called.
const MOST_FRAME_BYTES: usize = 512 << 20;
/// The least: the widest message of any protocol still fits.
const LEAST_FRAME_BYTES: usize = 64 << 20;

/// What others ask of this node.
static REQUESTS: Budget = Budget::new(MOST_FRAME_BYTES);
/// The answers to what this node asked: others' requests leave them their room.
static ANSWERS: Budget = Budget::new(MOST_FRAME_BYTES);

/// Keeps the requests arriving at once, and the answers, each within an eighth
/// of this PC's `ram`.
pub fn limit_frame_memory(ram: u64) {
    let eighth = usize::try_from(ram / 8).unwrap_or(usize::MAX);
    let limit = eighth.clamp(LEAST_FRAME_BYTES, MOST_FRAME_BYTES);
    REQUESTS.limit.store(limit, Ordering::Relaxed);
    ANSWERS.limit.store(limit, Ordering::Relaxed);
}

/// The room the requests arriving on one connection may take, so that a peer
/// that sends slowly cannot fill [`REQUESTS`] by itself (it has few
/// connections). request_response clones its codec once for each connection,
/// then once more for each stream: the first clone starts a share, the rest
/// keep it.
#[derive(Debug, Default)]
pub(crate) struct Share(Option<Arc<Budget>>);

impl Clone for Share {
    fn clone(&self) -> Self {
        Self(Some(self.0.clone().unwrap_or_else(|| {
            let quarter = REQUESTS.limit.load(Ordering::Relaxed) / 4;
            Arc::new(Budget::new(quarter.max(MAX_MESSAGE_BYTES)))
        })))
    }
}

/// What one arriving frame took of a [`Budget`], given back when it has
/// arrived or failed.
struct Taken<'a> {
    budget: &'a Budget,
    bytes: usize,
}

impl<'a> Taken<'a> {
    fn of(budget: &'a Budget) -> Self {
        Self { budget, bytes: 0 }
    }

    /// Takes what a frame of `held` bytes counts and has not taken yet, or
    /// fails at once if there is no room for it.
    fn hold(&mut self, held: usize) -> io::Result<()> {
        let more = held.saturating_sub(FREE_BYTES) - self.bytes;
        if more == 0 {
            return Ok(());
        }
        let limit = self.budget.limit.load(Ordering::Relaxed);
        let within = |used: usize| used.checked_add(more).filter(|&all| all <= limit);
        (self.budget.used)
            .try_update(Ordering::Relaxed, Ordering::Relaxed, within)
            .map_err(|_| invalid("too many large messages are arriving at once".into()))?;
        self.bytes += more;
        Ok(())
    }
}

impl Drop for Taken<'_> {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// A frame a peer sends unasked, outside request_response.
pub(crate) async fn read_frame<T: AsyncRead + Unpin>(
    io: &mut T,
    max: usize,
) -> io::Result<Vec<u8>> {
    read_frame_within(&REQUESTS, None, io, max).await
}

/// A request_response request, within its connection's `share` too.
pub(crate) async fn read_request_frame<T: AsyncRead + Unpin>(
    share: &Share,
    io: &mut T,
    max: usize,
) -> io::Result<Vec<u8>> {
    read_frame_within(&REQUESTS, share.0.as_deref(), io, max).await
}

/// The answer to something this node asked.
pub(crate) async fn read_answer_frame<T: AsyncRead + Unpin>(
    io: &mut T,
    max: usize,
) -> io::Result<Vec<u8>> {
    read_frame_within(&ANSWERS, None, io, max).await
}

async fn read_frame_within<T: AsyncRead + Unpin>(
    budget: &Budget,
    share: Option<&Budget>,
    io: &mut T,
    max: usize,
) -> io::Result<Vec<u8>> {
    let mut len = [0u8; 4];
    io.read_exact(&mut len).await?;
    let len = u32::from_le_bytes(len) as usize;
    if len > max {
        return Err(invalid(format!("message of {len} bytes exceeds the limit")));
    }
    // Room is made for no more than has already arrived, so that taking it
    // costs sending: a frame that only claims a large size costs FREE_BYTES.
    let mut buf = Vec::new();
    let mut taken = Taken::of(budget);
    let mut shared = share.map(Taken::of);
    while buf.len() < len {
        let start = buf.len();
        let more = start.clamp(FREE_BYTES, FRAME_STEP).min(len - start);
        if let Some(shared) = &mut shared {
            shared.hold(start + more)?;
        }
        taken.hold(start + more)?;
        buf.reserve_exact(more);
        buf.resize(start + more, 0);
        io.read_exact(&mut buf[start..]).await?;
    }
    Ok(buf)
}

/// Writes one frame and closes the stream: the whole message.
pub(crate) async fn write_frame<T: AsyncWrite + Unpin>(io: &mut T, buf: &[u8]) -> io::Result<()> {
    send_frame(io, buf).await?;
    io.close().await
}

/// Writes one frame and leaves the stream open for the next.
pub(crate) async fn send_frame<T: AsyncWrite + Unpin>(io: &mut T, buf: &[u8]) -> io::Result<()> {
    io.write_all(&(buf.len() as u32).to_le_bytes()).await?;
    io.write_all(buf).await?;
    io.flush().await
}

/// The most of another node's error message that is kept. Honest ones may list
/// many layers and experts.
const MAX_SAID_BYTES: usize = 1024;

/// Another node's error message, cut and on one line: it goes to the log and to
/// whoever asked.
pub(crate) fn said(bytes: &[u8]) -> String {
    let kept = &bytes[..bytes.len().min(MAX_SAID_BYTES)];
    String::from_utf8_lossy(kept).replace(char::is_control, " ")
}

pub(crate) fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

pub(crate) fn check_size(buf: &[u8], max: usize) -> io::Result<()> {
    if buf.len() > max {
        return Err(invalid(format!(
            "message of {} bytes exceeds the limit",
            buf.len()
        )));
    }
    Ok(())
}

/// A count as `u32`, refused above `max` as [`Reader::count`] would.
pub(crate) fn put_count(buf: &mut Vec<u8>, n: usize, max: usize, what: &str) -> io::Result<()> {
    if n > max {
        return Err(invalid(format!("{n} {what} exceed the limit")));
    }
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    Ok(())
}

/// A text as `len u32 | utf-8`, refused above `max` bytes as [`Reader::text`] would.
pub(crate) fn put_text(buf: &mut Vec<u8>, text: &str, max: usize, what: &str) -> io::Result<()> {
    if text.len() > max {
        return Err(invalid(format!(
            "{what} of {} bytes exceeds the limit",
            text.len()
        )));
    }
    buf.extend_from_slice(&(text.len() as u32).to_le_bytes());
    buf.extend_from_slice(text.as_bytes());
    Ok(())
}

/// A message is read to its last byte: anything left over means it was not
/// what the reader took it for. A stage response cut short included, which
/// alone would pass for one of an older node.
pub(crate) fn whole(r: &Reader) -> io::Result<()> {
    if r.0.is_empty() {
        Ok(())
    } else {
        Err(invalid(format!(
            "{} bytes left over in a message",
            r.0.len()
        )))
    }
}

pub(crate) struct Reader<'a>(pub(crate) &'a [u8]);

impl<'a> Reader<'a> {
    pub(crate) fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.0.len() < n {
            return Err(invalid("truncated message".into()));
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    pub(crate) fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    pub(crate) fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub(crate) fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    /// What [`put_count`] wrote.
    pub(crate) fn count(&mut self, max: usize, what: &str) -> io::Result<usize> {
        let n = self.u32()? as usize;
        if n > max {
            return Err(invalid(format!("{n} {what} exceed the limit")));
        }
        Ok(n)
    }

    /// What [`put_text`] wrote.
    pub(crate) fn text(&mut self, max: usize, what: &str) -> io::Result<String> {
        let len = self.u32()? as usize;
        if len > max {
            return Err(invalid(format!("{what} of {len} bytes exceeds the limit")));
        }
        String::from_utf8(self.take(len)?.to_vec())
            .map_err(|_| invalid(format!("{what} is not UTF-8")))
    }

    pub(crate) fn model(&mut self) -> io::Result<String> {
        let len = self.u16()? as usize;
        if len > MAX_MODEL_BYTES {
            return Err(invalid(format!("a model name of {len} bytes is too long")));
        }
        String::from_utf8(self.take(len)?.to_vec())
            .map_err(|_| invalid("the model name is not UTF-8".into()))
    }

    fn layers(&mut self) -> io::Result<std::ops::Range<u32>> {
        let layers = self.u32()?..self.u32()?;
        if layers.is_empty() {
            return Err(invalid(format!("no layers in {layers:?}")));
        }
        Ok(layers)
    }

    /// What [`put_peer`] wrote.
    pub(crate) fn peer(&mut self) -> io::Result<PeerId> {
        let len = self.u16()? as usize;
        PeerId::from_bytes(self.take(len)?).map_err(|e| invalid(format!("bad peer id: {e}")))
    }

    /// What [`put_stage_request`] wrote.
    pub(crate) fn stage_request(&mut self) -> io::Result<StageRequest> {
        let asker = no_asker();
        let session = self.u64()?;
        let visit = self.u8()?;
        let offset = self.u32()?;
        let until = self.u32()?;
        let model = self.model()?;
        let layers = self.layers()?;
        let hidden = self.activations()?;
        let positions = self.positions(&hidden)?;
        let scope = read_scope(self)?;
        Ok(StageRequest {
            asker,
            model,
            layers,
            session,
            visit,
            offset,
            until,
            hidden,
            positions,
            scope,
        })
    }

    /// What [`put_positions`] wrote.
    fn positions(&mut self, hidden: &Activations) -> io::Result<StagePositions> {
        match self.u8()? {
            0 => Ok(StagePositions::Run(self.u32()?)),
            1 => {
                let rows = hidden.rows as usize;
                // Without activations, rows cost their sender nothing.
                if hidden.cols == 0 || rows > MAX_GRID_ROWS {
                    return Err(invalid(format!(
                        "a grid of {rows} rows of {} values is refused",
                        hidden.cols
                    )));
                }
                let (words, _) = self.take(rows * 12)?.as_chunks::<4>();
                let (rows, _) = words.as_chunks::<3>();
                let grid = rows.iter().map(|row| row.map(u32::from_le_bytes));
                Ok(StagePositions::Grid(grid.collect()))
            }
            tag => Err(invalid(format!("unknown positions tag {tag}"))),
        }
    }

    /// What [`put_stage_response`] wrote. It runs to the end of the buffer:
    /// older nodes leave out `compute_micros`.
    pub(crate) fn stage_response(&mut self) -> io::Result<StageResponse> {
        match self.u8()? {
            0 => {
                let mut hidden = self.activations()?;
                // Older nodes stop here.
                if self.0.len() >= 4 {
                    hidden.compute_micros = self.u32()?;
                }
                Ok(Ok(hidden))
            }
            1 => {
                let len = self.u32()? as usize;
                Ok(Err(said(self.take(len)?)))
            }
            tag => Err(invalid(format!("unknown response tag {tag}"))),
        }
    }

    pub(crate) fn activations(&mut self) -> io::Result<Activations> {
        let rows = self.u32()?;
        let cols = self.u32()?;
        let len = (rows as usize)
            .checked_mul(cols as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("activation shape overflows".into()))?;
        let (floats, _) = self.take(len)?.as_chunks::<4>();
        let data = floats.iter().map(|c| f32::from_le_bytes(*c)).collect();
        Ok(Activations {
            rows,
            cols,
            data,
            compute_micros: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::request_response::Codec;

    #[tokio::test]
    async fn a_stage_frame_past_40_mib_is_refused_by_its_length() {
        let mut wire = futures::io::Cursor::new((41u32 << 20).to_le_bytes().to_vec());
        let err = StageCodec::default()
            .read_request(&STAGE_PROTOCOL, &mut wire)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("exceeds the limit"), "{err}");
    }

    /// A peer that sends all of a frame but its last byte, then nothing.
    struct Stalled {
        left: usize,
        header: Vec<u8>,
    }

    impl AsyncRead for Stalled {
        fn poll_read(
            mut self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
            buf: &mut [u8],
        ) -> std::task::Poll<io::Result<usize>> {
            if !self.header.is_empty() {
                let n = buf.len().min(self.header.len());
                buf[..n].copy_from_slice(&self.header[..n]);
                self.header.drain(..n);
                return std::task::Poll::Ready(Ok(n));
            }
            let n = buf.len().min(self.left - 1);
            if n == 0 {
                return std::task::Poll::Pending;
            }
            self.left -= n;
            std::task::Poll::Ready(Ok(n))
        }
    }

    /// Twenty peers at once, each with the largest frame: what they take stays
    /// within the budget, the rest are refused, and all of it is given back.
    #[tokio::test]
    async fn frames_arriving_at_once_stay_within_their_budget() {
        use futures::stream::{FuturesUnordered, StreamExt};
        let max = MAX_MESSAGE_BYTES;
        let budget = Budget::new(3 * max);
        let mut wires: Vec<Stalled> = (0..20)
            .map(|_| Stalled {
                left: max,
                header: (max as u32).to_le_bytes().to_vec(),
            })
            .collect();
        let mut reading: FuturesUnordered<_> = (wires.iter_mut())
            .map(|wire| read_frame_within(&budget, None, wire, max))
            .collect();
        let mut refused = 0;
        while let std::task::Poll::Ready(Some(done)) = futures::poll!(reading.next()) {
            done.unwrap_err();
            refused += 1;
        }
        assert!(refused >= 17, "{refused} refused");
        assert!(budget.used() <= 3 * max, "{} bytes", budget.used());
        drop(reading);
        assert_eq!(budget.used(), 0);
    }

    /// A frame whose length arrives and nothing else.
    struct Announced(Vec<u8>);

    impl AsyncRead for Announced {
        fn poll_read(
            mut self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
            buf: &mut [u8],
        ) -> std::task::Poll<io::Result<usize>> {
            let n = buf.len().min(self.0.len());
            if n == 0 {
                return std::task::Poll::Pending;
            }
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0.drain(..n);
            std::task::Poll::Ready(Ok(n))
        }
    }

    /// A peer that opens many streams and only says how long each frame is
    /// going to be takes none of the room of the others.
    #[tokio::test]
    async fn streams_that_only_claim_a_large_frame_leave_room_for_others() {
        use futures::stream::{FuturesUnordered, StreamExt};
        let max = MAX_MESSAGE_BYTES;
        let budget = Budget::new(LEAST_FRAME_BYTES);
        let mut wires: Vec<Announced> = (0..192)
            .map(|_| Announced((max as u32).to_le_bytes().to_vec()))
            .collect();
        let mut reading: FuturesUnordered<_> = (wires.iter_mut())
            .map(|wire| read_frame_within(&budget, None, wire, max))
            .collect();
        assert!(
            futures::poll!(reading.next()).is_pending(),
            "one was refused"
        );
        for len in [100, 8 << 20] {
            let mut honest = futures::io::Cursor::new(Vec::new());
            send_frame(&mut honest, &vec![7; len]).await.unwrap();
            honest.set_position(0);
            let got = read_frame_within(&budget, None, &mut honest, max).await;
            assert_eq!(got.unwrap().len(), len);
        }
    }

    /// What a peer sends on one connection, however slowly and on however many
    /// streams, leaves room for the requests of the others.
    #[tokio::test]
    async fn one_connection_cannot_take_all_the_room_of_the_requests() {
        use futures::stream::{FuturesUnordered, StreamExt};
        let max = MAX_MESSAGE_BYTES;
        // As request_response clones it: for the connection, then per stream.
        let codec = StageCodec::default();
        let [connection, other] = [(); 2].map(|_| codec.clone());
        let mut streams: Vec<_> = (0..8)
            .map(|_| {
                let wire = Stalled {
                    left: max,
                    header: (max as u32).to_le_bytes().to_vec(),
                };
                (connection.clone(), wire)
            })
            .collect();
        let protocol = STAGE_PROTOCOL;
        let mut reading: FuturesUnordered<_> = (streams.iter_mut())
            .map(|(codec, wire)| codec.read_request(&protocol, wire))
            .collect();
        let mut refused = 0;
        while let std::task::Poll::Ready(Some(done)) = futures::poll!(reading.next()) {
            done.unwrap_err();
            refused += 1;
        }
        // A quarter of the room holds three of the widest frames.
        assert_eq!(refused, 5);
        let (stream, mut wire) = (other.clone(), frame_of(30 << 20).await);
        let mine = read_request_frame(&stream.0, &mut wire, max).await;
        assert_eq!(mine.unwrap().len(), 30 << 20);
    }

    async fn frame_of(len: usize) -> futures::io::Cursor<Vec<u8>> {
        let mut wire = futures::io::Cursor::new(Vec::new());
        send_frame(&mut wire, &vec![7; len]).await.unwrap();
        wire.set_position(0);
        wire
    }

    #[tokio::test]
    async fn a_frame_that_claims_the_most_and_sends_little_is_cut_short() {
        let max = MAX_MESSAGE_BYTES;
        let frame = [(max as u32).to_le_bytes().as_slice(), &[1, 2, 3]].concat();
        let err = read_frame(&mut futures::io::Cursor::new(frame), max)
            .await
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[tokio::test]
    async fn a_frame_longer_than_a_step_arrives_whole() {
        let body: Vec<u8> = (0..FRAME_STEP + 5).map(|i| i as u8).collect();
        let mut wire = futures::io::Cursor::new(Vec::new());
        send_frame(&mut wire, &body).await.unwrap();
        wire.set_position(0);
        assert!(read_frame(&mut wire, MAX_MESSAGE_BYTES).await.unwrap() == body);
    }

    fn sample_request() -> StageRequest {
        StageRequest {
            asker: no_asker(),
            model: "Qwen3-30B-A3B-Q4_K_M.gguf".into(),
            layers: 12..24,
            session: 7,
            visit: 1,
            offset: 42,
            until: 4329,
            hidden: Activations {
                rows: 2,
                cols: 3,
                data: vec![1.0, -2.5, 0.0, 3.25, f32::MIN_POSITIVE, 1e9],
                compute_micros: 0,
            },
            positions: StagePositions::Run(42),
            scope: Scope::Everyone,
        }
    }

    /// The "turn over" notice (issue #193) carries no rows and must survive the wire.
    #[tokio::test]
    async fn a_stage_request_without_rows_round_trips() {
        let mut notice = sample_request();
        notice.until = 0;
        notice.hidden = Activations::default();
        let mut wire = futures::io::Cursor::new(Vec::new());
        StageCodec::default()
            .write_request(&STAGE_PROTOCOL, &mut wire, notice.clone())
            .await
            .unwrap();
        wire.set_position(0);
        let back = StageCodec::default()
            .read_request(&STAGE_PROTOCOL, &mut wire)
            .await
            .unwrap();
        assert_eq!(back, notice);
    }

    #[tokio::test]
    async fn request_roundtrips() {
        let mut wire = futures::io::Cursor::new(Vec::new());
        StageCodec::default()
            .write_request(&STAGE_PROTOCOL, &mut wire, sample_request())
            .await
            .unwrap();
        wire.set_position(0);
        let back = StageCodec::default()
            .read_request(&STAGE_PROTOCOL, &mut wire)
            .await
            .unwrap();
        assert_eq!(back, sample_request());
    }

    /// GLM-5.3-Flash sends four streams of 4096 between stages: a full chunk of 512
    /// positions fits in a message, and its rows come back as they went.
    #[tokio::test]
    async fn activations_four_streams_wide_fit_and_round_trip() {
        const COLS: usize = 4 * 4096;
        const ROWS: usize = 512;
        const { assert!(ROWS * COLS * 4 + 4096 <= MAX_MESSAGE_BYTES) };
        let mut request = sample_request();
        request.hidden = Activations {
            rows: ROWS as u32,
            cols: COLS as u32,
            data: (0..ROWS * COLS).map(|i| i as f32 * 0.25 - 7.0).collect(),
            compute_micros: 0,
        };
        let mut wire = futures::io::Cursor::new(Vec::new());
        StageCodec::default()
            .write_request(&STAGE_PROTOCOL, &mut wire, request.clone())
            .await
            .unwrap();
        wire.set_position(0);
        let back = StageCodec::default()
            .read_request(&STAGE_PROTOCOL, &mut wire)
            .await
            .unwrap();
        assert!(back == request, "the wide rows changed on the way");
    }

    #[tokio::test]
    async fn media_positions_round_trip() {
        let grid = StagePositions::Grid(vec![[10, 10, 10], [10, 10, 11]]);
        for (offset, positions) in [(42, grid), (290, StagePositions::Run(30))] {
            let request = StageRequest {
                offset,
                positions,
                ..sample_request()
            };
            let wire = encode(request.clone()).await.unwrap();
            assert_eq!(decode(&wire).await.unwrap(), request);
        }
    }

    #[tokio::test]
    async fn a_grid_of_other_rows_is_never_sent() {
        let request = StageRequest {
            positions: StagePositions::Grid(vec![[0; 3]; 3]),
            ..sample_request()
        };
        let err = encode(request).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    /// A grid is the only part of a request that takes memory apart from its
    /// activations: it must come with them, and within a cap of its own.
    #[tokio::test]
    async fn a_grid_without_activations_or_too_long_is_refused() {
        let grid = |rows: usize, cols: u32| StageRequest {
            hidden: Activations {
                rows: rows as u32,
                cols,
                data: vec![0.0; rows * cols as usize],
                compute_micros: 0,
            },
            positions: StagePositions::Grid(vec![[0; 3]; rows]),
            ..sample_request()
        };
        let longest = encode(grid(MAX_GRID_ROWS, 1)).await.unwrap();
        assert!(decode(&longest).await.is_ok());
        for bad in [grid(2, 0), grid(MAX_GRID_ROWS + 1, 1)] {
            let wire = encode(bad).await.unwrap();
            let err = decode(&wire).await.unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[tokio::test]
    async fn a_request_with_bytes_left_over_or_an_unknown_tag_is_refused() {
        let good = encode(sample_request()).await.unwrap();
        let mut longer = good.clone();
        longer.push(0);
        // `Run`'s tag and base, then the scope's tag, end it.
        let mut unknown = good.clone();
        unknown[good.len() - 6] = 7;
        for bad in [longer, unknown] {
            let err = decode(&bad).await.unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[tokio::test]
    async fn a_request_of_the_old_protocol_is_refused() {
        // Stage 0.4.0 ended at the activations, 0.5.0 at the positions.
        let new = raw(b"m", (0, 1));
        assert!(decode(&new).await.is_ok());
        for cut in [6, 1] {
            let err = decode(&new[..new.len() - cut]).await.unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[tokio::test]
    async fn responses_roundtrip() {
        for res in [
            Ok(sample_request().hidden),
            Err("layer 3 exploded".to_string()),
        ] {
            let mut wire = futures::io::Cursor::new(Vec::new());
            StageCodec::default()
                .write_response(&STAGE_PROTOCOL, &mut wire, res.clone())
                .await
                .unwrap();
            wire.set_position(0);
            let back = StageCodec::default()
                .read_response(&STAGE_PROTOCOL, &mut wire)
                .await
                .unwrap();
            assert_eq!(back, res);
        }
    }

    #[test]
    fn cache_lost_is_recognized_by_its_prefix() {
        assert!(is_cache_lost(&format!(
            "{CACHE_LOST}: session 7 has no cache"
        )));
        assert!(!is_cache_lost("layer 3 exploded"));
        assert_eq!(STAGE_PROTOCOL.as_ref(), "/iamule/stage/0.6.0");
    }

    #[test]
    fn no_room_errors_are_recognized_by_their_prefix() {
        let memory = format!("{NO_ROOM_MEMORY}: this node has no memory for 4329 positions");
        let quota = format!("{NO_ROOM_QUOTA}: the PC's share holds no more");
        assert!(is_no_room_memory(&memory) && !is_no_room_quota(&memory));
        assert!(is_no_room_quota(&quota) && !is_no_room_memory(&quota));
        assert!(!is_no_room_memory("layer 3 exploded") && !is_no_room_quota("layer 3 exploded"));
        assert!(!is_cache_lost(&memory) && !is_cache_lost(&quota));
    }

    #[test]
    fn node_said_reads_back_what_a_failed_stage_call_brought() {
        // The error `NodeHandle::forward` fails with, whether the node answered
        // directly or through a gateway: both reach it as the same text.
        let peer = PeerId::random();
        let said = format!("{NO_ROOM_MEMORY}: this node has no memory for 4329 positions");
        let err = stage_failed(peer, said.clone());
        assert_eq!(err.to_string(), format!("stage on {peer} failed: {said}"));
        assert_eq!(node_said(&err), Some(said.as_str()));
        // However the client wraps it.
        let wrapped = err
            .context("the chain of nodes broke")
            .context("after: it broke");
        assert_eq!(node_said(&wrapped), Some(said.as_str()));
        assert_eq!(node_said(&anyhow::anyhow!("node stopped")), None);
    }

    #[tokio::test]
    async fn a_request_cut_right_after_offset_is_a_read_error() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.push(0); // visit
        buf.extend_from_slice(&0u32.to_le_bytes());
        let err = decode(&buf).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[tokio::test]
    async fn a_stage_request_names_no_asker() {
        let secret = PeerId::random();
        let named = StageRequest {
            asker: secret,
            ..sample_request()
        };
        let sent = encode(named).await.unwrap();
        let id = secret.to_bytes();
        assert!(!sent.windows(id.len()).any(|w| w == id));
        assert_eq!(sent, encode(sample_request()).await.unwrap());
        assert_eq!(decode(&sent).await.unwrap().asker, no_asker());
    }

    async fn decode(buf: &[u8]) -> io::Result<StageRequest> {
        let mut wire = futures::io::Cursor::new(Vec::new());
        write_frame(&mut wire, buf).await.unwrap();
        wire.set_position(0);
        StageCodec::default()
            .read_request(&STAGE_PROTOCOL, &mut wire)
            .await
    }

    async fn encode(req: StageRequest) -> io::Result<Vec<u8>> {
        let mut wire = futures::io::Cursor::new(Vec::new());
        StageCodec::default()
            .write_request(&STAGE_PROTOCOL, &mut wire, req)
            .await?;
        Ok(wire.into_inner()[4..].to_vec())
    }

    /// A request with this model name (raw bytes) and layers, and no rows.
    fn raw(model: &[u8], layers: (u32, u32)) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.push(0); // visit
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(model.len() as u16).to_le_bytes());
        buf.extend_from_slice(model);
        buf.extend_from_slice(&layers.0.to_le_bytes());
        buf.extend_from_slice(&layers.1.to_le_bytes());
        buf.extend_from_slice(&[0u8; 8]);
        buf.push(0); // positions: a run
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.push(0); // scope: everyone
        buf
    }

    #[tokio::test]
    async fn requests_say_which_model_and_layers_they_expect() {
        let back = decode(&raw(b"m.gguf", (3, 9))).await.unwrap();
        assert_eq!((back.model.as_str(), back.layers), ("m.gguf", 3..9));
        // No layers, layers backwards, a name that is not text or is too long.
        for bad in [
            raw(b"m.gguf", (4, 4)),
            raw(b"m.gguf", (9, 3)),
            raw(&[0xff, 0xfe], (0, 1)),
            raw(&[b'a'; MAX_MODEL_BYTES + 1], (0, 1)),
        ] {
            let err = decode(&bad).await.unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
        // Nor is such a request ever sent.
        for (model, layers) in [("m".repeat(MAX_MODEL_BYTES + 1), 0..1), ("m".into(), 5..5)] {
            let req = StageRequest {
                model,
                layers,
                ..sample_request()
            };
            assert_eq!(
                encode(req).await.unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
        assert!(encode(sample_request()).await.is_ok());
    }

    #[tokio::test]
    async fn rejects_truncated_activations() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.push(0); // visit
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(b"m");
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 8]);
        let mut wire = futures::io::Cursor::new(Vec::new());
        write_frame(&mut wire, &buf).await.unwrap();
        wire.set_position(0);
        let err = StageCodec::default()
            .read_request(&STAGE_PROTOCOL, &mut wire)
            .await
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    /// A refusal as a hostile node would write it: forged log lines and a flood.
    fn long_refusal() -> Vec<u8> {
        let said = format!("{NO_ROOM_MEMORY}: \r\n\x1b[2J{}", "x".repeat(2 << 20));
        let mut body = vec![1u8];
        body.extend_from_slice(&(said.len() as u32).to_le_bytes());
        body.extend_from_slice(said.as_bytes());
        body
    }

    #[test]
    fn what_a_node_says_is_cut_and_kept_on_one_line() {
        let said = Reader(&long_refusal())
            .stage_response()
            .unwrap()
            .unwrap_err();
        assert!(said.len() <= 1100, "{}", said.len());
        assert!(!said.chars().any(char::is_control), "{said:?}");
        assert!(is_no_room_memory(&said));
    }
}
