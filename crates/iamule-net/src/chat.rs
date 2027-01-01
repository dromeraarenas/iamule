//! `/iamule/chat/0.3.0`: ask a node to answer a conversation.
//!
//! A client opens one stream per question and sends the request; the node,
//! its coordinator, sends the answer back over the same stream as it is
//! written, one frame per chunk, and ends with the usage or an error. Every
//! frame is length-prefixed little-endian binary, like the other protocols;
//! strings are `len u32 | utf-8`:
//!
//! ```text
//! request: model | n u32 | n × ( role | content | reasoning_content | images ) |
//!          max_tokens ( 0u8 | 1u8 u32 ) |
//!          n u32 | n × stop | conversation ( 0u8 | 1u8 u64 ) |
//!          scope (see `scope.rs`) | to ( 0u8 | 1u8 len u16 | peer id bytes )
//! images:  n u32 | n × ( len u32 | the bytes of a PNG, JPEG or WebP )
//! chunk:   0u8 | utf-8 text to the end of the frame                          (text)
//!          1u8 | prompt u32 | completion u32 | cached u32 | finish u8          (done)
//!          2u8 | kind u8 | utf-8 message to the end of the frame               (error)
//!          3u8 | utf-8 note to the end of the frame                            (waiting)
//! ```
//!
//! Rule: the client never closes its side of the stream while it waits. The
//! node takes the end of the client's side as the client giving up, and stops
//! answering: over yamux a dropped stream may look just like a closed one.
//! [`ChatReply`] keeps its side open until it is dropped.
//!
//! A question naming another node in `to` is carried there by the node that
//! takes it, and the answer back: only for a program on its own PC, one hop
//! (it goes on without `to`), to a node its scope allows.

use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::{Result, anyhow};
use futures::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, StreamExt};
use libp2p::swarm::Stream;
use libp2p::{PeerId, StreamProtocol};
use tokio::sync::mpsc;
use tokio::time::timeout;

use crate::protocol::{
    MAX_MODEL_BYTES, Reader, check_size, invalid, put_count, put_peer, put_text, read_answer_frame,
    read_frame, send_frame, whole,
};
use crate::scope::{Scope, put_scope, read_scope};
use crate::{Command, NetEvent, OwnClients, open_chat};

/// See the module docs: the client keeps its side open while it waits.
pub const CHAT_PROTOCOL: StreamProtocol = StreamProtocol::new("/iamule/chat/0.3.0");

/// A long conversation is a few MB of text at most, and its images 12 MiB more.
const MAX_REQUEST_BYTES: usize = 16 * 1024 * 1024;
/// A chunk is a few tokens of text, or an error message.
const MAX_CHUNK_BYTES: usize = 1024 * 1024;
const MAX_ROLE_BYTES: usize = 64;
const MAX_MESSAGES: usize = 16 * 1024;
const MAX_STOPS: usize = 64;
const MAX_STOP_BYTES: usize = 1024;
/// Images in one request, those of its history included.
pub const MAX_IMAGES: usize = 8;
/// The bytes of one image as sent (compressed): a phone photo.
pub const MAX_IMAGE_BYTES: usize = 8 << 20;
/// The bytes of all the images of a request; leaves 4 MiB to the text.
pub const MAX_IMAGES_BYTES: usize = 12 << 20;
/// Where a message's text has a picture: a Unicode noncharacter.
pub const IMAGE_MARK: char = '\u{FDD0}';
/// How long the node waits for the request once the stream opens.
/// Its images take a while: 12 MiB in two minutes is under 1 Mbit/s.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
/// Questions whose request is still on its way: more streams are refused,
/// so peers cannot tie up the node's memory with requests they never finish.
const MAX_ARRIVING: usize = 16;
/// The same from one peer, so that one cannot take every place.
const MAX_ARRIVING_PER_PEER: usize = 4;
/// How long a refused client gets to send its request and take its refusal: as
/// long as one that is served, or a slow one with pictures would see the node
/// fail instead of refusing.
const REFUSE_TIMEOUT: Duration = REQUEST_TIMEOUT;
/// The longest the client waits between two chunks. Generous: a question may
/// wait its turn behind others, then prefill a long prompt on a CPU. The
/// node waits on its consumer for the next chunk with no limit.
#[cfg(not(test))]
const IDLE_TIMEOUT: Duration = Duration::from_secs(600);
#[cfg(test)]
const IDLE_TIMEOUT: Duration = Duration::from_millis(200);
/// The longest the client waits between two chunks once the text began: past
/// its turn and its prompt, a coordinator that says nothing this long is gone.
const SPOKEN_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
/// The longest the client waits for the first text, however many notes (`Waiting`)
/// keep it company: more than the waits a coordinator makes (turns, the nodes
/// covering the model, its stages).
#[cfg(not(test))]
const MAX_BEFORE_TEXT: Duration = Duration::from_secs(3600);
#[cfg(test)]
const MAX_BEFORE_TEXT: Duration = Duration::from_secs(1);
/// The longest a chunk may take to reach a client that is not reading.
const WRITE_TIMEOUT: Duration = Duration::from_secs(600);
/// Chunks the coordinator may write ahead of the client reading them.
const REPLY_BUFFER: usize = 64;

/// One turn of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// `system`, `user` or `assistant`.
    pub role: String,
    pub content: String,
    /// Optional hidden reasoning kept for models that expose it.
    pub reasoning_content: Option<String>,
    /// The pictures of the message as they were sent (PNG, JPEG or WebP), one
    /// for each [`IMAGE_MARK`] of its `content`, in order.
    pub images: Vec<Arc<[u8]>>,
}

/// A question for a coordinator: the conversation so far, to be answered by `model`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    /// The most tokens to answer with; `None`: the coordinator decides.
    pub max_tokens: Option<u32>,
    /// Texts that end the answer.
    pub stop: Vec<String>,
    /// Chosen by the client and the same on every turn of one conversation,
    /// so the coordinator can reuse what it computed for the earlier turns.
    pub conversation: Option<u64>,
    /// The PCs the question may reach, the coordinator's work for it included.
    pub scope: Scope,
    /// The node that is to answer, if not the one asked: see the module docs.
    pub to: Option<PeerId>,
}

/// A piece of the answer. `Done` or `Error` is the last one. `Waiting` says
/// why the answer has not begun; it may come any number of times before the
/// first `Text`, and each one keeps the client's wait alive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatChunk {
    Text(String),
    /// Why the coordinator is not answering yet, for the person to read.
    Waiting(String),
    Done {
        prompt_tokens: u32,
        completion_tokens: u32,
        /// Tokens of the prompt reused from earlier turns.
        cached_tokens: u32,
        finish: FinishReason,
    },
    Error {
        kind: ChatErrorKind,
        message: String,
    },
}

impl ChatRequest {
    /// Whether it can be sent as it is: within the protocol's limits. One that
    /// cannot fails [`NodeHandle::chat`](crate::NodeHandle::chat) with any node.
    pub fn check(&self) -> Result<()> {
        encode_request(self).map_err(|e| anyhow!("the question cannot be sent: {e}"))?;
        Ok(())
    }
}

impl ChatChunk {
    pub fn is_last(&self) -> bool {
        !matches!(self, Self::Text(_) | Self::Waiting(_))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model ended its answer, or wrote a stop text.
    Stop,
    /// The answer ran out of tokens.
    Length,
}

/// Why a coordinator could not answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatErrorKind {
    /// It does not coordinate this model.
    ModelNotServed,
    /// It has no memory or turn for another question now: busy, ask again later.
    NoRoom,
    /// The coordinator's own PC has no memory to coordinate the model: another
    /// coordinator may, and nothing is wrong with the conversation.
    NoRoomCoordinator,
    /// The nodes do not cover the model: the network is the same for every
    /// coordinator, so asking another changes nothing.
    NotCovered,
    /// The conversation does not fit: in the model's context, or in the memory
    /// the chain's nodes have for it.
    ContextTooLong,
    /// Its machine cannot read images for the model: another may.
    CannotSee,
    /// An image of the question cannot be read: no coordinator would.
    BadImage,
    /// The coordinator does not take a closed question from whoever asked:
    /// it is not one of the PCs of its list, or is not itself in the scope.
    NotListed,
    /// Anything else, including an answer cut short.
    Internal,
}

impl FinishReason {
    fn code(self) -> u8 {
        match self {
            Self::Stop => 0,
            Self::Length => 1,
        }
    }

    fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Stop),
            1 => Some(Self::Length),
            _ => None,
        }
    }
}

impl ChatErrorKind {
    fn code(self) -> u8 {
        match self {
            Self::ModelNotServed => 0,
            Self::NoRoom => 1,
            Self::ContextTooLong => 2,
            Self::Internal => 3,
            Self::NoRoomCoordinator => 4,
            Self::NotCovered => 5,
            Self::CannotSee => 6,
            Self::BadImage => 7,
            Self::NotListed => 8,
        }
    }

    /// A kind added in a later version still reads as an error.
    fn from_code(code: u8) -> Self {
        match code {
            0 => Self::ModelNotServed,
            1 => Self::NoRoom,
            2 => Self::ContextTooLong,
            4 => Self::NoRoomCoordinator,
            5 => Self::NotCovered,
            6 => Self::CannotSee,
            7 => Self::BadImage,
            8 => Self::NotListed,
            _ => Self::Internal,
        }
    }
}

pub(crate) fn encode_request(req: &ChatRequest) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    put_text(&mut buf, &req.model, MAX_MODEL_BYTES, "model name")?;
    put_count(&mut buf, req.messages.len(), MAX_MESSAGES, "messages")?;
    let (mut images, mut image_bytes) = (0, 0);
    for m in &req.messages {
        put_text(&mut buf, &m.role, MAX_ROLE_BYTES, "role")?;
        put_text(&mut buf, &m.content, MAX_REQUEST_BYTES, "message")?;
        match &m.reasoning_content {
            None => buf.push(0),
            Some(reasoning) => {
                buf.push(1);
                put_text(&mut buf, reasoning, MAX_REQUEST_BYTES, "reasoning text")?;
            }
        }
        images += m.images.len();
        if images > MAX_IMAGES {
            return Err(invalid(format!("{images} images exceed the limit")));
        }
        put_count(&mut buf, m.images.len(), MAX_IMAGES, "images")?;
        for image in &m.images {
            image_bytes += image.len();
            check_image(image.len(), image_bytes)?;
            buf.extend_from_slice(&(image.len() as u32).to_le_bytes());
            buf.extend_from_slice(image);
        }
    }
    match req.max_tokens {
        None => buf.push(0),
        Some(n) => {
            buf.push(1);
            buf.extend_from_slice(&n.to_le_bytes());
        }
    }
    put_count(&mut buf, req.stop.len(), MAX_STOPS, "stop texts")?;
    for stop in &req.stop {
        put_text(&mut buf, stop, MAX_STOP_BYTES, "stop text")?;
    }
    match req.conversation {
        None => buf.push(0),
        Some(id) => {
            buf.push(1);
            buf.extend_from_slice(&id.to_le_bytes());
        }
    }
    check_chat_scope(&req.scope)?;
    put_scope(&mut buf, &req.scope)?;
    match &req.to {
        None => buf.push(0),
        Some(to) => {
            buf.push(1);
            put_peer(&mut buf, to)?;
        }
    }
    check_size(&buf, MAX_REQUEST_BYTES)?;
    Ok(buf)
}

/// Fails unless an image of `len` bytes fits, those of its request adding up
/// to `total` with it.
fn check_image(len: usize, total: usize) -> io::Result<()> {
    if len > MAX_IMAGE_BYTES || total > MAX_IMAGES_BYTES {
        return Err(invalid(format!(
            "an image of {len} bytes, {total} with those before it, exceeds the limit"
        )));
    }
    Ok(())
}

/// A question names who it may reach, never who it may not: that is only for
/// the calls of whoever coordinates it.
fn check_chat_scope(scope: &Scope) -> io::Result<()> {
    match scope {
        Scope::Except(_) => Err(invalid("a question cannot leave PCs out".into())),
        Scope::Everyone | Scope::Only(_) => Ok(()),
    }
}

pub(crate) fn decode_request(buf: &[u8]) -> io::Result<ChatRequest> {
    let mut r = Reader(buf);
    let model = r.text(MAX_MODEL_BYTES, "model name")?;
    let n = r.count(MAX_MESSAGES, "messages")?;
    let mut messages = Vec::with_capacity(n.min(64));
    // Over the whole request.
    let (mut left, mut image_bytes) = (MAX_IMAGES, 0);
    for _ in 0..n {
        let role = r.text(MAX_ROLE_BYTES, "role")?;
        let content = r.text(MAX_REQUEST_BYTES, "message")?;
        let reasoning_content = match r.u8()? {
            0 => None,
            1 => Some(r.text(MAX_REQUEST_BYTES, "reasoning text")?),
            tag => return Err(invalid(format!("unknown reasoning text tag {tag}"))),
        };
        let count = r.count(left, "images")?;
        left -= count;
        let mut images = Vec::with_capacity(count);
        for _ in 0..count {
            let len = r.u32()? as usize;
            // Before anything of that size is allocated.
            image_bytes += len;
            check_image(len, image_bytes)?;
            images.push(Arc::from(r.take(len)?));
        }
        if count > 0 && content.matches(IMAGE_MARK).count() != count {
            return Err(invalid(format!(
                "a message of {count} images with another number of marks"
            )));
        }
        messages.push(ChatMessage {
            role,
            content,
            reasoning_content,
            images,
        });
    }
    let max_tokens = match r.u8()? {
        0 => None,
        1 => Some(r.u32()?),
        tag => return Err(invalid(format!("unknown max_tokens tag {tag}"))),
    };
    let n = r.count(MAX_STOPS, "stop texts")?;
    let stop = (0..n)
        .map(|_| r.text(MAX_STOP_BYTES, "stop text"))
        .collect::<io::Result<_>>()?;
    let conversation = match r.u8()? {
        0 => None,
        1 => Some(r.u64()?),
        tag => return Err(invalid(format!("unknown conversation tag {tag}"))),
    };
    let scope = read_scope(&mut r)?;
    check_chat_scope(&scope)?;
    let to = match r.u8()? {
        0 => None,
        1 => Some(r.peer()?),
        tag => return Err(invalid(format!("unknown forwarding tag {tag}"))),
    };
    whole(&r)?;
    Ok(ChatRequest {
        model,
        messages,
        max_tokens,
        stop,
        conversation,
        scope,
        to,
    })
}

fn encode_chunk(chunk: &ChatChunk) -> io::Result<Vec<u8>> {
    let buf = match chunk {
        ChatChunk::Text(text) => [&[0], text.as_bytes()].concat(),
        ChatChunk::Done {
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            finish,
        } => {
            let mut buf = Vec::with_capacity(14);
            buf.push(1);
            for n in [prompt_tokens, completion_tokens, cached_tokens] {
                buf.extend_from_slice(&n.to_le_bytes());
            }
            buf.push(finish.code());
            buf
        }
        ChatChunk::Error { kind, message } => [&[2, kind.code()], message.as_bytes()].concat(),
        ChatChunk::Waiting(why) => [&[3], why.as_bytes()].concat(),
    };
    check_size(&buf, MAX_CHUNK_BYTES)?;
    Ok(buf)
}

/// Takes the frame whole: the text of a chunk is the frame's own bytes.
fn decode_chunk(buf: Vec<u8>) -> io::Result<ChatChunk> {
    let text_from = |mut buf: Vec<u8>, start: usize| {
        buf.drain(..start);
        String::from_utf8(buf).map_err(|_| invalid("chunk text is not UTF-8".into()))
    };
    // Errors and notes are one line for people: what a peer puts in them reaches terminals
    // and logs. The answer's text is left as the model wrote it.
    let line_from =
        |buf, start| text_from(buf, start).map(|text| text.replace(char::is_control, " "));
    let mut r = Reader(&buf);
    match r.u8()? {
        0 => Ok(ChatChunk::Text(text_from(buf, 1)?)),
        1 => Ok(ChatChunk::Done {
            prompt_tokens: r.u32()?,
            completion_tokens: r.u32()?,
            cached_tokens: r.u32()?,
            finish: {
                let code = r.u8()?;
                FinishReason::from_code(code)
                    .ok_or_else(|| invalid(format!("unknown finish reason {code}")))?
            },
        }),
        2 => {
            let kind = ChatErrorKind::from_code(r.u8()?);
            Ok(ChatChunk::Error {
                kind,
                message: line_from(buf, 2)?,
            })
        }
        3 => Ok(ChatChunk::Waiting(line_from(buf, 1)?)),
        tag => Err(invalid(format!("unknown chunk tag {tag}"))),
    }
}

async fn write_request<T: AsyncWrite + Unpin>(io: &mut T, req: &ChatRequest) -> io::Result<()> {
    send_frame(io, &encode_request(req)?).await
}

async fn read_request<T: AsyncRead + Unpin>(io: &mut T) -> io::Result<ChatRequest> {
    decode_request(&read_frame(io, MAX_REQUEST_BYTES).await?)
}

async fn write_chunk<T: AsyncWrite + Unpin>(io: &mut T, chunk: &ChatChunk) -> io::Result<()> {
    send_frame(io, &encode_chunk(chunk)?).await
}

async fn read_chunk<T: AsyncRead + Unpin>(io: &mut T) -> io::Result<ChatChunk> {
    decode_chunk(read_answer_frame(io, MAX_CHUNK_BYTES).await?)
}

/// The answer to a question, chunk by chunk as the coordinator writes it.
/// Dropping it tells the coordinator to stop.
pub struct ChatReply<T = Stream> {
    peer: PeerId,
    stream: T,
    ended: bool,
    /// Some text came already.
    spoke: bool,
    /// When the question was sent.
    asked: tokio::time::Instant,
}

impl ChatReply {
    /// Sends `request` over `stream`, opened to `peer` for it.
    pub(crate) async fn ask(
        peer: PeerId,
        mut stream: Stream,
        request: &ChatRequest,
    ) -> Result<Self> {
        // The node waits for the request as long, then gives up on it.
        timeout(REQUEST_TIMEOUT, write_request(&mut stream, request))
            .await
            .map_err(|_| anyhow!("{peer} did not take the question"))?
            .map_err(|e| anyhow!("cannot ask {peer}: {e}"))?;
        Ok(Self {
            peer,
            stream,
            ended: false,
            spoke: false,
            asked: tokio::time::Instant::now(),
        })
    }
}

impl<T: AsyncRead + Unpin> ChatReply<T> {
    /// The next chunk; `None` after the last one (`Done` or `Error`). An error
    /// if the coordinator went away before it, sent something unreadable, or
    /// said nothing for `IDLE_TIMEOUT` (`SPOKEN_IDLE_TIMEOUT` once some text
    /// came); nothing follows an error.
    ///
    /// Not cancel-safe: a call cancelled halfway leaves part of a chunk read.
    /// To stop waiting, drop the reply rather than cancel this.
    pub async fn next(&mut self) -> Option<Result<ChatChunk>> {
        if self.ended {
            return None;
        }
        let (idle, capped) = match self.spoke {
            true => (SPOKEN_IDLE_TIMEOUT, false),
            false => {
                // Notes keep it waiting, but not past a total.
                let left = MAX_BEFORE_TEXT.saturating_sub(self.asked.elapsed());
                (IDLE_TIMEOUT.min(left), left < IDLE_TIMEOUT)
            }
        };
        let read = timeout(idle, read_chunk(&mut self.stream)).await;
        let chunk = match read {
            Ok(Ok(chunk)) => Ok(chunk),
            Ok(Err(e)) => Err(anyhow!("the answer from {} broke off: {e}", self.peer)),
            Err(_) if capped => Err(self.no_text()),
            Err(_) => Err(anyhow!(
                "no word from {} for {}s",
                self.peer,
                idle.as_secs()
            )),
        };
        // A note that arrives past the total is no reason to go on waiting.
        let chunk = match chunk {
            Ok(ChatChunk::Waiting(_)) if !self.spoke && self.asked.elapsed() >= MAX_BEFORE_TEXT => {
                Err(self.no_text())
            }
            chunk => chunk,
        };
        self.ended = chunk.as_ref().map_or(true, ChatChunk::is_last);
        self.spoke |= matches!(chunk, Ok(ChatChunk::Text(_)));
        Some(chunk)
    }

    /// The error of a coordinator that said nothing but notes for too long.
    fn no_text(&self) -> anyhow::Error {
        anyhow!(
            "no text from {} in {}s",
            self.peer,
            MAX_BEFORE_TEXT.as_secs()
        )
    }
}

/// Takes the questions that come in, each answered in a task of its own,
/// until the node stops. Its own task, always waiting: libp2p drops a stream
/// that arrives while nobody waits for it.
pub(crate) async fn accept(
    mut questions: libp2p_stream::IncomingStreams,
    events: mpsc::UnboundedSender<NetEvent>,
    own: OwnClients,
    relay: Relay,
) {
    let gate = Gate::default();
    loop {
        let (peer, stream) = tokio::select! {
            question = questions.next() => match question {
                Some(question) => question,
                None => return,
            },
            _ = events.closed() => return,
        };
        let own = own.contains(&peer);
        match gate.admit(peer, own) {
            Admission::Serve(place) => {
                let (events, relay) = (events.clone(), relay.clone());
                tokio::spawn(serve(peer, own, stream, events, relay, place));
            }
            Admission::Refuse(place) => {
                tracing::debug!(%peer, "chat question refused: too many arriving");
                tokio::spawn(async move {
                    refuse(stream).await;
                    drop(place);
                });
            }
            Admission::Drop => {
                tracing::debug!(%peer, "chat question dropped: too many being refused");
            }
        }
    }
}

/// What a node needs to carry a question of its own PC to another node, as
/// itself.
#[derive(Clone)]
pub(crate) struct Relay {
    pub(crate) me: PeerId,
    /// Weak: carrying questions does not keep the node alive.
    pub(crate) commands: mpsc::WeakUnboundedSender<Command>,
    pub(crate) chat: libp2p_stream::Control,
}

impl Relay {
    /// Asks `to` the question a client put to this node, and sends what it
    /// answers through `reply`; `own`: the client runs on this PC. Returns once
    /// `reply` closes, which drops the question put to `to` and so ends it there.
    async fn carry(
        self,
        own: bool,
        to: PeerId,
        request: ChatRequest,
        reply: mpsc::Sender<ChatChunk>,
    ) {
        let failed = |kind, message: String| ChatChunk::Error { kind, message };
        if !own || !request.scope.allows(&to) {
            // Not listed is what `to` itself says: a client this node does not know as
            // its owner's was not refused by the PC it asks for.
            let (kind, why) = match own {
                false => (
                    ChatErrorKind::Internal,
                    "only programs on this PC ask through it",
                ),
                true => (
                    ChatErrorKind::NotListed,
                    "the question may not reach that PC",
                ),
            };
            let _ = reply.send(failed(kind, why.into())).await;
            return;
        }
        let Some(commands) = self.commands.upgrade() else {
            return;
        };
        let asked = tokio::select! {
            asked = open_chat(&commands, self.chat.clone(), to, &request) => asked,
            () = reply.closed() => return,
        };
        drop(commands);
        let mut answer = match asked {
            Ok(answer) => answer,
            Err(e) => {
                let why = format!("cannot reach {to}: {e:#}");
                let _ = reply.send(failed(ChatErrorKind::Internal, why)).await;
                return;
            }
        };
        loop {
            // Cut short only when nothing will read it again.
            let chunk = tokio::select! {
                chunk = answer.next() => chunk,
                () = reply.closed() => return,
            };
            let chunk = match chunk {
                Some(Ok(chunk)) => chunk,
                Some(Err(e)) => failed(ChatErrorKind::Internal, format!("{e:#}")),
                None => return,
            };
            let last = chunk.is_last();
            if reply.send(chunk).await.is_err() || last {
                return;
            }
        }
    }
}

/// The questions whose request is still arriving, by peer.
#[derive(Clone, Default)]
struct Arriving(Arc<Mutex<HashMap<PeerId, usize>>>);

impl Arriving {
    /// A place for one more question from `peer`, while there is one. The
    /// last ones are for this PC's (`own`): strangers never keep its owner out.
    fn admit(&self, peer: PeerId, own: bool) -> Option<ArrivingPlace> {
        let mut by_peer = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let from_peer = by_peer.get(&peer).copied().unwrap_or(0);
        let most = if own {
            MAX_ARRIVING
        } else {
            MAX_ARRIVING - MAX_ARRIVING_PER_PEER
        };
        if from_peer >= MAX_ARRIVING_PER_PEER || by_peer.values().sum::<usize>() >= most {
            return None;
        }
        by_peer.insert(peer, from_peer + 1);
        Some(ArrivingPlace {
            arriving: self.clone(),
            peer,
        })
    }
}

/// A place in [`Arriving`], given back when dropped.
struct ArrivingPlace {
    arriving: Arriving,
    peer: PeerId,
}

impl Drop for ArrivingPlace {
    fn drop(&mut self) {
        let mut by_peer = self
            .arriving
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(n) = by_peer.get_mut(&self.peer) {
            *n -= 1;
            if *n == 0 {
                by_peer.remove(&self.peer);
            }
        }
    }
}

/// The questions being read: those to serve and those to refuse, each capped.
#[derive(Default)]
struct Gate {
    arriving: Arriving,
    refusing: Arriving,
}

/// What to do with a question that comes in.
enum Admission {
    Serve(ArrivingPlace),
    Refuse(ArrivingPlace),
    /// Too many are being refused already: its stream is closed unread.
    Drop,
}

impl Gate {
    fn admit(&self, peer: PeerId, own: bool) -> Admission {
        if let Some(place) = self.arriving.admit(peer, own) {
            Admission::Serve(place)
        } else if let Some(place) = self.refusing.admit(peer, own) {
            Admission::Refuse(place)
        } else {
            Admission::Drop
        }
    }
}

/// Tells a client its question cannot be taken now, so it can ask another
/// node instead of seeing a broken answer. The request is read and thrown
/// away first, never kept: a client whose request does not fit the stream's
/// window would otherwise never get to read the refusal.
async fn refuse<S: AsyncRead + AsyncWrite + Unpin>(mut stream: S) {
    let busy = ChatChunk::Error {
        kind: ChatErrorKind::NoRoom,
        message: "too many questions arriving".into(),
    };
    let refused = async {
        let mut len = [0u8; 4];
        stream.read_exact(&mut len).await?;
        let len = u32::from_le_bytes(len) as usize;
        if len > MAX_REQUEST_BYTES {
            return Err(invalid(format!("message of {len} bytes exceeds the limit")));
        }
        futures::io::copy((&mut stream).take(len as u64), &mut futures::io::sink()).await?;
        write_chunk(&mut stream, &busy).await?;
        stream.close().await
    };
    let _ = timeout(REFUSE_TIMEOUT, refused).await;
}

/// Answers one question that came in on `stream`: reads the request, hands
/// it to the consumer as [`NetEvent::ChatRequest`] (or to `relay` if it names
/// another node), and forwards the chunks
/// the consumer sends to the client until the last one. Stops early, closing
/// the consumer's channel, if the client goes away.
async fn serve(
    peer: PeerId,
    own: bool,
    stream: Stream,
    events: mpsc::UnboundedSender<NetEvent>,
    relay: Relay,
    arriving: ArrivingPlace,
) {
    let (mut reader, mut writer) = stream.split();
    let read = timeout(REQUEST_TIMEOUT, read_request(&mut reader)).await;
    drop(arriving);
    let mut request = match read {
        Ok(Ok(request)) => request,
        Ok(Err(e)) => {
            tracing::debug!(%peer, "unreadable chat request: {e}");
            return;
        }
        Err(_) => {
            tracing::debug!(%peer, "no chat request came");
            return;
        }
    };
    let (reply, mut chunks) = mpsc::channel(REPLY_BUFFER);
    match request.to.take() {
        Some(to) if to != relay.me => {
            tokio::spawn(relay.carry(own, to, request, reply));
        }
        _ => {
            let asked = NetEvent::ChatRequest {
                peer,
                own,
                request,
                reply,
            };
            if events.send(asked).is_err() {
                return;
            }
        }
    }
    // The client sends nothing more: anything read means it is gone.
    let gone = async {
        let mut byte = [0u8; 1];
        let _ = reader.read(&mut byte).await;
    };
    tokio::pin!(gone);
    loop {
        let chunk = tokio::select! {
            _ = &mut gone => {
                tracing::debug!(%peer, "the client stopped waiting for its answer");
                return;
            }
            chunk = chunks.recv() => chunk.unwrap_or_else(|| ChatChunk::Error {
                kind: ChatErrorKind::Internal,
                message: "the node dropped the question".into(),
            }),
        };
        match timeout(WRITE_TIMEOUT, write_chunk(&mut writer, &chunk)).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                tracing::debug!(%peer, "chat answer not delivered: {e}");
                return;
            }
            Err(_) => {
                tracing::debug!(%peer, "the client stopped reading its answer");
                return;
            }
        }
        if chunk.is_last() {
            let _ = writer.close().await;
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> ChatRequest {
        ChatRequest {
            model: "Qwen3-4B-Q4_K_M".into(),
            messages: vec![
                ChatMessage {
                    role: "system".into(),
                    content: "Be brief.".into(),
                    reasoning_content: Some("Think first.".into()),
                    images: Vec::new(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: "¿Qué hora es? 🕒".into(),
                    reasoning_content: None,
                    images: Vec::new(),
                },
            ],
            max_tokens: Some(256),
            stop: vec!["</s>".into(), "\n\n".into()],
            conversation: Some(u64::MAX - 7),
            scope: Scope::Everyone,
            to: None,
        }
    }

    async fn roundtrip_request(req: &ChatRequest) -> ChatRequest {
        let mut wire = futures::io::Cursor::new(Vec::new());
        write_request(&mut wire, req).await.unwrap();
        wire.set_position(0);
        read_request(&mut wire).await.unwrap()
    }

    #[test]
    fn a_request_past_the_limits_is_told_before_it_is_sent() {
        assert!(request().check().is_ok());
        let mut stops = request();
        stops.stop = (0..=MAX_STOPS).map(|i| i.to_string()).collect();
        let e = stops.check().unwrap_err().to_string();
        assert!(e.contains("cannot be sent"), "{e}");
        let mut role = request();
        role.messages[0].role = "r".repeat(MAX_ROLE_BYTES + 1);
        assert!(role.check().is_err());
    }

    fn image(len: usize, fill: u8) -> Arc<[u8]> {
        vec![fill; len].into()
    }

    /// [`request`] with `images` in its last message and as many marks.
    fn seeing(images: Vec<Arc<[u8]>>) -> ChatRequest {
        let mut req = request();
        let last = req.messages.last_mut().unwrap();
        last.content = format!("look {}", IMAGE_MARK.to_string().repeat(images.len()));
        last.images = images;
        req
    }

    #[tokio::test]
    async fn a_request_with_images_round_trips() {
        let req = seeing(vec![image(3, 1), image(70_000, 2)]);
        assert_eq!(roundtrip_request(&req).await, req);
    }

    #[test]
    fn a_request_whose_marks_and_images_differ_is_refused() {
        let mut req = seeing(vec![image(3, 1)]);
        req.messages[1].content.push(IMAGE_MARK);
        assert!(decode_request(&encode_request(&req).unwrap()).is_err());
        req.messages[1].content = "no mark".into();
        assert!(decode_request(&encode_request(&req).unwrap()).is_err());
        // Without images a noncharacter is only text.
        req.messages[1].images.clear();
        req.messages[1].content = IMAGE_MARK.into();
        assert!(decode_request(&encode_request(&req).unwrap()).is_ok());
    }

    #[test]
    fn too_many_or_too_large_images_are_refused_both_ways() {
        assert!(seeing(vec![image(1, 0); MAX_IMAGES]).check().is_ok());
        let many = seeing(vec![image(1, 0); MAX_IMAGES + 1]);
        assert!(many.check().is_err());
        assert!(seeing(vec![image(MAX_IMAGE_BYTES + 1, 0)]).check().is_err());
        assert!(seeing(vec![image(MAX_IMAGE_BYTES, 0); 2]).check().is_err());
        // Spread over two messages they count together.
        let mut two = seeing(vec![image(1, 0); MAX_IMAGES]);
        let mut again = two.messages[1].clone();
        again.images.truncate(1);
        again.content = IMAGE_MARK.into();
        two.messages.push(again);
        assert!(two.check().is_err());
        // Read: the images of one message of one byte, then lengths made up.
        let one = |len: u32| {
            let mut buf = Vec::new();
            put_text(&mut buf, "m", 8, "model").unwrap();
            buf.extend(1u32.to_le_bytes());
            put_text(&mut buf, "user", 8, "role").unwrap();
            put_text(&mut buf, &IMAGE_MARK.to_string(), 8, "content").unwrap();
            buf.push(0);
            buf.extend(1u32.to_le_bytes());
            buf.extend(len.to_le_bytes());
            buf
        };
        let e = decode_request(&one(u32::MAX)).unwrap_err().to_string();
        assert!(e.contains("image"), "{e}");
        let e = decode_request(&one(MAX_IMAGE_BYTES as u32 + 1))
            .unwrap_err()
            .to_string();
        assert!(e.contains("image"), "{e}");
        let mut count = one(1);
        let at = count.len() - 8;
        count[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let e = decode_request(&count).unwrap_err().to_string();
        assert!(e.contains("images"), "{e}");
    }

    #[test]
    fn a_request_with_bytes_left_over_is_refused() {
        let mut bytes = encode_request(&request()).unwrap();
        assert!(decode_request(&bytes).is_ok());
        bytes.push(0);
        assert!(decode_request(&bytes).is_err());
    }

    #[tokio::test]
    async fn the_new_error_kinds_round_trip() {
        assert_eq!(ChatErrorKind::CannotSee.code(), 6);
        assert_eq!(ChatErrorKind::BadImage.code(), 7);
        for kind in [
            ChatErrorKind::CannotSee,
            ChatErrorKind::BadImage,
            ChatErrorKind::NotListed,
        ] {
            assert_eq!(ChatErrorKind::from_code(kind.code()), kind);
        }
    }

    #[tokio::test]
    async fn chat_request_roundtrip() {
        let req = request();
        assert_eq!(roundtrip_request(&req).await, req);
        let bare = ChatRequest {
            model: "m".into(),
            messages: vec![],
            max_tokens: None,
            stop: vec![],
            conversation: None,
            scope: Scope::Everyone,
            to: None,
        };
        assert_eq!(roundtrip_request(&bare).await, bare);
    }

    #[tokio::test]
    async fn chat_chunks_roundtrip_in_order_on_one_stream() {
        let chunks = [
            ChatChunk::Text("Hola".into()),
            ChatChunk::Text(String::new()),
            ChatChunk::Text(", ¿qué tal? 🙂".into()),
            ChatChunk::Done {
                prompt_tokens: 120,
                completion_tokens: 7,
                cached_tokens: 100,
                finish: FinishReason::Stop,
            },
            ChatChunk::Done {
                prompt_tokens: 0,
                completion_tokens: u32::MAX,
                cached_tokens: 0,
                finish: FinishReason::Length,
            },
            ChatChunk::Error {
                kind: ChatErrorKind::ModelNotServed,
                message: "not here".into(),
            },
            ChatChunk::Error {
                kind: ChatErrorKind::NoRoom,
                message: String::new(),
            },
            ChatChunk::Error {
                kind: ChatErrorKind::NoRoomCoordinator,
                message: "this PC has 1 GB free".into(),
            },
            ChatChunk::Error {
                kind: ChatErrorKind::NotCovered,
                message: "layer 3 is held by no node".into(),
            },
            ChatChunk::Error {
                kind: ChatErrorKind::ContextTooLong,
                message: "40000 > 32768".into(),
            },
            ChatChunk::Error {
                kind: ChatErrorKind::Internal,
                message: "boom".into(),
            },
        ];
        let mut wire = futures::io::Cursor::new(Vec::new());
        for chunk in &chunks {
            write_chunk(&mut wire, chunk).await.unwrap();
        }
        wire.set_position(0);
        for chunk in &chunks {
            assert_eq!(&read_chunk(&mut wire).await.unwrap(), chunk);
        }
    }

    #[test]
    fn a_waiting_chunk_round_trips() {
        let waiting = ChatChunk::Waiting("faltan las capas 15–20".into());
        assert!(!waiting.is_last());
        assert_eq!(
            decode_chunk(encode_chunk(&waiting).unwrap()).unwrap(),
            waiting
        );
        assert_eq!(encode_chunk(&waiting).unwrap()[0], 3);
        assert!(decode_chunk(vec![3, 0xff]).is_err(), "text must be UTF-8");
    }

    /// A reader fed frame by frame, as a coordinator writes them over time.
    struct Pipe(futures::channel::mpsc::UnboundedReceiver<Vec<u8>>, Vec<u8>);

    impl AsyncRead for Pipe {
        fn poll_read(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
            out: &mut [u8],
        ) -> std::task::Poll<io::Result<usize>> {
            use std::task::Poll;
            if self.1.is_empty() {
                match self.0.poll_next_unpin(cx) {
                    Poll::Ready(Some(bytes)) => self.1 = bytes,
                    Poll::Ready(None) => return Poll::Ready(Ok(0)),
                    Poll::Pending => return Poll::Pending,
                }
            }
            let n = out.len().min(self.1.len());
            out[..n].copy_from_slice(&self.1[..n]);
            self.1.drain(..n);
            Poll::Ready(Ok(n))
        }
    }

    /// `chunk` as it goes on the wire.
    async fn frame_of(chunk: &ChatChunk) -> Vec<u8> {
        let mut frame = Vec::new();
        write_chunk(&mut frame, chunk).await.unwrap();
        frame
    }

    // The clock is paused: sleeps and timeouts run on virtual time.
    #[tokio::test(start_paused = true)]
    async fn waiting_chunks_keep_the_client_waiting() {
        let (tx, rx) = futures::channel::mpsc::unbounded();
        let mut reply = ChatReply {
            peer: PeerId::random(),
            stream: Pipe(rx, Vec::new()),
            ended: false,
            spoke: false,
            asked: tokio::time::Instant::now(),
        };
        // Together they outlast `IDLE_TIMEOUT`, but none is that far from the last.
        let gap = IDLE_TIMEOUT / 2;
        let waiting = ChatChunk::Waiting("faltan capas".into());
        for _ in 0..4 {
            tokio::time::sleep(gap).await;
            tx.unbounded_send(frame_of(&waiting).await).unwrap();
            assert_eq!(reply.next().await.unwrap().unwrap(), waiting);
            assert!(!reply.spoke, "waiting is not speaking");
        }
        tokio::time::sleep(gap).await;
        tx.unbounded_send(frame_of(&ChatChunk::Text("Hola".into())).await)
            .unwrap();
        assert_eq!(
            reply.next().await.unwrap().unwrap(),
            ChatChunk::Text("Hola".into())
        );
        assert!(reply.spoke);
        // Said nothing for too long without having spoken: an error.
        let mut silent = ChatReply {
            peer: PeerId::random(),
            stream: Pipe(futures::channel::mpsc::unbounded().1, Vec::new()),
            ended: false,
            spoke: false,
            asked: tokio::time::Instant::now(),
        };
        assert!(silent.next().await.unwrap().is_err());
    }

    /// A coordinator that keeps saying it works and never writes is not waited for
    /// for ever: the notes keep the client waiting, but only up to a total.
    #[tokio::test(start_paused = true)]
    async fn notes_do_not_keep_the_client_waiting_for_ever() {
        let (tx, rx) = futures::channel::mpsc::unbounded();
        let mut reply = ChatReply {
            peer: PeerId::random(),
            stream: Pipe(rx, Vec::new()),
            ended: false,
            spoke: false,
            asked: tokio::time::Instant::now(),
        };
        let frame = frame_of(&ChatChunk::Waiting("still working".into())).await;
        let started = tokio::time::Instant::now();
        let error = loop {
            tokio::time::sleep(IDLE_TIMEOUT / 2).await;
            tx.unbounded_send(frame.clone()).unwrap();
            if let Err(e) = reply.next().await.unwrap() {
                break e;
            }
            assert!(started.elapsed() <= MAX_BEFORE_TEXT * 2, "never gave up");
        };
        assert!(started.elapsed() <= MAX_BEFORE_TEXT + IDLE_TIMEOUT);
        assert!(error.to_string().contains("no text"), "{error}");
    }

    #[test]
    fn arriving_questions_are_capped_per_peer_and_in_all() {
        let arriving = Arriving::default();
        let (a, b) = (PeerId::random(), PeerId::random());
        let a_places: Vec<_> = (0..MAX_ARRIVING_PER_PEER)
            .map(|_| arriving.admit(a, false).expect("a place for a"))
            .collect();
        assert!(arriving.admit(a, false).is_none(), "a has its share");
        let b_place = arriving
            .admit(b, false)
            .expect("a filled only its own share");
        drop(a_places);
        assert!(
            arriving.admit(a, false).is_some(),
            "the places of a came back"
        );
        drop(b_place);
        let all: Vec<_> = (0..MAX_ARRIVING)
            .filter_map(|_| arriving.admit(PeerId::random(), false))
            .collect();
        assert_eq!(all.len(), MAX_ARRIVING - MAX_ARRIVING_PER_PEER);
        assert!(
            arriving.admit(PeerId::random(), false).is_none(),
            "no place left"
        );
        drop(all);
        assert!(arriving.0.lock().unwrap().is_empty());
    }

    #[test]
    fn strangers_never_take_the_places_of_this_pc() {
        let arriving = Arriving::default();
        let strangers: Vec<_> = (0..MAX_ARRIVING)
            .flat_map(|_| {
                let peer = PeerId::random();
                [(); MAX_ARRIVING_PER_PEER].map(|()| arriving.admit(peer, false))
            })
            .collect();
        assert!(arriving.admit(PeerId::random(), true).is_some());
        drop(strangers);
    }

    #[tokio::test]
    async fn a_refusal_reads_past_the_request_first() {
        // Bigger than a stream's window: the client is still writing it.
        let mut big = request();
        big.messages[0].content = "x".repeat(4 * 1024 * 1024);
        let mut wire = futures::io::Cursor::new(Vec::new());
        write_request(&mut wire, &big).await.unwrap();
        let sent = wire.get_ref().len();
        wire.set_position(0);
        refuse(&mut wire).await;
        // The refusal comes after the request it read past.
        let mut answer = futures::io::Cursor::new(wire.get_ref()[sent..].to_vec());
        assert_eq!(
            read_chunk(&mut answer).await.unwrap(),
            ChatChunk::Error {
                kind: ChatErrorKind::NoRoom,
                message: "too many questions arriving".into(),
            }
        );
    }

    #[test]
    fn an_unknown_error_kind_reads_as_internal() {
        let chunk = decode_chunk(vec![2, 200, b'x']).unwrap();
        assert_eq!(
            chunk,
            ChatChunk::Error {
                kind: ChatErrorKind::Internal,
                message: "x".into()
            }
        );
    }

    #[tokio::test]
    async fn oversize_requests_and_chunks_are_refused_both_ways() {
        let mut wire = futures::io::Cursor::new(Vec::new());
        let too_long = |change: fn(&mut ChatRequest)| {
            let mut req = request();
            change(&mut req);
            req
        };
        for req in [
            too_long(|r| r.model = "m".repeat(MAX_MODEL_BYTES + 1)),
            too_long(|r| r.messages[0].role = "r".repeat(MAX_ROLE_BYTES + 1)),
            too_long(|r| r.messages[0].content = "c".repeat(MAX_REQUEST_BYTES)),
            too_long(|r| {
                r.messages = vec![r.messages[0].clone(); MAX_MESSAGES + 1];
            }),
            too_long(|r| r.stop = vec!["s".into(); MAX_STOPS + 1]),
            too_long(|r| r.stop = vec!["s".repeat(MAX_STOP_BYTES + 1)]),
        ] {
            let err = write_request(&mut wire, &req).await.unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
        let err = write_chunk(&mut wire, &ChatChunk::Text("t".repeat(MAX_CHUNK_BYTES)))
            .await
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(wire.get_ref().is_empty(), "nothing is written");

        // A peer that writes them anyway is refused on reading.
        let frame = |claimed: usize| (claimed as u32).to_le_bytes().to_vec();
        let mut wire = futures::io::Cursor::new(frame(MAX_REQUEST_BYTES + 1));
        let err = read_request(&mut wire).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let mut wire = futures::io::Cursor::new(frame(MAX_CHUNK_BYTES + 1));
        let err = read_chunk(&mut wire).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn garbage_is_an_error_not_a_panic() {
        let mut long_model = Vec::new();
        long_model.extend_from_slice(&(MAX_MODEL_BYTES as u32 + 1).to_le_bytes());
        long_model.resize(4 + MAX_MODEL_BYTES + 1, b'm');
        let mut many_messages = Vec::new();
        put_text(&mut many_messages, "m", 1, "model").unwrap();
        many_messages.extend_from_slice(&u32::MAX.to_le_bytes());
        for frame in [
            vec![],
            vec![1, 2, 3],
            long_model,
            many_messages,
            // A model name that is not UTF-8.
            [1u32.to_le_bytes().as_slice(), &[0xff]].concat(),
        ] {
            let err = decode_request(&frame).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{frame:?}");
        }
        for frame in [
            &[][..],
            &[9],
            &[0, 0xff],
            &[1, 0, 0],
            &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7],
            &[2],
        ] {
            let err = decode_chunk(frame.to_vec()).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{frame:?}");
        }
    }

    /// The one-line messages of a peer reach terminals and logs: no control characters.
    #[test]
    fn a_peers_notes_and_errors_carry_no_control_characters() {
        for frame in [&b"\x03a\x1b]52;c;eA==\x07\nb"[..], b"\x02\x01a\x1b[2J\rb"] {
            let text = match decode_chunk(frame.to_vec()).unwrap() {
                ChatChunk::Waiting(text) => text,
                ChatChunk::Error { message, .. } => message,
                other => panic!("{other:?}"),
            };
            assert!(!text.contains(char::is_control), "{text:?}");
            assert!(text.starts_with('a') && text.ends_with('b'), "{text:?}");
        }
    }

    /// A request whose bytes start coming after `wait`.
    struct Slow {
        wire: futures::io::Cursor<Vec<u8>>,
        wait: std::pin::Pin<Box<tokio::time::Sleep>>,
    }

    impl AsyncRead for Slow {
        fn poll_read(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
            buf: &mut [u8],
        ) -> std::task::Poll<io::Result<usize>> {
            std::task::ready!(self.wait.as_mut().poll(cx));
            std::pin::Pin::new(&mut self.wire).poll_read(cx, buf)
        }
    }

    impl AsyncWrite for Slow {
        fn poll_write(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
            buf: &[u8],
        ) -> std::task::Poll<io::Result<usize>> {
            std::pin::Pin::new(&mut self.wire).poll_write(cx, buf)
        }
        fn poll_flush(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<io::Result<()>> {
            std::pin::Pin::new(&mut self.wire).poll_flush(cx)
        }
        fn poll_close(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<io::Result<()>> {
            std::pin::Pin::new(&mut self.wire).poll_close(cx)
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_refusal_waits_for_a_request_as_long_as_serving_it_would() {
        let mut wire = futures::io::Cursor::new(Vec::new());
        write_request(&mut wire, &request()).await.unwrap();
        let sent = wire.get_ref().len();
        wire.set_position(0);
        let mut slow = Slow {
            wire,
            wait: Box::pin(tokio::time::sleep(REQUEST_TIMEOUT - Duration::from_secs(1))),
        };
        refuse(&mut slow).await;
        assert!(slow.wire.get_ref().len() > sent, "it was told");
    }

    #[test]
    fn refusals_in_progress_are_capped_too() {
        let gate = Gate::default();
        let peer = PeerId::random();
        let held: Vec<_> = (0..2 * MAX_ARRIVING_PER_PEER)
            .map(|_| gate.admit(peer, false))
            .collect();
        let served = |a: &&Admission| matches!(a, Admission::Serve(_));
        let refused = |a: &&Admission| matches!(a, Admission::Refuse(_));
        assert_eq!(held.iter().filter(served).count(), MAX_ARRIVING_PER_PEER);
        assert_eq!(held.iter().filter(refused).count(), MAX_ARRIVING_PER_PEER);
        assert!(
            matches!(gate.admit(peer, false), Admission::Drop),
            "its share"
        );
        drop(held);
        assert!(matches!(gate.admit(peer, false), Admission::Serve(_)));
    }
}
