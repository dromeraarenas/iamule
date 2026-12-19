//! `/iamule/chat/0.1.0`: ask a node to answer a conversation.
//!
//! A client opens one stream per question and sends the request; the node,
//! its coordinator, sends the answer back over the same stream as it is
//! written, one frame per chunk, and ends with the usage or an error. Every
//! frame is length-prefixed little-endian binary, like the other protocols;
//! strings are `len u32 | utf-8`:
//!
//! ```text
//! request: model | n u32 | n × ( role | content | reasoning_content ) |
//!          max_tokens ( 0u8 | 1u8 u32 ) |
//!          n u32 | n × stop | conversation ( 0u8 | 1u8 u64 )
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

use crate::NetEvent;
use crate::protocol::{
    MAX_MODEL_BYTES, Reader, check_size, invalid, put_count, put_text, read_frame, send_frame,
};

/// See the module docs: the client keeps its side open while it waits.
pub const CHAT_PROTOCOL: StreamProtocol = StreamProtocol::new("/iamule/chat/0.1.0");

/// A long conversation is a few MB of text at most.
const MAX_REQUEST_BYTES: usize = 16 * 1024 * 1024;
/// A chunk is a few tokens of text, or an error message.
const MAX_CHUNK_BYTES: usize = 1024 * 1024;
const MAX_ROLE_BYTES: usize = 64;
const MAX_MESSAGES: usize = 16 * 1024;
const MAX_STOPS: usize = 64;
const MAX_STOP_BYTES: usize = 1024;
/// How long the node waits for the request once the stream opens.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Questions whose request is still on its way: more streams are refused,
/// so peers cannot tie up the node's memory with requests they never finish.
const MAX_ARRIVING: usize = 16;
/// The same from one peer, so that one cannot take every place.
const MAX_ARRIVING_PER_PEER: usize = 2;
/// How long a refused client gets to send its request and take its refusal.
const REFUSE_TIMEOUT: Duration = Duration::from_secs(5);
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
            _ => Self::Internal,
        }
    }
}

fn encode_request(req: &ChatRequest) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    put_text(&mut buf, &req.model, MAX_MODEL_BYTES, "model name")?;
    put_count(&mut buf, req.messages.len(), MAX_MESSAGES, "messages")?;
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
    check_size(&buf, MAX_REQUEST_BYTES)?;
    Ok(buf)
}

fn decode_request(buf: &[u8]) -> io::Result<ChatRequest> {
    let mut r = Reader(buf);
    let model = r.text(MAX_MODEL_BYTES, "model name")?;
    let n = r.count(MAX_MESSAGES, "messages")?;
    let mut messages = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let role = r.text(MAX_ROLE_BYTES, "role")?;
        let content = r.text(MAX_REQUEST_BYTES, "message")?;
        let reasoning_content = match r.u8()? {
            0 => None,
            1 => Some(r.text(MAX_REQUEST_BYTES, "reasoning text")?),
            tag => return Err(invalid(format!("unknown reasoning text tag {tag}"))),
        };
        messages.push(ChatMessage {
            role,
            content,
            reasoning_content,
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
    Ok(ChatRequest {
        model,
        messages,
        max_tokens,
        stop,
        conversation,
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
                message: text_from(buf, 2)?,
            })
        }
        3 => Ok(ChatChunk::Waiting(text_from(buf, 1)?)),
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
    decode_chunk(read_frame(io, MAX_CHUNK_BYTES).await?)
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
) {
    let arriving = Arriving::default();
    loop {
        let (peer, stream) = tokio::select! {
            question = questions.next() => match question {
                Some(question) => question,
                None => return,
            },
            _ = events.closed() => return,
        };
        match arriving.admit(peer) {
            Some(place) => {
                tokio::spawn(serve(peer, stream, events.clone(), place));
            }
            None => {
                tracing::debug!(%peer, "chat question refused: too many arriving");
                tokio::spawn(refuse(stream));
            }
        }
    }
}

/// The questions whose request is still arriving, by peer.
#[derive(Clone, Default)]
struct Arriving(Arc<Mutex<HashMap<PeerId, usize>>>);

impl Arriving {
    /// A place for one more question from `peer`, while there is one.
    fn admit(&self, peer: PeerId) -> Option<ArrivingPlace> {
        let mut by_peer = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let from_peer = by_peer.get(&peer).copied().unwrap_or(0);
        if from_peer >= MAX_ARRIVING_PER_PEER || by_peer.values().sum::<usize>() >= MAX_ARRIVING {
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
/// it to the consumer as [`NetEvent::ChatRequest`], and forwards the chunks
/// the consumer sends to the client until the last one. Stops early, closing
/// the consumer's channel, if the client goes away.
async fn serve(
    peer: PeerId,
    stream: Stream,
    events: mpsc::UnboundedSender<NetEvent>,
    arriving: ArrivingPlace,
) {
    let (mut reader, mut writer) = stream.split();
    let read = timeout(REQUEST_TIMEOUT, read_request(&mut reader)).await;
    drop(arriving);
    let request = match read {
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
    if events
        .send(NetEvent::ChatRequest {
            peer,
            request,
            reply,
        })
        .is_err()
    {
        return;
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
                },
                ChatMessage {
                    role: "user".into(),
                    content: "¿Qué hora es? 🕒".into(),
                    reasoning_content: None,
                },
            ],
            max_tokens: Some(256),
            stop: vec!["</s>".into(), "\n\n".into()],
            conversation: Some(u64::MAX - 7),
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
            .map(|_| arriving.admit(a).expect("a place for a"))
            .collect();
        assert!(arriving.admit(a).is_none(), "a has its share");
        let b_place = arriving.admit(b).expect("a filled only its own share");
        drop(a_places);
        assert!(arriving.admit(a).is_some(), "the places of a came back");
        drop(b_place);
        let all: Vec<_> = (0..MAX_ARRIVING)
            .filter_map(|_| arriving.admit(PeerId::random()))
            .collect();
        assert_eq!(all.len(), MAX_ARRIVING);
        assert!(arriving.admit(PeerId::random()).is_none(), "no place left");
        drop(all);
        assert!(arriving.0.lock().unwrap().is_empty());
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
}
