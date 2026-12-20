//! `/iamule/pieces/0.1.0`: ask a peer for a slice of a model piece it stores.
//!
//! Pieces are the files a node keeps in its piece store (the trunk of a layer
//! or the experts of one). A piece is far bigger than a message, so the caller
//! asks for it in chunks: a byte range of the piece named by its textual key
//! (`t12`, `x12.37`). This crate does not know what a piece is, only the key.
//! Every message is length-prefixed little-endian binary:
//!
//! ```text
//! request:  model_len u16 | model utf-8 | key_len u8 | key utf-8 | offset u64 | len u32
//! response: 0u8 | len u32 | bytes            (ok: exactly the bytes asked for)
//!           1u8 | len u32 | utf-8 message    (error: not stored, busy, invalid request)
//! ```
//!
//! The server does not check the bytes it sends: whoever receives a whole
//! piece checks it against its manifest. The protocol was added without
//! raising `NETWORK_VERSION`: a node that predates it answers "protocol not
//! supported", which for the caller is one more failure of that node.

use std::io;

use futures::{AsyncRead, AsyncWrite};
use libp2p::StreamProtocol;
use libp2p::request_response;

use crate::protocol::{Reader, invalid, put_model, read_frame, write_frame};

pub const PIECES_PROTOCOL: StreamProtocol = StreamProtocol::new("/iamule/pieces/0.1.0");

/// The most bytes one request may ask for (and one response carry).
pub const MAX_PIECE_CHUNK: usize = 16 << 20;
/// Longest piece key (`x65535.65535` is 12 bytes; this leaves room).
const MAX_KEY_BYTES: usize = 32;
/// Tag and length before the body of a response.
const RESPONSE_HEADER: usize = 5;
/// The largest response.
const MAX_MESSAGE_BYTES: usize = MAX_PIECE_CHUNK + RESPONSE_HEADER;
/// The largest request, well above a valid one (model name, key, offset and
/// length: about 300 bytes).
const MAX_REQUEST_BYTES: usize = 512;

/// Error message: the node does not have that piece.
pub const PIECE_NOT_STORED: &str = "piece-not-stored";
/// Error message: the node is already serving as many requests as it allows.
pub const PIECES_BUSY: &str = "pieces-busy";

/// Whether an error message is a `pieces-busy` refusal from a peer.
pub fn is_pieces_busy(message: &str) -> bool {
    message.ends_with(PIECES_BUSY)
}

/// A byte range of one piece of one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PieceRequest {
    pub model: String,
    /// The piece's textual key, like `t12` or `x12.37`.
    pub key: String,
    pub offset: u64,
    pub len: u32,
}

/// The bytes asked for, or why they are not given.
pub type PieceResponse = Result<Vec<u8>, String>;

#[derive(Debug, Clone, Default)]
pub(crate) struct PiecesCodec;

fn check_request(req: &PieceRequest) -> io::Result<()> {
    if req.len == 0 || req.len as usize > MAX_PIECE_CHUNK {
        return Err(invalid(format!(
            "a request for {} bytes is outside 1..={MAX_PIECE_CHUNK}",
            req.len
        )));
    }
    if req.key.is_empty() || req.key.len() > MAX_KEY_BYTES {
        return Err(invalid(format!(
            "a piece key of {} bytes is outside 1..={MAX_KEY_BYTES}",
            req.key.len()
        )));
    }
    Ok(())
}

fn encode_request(req: &PieceRequest) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    put_model(&mut buf, &req.model)?;
    buf.push(req.key.len() as u8);
    buf.extend_from_slice(req.key.as_bytes());
    buf.extend_from_slice(&req.offset.to_le_bytes());
    buf.extend_from_slice(&req.len.to_le_bytes());
    Ok(buf)
}

impl request_response::Codec for PiecesCodec {
    type Protocol = StreamProtocol;
    type Request = PieceRequest;
    type Response = PieceResponse;

    async fn read_request<T>(&mut self, _: &StreamProtocol, io: &mut T) -> io::Result<PieceRequest>
    where
        T: AsyncRead + Unpin + Send,
    {
        let buf = read_frame(io, MAX_REQUEST_BYTES).await?;
        let mut r = Reader(&buf);
        let model = r.model()?;
        let key_len = r.u8()? as usize;
        let key = String::from_utf8(r.take(key_len)?.to_vec())
            .map_err(|_| invalid("the piece key is not UTF-8".into()))?;
        let offset = r.u64()?;
        let len = r.u32()?;
        let req = PieceRequest {
            model,
            key,
            offset,
            len,
        };
        check_request(&req)?;
        Ok(req)
    }

    async fn read_response<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
    ) -> io::Result<PieceResponse>
    where
        T: AsyncRead + Unpin + Send,
    {
        let buf = read_frame(io, MAX_MESSAGE_BYTES).await?;
        let mut r = Reader(&buf);
        let tag = r.u8()?;
        let len = r.u32()? as usize;
        let body = r.take(len)?;
        match tag {
            0 => Ok(Ok(body.to_vec())),
            1 => Ok(Err(String::from_utf8_lossy(body).into_owned())),
            tag => Err(invalid(format!("unknown response tag {tag}"))),
        }
    }

    async fn write_request<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
        req: PieceRequest,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        check_request(&req)?;
        let buf = encode_request(&req)?;
        write_frame(io, &buf).await
    }

    async fn write_response<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
        res: PieceResponse,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let (tag, body) = match &res {
            Ok(bytes) => (0u8, bytes.as_slice()),
            Err(message) => (1u8, message.as_bytes()),
        };
        if body.len() > MAX_PIECE_CHUNK {
            return Err(invalid(format!(
                "a response of {} bytes exceeds a chunk",
                body.len()
            )));
        }
        let mut buf = Vec::with_capacity(RESPONSE_HEADER + body.len());
        buf.push(tag);
        buf.extend_from_slice(&(body.len() as u32).to_le_bytes());
        buf.extend_from_slice(body);
        write_frame(io, &buf).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::request_response::Codec;

    fn request() -> PieceRequest {
        PieceRequest {
            model: "Qwen3-4B-Q4_K_M".into(),
            key: "x12.37".into(),
            offset: 4 << 20,
            len: 4 << 20,
        }
    }

    async fn write_req(req: PieceRequest) -> io::Result<Vec<u8>> {
        let mut wire = futures::io::Cursor::new(Vec::new());
        PiecesCodec
            .write_request(&PIECES_PROTOCOL, &mut wire, req)
            .await?;
        Ok(wire.into_inner())
    }

    async fn read_req(bytes: Vec<u8>) -> io::Result<PieceRequest> {
        PiecesCodec
            .read_request(&PIECES_PROTOCOL, &mut futures::io::Cursor::new(bytes))
            .await
    }

    async fn read_res(bytes: Vec<u8>) -> io::Result<PieceResponse> {
        PiecesCodec
            .read_response(&PIECES_PROTOCOL, &mut futures::io::Cursor::new(bytes))
            .await
    }

    fn frame(body: &[u8]) -> Vec<u8> {
        [(body.len() as u32).to_le_bytes().as_slice(), body].concat()
    }

    /// A request as a hostile peer would write it, without the codec's checks.
    fn raw_request(req: &PieceRequest) -> Vec<u8> {
        frame(&encode_request(req).unwrap())
    }

    #[tokio::test]
    async fn a_piece_request_roundtrips() {
        let wire = write_req(request()).await.unwrap();
        assert_eq!(read_req(wire).await.unwrap(), request());
    }

    #[tokio::test]
    async fn a_piece_response_roundtrips() {
        for res in [
            Ok(vec![1u8, 2, 3, 0, 255]),
            Err(PIECE_NOT_STORED.to_string()),
            Err(String::new()),
        ] {
            let mut wire = futures::io::Cursor::new(Vec::new());
            PiecesCodec
                .write_response(&PIECES_PROTOCOL, &mut wire, res.clone())
                .await
                .unwrap();
            assert_eq!(read_res(wire.into_inner()).await.unwrap(), res);
        }
    }

    #[tokio::test]
    async fn a_request_for_too_many_bytes_is_rejected() {
        for len in [0, MAX_PIECE_CHUNK as u32 + 1] {
            let bad = PieceRequest { len, ..request() };
            let err = write_req(bad.clone()).await.unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            let err = read_req(raw_request(&bad)).await.unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
        let biggest = PieceRequest {
            len: MAX_PIECE_CHUNK as u32,
            ..request()
        };
        assert!(write_req(biggest).await.is_ok());
    }

    #[tokio::test]
    async fn an_empty_or_long_key_is_rejected() {
        for key in [String::new(), "x".repeat(MAX_KEY_BYTES + 1)] {
            let bad = PieceRequest { key, ..request() };
            assert!(write_req(bad.clone()).await.is_err());
            assert!(read_req(raw_request(&bad)).await.is_err());
        }
    }

    #[tokio::test]
    async fn a_request_frame_above_the_request_limit_is_refused_unread() {
        let longest = PieceRequest {
            model: "m".repeat(crate::protocol::MAX_MODEL_BYTES),
            key: "k".repeat(MAX_KEY_BYTES),
            ..request()
        };
        assert!(encode_request(&longest).unwrap().len() <= MAX_REQUEST_BYTES);
        assert!(read_req(raw_request(&longest)).await.is_ok());
        // Only the length is sent: the codec refuses it before reading on.
        let claim = (MAX_REQUEST_BYTES as u32 + 1).to_le_bytes().to_vec();
        let err = read_req(claim).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[tokio::test]
    async fn an_unknown_response_tag_is_rejected() {
        let body = [&[2u8][..], &0u32.to_le_bytes()].concat();
        let err = read_res(frame(&body)).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[tokio::test]
    async fn a_response_larger_than_a_chunk_is_rejected() {
        let mut wire = futures::io::Cursor::new(Vec::new());
        let err = PiecesCodec
            .write_response(
                &PIECES_PROTOCOL,
                &mut wire,
                Ok(vec![0u8; MAX_PIECE_CHUNK + 1]),
            )
            .await
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // A header that claims more than a chunk, inside a frame within the limit.
        let body = [&[0u8][..], &(MAX_PIECE_CHUNK as u32 + 1).to_le_bytes()].concat();
        let err = read_res(frame(&body)).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        // And a frame that claims more than the limit.
        let huge = (MAX_MESSAGE_BYTES as u32 + 1).to_le_bytes().to_vec();
        assert!(read_res(huge).await.is_err());
    }
}
