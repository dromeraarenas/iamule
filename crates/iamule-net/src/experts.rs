//! `/iamule/experts/0.1.0`: run experts of one MoE layer on a peer.
//!
//! The caller sends, for one layer of one model, the rows each expert must
//! process; the peer answers with each expert's output rows. Every message is
//! length-prefixed little-endian binary, like the stage protocol:
//!
//! ```text
//! request:  model_len u16 | model utf-8 | layer u32 | n u32 |
//!           n × ( expert u32 | rows u32 | cols u32 | rows*cols f32 )
//! response: 0u8 | n u32 | n × ( expert u32 | rows u32 | cols u32 | rows*cols f32 | compute_micros u32 )   (ok)
//!           1u8 | len u32 | utf-8 message                                                                 (error)
//! ```
//!
//! The response lists the experts it computed, each with its id, so the caller
//! can check them against what it asked for.

use std::io;

use futures::{AsyncRead, AsyncWrite};
use libp2p::StreamProtocol;
use libp2p::request_response;

use crate::protocol::{
    Activations, Reader, check_size, invalid, put_activations, put_count, put_model, read_frame,
    write_frame,
};

pub const EXPERTS_PROTOCOL: StreamProtocol = StreamProtocol::new("/iamule/experts/0.1.0");

/// Enough for a long prefill routed to a few experts of a wide model, far
/// below the stage limit: expert traffic is only the rows each expert sees.
const MAX_MESSAGE_BYTES: usize = 64 * 1024 * 1024;
/// A model has at most a few hundred experts per layer.
const MAX_EXPERTS: usize = 4096;

/// The work for a set of experts of one layer: `(expert id, input rows)`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertRequest {
    pub model: String,
    pub layer: u32,
    pub work: Vec<(u32, Activations)>,
}

/// Each computed expert's id with its output rows, or why it failed.
pub type ExpertResponse = Result<Vec<(u32, Activations)>, String>;

#[derive(Debug, Clone, Default)]
pub(crate) struct ExpertsCodec;

impl request_response::Codec for ExpertsCodec {
    type Protocol = StreamProtocol;
    type Request = ExpertRequest;
    type Response = ExpertResponse;

    async fn read_request<T>(&mut self, _: &StreamProtocol, io: &mut T) -> io::Result<ExpertRequest>
    where
        T: AsyncRead + Unpin + Send,
    {
        let buf = read_frame(io, MAX_MESSAGE_BYTES).await?;
        let mut r = Reader(&buf);
        let model = r.model()?;
        let layer = r.u32()?;
        let n = r.count(MAX_EXPERTS, "experts")?;
        let mut work = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            let expert = r.u32()?;
            work.push((expert, r.activations()?));
        }
        Ok(ExpertRequest { model, layer, work })
    }

    async fn read_response<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
    ) -> io::Result<ExpertResponse>
    where
        T: AsyncRead + Unpin + Send,
    {
        let buf = read_frame(io, MAX_MESSAGE_BYTES).await?;
        let mut r = Reader(&buf);
        match r.u8()? {
            0 => {
                let n = r.count(MAX_EXPERTS, "experts")?;
                let mut outputs = Vec::with_capacity(n.min(64));
                for _ in 0..n {
                    let expert = r.u32()?;
                    let mut out = r.activations()?;
                    out.compute_micros = r.u32()?;
                    outputs.push((expert, out));
                }
                Ok(Ok(outputs))
            }
            1 => {
                let len = r.u32()? as usize;
                Ok(Err(String::from_utf8_lossy(r.take(len)?).into_owned()))
            }
            tag => Err(invalid(format!("unknown response tag {tag}"))),
        }
    }

    async fn write_request<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
        req: ExpertRequest,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let mut buf = Vec::new();
        put_model(&mut buf, &req.model)?;
        buf.extend_from_slice(&req.layer.to_le_bytes());
        put_count(&mut buf, req.work.len(), MAX_EXPERTS, "experts")?;
        for (expert, rows) in &req.work {
            buf.extend_from_slice(&expert.to_le_bytes());
            put_activations(&mut buf, rows);
        }
        check_size(&buf, MAX_MESSAGE_BYTES)?;
        write_frame(io, &buf).await
    }

    async fn write_response<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
        res: ExpertResponse,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let mut buf = Vec::new();
        match res {
            Ok(outputs) => {
                buf.push(0);
                buf.extend_from_slice(&(outputs.len() as u32).to_le_bytes());
                for (expert, out) in &outputs {
                    buf.extend_from_slice(&expert.to_le_bytes());
                    put_activations(&mut buf, out);
                    buf.extend_from_slice(&out.compute_micros.to_le_bytes());
                }
            }
            Err(message) => {
                buf.push(1);
                buf.extend_from_slice(&(message.len() as u32).to_le_bytes());
                buf.extend_from_slice(message.as_bytes());
            }
        }
        check_size(&buf, MAX_MESSAGE_BYTES)?;
        write_frame(io, &buf).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::request_response::Codec;

    fn rows(n: u32, cols: u32, micros: u32) -> Activations {
        Activations {
            rows: n,
            cols,
            data: (0..n * cols).map(|i| i as f32 * 0.5 - 1.0).collect(),
            compute_micros: micros,
        }
    }

    #[tokio::test]
    async fn expert_codec_roundtrip() {
        let req = ExpertRequest {
            model: "Qwen3-30B-A3B-Q4_K_M".into(),
            layer: 17,
            work: vec![(3, rows(2, 4, 0)), (99, rows(1, 4, 0)), (7, rows(0, 4, 0))],
        };
        let mut wire = futures::io::Cursor::new(Vec::new());
        ExpertsCodec
            .write_request(&EXPERTS_PROTOCOL, &mut wire, req.clone())
            .await
            .unwrap();
        wire.set_position(0);
        let back = ExpertsCodec
            .read_request(&EXPERTS_PROTOCOL, &mut wire)
            .await
            .unwrap();
        assert_eq!(back, req);

        for res in [
            Ok(vec![(3, rows(2, 4, 120)), (99, rows(1, 4, 5))]),
            Ok(vec![]),
            Err("expert 3 is not loaded".to_string()),
        ] {
            let mut wire = futures::io::Cursor::new(Vec::new());
            ExpertsCodec
                .write_response(&EXPERTS_PROTOCOL, &mut wire, res.clone())
                .await
                .unwrap();
            wire.set_position(0);
            let back = ExpertsCodec
                .read_response(&EXPERTS_PROTOCOL, &mut wire)
                .await
                .unwrap();
            assert_eq!(back, res);
        }
    }

    #[tokio::test]
    async fn garbage_and_oversize_are_errors_not_panics() {
        let mut too_many = Vec::new();
        too_many.extend_from_slice(&1u16.to_le_bytes());
        too_many.push(b'm');
        too_many.extend_from_slice(&0u32.to_le_bytes());
        too_many.extend_from_slice(&u32::MAX.to_le_bytes());
        let mut huge_frame = Vec::new();
        huge_frame.extend_from_slice(&u32::MAX.to_le_bytes());
        for frame in [
            vec![],
            vec![1, 2, 3],
            // Frame whose length prefix claims more than the limit.
            huge_frame,
            // Model length beyond the buffer.
            [3u32.to_le_bytes().as_slice(), &[0xff, 0xff, 1]].concat(),
            [(too_many.len() as u32).to_le_bytes().to_vec(), too_many].concat(),
        ] {
            let mut wire = futures::io::Cursor::new(frame.clone());
            let err = ExpertsCodec
                .read_request(&EXPERTS_PROTOCOL, &mut wire)
                .await
                .unwrap_err();
            assert!(
                matches!(
                    err.kind(),
                    io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                ),
                "{err:?} for {frame:?}"
            );
        }
        let mut wire = futures::io::Cursor::new(Vec::new());
        let oversize = ExpertRequest {
            model: "m".into(),
            layer: 0,
            work: vec![(0, rows(1, 17 * 1024 * 1024, 0))],
        };
        let err = ExpertsCodec
            .write_request(&EXPERTS_PROTOCOL, &mut wire, oversize)
            .await
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
}
