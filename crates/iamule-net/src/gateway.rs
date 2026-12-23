//! `/iamule/gateway/0.1.0`: a client sends its traffic through the node on its PC.
//! `/iamule/gateway/0.13.0` is the same with [`Holdings::would`] in the holdings,
//! which a 0.12.x client would take for garbage.
//!
//! A short-lived client (`ask`, `test`, `api`) has no connections worth the
//! name: the node running on the same PC has direct ones to the rest of the
//! network. The client asks it which nodes it sees and has it run stages on
//! them. A node serves this only to connections from its own machine.
//!
//! Every message is one length-prefixed little-endian frame, as on the stage
//! protocol:
//!
//! ```text
//! request:  0u8                                              (peers)
//!           1u8 | peer | stage request                       (stage)
//! response: 0u8 | count u32 | count x gateway peer           (peers)
//!           1u8 | stage response                             (stage)
//! peer:         len u16 | peer id bytes
//! gateway peer: peer | len u32 | holdings utf-8 (empty: none)
//!               | count u16 | count x (len u16 | multiaddr bytes)
//!               | 0u8 (no rtt) or 1u8 | rtt_micros u64
//! ```
//!
//! The stage request and response are those of `/iamule/stage/0.4.0`.

use std::io;
use std::time::Duration;

use futures::{AsyncRead, AsyncWrite};
use libp2p::request_response;
use libp2p::{Multiaddr, PeerId, StreamProtocol};

use crate::Holdings;
use crate::protocol::{
    MAX_MESSAGE_BYTES, Reader, StageRequest, StageResponse, invalid, put_stage_request,
    put_stage_response, read_frame, write_frame,
};

pub const GATEWAY_PROTOCOL: StreamProtocol = StreamProtocol::new("/iamule/gateway/0.1.0");
/// [`GATEWAY_PROTOCOL`] with [`Holdings::would`]. Both ends offer both.
pub const GATEWAY_WOULD_PROTOCOL: StreamProtocol = StreamProtocol::new("/iamule/gateway/0.13.0");

// The stage request is written into one frame and answered at once: boxing it
// would add an allocation to every gateway call just to shrink this enum.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum GatewayRequest {
    /// Which IAMule nodes the gateway has a direct connection to.
    Peers,
    /// Run `request` on the stage `peer` serves.
    Stage { peer: PeerId, request: StageRequest },
}

#[derive(Debug, Clone, PartialEq)]
pub enum GatewayResponse {
    Peers(Vec<GatewayPeer>),
    Stage(StageResponse),
}

/// An IAMule node the gateway has a direct connection to, as it knows it.
#[derive(Debug, Clone, PartialEq)]
pub struct GatewayPeer {
    pub peer: PeerId,
    pub holdings: Option<Holdings>,
    /// Where the node says it listens.
    pub addrs: Vec<Multiaddr>,
    /// The last round trip from the gateway to the node.
    pub rtt: Option<Duration>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct GatewayCodec;

impl request_response::Codec for GatewayCodec {
    type Protocol = StreamProtocol;
    type Request = GatewayRequest;
    type Response = GatewayResponse;

    async fn read_request<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
    ) -> io::Result<GatewayRequest>
    where
        T: AsyncRead + Unpin + Send,
    {
        let buf = read_frame(io, MAX_MESSAGE_BYTES).await?;
        let mut r = Reader(&buf);
        let request = match r.u8()? {
            0 => GatewayRequest::Peers,
            1 => GatewayRequest::Stage {
                peer: read_peer(&mut r)?,
                request: r.stage_request()?,
            },
            tag => return Err(invalid(format!("unknown gateway request tag {tag}"))),
        };
        whole(&r)?;
        Ok(request)
    }

    async fn read_response<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
    ) -> io::Result<GatewayResponse>
    where
        T: AsyncRead + Unpin + Send,
    {
        let buf = read_frame(io, MAX_MESSAGE_BYTES).await?;
        let mut r = Reader(&buf);
        let response = match r.u8()? {
            0 => {
                // Not reserved up front: the count is only as good as the
                // bytes that follow it.
                let mut peers = Vec::new();
                for _ in 0..r.u32()? {
                    peers.push(read_gateway_peer(&mut r)?);
                }
                GatewayResponse::Peers(peers)
            }
            1 => GatewayResponse::Stage(r.stage_response()?),
            tag => return Err(invalid(format!("unknown gateway response tag {tag}"))),
        };
        whole(&r)?;
        Ok(response)
    }

    async fn write_request<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
        req: GatewayRequest,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let mut buf = Vec::new();
        match req {
            GatewayRequest::Peers => buf.push(0),
            GatewayRequest::Stage { peer, request } => {
                buf.push(1);
                put_peer(&mut buf, &peer)?;
                put_stage_request(&mut buf, &request)?;
            }
        }
        write_frame(io, &buf).await
    }

    async fn write_response<T>(
        &mut self,
        protocol: &StreamProtocol,
        io: &mut T,
        res: GatewayResponse,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let mut buf = Vec::new();
        match res {
            GatewayResponse::Peers(peers) => {
                buf.push(0);
                put_len32(&mut buf, peers.len(), "a list of peers")?;
                let would = *protocol == GATEWAY_WOULD_PROTOCOL;
                for p in &peers {
                    put_gateway_peer(&mut buf, p, would)?;
                }
            }
            GatewayResponse::Stage(response) => {
                buf.push(1);
                put_stage_response(&mut buf, &response);
            }
        }
        write_frame(io, &buf).await
    }
}

/// A message is read to its last byte: anything left over means it was not
/// what the reader took it for. A stage response cut short included, which
/// alone would pass for one of an older node.
fn whole(r: &Reader) -> io::Result<()> {
    if r.0.is_empty() {
        Ok(())
    } else {
        Err(invalid(format!(
            "{} bytes left over in a gateway message",
            r.0.len()
        )))
    }
}

fn too_long(what: &str, len: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("{what} of length {len} does not fit in a gateway message"),
    )
}

fn put_len16(buf: &mut Vec<u8>, len: usize, what: &str) -> io::Result<()> {
    let len = u16::try_from(len).map_err(|_| too_long(what, len))?;
    buf.extend_from_slice(&len.to_le_bytes());
    Ok(())
}

fn put_len32(buf: &mut Vec<u8>, len: usize, what: &str) -> io::Result<()> {
    let len = u32::try_from(len).map_err(|_| too_long(what, len))?;
    buf.extend_from_slice(&len.to_le_bytes());
    Ok(())
}

fn put_peer(buf: &mut Vec<u8>, peer: &PeerId) -> io::Result<()> {
    let bytes = peer.to_bytes();
    put_len16(buf, bytes.len(), "a peer id")?;
    buf.extend_from_slice(&bytes);
    Ok(())
}

fn read_peer(r: &mut Reader) -> io::Result<PeerId> {
    let len = r.u16()? as usize;
    PeerId::from_bytes(r.take(len)?).map_err(|e| invalid(format!("bad peer id: {e}")))
}

fn put_gateway_peer(buf: &mut Vec<u8>, p: &GatewayPeer, would: bool) -> io::Result<()> {
    put_peer(buf, &p.peer)?;
    let holdings = p
        .holdings
        .as_ref()
        .map(|h| h.text(would))
        .unwrap_or_default();
    put_len32(buf, holdings.len(), "holdings")?;
    buf.extend_from_slice(holdings.as_bytes());
    put_len16(buf, p.addrs.len(), "a list of addresses")?;
    for addr in &p.addrs {
        let bytes = addr.to_vec();
        put_len16(buf, bytes.len(), "an address")?;
        buf.extend_from_slice(&bytes);
    }
    match p.rtt {
        None => buf.push(0),
        Some(rtt) => {
            buf.push(1);
            let micros = u64::try_from(rtt.as_micros()).unwrap_or(u64::MAX);
            buf.extend_from_slice(&micros.to_le_bytes());
        }
    }
    Ok(())
}

fn read_gateway_peer(r: &mut Reader) -> io::Result<GatewayPeer> {
    let peer = read_peer(r)?;
    let len = r.u32()? as usize;
    let text =
        std::str::from_utf8(r.take(len)?).map_err(|_| invalid("holdings are not UTF-8".into()))?;
    // `Holdings::encode` never writes an empty string.
    let holdings = if text.is_empty() {
        None
    } else {
        Some(Holdings::decode(text).ok_or_else(|| invalid("malformed holdings".into()))?)
    };
    let mut addrs = Vec::new();
    for _ in 0..r.u16()? {
        let len = r.u16()? as usize;
        let addr = Multiaddr::try_from(r.take(len)?.to_vec())
            .map_err(|e| invalid(format!("bad address: {e}")))?;
        addrs.push(addr);
    }
    let rtt = match r.u8()? {
        0 => None,
        1 => Some(Duration::from_micros(r.u64()?)),
        tag => return Err(invalid(format!("unknown rtt tag {tag}"))),
    };
    Ok(GatewayPeer {
        peer,
        holdings,
        addrs,
        rtt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tramo;
    use crate::protocol::{Activations, CACHE_LOST};
    use libp2p::PeerId;
    use libp2p::request_response::Codec;

    fn stage_request() -> StageRequest {
        StageRequest {
            asker: PeerId::random(),
            model: "m.gguf".into(),
            layers: 4..8,
            session: 9,
            visit: 0,
            offset: 3,
            until: 0,
            hidden: Activations {
                rows: 1,
                cols: 2,
                data: vec![0.5, -1.0],
                compute_micros: 0,
            },
        }
    }

    fn requests() -> Vec<GatewayRequest> {
        vec![
            GatewayRequest::Peers,
            GatewayRequest::Stage {
                peer: PeerId::random(),
                request: stage_request(),
            },
        ]
    }

    fn responses() -> Vec<GatewayResponse> {
        let holdings = Holdings {
            model: "m.gguf".into(),
            tramos: vec![Tramo {
                layers: 0..4,
                trunk: true,
                experts: 0..0,
            }],
            taking: Vec::new(),
            layer_micros: 120,
            ..Default::default()
        };
        vec![
            GatewayResponse::Peers(vec![]),
            GatewayResponse::Peers(vec![
                GatewayPeer {
                    peer: PeerId::random(),
                    holdings: Some(holdings),
                    addrs: vec![
                        "/ip4/192.168.1.4/udp/4664/quic-v1".parse().unwrap(),
                        "/ip6/::1/tcp/4664".parse().unwrap(),
                    ],
                    rtt: Some(Duration::from_micros(1234)),
                },
                GatewayPeer {
                    peer: PeerId::random(),
                    holdings: None,
                    addrs: vec![],
                    rtt: None,
                },
            ]),
            GatewayResponse::Stage(Ok(Activations {
                compute_micros: 77,
                ..stage_request().hidden
            })),
            GatewayResponse::Stage(Err(format!("{CACHE_LOST}: session 9 has no cache"))),
        ]
    }

    async fn written_request(req: GatewayRequest) -> Vec<u8> {
        let mut wire = futures::io::Cursor::new(Vec::new());
        GatewayCodec
            .write_request(&GATEWAY_PROTOCOL, &mut wire, req)
            .await
            .unwrap();
        wire.into_inner()
    }

    async fn written_response(res: GatewayResponse) -> Vec<u8> {
        let mut wire = futures::io::Cursor::new(Vec::new());
        GatewayCodec
            .write_response(&GATEWAY_PROTOCOL, &mut wire, res)
            .await
            .unwrap();
        wire.into_inner()
    }

    /// The frame of `written` with its last byte cut off, framed again.
    async fn truncated(written: &[u8]) -> futures::io::Cursor<Vec<u8>> {
        let mut wire = futures::io::Cursor::new(Vec::new());
        write_frame(&mut wire, &written[4..written.len() - 1])
            .await
            .unwrap();
        wire.set_position(0);
        wire
    }

    #[tokio::test]
    async fn requests_and_responses_roundtrip() {
        for req in requests() {
            let written = written_request(req.clone()).await;
            let back = GatewayCodec
                .read_request(&GATEWAY_PROTOCOL, &mut futures::io::Cursor::new(&written))
                .await
                .unwrap();
            assert_eq!(back, req);
            let err = GatewayCodec
                .read_request(&GATEWAY_PROTOCOL, &mut truncated(&written).await)
                .await
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{req:?}");
        }
        for res in responses() {
            let written = written_response(res.clone()).await;
            let back = GatewayCodec
                .read_response(&GATEWAY_PROTOCOL, &mut futures::io::Cursor::new(&written))
                .await
                .unwrap();
            assert_eq!(back, res);
            let err = GatewayCodec
                .read_response(&GATEWAY_PROTOCOL, &mut truncated(&written).await)
                .await
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{res:?}");
        }
        // `would` reaches the client only over the protocol that knows it.
        for (protocol, would) in [(GATEWAY_WOULD_PROTOCOL, 3), (GATEWAY_PROTOCOL, 0)] {
            let sent = GatewayResponse::Peers(vec![GatewayPeer {
                peer: PeerId::random(),
                holdings: Some(Holdings {
                    model: "m.gguf".into(),
                    accepts: 1,
                    would: 3,
                    ..Default::default()
                }),
                addrs: vec![],
                rtt: None,
            }]);
            let mut wire = futures::io::Cursor::new(Vec::new());
            GatewayCodec
                .write_response(&protocol, &mut wire, sent)
                .await
                .unwrap();
            wire.set_position(0);
            let back = GatewayCodec.read_response(&protocol, &mut wire).await;
            let GatewayResponse::Peers(peers) = back.unwrap() else {
                panic!("not peers");
            };
            assert_eq!(peers[0].holdings.as_ref().unwrap().would, would);
        }
        // A frame that ends early is an error too.
        let written = written_request(requests().pop().unwrap()).await;
        let cut = &written[..written.len() - 1];
        assert!(
            GatewayCodec
                .read_request(&GATEWAY_PROTOCOL, &mut futures::io::Cursor::new(cut))
                .await
                .is_err()
        );
    }
}
