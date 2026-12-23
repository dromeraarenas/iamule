//! What the network does with nodes it can only reach in part: through a relay,
//! or speaking another version of IAMule.

mod common;

use std::io;
use std::time::Duration;

use common::{
    dense, listening, local_config, no_event_for, request, serve_doubling_stage, wait_for,
};
use futures::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, StreamExt};
use iamule_net::{
    Activations, AminoState, GATEWAY_PROTOCOL, Gateway, HOLDINGS_PROTOCOL, Keypair, Multiaddr,
    NetEvent, NodeConfig, NodeHandle, PeerId, Protocol, spawn,
};
use libp2p::kad::store::RecordStore;
use libp2p::request_response::{self, ProtocolSupport};
use libp2p::swarm::{NetworkBehaviour, SwarmEvent};
use libp2p::{StreamProtocol, identify, kad, ping};
use tokio::sync::mpsc::{self, UnboundedReceiver};
use tokio::sync::oneshot;
use tokio::time::timeout;

const QUIC: &str = "/ip4/127.0.0.1/udp/0/quic-v1";

/// A loopback QUIC address nobody listens on, for a node that must know its
/// address before it starts.
fn free_quic_addr() -> Multiaddr {
    let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let port = socket.local_addr().unwrap().port();
    format!("/ip4/127.0.0.1/udp/{port}/quic-v1")
        .parse()
        .unwrap()
}

/// A relay on loopback: R serves only on an address it knows is external, so
/// it is given its own. Returns R, its events and its address with its id.
fn relay() -> (NodeHandle, UnboundedReceiver<NetEvent>, Multiaddr) {
    // A node of another test may bind the free port before R does: R then
    // tries another.
    for _ in 0..10 {
        let r_addr = free_quic_addr();
        let config = NodeConfig {
            nat: true,
            external: vec![r_addr.clone()],
            ..local_config(&r_addr.to_string(), vec![])
        };
        if let Ok((r, r_events)) = spawn(config) {
            let r_addr = r_addr.with(Protocol::P2p(r.peer_id()));
            return (r, r_events, r_addr);
        }
    }
    panic!("no free port for the relay");
}

fn reserved_on(relay: PeerId) -> impl Fn(&NetEvent) -> bool {
    move |e| matches!(e, NetEvent::Reachability(r) if r.relays == [relay])
}

#[tokio::test]
async fn an_unreachable_node_reserves_a_relay_by_itself() {
    let (r, _r_events, r_addr) = relay();
    let (_b, mut b_events) = spawn(NodeConfig {
        nat: true,
        ..local_config(QUIC, vec![r_addr])
    })
    .unwrap();
    // AutoNAT never says a node on loopback is reachable: B wants a relay.
    wait_for(&mut b_events, reserved_on(r.peer_id())).await;
}

/// R relays; B reserves a slot on R by itself; A reaches B only through R and
/// cannot punch through (no `nat`, so no `dcutr`).
#[tokio::test]
async fn nothing_iamule_crosses_a_relayed_connection() {
    let (r, _r_events, r_addr) = relay();

    // B listens on nothing, like a node behind a router: R is the only way in,
    // and no node can learn a direct address of B to dial.
    let (b, mut b_events) = spawn(NodeConfig {
        nat: true,
        listen: vec![],
        ..local_config(QUIC, vec![r_addr.clone()])
    })
    .unwrap();
    wait_for(&mut b_events, reserved_on(r.peer_id())).await;

    let circuit = r_addr
        .with(Protocol::P2pCircuit)
        .with(Protocol::P2p(b.peer_id()));
    let (a, mut a_events) = spawn(local_config(QUIC, vec![circuit])).unwrap();
    let (a_id, b_id) = (a.peer_id(), b.peer_id());

    // Neither sees the other as connected, announced, or measured.
    let (a_quiet, b_quiet) = tokio::join!(
        no_event_for(&mut a_events, Duration::from_secs(5), |e| matches!(e,
            NetEvent::PeerConnected(p) | NetEvent::PeerInfo { peer: p, .. } | NetEvent::Rtt { peer: p, .. }
                if *p == b_id)),
        no_event_for(&mut b_events, Duration::from_secs(5), |e| matches!(e,
            NetEvent::PeerConnected(p) | NetEvent::PeerInfo { peer: p, .. } | NetEvent::Rtt { peer: p, .. }
                | NetEvent::StageRequest { peer: p, .. }
                if *p == a_id)),
    );
    assert!(a_quiet, "A treats B as a peer");
    assert!(b_quiet, "B treats A as a peer");

    // A stage on B fails instead of going through the relay. The message also
    // proves A does hold the relayed connection.
    let err = timeout(Duration::from_secs(10), a.forward(b_id, request(0)))
        .await
        .expect("the stage was sent instead of refused")
        .unwrap_err();
    assert!(err.to_string().contains("no direct connection"), "{err}");
}

/// A and B both behind routers, B with a slot on R. A dials B through R, the
/// two end up directly connected, and the one through R is closed.
#[tokio::test]
async fn two_nodes_behind_a_relay_end_up_directly_connected() {
    let (r, _r_events, r_addr) = relay();
    // Neither A nor B goes into R's peer table: R would hand out the loopback
    // address they listen on, which on this machine reaches them directly,
    // and they would never need to punch. Behind a router that address would
    // not work from outside.
    let behind_a_router = || NodeConfig {
        nat: true,
        dht_server: false,
        ..local_config(QUIC, vec![r_addr.clone()])
    };
    let (b, mut b_events) = spawn(behind_a_router()).unwrap();
    wait_for(&mut b_events, reserved_on(r.peer_id())).await;

    let (a, mut a_events) = spawn(behind_a_router()).unwrap();
    let (a_id, b_id) = (a.peer_id(), b.peer_id());
    // What A offers B to punch to is the address R sees it at: A learns it
    // when R identifies itself, before R's announcement arrives.
    wait_for(
        &mut a_events,
        |e| matches!(e, NetEvent::PeerInfo { peer, .. } if *peer == r.peer_id()),
    )
    .await;
    serve_doubling_stage(b_events, a_id);
    a.dial(r_addr.with(Protocol::P2pCircuit).with(Protocol::P2p(b_id)));

    // On this PC the two nodes can find each other over loopback before dcutr
    // finishes: there is not always a `Punched` event, but there is a direct connection.
    let only_direct = |links: Vec<bool>| !links.is_empty() && links.iter().all(|relayed| !relayed);
    timeout(Duration::from_secs(30), async {
        while !only_direct(a.connections(b_id).await) {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .expect("no direct connection between A and B");

    let out = timeout(Duration::from_secs(10), a.forward(b_id, request(7)))
        .await
        .expect("the stage did not answer")
        .unwrap();
    assert_eq!(out.data, vec![7.0, 4.0, 6.0, 8.0]);

    // The connection through R closes by itself: requests must not be spread
    // over it.
    timeout(Duration::from_secs(5), async {
        while !(only_direct(a.connections(b_id).await) && only_direct(b.connections(a_id).await)) {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("a relayed connection between A and B is still open"));
}

/// A request to a peer that is not connected waits for a direct connection.
/// One through a relay that comes up first must not take it.
#[tokio::test]
async fn a_request_never_takes_a_relayed_connection_that_comes_up_first() {
    let (r, _r_events, r_addr) = relay();
    let key = Keypair::generate_ed25519();
    // B first listens on loopback, and A connects to it there.
    let (b1, mut b1_events) = spawn(NodeConfig {
        keypair: Some(key.clone()),
        dht_server: false,
        ..local_config(QUIC, vec![])
    })
    .unwrap();
    let b_id = b1.peer_id();
    let b_addr = listening(&mut b1_events).await.with(Protocol::P2p(b_id));
    // Out of R's peer table, or B would find A there and dial it directly.
    let (a, mut a_events) = spawn(NodeConfig {
        dht_server: false,
        ..local_config(QUIC, vec![r_addr.clone()])
    })
    .unwrap();
    a.dial(b_addr);
    wait_for(
        &mut a_events,
        |e| matches!(e, NetEvent::PeerInfo { peer, .. } if *peer == b_id),
    )
    .await;

    // B starts again behind a router: the address A knows of it is dead, and
    // R is the only way in.
    drop((b1, b1_events));
    wait_for(
        &mut a_events,
        |e| matches!(e, NetEvent::PeerDisconnected(p) if *p == b_id),
    )
    .await;
    let (_b2, mut b2_events) = spawn(NodeConfig {
        keypair: Some(key),
        nat: true,
        listen: vec![],
        ..local_config(QUIC, vec![r_addr.clone()])
    })
    .unwrap();
    wait_for(&mut b2_events, reserved_on(r.peer_id())).await;

    // A sends B a stage, which redials B at the dead address; meanwhile a
    // connection through R comes up first. A has no `dcutr`: it stays relayed.
    let mut stage = Box::pin(a.forward(b_id, request(0)));
    assert!(futures::poll!(&mut stage).is_pending());
    a.dial(r_addr.with(Protocol::P2pCircuit).with(Protocol::P2p(b_id)));
    timeout(Duration::from_secs(10), async {
        while a.connections(b_id).await != [true] {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("A never got the connection through R");

    // The stage fails because the direct dial does, not on its way through R.
    let err = timeout(Duration::from_secs(30), stage)
        .await
        .expect("the stage hangs")
        .unwrap_err();
    assert!(err.to_string().contains("Failed to dial"), "{err}");
}

/// AutoNAT only trusts peers that see it at a global address: on loopback it
/// never confirms the node as reachable, whatever the peers answer.
#[tokio::test]
async fn a_node_on_loopback_says_it_is_not_reachable_from_outside() {
    common::fast_autonat();
    let (a, mut a_events) = spawn(NodeConfig {
        nat: true,
        ..local_config(QUIC, vec![])
    })
    .unwrap();
    let a_addr = listening(&mut a_events)
        .await
        .with(Protocol::P2p(a.peer_id()));
    let (_b, mut b_events) = spawn(NodeConfig {
        nat: true,
        ..local_config(QUIC, vec![a_addr])
    })
    .unwrap();
    wait_for(
        &mut b_events,
        |e| matches!(e, NetEvent::PeerConnected(p) if *p == a.peer_id()),
    )
    .await;

    // Boot delay 1 s, retry every 2 s: several rounds of probes.
    let reachable = |e: &NetEvent| {
        matches!(e, NetEvent::Reachability(r)
            if r.public == Some(true) || !r.confirmed.is_empty())
    };
    let (a_quiet, b_quiet) = tokio::join!(
        no_event_for(&mut a_events, Duration::from_secs(10), reachable),
        no_event_for(&mut b_events, Duration::from_secs(10), reachable),
    );
    assert!(a_quiet, "A says it is reachable from outside");
    assert!(b_quiet, "B says it is reachable from outside");
}

/// A node with an address that works from outside shares that one, not the
/// loopback address it listens on.
#[tokio::test]
async fn identify_shares_the_external_address_instead_of_loopback() {
    // A documentation address: nothing is ever dialed there.
    let external: Multiaddr = "/ip4/203.0.113.4/udp/4664/quic-v1".parse().unwrap();
    let (a, mut a_events) = spawn(NodeConfig {
        external: vec![external.clone()],
        ..local_config(QUIC, vec![])
    })
    .unwrap();
    let a_addr = listening(&mut a_events)
        .await
        .with(Protocol::P2p(a.peer_id()));
    let (_b, mut b_events) = spawn(local_config(QUIC, vec![a_addr])).unwrap();
    let NetEvent::PeerInfo { addrs, .. } = wait_for(
        &mut b_events,
        |e| matches!(e, NetEvent::PeerInfo { peer, .. } if *peer == a.peer_id()),
    )
    .await
    else {
        unreachable!()
    };
    assert_eq!(addrs, vec![external]);
}

/// Holdings messages as raw bytes: an 8-byte sequence number, then the text.
#[derive(Clone, Default)]
struct RawHoldings;

impl request_response::Codec for RawHoldings {
    type Protocol = StreamProtocol;
    type Request = Vec<u8>;
    type Response = ();

    async fn read_request<T>(&mut self, _: &StreamProtocol, io: &mut T) -> io::Result<Vec<u8>>
    where
        T: AsyncRead + Unpin + Send,
    {
        let mut buf = Vec::new();
        io.take(64 * 1024).read_to_end(&mut buf).await?;
        Ok(buf)
    }

    async fn read_response<T>(&mut self, _: &StreamProtocol, io: &mut T) -> io::Result<()>
    where
        T: AsyncRead + Unpin + Send,
    {
        let mut buf = Vec::new();
        io.take(16).read_to_end(&mut buf).await?;
        Ok(())
    }

    async fn write_request<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
        req: Vec<u8>,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        io.write_all(&req).await?;
        io.close().await
    }

    async fn write_response<T>(&mut self, _: &StreamProtocol, io: &mut T, _: ()) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        io.close().await
    }
}

// The impl that libp2p's derive macro (libp2p-swarm-derive 0.36) generates
// passes on events of uninhabited types (ping's handler takes none),
// which rustc flags as unreachable code. A lint level on the struct does not
// reach the generated impl, so the module scopes it.
#[allow(unreachable_code)]
mod old_node {
    use super::*;

    /// A node that is no IAMule node of this version, or only speaks a part of
    /// it. It answers pings, as IPFS nodes do.
    #[derive(NetworkBehaviour)]
    pub(super) struct OldNode {
        pub(super) identify: identify::Behaviour,
        pub(super) ping: ping::Behaviour,
        pub(super) holdings: request_response::Behaviour<RawHoldings>,
    }
}
use old_node::{OldNode, OldNodeEvent};

#[tokio::test]
async fn a_node_of_another_version_is_not_an_iamule_peer() {
    let (a, mut a_events) = spawn(local_config(QUIC, vec![])).unwrap();
    let a_addr = listening(&mut a_events).await;

    // A node of the previous version: it says it is IAMule, speaks the same
    // holdings protocol and announces that it holds nothing.
    let mut old = libp2p::SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_quic()
        .with_behaviour(|key| OldNode {
            identify: identify::Behaviour::new(
                identify::Config::new("/iamule/0.2.0".into(), key.public())
                    .with_agent_version("iamule/x".into()),
            ),
            ping: ping::Behaviour::default(),
            holdings: request_response::Behaviour::new(
                [(HOLDINGS_PROTOCOL, ProtocolSupport::Full)],
                request_response::Config::default(),
            ),
        })
        .unwrap()
        // It would otherwise close the connection itself as soon as it idles.
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(60)))
        .build();
    let old_id = *old.local_peer_id();
    old.dial(a_addr).unwrap();
    // Every announcement A sends it.
    let (announced_tx, mut announced) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        loop {
            match old.select_next_some().await {
                SwarmEvent::ConnectionEstablished { peer_id, .. } => {
                    let holds_nothing = 1u64.to_le_bytes().to_vec();
                    old.behaviour_mut()
                        .holdings
                        .send_request(&peer_id, holds_nothing);
                }
                SwarmEvent::Behaviour(OldNodeEvent::Holdings(
                    request_response::Event::Message {
                        message: request_response::Message::Request { channel, .. },
                        ..
                    },
                )) => {
                    let _ = old.behaviour_mut().holdings.send_response(channel, ());
                    let _ = announced_tx.send(());
                }
                _ => {}
            }
        }
    });

    // A has the connection, but tells its consumer nothing of it: not that
    // it is connected, nor what it holds, nor its round trip. The same goes
    // for every IPFS node A talks to.
    timeout(Duration::from_secs(10), async {
        while a.connections(old_id).await.is_empty() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the old node never connected to A");
    assert!(
        no_event_for(&mut a_events, Duration::from_secs(5), |e| matches!(e,
            NetEvent::PeerConnected(p) | NetEvent::PeerInfo { peer: p, .. } | NetEvent::Rtt { peer: p, .. }
                if *p == old_id))
        .await,
        "A takes the old node for an IAMule peer"
    );
    assert_eq!(a.connections(old_id).await, [false], "the old node left");
    assert!(
        announced.try_recv().is_err(),
        "A announced its holdings to the old node"
    );
    drop(a);
}

/// A node dials the nodes it saw on earlier runs, by itself; a stale
/// address among them only fails its own dial.
#[tokio::test]
async fn a_node_dials_the_nodes_it_remembers() {
    let (b, mut b_events) = spawn(local_config(QUIC, vec![])).unwrap();
    let b_id = b.peer_id();
    let b_addr = listening(&mut b_events).await.with(Protocol::P2p(b_id));
    // A node gone since: nobody listens there any more.
    let gone = free_quic_addr().with(Protocol::P2p(PeerId::random()));
    let (_a, mut a_events) = spawn(NodeConfig {
        remembered: vec![gone, b_addr],
        ..local_config(QUIC, vec![])
    })
    .unwrap();
    wait_for(
        &mut a_events,
        |e| matches!(e, NetEvent::PeerConnected(p) if *p == b_id),
    )
    .await;
}

/// The IPFS DHT of these tests: a libp2p node on loopback serving
/// `/ipfs/kad/1.0.0`, as the nodes of Amino do.
#[derive(NetworkBehaviour)]
struct AminoNode {
    identify: identify::Behaviour,
    kad: kad::Behaviour<kad::store::MemoryStore>,
}

/// What the test asks of its Amino node.
enum AminoCall {
    /// Puts `peer` at `addr` in its table and runs a FIND_NODE query, which
    /// can only go to `peer`. Answers with the peers that answered.
    FindNode {
        peer: PeerId,
        addr: Multiaddr,
        reply: oneshot::Sender<Vec<PeerId>>,
    },
}

/// What the Amino node of a test saw.
#[derive(Debug)]
enum AminoSaw {
    /// A node announced itself as a provider.
    Provider(PeerId),
    /// A node identified itself, offering these protocols.
    Identified(PeerId, Vec<StreamProtocol>),
}

struct FakeAmino {
    /// Its address, with its id.
    addr: Multiaddr,
    calls: mpsc::UnboundedSender<AminoCall>,
    saw: UnboundedReceiver<AminoSaw>,
}

impl FakeAmino {
    async fn start() -> Self {
        Self::start_as(Keypair::generate_ed25519(), QUIC).await
    }

    /// An Amino node with identity `key`, listening on `listen` (QUIC or TCP).
    async fn start_as(key: Keypair, listen: &str) -> Self {
        let mut s = libp2p::SwarmBuilder::with_existing_identity(key)
            .with_tokio()
            .with_tcp(
                libp2p::tcp::Config::default(),
                libp2p::noise::Config::new,
                libp2p::yamux::Config::default,
            )
            .unwrap()
            .with_quic()
            .with_behaviour(|key| {
                let id = key.public().to_peer_id();
                let mut config = kad::Config::new(kad::PROTOCOL_NAME);
                // Provider records come out as events, to be told to the test.
                config.set_record_filtering(kad::StoreInserts::FilterBoth);
                let mut kad =
                    kad::Behaviour::with_config(id, kad::store::MemoryStore::new(id), config);
                kad.set_mode(Some(kad::Mode::Server));
                AminoNode {
                    identify: identify::Behaviour::new(identify::Config::new(
                        "/ipfs/0.1.0".into(),
                        key.public(),
                    )),
                    kad,
                }
            })
            .unwrap()
            .build();
        s.listen_on(listen.parse().unwrap()).unwrap();
        let addr = loop {
            if let SwarmEvent::NewListenAddr { address, .. } = s.select_next_some().await {
                break address.with(Protocol::P2p(*s.local_peer_id()));
            }
        };
        let (calls, mut calls_rx) = mpsc::unbounded_channel();
        let (saw_tx, saw) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            let mut finding = std::collections::HashMap::new();
            loop {
                tokio::select! {
                    call = calls_rx.recv() => match call {
                        Some(AminoCall::FindNode { peer, addr, reply }) => {
                            let kad = &mut s.behaviour_mut().kad;
                            kad.add_address(&peer, addr);
                            finding.insert(kad.get_closest_peers(PeerId::random()), reply);
                        }
                        None => return,
                    },
                    event = s.select_next_some() => match event {
                        SwarmEvent::Behaviour(AminoNodeEvent::Kad(kad::Event::InboundRequest {
                            request: kad::InboundRequest::AddProvider { record: Some(record) },
                        })) => {
                            let provider = record.provider;
                            s.behaviour_mut().kad.store_mut().add_provider(record).unwrap();
                            let _ = saw_tx.send(AminoSaw::Provider(provider));
                        }
                        SwarmEvent::Behaviour(AminoNodeEvent::Kad(
                            kad::Event::OutboundQueryProgressed { id, result, step, .. },
                        )) if step.last => {
                            let peers = match result {
                                kad::QueryResult::GetClosestPeers(Ok(ok)) => ok.peers,
                                kad::QueryResult::GetClosestPeers(Err(
                                    kad::GetClosestPeersError::Timeout { peers, .. },
                                )) => peers,
                                _ => continue,
                            };
                            if let Some(reply) = finding.remove(&id) {
                                let _ = reply.send(peers.into_iter().map(|p| p.peer_id).collect());
                            }
                        }
                        SwarmEvent::Behaviour(AminoNodeEvent::Identify(
                            identify::Event::Received { peer_id, info, .. },
                        )) => {
                            let _ = saw_tx.send(AminoSaw::Identified(peer_id, info.protocols));
                        }
                        _ => {}
                    },
                }
            }
        });
        FakeAmino { addr, calls, saw }
    }

    async fn wait_for(&mut self, pred: impl Fn(&AminoSaw) -> bool) -> AminoSaw {
        timeout(Duration::from_secs(20), async {
            loop {
                let saw = self.saw.recv().await.expect("the Amino node stopped");
                if pred(&saw) {
                    return saw;
                }
            }
        })
        .await
        .expect("timed out waiting on the Amino node")
    }
}

/// A node that joins `amino` and, having no other, gives the loopback
/// address it listens on as its external one, so that its provider record
/// carries an address.
fn amino_node(amino: &FakeAmino) -> (NodeHandle, UnboundedReceiver<NetEvent>) {
    for _ in 0..10 {
        let addr = free_quic_addr();
        let config = NodeConfig {
            amino: vec![amino.addr.clone()],
            external: vec![addr.clone()],
            ..local_config(&addr.to_string(), vec![])
        };
        if let Ok(node) = spawn(config) {
            return node;
        }
    }
    panic!("no free port for the node");
}

fn amino_connected(e: &NetEvent) -> bool {
    matches!(e, NetEvent::Reachability(r) if r.amino.as_ref().is_some_and(|a| a.connected))
}

#[tokio::test]
async fn two_nodes_that_know_nobody_meet_through_the_public_dht() {
    let mut s = FakeAmino::start().await;
    // B is in the DHT before A looks.
    let (b, _b_events) = amino_node(&s);
    let b_id = b.peer_id();
    s.wait_for(|saw| matches!(saw, AminoSaw::Provider(p) if *p == b_id))
        .await;

    let (_a, mut a_events) = amino_node(&s);
    let (mut connected, mut info, mut found) = (false, false, false);
    timeout(Duration::from_secs(30), async {
        while !(connected && info && found) {
            match a_events.recv().await.expect("node stopped") {
                NetEvent::PeerConnected(p) if p == b_id => connected = true,
                NetEvent::PeerInfo { peer, .. } if peer == b_id => info = true,
                NetEvent::Reachability(r) => {
                    found = r.amino.is_some_and(
                        |AminoState {
                             connected, found, ..
                         }| connected && found >= 1,
                    )
                }
                _ => {}
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("connected: {connected}, info: {info}, found: {found}"));
}

/// An RSA identity, as five of the six Amino entry nodes have (their ids start
/// with `Qm`). The fixture is a 2048-bit PKCS#1 key made once with
/// `openssl genrsa -traditional 2048 | openssl rsa -traditional -outform DER`;
/// libp2p reads it as its own protobuf encoding: type RSA (0) and the key.
fn rsa_keypair() -> Keypair {
    let der = include_bytes!("fixtures/amino-rsa.der");
    let len = der.len();
    assert!((128..16384).contains(&len), "{len} needs a two-byte varint");
    // Field 1 (type) = 0; field 2 (data), its length a two-byte varint.
    let mut proto = vec![0x08, 0x00, 0x12];
    proto.extend([(len & 0x7f) as u8 | 0x80, (len >> 7) as u8]);
    proto.extend_from_slice(der);
    Keypair::from_protobuf_encoding(&proto).expect("an RSA identity")
}

/// A joins an Amino entry node with an RSA identity over `listen`'s transport.
async fn joins_an_rsa_entry_node(listen: &str) {
    let s = FakeAmino::start_as(rsa_keypair(), listen).await;
    let (_a, mut a_events) = amino_node(&s);
    wait_for(&mut a_events, amino_connected).await;
}

#[tokio::test]
async fn a_node_joins_an_amino_entry_node_with_an_rsa_identity_over_quic() {
    joins_an_rsa_entry_node(QUIC).await;
}

#[tokio::test]
async fn a_node_joins_an_amino_entry_node_with_an_rsa_identity_over_tcp() {
    joins_an_rsa_entry_node("/ip4/127.0.0.1/tcp/0").await;
}

#[tokio::test]
async fn a_node_does_not_answer_queries_of_the_public_dht() {
    let mut s = FakeAmino::start().await;
    let (a, mut a_events) = amino_node(&s);
    let a_id = a.peer_id();
    let a_addr = listening(&mut a_events).await;
    wait_for(&mut a_events, amino_connected).await;

    // A does not even offer the protocol...
    let AminoSaw::Identified(_, protocols) = s
        .wait_for(|saw| matches!(saw, AminoSaw::Identified(p, _) if *p == a_id))
        .await
    else {
        unreachable!()
    };
    assert!(!protocols.contains(&kad::PROTOCOL_NAME), "{protocols:?}");
    // ...and a query sent to it gets no answer.
    let (reply, answered) = oneshot::channel();
    s.calls
        .send(AminoCall::FindNode {
            peer: a_id,
            addr: a_addr,
            reply,
        })
        .unwrap();
    let answered = timeout(Duration::from_secs(20), answered)
        .await
        .expect("the query never ended")
        .unwrap();
    assert!(!answered.contains(&a_id), "A answered a FIND_NODE");
}

/// How many requests of each kind the nodes of a fake Amino were sent.
#[derive(Default)]
struct AminoLoad {
    find_node: std::sync::atomic::AtomicUsize,
    get_providers: std::sync::atomic::AtomicUsize,
    add_provider: std::sync::atomic::AtomicUsize,
    /// The nodes whose own bootstrap is over.
    bootstrapped: std::sync::atomic::AtomicUsize,
    /// Which node of the fake Amino had a connection from which peer.
    reached: std::sync::Mutex<std::collections::HashSet<(usize, PeerId)>>,
}

/// How many requests of each kind, at one moment.
#[derive(Debug, Clone, Copy)]
struct Sent {
    find_node: usize,
    get_providers: usize,
    add_provider: usize,
}

impl AminoLoad {
    fn now(&self) -> Sent {
        use std::sync::atomic::Ordering::Relaxed;
        Sent {
            find_node: self.find_node.load(Relaxed),
            get_providers: self.get_providers.load(Relaxed),
            add_provider: self.add_provider.load(Relaxed),
        }
    }

    /// How many nodes of the fake Amino `peer` had a connection to.
    fn reached_by(&self, peer: PeerId) -> usize {
        let reached = self.reached.lock().unwrap();
        reached.iter().filter(|(_, p)| *p == peer).count()
    }

    /// What was sent once no request has come for a whole second.
    async fn quiet(&self) -> Sent {
        let mut before = None;
        timeout(Duration::from_secs(60), async {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                let now = self.now();
                if before.is_some_and(|b: Sent| {
                    (b.find_node, b.get_providers, b.add_provider)
                        == (now.find_node, now.get_providers, now.add_provider)
                }) {
                    return now;
                }
                before = Some(now);
            }
        })
        .await
        .expect("the fake Amino never went quiet")
    }
}

/// A fake Amino of `n` nodes on loopback that all know each other, once
/// each has run the bootstrap kad starts by itself as its table fills.
/// Returns the address of one of them, the entry node, and what they are
/// sent.
async fn fake_amino_network(n: usize) -> (Multiaddr, std::sync::Arc<AminoLoad>) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut swarms = Vec::new();
    let mut addrs = Vec::new();
    for _ in 0..n {
        let mut s = libp2p::SwarmBuilder::with_new_identity()
            .with_tokio()
            .with_quic()
            .with_behaviour(|key| {
                let id = key.public().to_peer_id();
                let mut config = kad::Config::new(kad::PROTOCOL_NAME);
                config.set_periodic_bootstrap_interval(None);
                let mut kad =
                    kad::Behaviour::with_config(id, kad::store::MemoryStore::new(id), config);
                kad.set_mode(Some(kad::Mode::Server));
                AminoNode {
                    identify: identify::Behaviour::new(identify::Config::new(
                        "/ipfs/0.1.0".into(),
                        key.public(),
                    )),
                    kad,
                }
            })
            .unwrap()
            .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(60)))
            .build();
        s.listen_on(QUIC.parse().unwrap()).unwrap();
        let addr = loop {
            if let SwarmEvent::NewListenAddr { address, .. } = s.select_next_some().await {
                break address;
            }
        };
        addrs.push((*s.local_peer_id(), addr));
        swarms.push(s);
    }
    for s in &mut swarms {
        for (peer, addr) in &addrs {
            if peer != s.local_peer_id() {
                s.behaviour_mut().kad.add_address(peer, addr.clone());
            }
        }
    }
    let load = std::sync::Arc::new(AminoLoad::default());
    for (index, mut s) in swarms.into_iter().enumerate() {
        let load = load.clone();
        tokio::spawn(async move {
            loop {
                let counter = match s.select_next_some().await {
                    SwarmEvent::Behaviour(AminoNodeEvent::Kad(kad::Event::InboundRequest {
                        request,
                    })) => match request {
                        kad::InboundRequest::FindNode { .. } => &load.find_node,
                        kad::InboundRequest::GetProvider { .. } => &load.get_providers,
                        kad::InboundRequest::AddProvider { .. } => &load.add_provider,
                        _ => continue,
                    },
                    SwarmEvent::Behaviour(AminoNodeEvent::Kad(
                        kad::Event::OutboundQueryProgressed {
                            result: kad::QueryResult::Bootstrap(_),
                            step,
                            ..
                        },
                    )) if step.last => &load.bootstrapped,
                    SwarmEvent::ConnectionEstablished { peer_id, .. } => {
                        load.reached.lock().unwrap().insert((index, peer_id));
                        continue;
                    }
                    _ => continue,
                };
                counter.fetch_add(1, Relaxed);
            }
        });
    }
    // Each node bootstraps once, as the others go into its table: a lookup
    // may wait seconds on a peer, so quiet alone does not say it is over.
    timeout(Duration::from_secs(60), async {
        while load.bootstrapped.load(Relaxed) < n {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .expect("the fake Amino never finished bootstrapping");
    let (entry, addr) = addrs.swap_remove(0);
    (addr.with(Protocol::P2p(entry)), load)
}

/// A node that joins Amino neither keeps the IPFS nodes it meets in its table
/// nor bootstraps: the FIND_NODE requests of a bootstrap, its own and kad's
/// by itself once more after it, each went to every node of the network.
/// What is left is its search for IAMule nodes, which asks each node once.
#[tokio::test]
async fn joining_amino_runs_no_bootstrap_through_it() {
    const NODES: usize = 30;
    let (entry, load) = fake_amino_network(NODES).await;
    let before = load.quiet().await;
    let Some(Protocol::P2p(entry_id)) = entry.iter().last() else {
        unreachable!()
    };
    // The entry node in the farthest bucket: kad's bootstrap then has no
    // other bucket to refresh, one lookup of its own id and nothing more.
    let keypair = loop {
        let key = Keypair::generate_ed25519();
        let distance = kad::KBucketKey::from(key.public().to_peer_id())
            .distance(&kad::KBucketKey::from(entry_id));
        if distance.ilog2() == Some(255) {
            break key;
        }
    };
    // No external address: it searches, but does not announce itself, which
    // would take a lookup of FIND_NODE requests too.
    let (_a, mut a_events) = spawn(NodeConfig {
        amino: vec![entry],
        keypair: Some(keypair),
        ..local_config(QUIC, vec![])
    })
    .unwrap();
    wait_for(&mut a_events, amino_connected).await;
    // The bootstrap kad runs by itself starts half a second after the entry
    // node goes in; the one it ran again after it, once the first was over.
    tokio::time::sleep(Duration::from_secs(3)).await;
    let now = load.now();
    let find_node = now.find_node - before.find_node;
    let get_providers = now.get_providers - before.get_providers;
    assert!(
        (1..=NODES).contains(&get_providers),
        "the search asked {get_providers} times"
    );
    // A bootstrap's lookup asks at least the 20 closest nodes it finds.
    assert!(find_node < 10, "{find_node} FIND_NODE requests");
}

/// A node joining `entry` whose lookups in Amino are cut short at about
/// `budget` requests. With `announce`, it has an address to announce.
fn budget_node(
    entry: &Multiaddr,
    announce: bool,
    budget: u32,
) -> (NodeHandle, UnboundedReceiver<NetEvent>) {
    for _ in 0..10 {
        let addr = free_quic_addr();
        let config = NodeConfig {
            amino: vec![entry.clone()],
            external: if announce { vec![addr.clone()] } else { vec![] },
            amino_budget: Some(budget),
            ..local_config(&addr.to_string(), vec![])
        };
        if let Ok(node) = spawn(config) {
            return node;
        }
    }
    panic!("no free port for the node");
}

/// Lookups cut short still meet: B's announcement and A's search both end
/// at a budget of 8 requests, where on this Amino of 30 nodes a whole
/// lookup waits for the 20 closest to answer, and A still finds B. B tells
/// the peers that answered it before the cut; A asks the same ones first,
/// for both start from the same entry node.
#[tokio::test]
async fn a_search_cut_short_finds_an_announcement_cut_short() {
    const NODES: usize = 30;
    const BUDGET: u32 = 8;
    let (entry, load) = fake_amino_network(NODES).await;
    let before = load.quiet().await;

    let (b, _b_events) = budget_node(&entry, true, BUDGET);
    let b_id = b.peer_id();
    // B announces once its address has settled, 5 s after it starts.
    timeout(Duration::from_secs(20), async {
        while load.now().add_provider == before.add_provider {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .expect("B never announced itself");
    let after_b = load.quiet().await;
    let told = after_b.add_provider - before.add_provider;
    assert!(
        (1..20).contains(&told),
        "B's announcement went to {told} nodes, not those of a lookup cut short"
    );

    let (a, mut a_events) = budget_node(&entry, false, BUDGET);
    timeout(Duration::from_secs(20), async {
        loop {
            match a_events.recv().await.expect("node stopped") {
                NetEvent::Reachability(r) if r.amino.as_ref().is_some_and(|a| a.found >= 1) => {
                    return;
                }
                _ => {}
            }
        }
    })
    .await
    .expect("A never found B");
    wait_for(
        &mut a_events,
        |e| matches!(e, NetEvent::PeerConnected(p) if *p == b_id),
    )
    .await;
    let after_a = load.quiet().await;
    // kad counts a request when it picks the node to ask, dialing it if
    // need be; one cut short drops those not sent yet, but the dial goes
    // on. So every request A's search made reached a node.
    let reached = load.reached_by(a.peer_id());
    assert!(
        reached >= BUDGET as usize,
        "A's search reached {reached} nodes: it never got to {BUDGET} requests"
    );
    // A whole search waits for the 20 closest nodes to answer.
    let answered = after_a.get_providers - after_b.get_providers;
    assert!(
        (1..20).contains(&answered),
        "{answered} nodes answered A's search: it was not cut short"
    );
}

/// A takes a peer that only speaks the holdings protocol, as raw bytes, for
/// an IAMule node. Over a keepalive round, A sends it its announcement again
/// unchanged, and neither that nor the peer's own resent announcements make
/// either side answer or tell its consumer anything new.
#[tokio::test]
async fn a_keepalive_is_the_same_announcement_and_gets_no_echo() {
    let started = std::time::Instant::now();
    let (a, mut a_events) = spawn(local_config(QUIC, vec![])).unwrap();
    let a_addr = listening(&mut a_events).await;
    let mut t = libp2p::SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_quic()
        .with_behaviour(|key| OldNode {
            identify: identify::Behaviour::new(
                identify::Config::new(iamule_net::PROTOCOL_VERSION.into(), key.public())
                    .with_agent_version("iamule/test".into()),
            ),
            ping: ping::Behaviour::default(),
            holdings: request_response::Behaviour::new(
                [(HOLDINGS_PROTOCOL, ProtocolSupport::Full)],
                request_response::Config::default(),
            ),
        })
        .unwrap()
        // T would otherwise close the connection itself, after 10 s idle.
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(120)))
        .build();
    let t_id = *t.local_peer_id();
    t.dial(a_addr).unwrap();
    // Each announcement A sends T, raw; and when to send T's own again.
    let (announced_tx, mut announced) = mpsc::unbounded_channel::<Vec<u8>>();
    let (resend, mut resend_rx) = mpsc::unbounded_channel::<()>();
    let holds_nothing = 1u64.to_le_bytes().to_vec();
    tokio::spawn(async move {
        let mut a_id = None;
        loop {
            tokio::select! {
                Some(()) = resend_rx.recv() => if let Some(a_id) = a_id {
                    t.behaviour_mut().holdings.send_request(&a_id, holds_nothing.clone());
                },
                event = t.select_next_some() => match event {
                    SwarmEvent::ConnectionEstablished { peer_id, .. } => {
                        a_id = Some(peer_id);
                        t.behaviour_mut()
                            .holdings
                            .send_request(&peer_id, holds_nothing.clone());
                    }
                    SwarmEvent::Behaviour(OldNodeEvent::Holdings(
                        request_response::Event::Message {
                            message: request_response::Message::Request { request, channel, .. },
                            ..
                        },
                    )) => {
                        let _ = t.behaviour_mut().holdings.send_response(channel, ());
                        let _ = announced_tx.send(request);
                    }
                    _ => {}
                },
            }
        }
    });

    wait_for(
        &mut a_events,
        |e| matches!(e, NetEvent::PeerInfo { peer, .. } if *peer == t_id),
    )
    .await;
    // A's announcement first: it is still agreeing on a protocol with T, and the
    // burst below could take every stream of the connection before it is written.
    let first = tokio::time::timeout(Duration::from_secs(30), announced.recv())
        .await
        .expect("A never announced itself")
        .unwrap();
    // T's own keepalives: A must not answer them with announcements.
    for _ in 0..5 {
        resend.send(()).unwrap();
    }
    assert!(
        no_event_for(&mut a_events, Duration::from_secs(35), |e| matches!(e,
            NetEvent::PeerInfo { peer, .. } | NetEvent::PeerDisconnected(peer) if *peer == t_id))
        .await,
        "A told its consumer about T again, or lost it"
    );
    let mut got = vec![first];
    while let Ok(message) = announced.try_recv() {
        got.push(message);
    }
    // The first one, and at least one keepalive; and no more than fit in the
    // time since A started (a slow runner may stretch the window over a
    // second keepalive).
    let most = (started.elapsed().as_secs() / iamule_net::KEEPALIVE.as_secs()) as usize + 1;
    assert!(
        (2..=most).contains(&got.len()),
        "A sent T {} announcements, expected 2 to {most}",
        got.len()
    );
    assert!(
        got.iter().all(|message| *message == got[0]),
        "a keepalive is not the same announcement"
    );
    drop(a);
}

/// When the addresses a node shares change, its IAMule peers hear of it at
/// once, not at the next periodic identify minutes later.
#[tokio::test]
async fn peers_hear_at_once_of_a_new_address() {
    let (r1, _r1_events, r1_addr) = relay();
    let (r2, _r2_events, r2_addr) = relay();
    let (b, mut b_events) = spawn(local_config(QUIC, vec![])).unwrap();
    let b_addr = listening(&mut b_events)
        .await
        .with(Protocol::P2p(b.peer_id()));
    // A wants relays: AutoNAT never says a node on loopback is reachable.
    let (a, mut a_events) = spawn(NodeConfig {
        nat: true,
        dht_server: false,
        ..local_config(QUIC, vec![r1_addr, b_addr])
    })
    .unwrap();
    let a_id = a.peer_id();
    let through = |relay: PeerId| {
        move |e: &NetEvent| {
            matches!(e, NetEvent::PeerInfo { peer, addrs, .. } if *peer == a_id
                && addrs.iter().any(|a| a.iter().any(|p| p == Protocol::P2p(relay))))
        }
    };
    // The first reservation also changes the protocols A speaks, which
    // identify tells peers of by itself.
    wait_for(&mut b_events, through(r1.peer_id())).await;

    // A second one changes only its addresses.
    a.dial(r2_addr);
    wait_for(
        &mut a_events,
        |e| matches!(e, NetEvent::Reachability(r) if r.relays.contains(&r2.peer_id())),
    )
    .await;
    wait_for(&mut b_events, through(r2.peer_id())).await;
}

/// The node on this PC (L) with the gateway on, listening on `l_listen`, and
/// a node R that reaches L but no one else: R is not in L's peer table, so a
/// client finds no way to it. R holds `dense(0..4)` and serves the doubling
/// stage until the returned task is aborted.
struct GatewaySetup {
    l: NodeHandle,
    l_events: UnboundedReceiver<NetEvent>,
    /// L's loopback address, with its id.
    l_loopback: Multiaddr,
    /// The addresses L said it listens on before that one.
    l_others: Vec<Multiaddr>,
    r: NodeHandle,
    serving: tokio::task::JoinHandle<()>,
}

async fn gateway_and_hidden_node(l_listen: Vec<Multiaddr>) -> GatewaySetup {
    let (l, mut l_events) = spawn(NodeConfig {
        gateway: Gateway::Serve,
        listen: l_listen,
        ..local_config(QUIC, vec![])
    })
    .unwrap();
    let mut l_others = Vec::new();
    let l_loopback = loop {
        let addr = listening(&mut l_events).await;
        if addr
            .iter()
            .any(|p| p == Protocol::Ip4([127, 0, 0, 1].into()))
        {
            break addr.with(Protocol::P2p(l.peer_id()));
        }
        l_others.push(addr);
    };
    let (r, r_events) = spawn(NodeConfig {
        dht_server: false,
        holdings: Some(dense(0..4)),
        ..local_config(QUIC, vec![l_loopback.clone()])
    })
    .unwrap();
    let serving = serve_doubling_stage(r_events, l.peer_id());
    GatewaySetup {
        l,
        l_events,
        l_loopback,
        l_others,
        r,
        serving,
    }
}

#[tokio::test]
async fn a_client_reaches_a_node_it_cannot_dial_through_the_node_on_its_pc() {
    let GatewaySetup {
        l,
        l_loopback,
        r,
        serving,
        ..
    } = gateway_and_hidden_node(vec![QUIC.parse().unwrap()]).await;
    let r_id = r.peer_id();
    let (c, mut c_events) = spawn(NodeConfig {
        gateway: Gateway::Use,
        dht_server: false,
        ..local_config(QUIC, vec![l_loopback])
    })
    .unwrap();

    let (mut connected, mut info) = (false, false);
    timeout(Duration::from_secs(10), async {
        while !(connected && info) {
            match c_events.recv().await.expect("node stopped") {
                NetEvent::PeerConnected(p) if p == r_id => connected = true,
                NetEvent::PeerInfo { peer, holdings, .. } if peer == r_id => {
                    assert!(connected, "the info on R came before R");
                    assert_eq!(holdings, Some(dense(0..4)));
                    info = true;
                }
                _ => {}
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("connected: {connected}, info: {info}"));

    let out = timeout(Duration::from_secs(10), c.forward(r_id, request(3)))
        .await
        .expect("the stage did not answer")
        .unwrap();
    assert_eq!(out.data, vec![3.0, 4.0, 6.0, 8.0]);
    assert!(
        c.connections(r_id).await.is_empty(),
        "C reached R by itself, not through L"
    );

    // R stops: the task serving its stage holds its events.
    serving.abort();
    drop(r);
    timeout(
        Duration::from_secs(10),
        wait_for(
            &mut c_events,
            |e| matches!(e, NetEvent::PeerDisconnected(p) if *p == r_id),
        ),
    )
    .await
    .expect("C still sees R");
    drop(l);
}

/// A client with the node on its PC sends every stage call through it, even
/// to a node it has a direct connection to: the node quota counts PCs, and the
/// node on the other end sees the PC (the gateway's id), not the client's.
#[tokio::test]
async fn with_a_gateway_every_stage_call_goes_through_it() {
    let GatewaySetup {
        l,
        l_loopback,
        serving,
        ..
    } = gateway_and_hidden_node(vec![QUIC.parse().unwrap()]).await;
    serving.abort();
    // A third node that the gateway sees and the client can also dial.
    let r_addr = free_quic_addr();
    let (r, r_events) = spawn(NodeConfig {
        dht_server: false,
        holdings: Some(dense(0..4)),
        ..local_config(&r_addr.to_string(), vec![l_loopback.clone()])
    })
    .unwrap();
    let r_id = r.peer_id();
    let serving = serve_doubling_stage(r_events, l.peer_id());
    let (c, mut c_events) = spawn(NodeConfig {
        gateway: Gateway::Use,
        dht_server: false,
        ..local_config(QUIC, vec![l_loopback])
    })
    .unwrap();

    // R first shows up through the gateway; then C dials it by itself.
    timeout(
        Duration::from_secs(10),
        wait_for(
            &mut c_events,
            |e| matches!(e, NetEvent::PeerInfo { peer, .. } if *peer == r_id),
        ),
    )
    .await
    .expect("C never saw R through the gateway");
    c.dial(r_addr.with(Protocol::P2p(r_id)));
    timeout(Duration::from_secs(10), async {
        while c.connections(r_id).await.is_empty() {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("C did not connect to R directly");

    // R asserts that the caller is L.
    let out = timeout(Duration::from_secs(10), c.forward(r_id, request(3)))
        .await
        .expect("the stage did not answer")
        .unwrap();
    assert_eq!(out.data, vec![3.0, 4.0, 6.0, 8.0]);
    assert!(!serving.is_finished(), "R saw a caller other than L");
    serving.abort();
}

/// The gateway node measured what each node ran for the clients on its PC, so
/// it is the one that counts it and signs for it.
#[tokio::test]
async fn the_gateway_counts_and_signs_for_the_clients_on_its_pc() {
    let GatewaySetup {
        l,
        l_loopback,
        serving,
        ..
    } = gateway_and_hidden_node(vec![QUIC.parse().unwrap()]).await;
    serving.abort();
    let (r, mut r_events) = spawn(NodeConfig {
        dht_server: false,
        holdings: Some(dense(0..4)),
        ..local_config(QUIC, vec![l_loopback.clone()])
    })
    .unwrap();
    // Answers the calls, and the notice that a turn is over, which has no rows.
    let serving = tokio::spawn(async move {
        while let Some(event) = r_events.recv().await {
            if let NetEvent::StageRequest { request, reply, .. } = event {
                let _ = reply.send(Ok(request.hidden));
            }
        }
    });
    let (c, mut c_events) = spawn(NodeConfig {
        gateway: Gateway::Use,
        dht_server: false,
        ..local_config(QUIC, vec![l_loopback])
    })
    .unwrap();
    let (l_id, r_id) = (l.peer_id(), r.peer_id());
    timeout(
        Duration::from_secs(10),
        wait_for(
            &mut c_events,
            |e| matches!(e, NetEvent::PeerInfo { peer, .. } if *peer == r_id),
        ),
    )
    .await
    .expect("C never saw R through the gateway");

    // 2 layers over 2 rows: 4 layer-tokens.
    timeout(Duration::from_secs(10), c.forward(r_id, request(3)))
        .await
        .expect("the stage did not answer")
        .unwrap();
    assert_eq!(r.ledger().account(&l_id).served, 4);
    assert_eq!(l.ledger().account(&r_id).received, 4);
    assert_eq!(r.ledger().account(&l_id).confirmed, 0, "the turn goes on");

    // Values that are not finite are no work: R counts what it sent, L does not.
    let mut broken = request(3);
    broken.hidden.data[0] = f32::NAN;
    timeout(Duration::from_secs(10), c.forward(r_id, broken))
        .await
        .expect("the stage did not answer")
        .unwrap();
    assert_eq!(r.ledger().account(&l_id).served, 8);
    assert_eq!(l.ledger().account(&r_id).received, 4);

    let mut over = request(3);
    over.hidden = Activations::default();
    timeout(Duration::from_secs(10), c.forward(r_id, over))
        .await
        .expect("the notice was not answered")
        .unwrap();
    timeout(Duration::from_secs(5), async {
        while r.ledger().account(&l_id).confirmed != 4 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the gateway never signed for the work");
    assert_eq!(r.ledger().account(&c.peer_id()), Default::default());
    serving.abort();
}

/// The address this PC goes out to other machines from, if it has one. The
/// socket sends nothing: `connect` only picks the route.
fn lan_ip() -> Option<std::net::Ipv4Addr> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?;
    match socket.local_addr().ok()?.ip() {
        std::net::IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() => Some(ip),
        _ => None,
    }
}

/// Gateway messages as raw bytes, frame included: whatever any node may send.
#[derive(Clone, Default)]
struct RawGateway;

impl request_response::Codec for RawGateway {
    type Protocol = StreamProtocol;
    type Request = Vec<u8>;
    type Response = Vec<u8>;

    async fn read_request<T>(&mut self, _: &StreamProtocol, _: &mut T) -> io::Result<Vec<u8>>
    where
        T: AsyncRead + Unpin + Send,
    {
        Err(io::ErrorKind::Unsupported.into())
    }

    async fn read_response<T>(&mut self, _: &StreamProtocol, io: &mut T) -> io::Result<Vec<u8>>
    where
        T: AsyncRead + Unpin + Send,
    {
        let mut buf = Vec::new();
        io.take(1024 * 1024).read_to_end(&mut buf).await?;
        Ok(buf)
    }

    async fn write_request<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
        req: Vec<u8>,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        io.write_all(&req).await?;
        io.close().await
    }

    async fn write_response<T>(
        &mut self,
        _: &StreamProtocol,
        _: &mut T,
        _: Vec<u8>,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        Err(io::ErrorKind::Unsupported.into())
    }
}

fn framed(body: Vec<u8>) -> Vec<u8> {
    [(body.len() as u32).to_le_bytes().to_vec(), body].concat()
}

/// The gateway's `Peers` request.
fn raw_peers() -> Vec<u8> {
    framed(vec![0])
}

/// The gateway's `Stage` request: one position of layer 0 of model `m` on `peer`.
fn raw_stage(peer: PeerId) -> Vec<u8> {
    let id = peer.to_bytes();
    let mut body = vec![1];
    body.extend_from_slice(&(id.len() as u16).to_le_bytes());
    body.extend_from_slice(&id);
    // The asking PC travels in the stage request itself (`/iamule/stage/0.4.0`),
    // after the gateway's destination peer.
    body.extend_from_slice(&(id.len() as u16).to_le_bytes());
    body.extend_from_slice(&id);
    body.extend_from_slice(&1u64.to_le_bytes()); // session
    body.push(0); // visit
    body.extend_from_slice(&0u32.to_le_bytes()); // offset
    body.extend_from_slice(&0u32.to_le_bytes()); // until
    body.extend_from_slice(&1u16.to_le_bytes());
    body.extend_from_slice(b"m");
    body.extend_from_slice(&0u32.to_le_bytes()); // layers 0..1
    body.extend_from_slice(&1u32.to_le_bytes());
    body.extend_from_slice(&1u32.to_le_bytes()); // 1 x 1
    body.extend_from_slice(&1u32.to_le_bytes());
    body.extend_from_slice(&1.0f32.to_le_bytes());
    framed(body)
}

/// Dials `addr` from a new libp2p node that is no IAMule node, sends it each
/// of `requests` over the gateway protocol and returns the raw answers.
async fn ask_gateway_raw(addr: Multiaddr, requests: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    let mut s = libp2p::SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_quic()
        .with_behaviour(|_| {
            request_response::Behaviour::<RawGateway>::new(
                [(GATEWAY_PROTOCOL, ProtocolSupport::Outbound)],
                request_response::Config::default(),
            )
        })
        .unwrap()
        .build();
    s.dial(addr).unwrap();
    let mut asked = Vec::new();
    let mut answers = std::collections::HashMap::new();
    timeout(Duration::from_secs(10), async {
        while answers.len() < requests.len() {
            match s.select_next_some().await {
                SwarmEvent::ConnectionEstablished { peer_id, .. } if asked.is_empty() => {
                    for req in &requests {
                        asked.push(s.behaviour_mut().send_request(&peer_id, req.clone()));
                    }
                }
                SwarmEvent::Behaviour(request_response::Event::Message {
                    message:
                        request_response::Message::Response {
                            request_id,
                            response,
                        },
                    ..
                }) => {
                    answers.insert(request_id, response);
                }
                SwarmEvent::Behaviour(request_response::Event::OutboundFailure {
                    error, ..
                }) => panic!("the gateway did not answer: {error}"),
                _ => {}
            }
        }
    })
    .await
    .expect("the gateway did not answer in time");
    asked.iter().map(|id| answers.remove(id).unwrap()).collect()
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// [`gateway_and_hidden_node`] with L listening on loopback and on `ip`, an
/// address other machines reach this PC at. Returns once L knows R, with
/// L's address on `ip`.
async fn gateway_on_loopback_and_lan(ip: std::net::Ipv4Addr) -> (GatewaySetup, Multiaddr) {
    let lan: Multiaddr = format!("/ip4/{ip}/udp/0/quic-v1").parse().unwrap();
    let mut setup = gateway_and_hidden_node(vec![QUIC.parse().unwrap(), lan]).await;
    let r_id = setup.r.peer_id();
    let on_lan = |addr: &Multiaddr| addr.iter().any(|p| p == Protocol::Ip4(ip));
    let mut l_lan = setup.l_others.drain(..).find(on_lan);
    let mut knows_r = false;
    timeout(Duration::from_secs(10), async {
        while l_lan.is_none() || !knows_r {
            match setup.l_events.recv().await.expect("node stopped") {
                NetEvent::Listening(addr) if on_lan(&addr) => l_lan = Some(addr),
                NetEvent::PeerInfo { peer, .. } if peer == r_id => knows_r = true,
                _ => {}
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("L on the LAN: {l_lan:?}, knows R: {knows_r}"));
    let l_lan = l_lan.unwrap().with(Protocol::P2p(setup.l.peer_id()));
    (setup, l_lan)
}

/// L listens on loopback and on the address other machines reach this PC
/// at. Over the second, L answers no gateway request, whoever sends it.
#[tokio::test]
async fn the_gateway_is_not_served_to_other_machines() {
    let Some(ip) = lan_ip() else {
        eprintln!("skipped: this PC has no address other than loopback");
        return;
    };
    let (
        GatewaySetup {
            l,
            l_loopback,
            r,
            serving: _serving,
            ..
        },
        l_lan,
    ) = gateway_on_loopback_and_lan(ip).await;
    let r_id = r.peer_id();

    // From this machine, the same request is served: L lists R. This also
    // proves the raw requests are well formed.
    let answers = ask_gateway_raw(l_loopback, vec![raw_peers()]).await;
    assert!(contains(&answers[0], &r_id.to_bytes()), "L does not list R");

    // From the network, L lists no one and runs no stage.
    let answers = ask_gateway_raw(l_lan.clone(), vec![raw_peers(), raw_stage(r_id)]).await;
    assert_eq!(answers[0], framed(vec![0, 0, 0, 0, 0]), "L lists its peers");
    assert!(
        contains(&answers[1], b"the gateway only serves this machine"),
        "L ran the stage: {:?}",
        answers[1]
    );

    // A client that reaches L only from the network does not see R either.
    // It listens on the LAN address too: QUIC dials from the socket it listens on.
    let (c, mut c_events) = spawn(NodeConfig {
        gateway: Gateway::Use,
        dht_server: false,
        ..local_config(&format!("/ip4/{ip}/udp/0/quic-v1"), vec![l_lan])
    })
    .unwrap();
    wait_for(
        &mut c_events,
        |e| matches!(e, NetEvent::PeerConnected(p) if *p == l.peer_id()),
    )
    .await;
    assert!(
        no_event_for(&mut c_events, Duration::from_secs(6), |e| matches!(e,
            NetEvent::PeerConnected(p) | NetEvent::PeerInfo { peer: p, .. } | NetEvent::Rtt { peer: p, .. }
                if *p == r_id))
        .await,
        "C sees R through L"
    );
    timeout(Duration::from_secs(10), c.forward(r_id, request(0)))
        .await
        .expect("the stage hangs")
        .expect_err("C ran a stage on R");
}

/// C, a client on this PC, holds two direct connections to L: one over
/// loopback, one over the LAN (as when the two dial each other at once).
/// Request-response spreads C's gateway requests over both, and L serves
/// them all: C is on this machine whichever connection a request takes.
#[tokio::test]
async fn the_gateway_serves_a_client_on_this_pc_over_any_of_its_connections() {
    let Some(ip) = lan_ip() else {
        eprintln!("skipped: this PC has no address other than loopback");
        return;
    };
    let (
        GatewaySetup {
            l,
            l_loopback,
            r,
            serving: _serving,
            ..
        },
        l_lan,
    ) = gateway_on_loopback_and_lan(ip).await;
    let (l_id, r_id) = (l.peer_id(), r.peer_id());
    // QUIC dials a LAN address from a socket it listens on (any of them,
    // loopback included, so C listens on the LAN only), and a loopback
    // address from a loopback listener or, with none, from a socket of its
    // own: C reaches L from 127.0.0.1 and from the LAN.
    let (c, mut c_events) = spawn(NodeConfig {
        gateway: Gateway::Use,
        dht_server: false,
        ..local_config(&format!("/ip4/{ip}/udp/0/quic-v1"), vec![l_loopback])
    })
    .unwrap();
    wait_for(
        &mut c_events,
        |e| matches!(e, NetEvent::PeerInfo { peer, .. } if *peer == r_id),
    )
    .await;
    c.dial(l_lan);
    timeout(Duration::from_secs(10), async {
        while c.connections(l_id).await != [false, false] {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("C never got a second direct connection to L");

    // Several polls and stages, spread over both connections: R never
    // leaves, and every stage runs.
    let flaps = |e: &NetEvent| matches!(e, NetEvent::PeerDisconnected(p) if *p == r_id);
    let stages = async {
        for offset in 0..8 {
            let out = timeout(Duration::from_secs(10), c.forward(r_id, request(offset)))
                .await
                .expect("the stage did not answer")
                .unwrap_or_else(|e| panic!("stage {offset} failed: {e}"));
            assert_eq!(out.data, vec![offset as f32, 4.0, 6.0, 8.0]);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let (steady, ()) = tokio::join!(
        no_event_for(&mut c_events, Duration::from_secs(8), flaps),
        stages
    );
    assert!(steady, "C lost R while both connections to L were up");
    assert_eq!(c.connections(l_id).await, [false, false]);
}
