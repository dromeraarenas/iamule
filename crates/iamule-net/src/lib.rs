//! IAMule peer-to-peer layer: transport, discovery, latency measurement and the
//! stage protocol that carries activations between peers.
//!
//! [`spawn`] starts a task that owns the libp2p swarm. The caller gets a
//! [`NodeHandle`] to send requests through it and a stream of [`NetEvent`]s,
//! which includes the stage requests other peers send to this node.

pub mod amino;
mod chat;
mod experts;
mod gateway;
mod holdings;
mod identity;
mod lan;
mod lan_only;
mod ledger;
mod limits;
mod links;
mod nat;
mod online;
mod pieces;
mod protocol;
mod receipt;
mod scope;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use futures::StreamExt;
use libp2p::core::muxing::StreamMuxerBox;
use libp2p::core::transport::{ListenerId, Transport as _};
use libp2p::core::{ConnectedPoint, Endpoint, upgrade};
use libp2p::request_response::{
    self, InboundRequestId, OutboundRequestId, ProtocolSupport, ResponseChannel,
};
use libp2p::swarm::dial_opts::{DialOpts, PeerCondition};
use libp2p::swarm::{ConnectionId, NetworkBehaviour, SwarmEvent, behaviour::toggle::Toggle};
use libp2p::{
    StreamProtocol, Swarm, autonat, connection_limits, dcutr, dns, identify, kad, mdns, noise,
    ping, quic, relay, tcp, upnp, yamux,
};
use links::{Closed, DirectOnly, Links, Opened};
use tokio::sync::{mpsc, oneshot};

pub use chat::{
    CHAT_PROTOCOL, ChatChunk, ChatErrorKind, ChatMessage, ChatReply, ChatRequest, FinishReason,
    IMAGE_MARK, MAX_IMAGE_BYTES, MAX_IMAGES, MAX_IMAGES_BYTES,
};
pub use experts::{EXPERTS_PROTOCOL, ExpertRequest, ExpertResponse};
pub use gateway::{GATEWAY_PROTOCOL, GatewayPeer, GatewayRequest, GatewayResponse};
pub use holdings::{
    HOLDINGS_PROTOCOL, Holdings, MAX_DISK_TRAMOS, NO_DISK_MICROS, Next, OFFER_UNIT, Tramo,
};
pub use identity::load_or_create as load_or_create_identity;
pub use ledger::{Account, Ledger, Refused};
pub use libp2p::identity::Keypair;
pub use libp2p::multiaddr::Protocol;
pub use libp2p::{Multiaddr, PeerId};
pub use nat::{AminoState, Reachability, UpnpFailure};
pub use online::Offline;
pub use pieces::{
    MAX_PIECE_CHUNK, PIECE_NOT_STORED, PIECES_BUSY, PIECES_PROTOCOL, PieceRequest, PieceResponse,
    is_pieces_busy,
};
pub use protocol::{
    Activations, CACHE_LOST, MAX_GRID_ROWS, MAX_MESSAGE_BYTES, NO_ROOM_MEMORY, NO_ROOM_QUOTA,
    STAGE_PROTOCOL, StageFailed, StagePositions, StageRequest, StageResponse, is_cache_lost,
    is_no_room_memory, is_no_room_quota, limit_frame_memory, node_said,
};
pub use receipt::{Kind, RECEIPT_PROTOCOL, Receipt};
pub use scope::{MAX_SCOPE_PEERS, Scope};

/// The version of the network, apart from the app's (`Cargo.toml`): raised, to
/// the version of the release that brings it, only when a wire protocol changes
/// in a way older nodes cannot follow, or a release computes differently enough
/// that its nodes should not be mixed with the previous one's. Nodes of
/// different network versions do not take each other for IAMule peers; nodes of
/// different app versions on the same network do.
pub const NETWORK_VERSION: &str = "0.13.0";
/// Protocol version announced over identify: `NETWORK_VERSION` as identify
/// carries it. A node announcing another one is not an IAMule peer.
pub const PROTOCOL_VERSION: &str = "/iamule/0.13.0";
/// Identify's agent version: it only tells a peer this is an IAMule node.
const AGENT: &str = concat!("iamule/", env!("CARGO_PKG_VERSION"));

/// The peer table nodes share, so that knowing one node is enough to find
/// the rest and no node is needed for the others to stay in touch.
const DHT_PROTOCOL: StreamProtocol = StreamProtocol::new("/iamule/kad/0.1.0");
/// How often a disconnected bootstrap peer is dialed again, and the other
/// nodes are asked who else they know.
const REDIAL_EVERY: Duration = Duration::from_secs(30);
/// Asked once per token and node, so their data goes along with the protocol
/// they propose instead of a round trip later. The same on the wire: nodes of
/// any version understand it. Never one that only sends: it would lose the
/// message (see `Config::with_lazy_protocols` in vendor/libp2p-swarm).
static LAZY_PROTOCOLS: &[StreamProtocol] = &[STAGE_PROTOCOL, EXPERTS_PROTOCOL];

/// A connection nothing uses is closed after this long: those to IPFS nodes
/// soon after a query, so as not to load them. Those between IAMule nodes stay
/// up, kept busy by `KEEPALIVE`.
const IDLE_CONNECTION_TIMEOUT: Duration = Duration::from_secs(90);
/// How often a node sends its announcement again to every IAMule peer with a
/// direct connection, which keeps the connection from going idle. The peer
/// takes it as already known: same sequence number.
pub const KEEPALIVE: Duration = Duration::from_secs(30);
/// A stage may need a while to prefill a long prompt on a CPU.
const STAGE_REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
/// Connections one peer may hold with this node at once: a relayed one and the
/// direct ones a hole punch or two simultaneous dials may leave.
const MAX_CONNECTIONS_PER_PEER: u32 = 3;
/// Stage or expert calls under way on one connection, either way: a node computes
/// them one at a time, so a peer gains nothing from more than a few.
const MAX_STAGE_STREAMS: usize = 16;
/// Piece requests under way on one connection: a node serves two at once.
const MAX_PIECES_STREAMS: usize = 8;
/// Piece requests answered at once: what a response holds stays in memory until
/// the peer has read it, or the request times out. A node asks one at a time for
/// each model it fetches.
const MAX_PIECES_IN_HAND: usize = 16;
const MAX_PIECES_IN_HAND_PER_PEER: usize = 4;
/// Holdings messages under way on one connection: sent one at a time.
const MAX_HOLDINGS_STREAMS: usize = 4;
/// Calls of the clients on this PC under way through the gateway.
const MAX_GATEWAY_STREAMS: usize = 32;
/// Addresses taken of what one node announces, as many as an honest one does
/// (`identify` says them in no order): anyone may announce hundreds.
const MAX_DIAL_ADDRS: usize = 20;
/// Peers whose direct addresses are kept to redial them (`direct_addrs`).
const MAX_REMEMBERED_PEERS: usize = 1024;
/// Connections being set up from outside at once: handshakes cost CPU, and a
/// flood of them from fresh identities must not take it all.
const MAX_PENDING_INCOMING: u32 = 64;
/// Connections from outside at once, whoever they are from: many fresh
/// identities with one connection each are bounded too.
const MAX_ESTABLISHED_INCOMING: u32 = 512;
/// How often a stage request waiting for the work loop checks whether its
/// caller still waits for the answer.
const CALLER_CHECK_EVERY: Duration = Duration::from_secs(1);
const HOLDINGS_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// An expert call is one layer of one token: a helper that hangs without
/// closing its connection must not stall generation for minutes.
const EXPERTS_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// A chunk of a piece is a few MiB: long enough for a slow home uplink.
const PIECES_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// How long a question waits for the stream to its coordinator to open.
const CHAT_OPEN_TIMEOUT: Duration = Duration::from_secs(30);
/// How long an IAMule peer may be reached only through a relay, with no word
/// from `dcutr`, before it is reported as such.
const PUNCH_WAIT: Duration = Duration::from_secs(30);
/// How often peers waiting for a punch are checked against `PUNCH_WAIT`.
const PUNCH_CHECK_EVERY: Duration = Duration::from_secs(5);
/// How often a node looks whether its PC still has a network and internet.
const ONLINE_CHECK_EVERY: Duration = Duration::from_secs(10);
/// How often a client asks the node on its PC which nodes it sees. It also
/// keeps the connection between the two from going idle.
const GATEWAY_POLL: Duration = Duration::from_secs(2);
/// What a node serving the gateway answers a stage request from another machine.
const GATEWAY_ONLY_HERE: &str = "the gateway only serves this machine";
/// Why nothing is sent to a PC outside the scope of a question.
const OUT_OF_SCOPE: &str = "not one of the PCs this question may reach";

/// Opens a question to `peer` and sends `request`, once the node's loop has a
/// direct connection to it ready.
async fn open_chat(
    commands: &mpsc::UnboundedSender<Command>,
    mut control: libp2p_stream::Control,
    peer: PeerId,
    request: &ChatRequest,
) -> Result<ChatReply> {
    let (reply, reached) = oneshot::channel();
    commands
        .send(Command::Reach { peer, reply })
        .map_err(|_| anyhow!("node stopped"))?;
    reached
        .await
        .map_err(|_| anyhow!("node stopped"))?
        .map_err(|e| anyhow!(e))?;
    let open = control.open_stream(peer, CHAT_PROTOCOL);
    let stream = tokio::time::timeout(CHAT_OPEN_TIMEOUT, open)
        .await
        .map_err(|_| anyhow!("no stream to {peer} after {CHAT_OPEN_TIMEOUT:?}"))?
        .map_err(|e| NotSent(format!("cannot ask {peer}: {e}")))?;
    ChatReply::ask(peer, stream, request).await
}

pub struct NodeConfig {
    /// Addresses to listen on, e.g. `/ip4/0.0.0.0/udp/0/quic-v1`.
    pub listen: Vec<Multiaddr>,
    /// Peers dialed at startup, and again while they are away if named by id or,
    /// for a client, on this PC (`Gateway::Use`).
    pub bootstrap: Vec<Multiaddr>,
    /// Discover peers on the local network with mDNS.
    pub mdns: bool,
    /// Take part in the peer table nodes share. Off for a short-lived node,
    /// which still asks it but is not listed in it.
    pub dht_server: bool,
    /// The node's identity. `None` generates a new one, so the peer id changes
    /// on every start.
    pub keypair: Option<Keypair>,
    /// What this node holds, announced to every peer over the holdings protocol.
    pub holdings: Option<Holdings>,
    /// Make the node reachable from the internet: AutoNAT, serving as a relay,
    /// reservations on relays and hole punching (`dcutr`).
    pub nat: bool,
    /// Ask the router to open the listening ports.
    pub upnp: bool,
    /// Entry nodes of the IPFS DHT, where IAMule nodes meet. Empty: the node
    /// does not join it.
    pub amino: Vec<Multiaddr>,
    /// Whether the node carries the requests of clients on its PC, or sends its own through it.
    pub gateway: Gateway,
    /// Addresses known in advance to reach this node from outside.
    pub external: Vec<Multiaddr>,
    /// Nodes seen on earlier runs, each address ending in the node's id:
    /// dialed once at startup, never again. One that cannot be reached only
    /// fails its own dial.
    pub remembered: Vec<Multiaddr>,
    /// `Some`: the node talks only to the local network (loopback and private
    /// addresses, and what mDNS finds there) and to the hosts of these
    /// addresses, which its owner wrote; it neither dials nor accepts others.
    pub lan_only: Option<Vec<Multiaddr>>,
    /// About how many requests a lookup in Amino may send. `None`: the one
    /// in `IAMULE_AMINO_BUDGET`, or 60 (`amino::budget`). For tests.
    #[doc(hidden)]
    pub amino_budget: Option<u32>,
    /// What this node and each peer have done for each other, kept by the
    /// caller across runs (`Ledger::load`). Empty by default.
    pub ledger: Ledger,
    /// The same for model pieces, in bytes. Empty by default.
    pub piece_ledger: Ledger,
}

/// How a client on this PC and the node on it share the node's connections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Gateway {
    /// Each process uses its own connections.
    #[default]
    Off,
    /// The node carries the stage and expert requests of clients on its PC.
    Serve,
    /// The client sends its requests through the node on its PC.
    Use,
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            listen: vec![
                "/ip4/0.0.0.0/udp/0/quic-v1"
                    .parse()
                    .expect("valid multiaddr"),
                "/ip4/0.0.0.0/tcp/0".parse().expect("valid multiaddr"),
                "/ip6/::/udp/0/quic-v1".parse().expect("valid multiaddr"),
                "/ip6/::/tcp/0".parse().expect("valid multiaddr"),
            ],
            bootstrap: Vec::new(),
            mdns: true,
            dht_server: true,
            keypair: None,
            holdings: None,
            nat: false,
            upnp: false,
            amino: Vec::new(),
            gateway: Gateway::Off,
            external: Vec::new(),
            remembered: Vec::new(),
            lan_only: None,
            amino_budget: None,
            ledger: Ledger::default(),
            piece_ledger: Ledger::default(),
        }
    }
}

#[derive(Debug)]
pub enum NetEvent {
    Listening(Multiaddr),
    /// An IAMule node of this version has a direct connection to this one:
    /// emitted once it has identified itself over it, not when the
    /// connection opens, so the IPFS nodes and other strangers this node
    /// talks to never show up. A client also hears it of the nodes the
    /// node on its PC sees (`Gateway::Use`).
    PeerConnected(PeerId),
    /// A peer `PeerConnected` announced is gone.
    PeerDisconnected(PeerId),
    /// What is known about an IAMule peer. Two sources feed it: identify (that
    /// the peer is an IAMule node, and where it listens) and the holdings
    /// protocol (what it holds). The event is emitted once the peer has
    /// identified itself and again whenever its holdings change, always with
    /// the latest of both, so a consumer just keeps the last one per peer.
    /// `holdings` is `None` until the peer announces something, and when it
    /// announces that it holds nothing.
    PeerInfo {
        peer: PeerId,
        holdings: Option<Holdings>,
        /// Where the peer says it listens.
        addrs: Vec<Multiaddr>,
    },
    /// An IAMule node of another network version identified itself: it is not
    /// a peer, but a newer one means this node should be updated.
    OtherNetwork {
        peer: PeerId,
        version: String,
    },
    /// An IAMule node of another app version identified itself, of this network or
    /// not. Only a hint: a newer one makes the app ask GitHub for an update sooner.
    OtherApp {
        peer: PeerId,
        version: String,
    },
    /// The round trip to a peer `PeerConnected` announced.
    Rtt {
        peer: PeerId,
        rtt: Duration,
    },
    /// A peer wants this node to run its stage. Answer through `reply`; dropping
    /// it answers with an error.
    StageRequest {
        peer: PeerId,
        request: StageRequest,
        reply: oneshot::Sender<StageResponse>,
    },
    /// A peer wants this node to run experts of one layer. Answer through
    /// `reply`; dropping it answers with an error.
    ExpertRequest {
        peer: PeerId,
        request: ExpertRequest,
        reply: oneshot::Sender<ExpertResponse>,
    },
    /// A peer wants a byte range of a piece this node stores. Answer through
    /// `reply`; dropping it answers with an error.
    PieceRequest {
        peer: PeerId,
        request: PieceRequest,
        reply: oneshot::Sender<PieceResponse>,
    },
    /// A peer asks this node to answer a conversation. Send the answer
    /// through `reply`, ending with `ChatChunk::Done` or `ChatChunk::Error`;
    /// dropping it before then answers with an error. Sending fails, and
    /// `reply.closed()` resolves, once the peer stops waiting: stop then.
    ChatRequest {
        peer: PeerId,
        /// The client runs on this PC: this node accepted its connection from it.
        own: bool,
        request: ChatRequest,
        reply: mpsc::Sender<ChatChunk>,
    },
    /// How others can reach this node, emitted whenever it changes.
    Reachability(Reachability),
    /// This PC lost its network or its internet, or has it back (`None`):
    /// emitted whenever that changes, by a node on the public network that had
    /// reached one outside its local network.
    Offline(Option<Offline>),
    /// How a peer reached through a relay ended up: punched through to a
    /// direct connection, or left with the relayed one only. A node using the
    /// gateway also says `RelayOnly` of a node it sees there and could not
    /// reach itself: until `PeerConnected` comes again, nothing but stage calls
    /// goes to it.
    Link {
        peer: PeerId,
        link: Link,
    },
}

/// The outcome of trying to turn a connection through a relay into a direct one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Link {
    /// `dcutr` opened a direct connection.
    Punched,
    /// Only the connection through the relay is left, which carries no IAMule
    /// traffic. `error` is why punching failed; `None` if `dcutr` never said.
    RelayOnly { error: Option<String> },
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The layer-tokens a stage call asks for: each of its layers over each of its rows.
fn layer_tokens(request: &StageRequest) -> u64 {
    u64::from(request.layers.end.saturating_sub(request.layers.start))
        * u64::from(request.hidden.rows)
}

/// Whether `answer` is the work of `rows` hidden states: as many rows, each of
/// width `cols` (any, if the caller does not know it), the data to match and
/// every value finite. Anything else earns its sender nothing. Made up values
/// of the right shape cannot be told apart here.
fn is_the_work(rows: u32, cols: Option<u32>, answer: &Activations) -> bool {
    answer.rows == rows
        && (rows == 0 || (answer.cols > 0 && cols.is_none_or(|cols| cols == answer.cols)))
        && answer.data.len() as u64 == u64::from(rows) * u64::from(answer.cols)
        && answer.data.iter().all(|x| x.is_finite())
}

/// The stream to a node could not be opened (a connection that had died, say): nothing
/// of the request was sent, so it can be sent again.
#[derive(Debug)]
pub struct NotSent(String);

impl NotSent {
    pub fn new(why: impl Into<String>) -> Self {
        Self(why.into())
    }
}

impl std::fmt::Display for NotSent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NotSent {}

/// Cheap to clone; the node stops when every handle and the event receiver are gone.
#[derive(Clone)]
pub struct NodeHandle {
    peer_id: PeerId,
    commands: mpsc::UnboundedSender<Command>,
    /// Opens the streams questions go over, without the swarm's task.
    chat: libp2p_stream::Control,
    signer: receipt::Signer,
    /// The PCs what goes out through this handle may reach.
    scope: Scope,
}

impl NodeHandle {
    pub fn peer_id(&self) -> PeerId {
        self.peer_id
    }

    /// This node, reaching only what both this handle and `scope` allow: every
    /// question, stage, expert call and layer receipt to another PC is refused
    /// before anything is opened, and the requests that carry a scope say this
    /// one. Pieces of a model carry nothing of a question and are not held to it.
    #[must_use]
    pub fn within(&self, scope: &Scope) -> NodeHandle {
        NodeHandle {
            scope: self.scope.narrowed(scope),
            ..self.clone()
        }
    }

    pub fn scope(&self) -> &Scope {
        &self.scope
    }

    /// Runs `request` on the stage served by `peer` and returns its output.
    pub async fn forward(&self, peer: PeerId, request: StageRequest) -> Result<Activations> {
        self.forward_expecting(peer, request, None).await
    }

    /// As [`NodeHandle::forward`]; `cols` is the width the answer must have to
    /// earn its sender credit, if the caller knows it.
    pub async fn forward_expecting(
        &self,
        peer: PeerId,
        mut request: StageRequest,
        cols: Option<u32>,
    ) -> Result<Activations> {
        request.scope = self.scope.narrowed(&request.scope);
        if !request.scope.allows(&peer) {
            return Err(protocol::stage_failed(peer, OUT_OF_SCOPE.into()));
        }
        let (units, rows) = (layer_tokens(&request), request.hidden.rows);
        let (reply, response) = oneshot::channel();
        self.commands
            .send(Command::Forward {
                peer,
                request,
                reply,
            })
            .map_err(|_| anyhow!("node stopped"))?;
        let answer = response
            .await
            .map_err(|_| anyhow!("node stopped"))?
            .map_err(|said| protocol::stage_failed(peer, said))?;
        if peer != self.peer_id && is_the_work(rows, cols, &answer) {
            self.ledger().receive(peer, units);
        }
        Ok(answer)
    }

    /// Runs the experts in `request` on `peer`. Each output comes with the id
    /// of the expert that produced it; the caller checks them against the request.
    pub async fn experts(
        &self,
        peer: PeerId,
        request: ExpertRequest,
    ) -> Result<Vec<(u32, Activations)>> {
        if !self.scope.allows(&peer) {
            return Err(anyhow!("experts on {peer} refused: {OUT_OF_SCOPE}"));
        }
        let (reply, response) = oneshot::channel();
        self.commands
            .send(Command::Experts {
                peer,
                request,
                reply,
            })
            .map_err(|_| anyhow!("node stopped"))?;
        response
            .await
            .map_err(|_| anyhow!("node stopped"))?
            .map_err(|e| anyhow!("experts on {peer} failed: {e}"))
    }

    /// Asks `peer` for the byte range of a piece in `request`. Needs a direct
    /// connection, like every protocol but chat. The caller checks the bytes.
    pub async fn piece(&self, peer: PeerId, request: PieceRequest) -> Result<Vec<u8>> {
        let (reply, response) = oneshot::channel();
        self.commands
            .send(Command::Piece {
                peer,
                request,
                reply,
            })
            .map_err(|_| anyhow!("node stopped"))?;
        response
            .await
            .map_err(|_| anyhow!("node stopped"))?
            .map_err(|e| anyhow!("piece from {peer} failed: {e}"))
    }

    /// Asks `peer` to answer `request`, and returns the answer as it comes.
    ///
    /// Needs a direct connection to `peer`, or a direct address it announced:
    /// a client does not ask through the gateway, so a node only the node on
    /// its PC sees cannot be asked.
    pub async fn chat(&self, peer: PeerId, mut request: ChatRequest) -> Result<ChatReply> {
        request.scope = self.scope.narrowed(&request.scope);
        // Who answers it is a destination too, though `peer` carries it there.
        let mut reached = std::iter::once(peer).chain(request.to);
        if !reached.all(|peer| request.scope.allows(&peer)) {
            return Err(anyhow!("cannot ask {peer}: {OUT_OF_SCOPE}"));
        }
        open_chat(&self.commands, self.chat.clone(), peer, &request).await
    }

    /// What this node and each peer have done for each other.
    pub fn ledger(&self) -> &Ledger {
        &self.signer.ledgers.layers
    }

    /// What this node and each peer have given each other of model pieces.
    pub fn piece_ledger(&self) -> &Ledger {
        &self.signer.ledgers.pieces
    }

    /// As [`NodeHandle::send_receipt`], for the bytes of model pieces `peer` gave.
    pub async fn send_piece_receipt(&self, peer: PeerId, model: &str) -> Result<()> {
        self.signer.send(Kind::Pieces, peer, model, 0).await
    }

    /// Signs and sends `peer` a receipt for everything it has run for this node
    /// that no receipt covered yet, if there is anything. `session` and `model`
    /// are those of the turn that just ended. Best effort: a peer that does not
    /// take it (an older node, or gone) loses nothing, and the next receipt
    /// covers this one's work too.
    pub async fn send_receipt(&self, peer: PeerId, model: &str, session: u64) -> Result<()> {
        if !self.scope.allows(&peer) {
            return Err(anyhow!("no receipt to {peer}: {OUT_OF_SCOPE}"));
        }
        self.signer.send(Kind::Layers, peer, model, session).await
    }

    /// Replaces what this node announces and pushes it to every connected peer
    /// (peers that connect later get it when they do).
    pub fn announce(&self, holdings: Option<Holdings>) {
        let _ = self.commands.send(Command::Announce(holdings));
    }

    /// Dials `addr`. For tests, which need to choose when a node dials whom.
    #[doc(hidden)]
    pub fn dial(&self, addr: Multiaddr) {
        let _ = self.commands.send(Command::Dial(addr));
    }

    /// One entry per open connection to `peer`: whether it goes through a
    /// relay. For tests.
    #[doc(hidden)]
    pub async fn connections(&self, peer: PeerId) -> Vec<bool> {
        let (reply, answer) = oneshot::channel();
        let _ = self.commands.send(Command::Connections { peer, reply });
        answer.await.unwrap_or_default()
    }
}

enum Command {
    Forward {
        peer: PeerId,
        request: StageRequest,
        reply: oneshot::Sender<StageResponse>,
    },
    Respond {
        channel: ResponseChannel<StageResponse>,
        response: StageResponse,
    },
    Experts {
        peer: PeerId,
        request: ExpertRequest,
        reply: oneshot::Sender<ExpertResponse>,
    },
    RespondExperts {
        channel: ResponseChannel<ExpertResponse>,
        response: ExpertResponse,
    },
    Piece {
        peer: PeerId,
        request: PieceRequest,
        reply: oneshot::Sender<PieceResponse>,
    },
    RespondPiece {
        channel: ResponseChannel<PieceResponse>,
        response: PieceResponse,
    },
    /// Gets `peer` ready for a stream of this node's own ([`EventLoop::reach`]).
    Reach {
        peer: PeerId,
        reply: oneshot::Sender<Result<(), String>>,
    },
    Announce(Option<Holdings>),
    Dial(Multiaddr),
    Connections {
        peer: PeerId,
        reply: oneshot::Sender<Vec<bool>>,
    },
}

// The impl that libp2p's derive macro (libp2p-swarm-derive 0.36) generates
// passes on events of uninhabited types (ping's handler takes none),
// which rustc flags as unreachable code. A lint level on the struct does not
// reach the generated impl, so the module scopes it.
#[allow(unreachable_code)]
mod behaviour {
    use super::*;

    #[derive(NetworkBehaviour)]
    pub(super) struct Behaviour {
        /// First, so a connection it denies reaches no other behaviour.
        pub(super) limits: limits::Limits,
        pub(super) identify: nat::Identify,
        pub(super) ping: ping::Behaviour,
        pub(super) mdns: Toggle<mdns::tokio::Behaviour>,
        pub(super) stage: DirectOnly<request_response::Behaviour<protocol::StageCodec>>,
        pub(super) experts: DirectOnly<request_response::Behaviour<experts::ExpertsCodec>>,
        pub(super) pieces: DirectOnly<request_response::Behaviour<pieces::PiecesCodec>>,
        pub(super) holdings: DirectOnly<request_response::Behaviour<holdings::HoldingsCodec>>,
        pub(super) chat: DirectOnly<libp2p_stream::Behaviour>,
        /// Offered only by a node that serves the gateway (`NodeConfig::gateway`).
        pub(super) gateway: DirectOnly<request_response::Behaviour<gateway::GatewayCodec>>,
        pub(super) kad: kad::Behaviour<kad::store::MemoryStore>,
        /// The IPFS DHT, where IAMule nodes first meet (`NodeConfig::amino`).
        pub(super) amino: Toggle<amino::Amino>,
        pub(super) relay_client: relay::client::Behaviour,
        pub(super) relay: Toggle<relay::Behaviour>,
        pub(super) dcutr: Toggle<dcutr::Behaviour>,
        pub(super) autonat: Toggle<autonat::v1::Behaviour>,
        pub(super) upnp: Toggle<upnp::tokio::Behaviour>,
    }
}
use behaviour::{Behaviour, BehaviourEvent};

/// Starts a node on the current tokio runtime.
pub fn spawn(config: NodeConfig) -> Result<(NodeHandle, mpsc::UnboundedReceiver<NetEvent>)> {
    let keypair = config.keypair.unwrap_or_else(Keypair::generate_ed25519);
    let amino_budget = amino::budget(config.amino_budget);
    let reach = lan_only::Reach::new(config.lan_only.as_deref());
    if !config.amino.is_empty() && amino_budget != amino::QUERY_BUDGET {
        tracing::info!(
            amino_budget,
            "Amino: lookups cut short at this many requests"
        );
    }
    // Put together by hand, as the builder's own step would add it outside
    // `Guarded`, where circuit addresses would not be seen.
    let (relay_transport, relay_client) = relay::client::new(keypair.public().to_peer_id());
    let mut swarm = libp2p::SwarmBuilder::with_existing_identity(keypair.clone())
        .with_tokio()
        // Relay, TCP, QUIC and DNS as the builder's own steps make them, put
        // together by hand so that `Guarded` sees every dial and every caller.
        .with_other_transport(|key| {
            let tcp = tcp::tokio::Transport::new(tcp::Config::default())
                .upgrade(upgrade::Version::V1Lazy)
                .authenticate(noise::Config::new(key)?)
                .multiplex(yamux::Config::default())
                .map(|(peer, muxer), _| (peer, StreamMuxerBox::new(muxer)));
            let quic = quic::tokio::Transport::new(quic::Config::new(key))
                .map(|(peer, muxer), _| (peer, StreamMuxerBox::new(muxer)));
            let direct = tcp.or_transport(quic).map(|either, _| either.into_inner());
            let relayed = relay_transport
                .upgrade(upgrade::Version::V1Lazy)
                .authenticate(noise::Config::new(key)?)
                .multiplex(yamux::Config::default())
                .map(|(peer, muxer), _| (peer, StreamMuxerBox::new(muxer)));
            let direct = dns::tokio::Transport::system(direct)?;
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(lan_only::Guarded {
                inner: relayed
                    .or_transport(direct)
                    .map(|either, _| either.into_inner()),
                reach: reach.clone(),
            })
        })?
        .with_behaviour(|key| {
            let peer_id = key.public().to_peer_id();
            let mdns = config
                .mdns
                .then(|| mdns::tokio::Behaviour::new(mdns::Config::default(), peer_id))
                .transpose()?;
            // libp2p only serves as a relay while it knows an external address.
            let relay = config
                .nat
                .then(|| relay::Behaviour::new(peer_id, relay::Config::default()));
            Ok(Behaviour {
                limits: limits::Limits::new(
                    connection_limits::ConnectionLimits::default()
                        .with_max_established_per_peer(Some(MAX_CONNECTIONS_PER_PEER))
                        .with_max_pending_incoming(Some(MAX_PENDING_INCOMING))
                        .with_max_established_incoming(Some(MAX_ESTABLISHED_INCOMING)),
                ),
                relay_client,
                relay: relay.into(),
                dcutr: config.nat.then(|| dcutr::Behaviour::new(peer_id)).into(),
                identify: nat::Identify::new(
                    identify::Config::new(PROTOCOL_VERSION.to_string(), key.public())
                        .with_agent_version(AGENT.to_string()),
                ),
                autonat: config
                    .nat
                    .then(|| autonat::v1::Behaviour::new(peer_id, nat::autonat_config()))
                    .into(),
                upnp: config.upnp.then(searching_for_router).into(),
                kad: {
                    let mut kad = kad::Behaviour::with_config(
                        peer_id,
                        kad::store::MemoryStore::new(peer_id),
                        kad::Config::new(DHT_PROTOCOL),
                    );
                    // Never left to guess: on a LAN or VPN no address is ever
                    // confirmed as public, and the node would stay a client.
                    kad.set_mode(Some(if config.dht_server {
                        kad::Mode::Server
                    } else {
                        kad::Mode::Client
                    }));
                    kad
                },
                amino: (!config.amino.is_empty())
                    .then(|| amino::Amino::new(peer_id, amino_budget))
                    .into(),
                ping: ping::Behaviour::default(),
                mdns: mdns.into(),
                stage: DirectOnly::new(request_response::Behaviour::new(
                    [(STAGE_PROTOCOL, ProtocolSupport::Full)],
                    request_response::Config::default()
                        .with_request_timeout(STAGE_REQUEST_TIMEOUT)
                        .with_max_concurrent_streams(MAX_STAGE_STREAMS),
                )),
                experts: DirectOnly::new(request_response::Behaviour::new(
                    [(EXPERTS_PROTOCOL, ProtocolSupport::Full)],
                    request_response::Config::default()
                        .with_request_timeout(EXPERTS_REQUEST_TIMEOUT)
                        .with_max_concurrent_streams(MAX_STAGE_STREAMS),
                )),
                pieces: DirectOnly::new(request_response::Behaviour::new(
                    [(PIECES_PROTOCOL, ProtocolSupport::Full)],
                    request_response::Config::default()
                        .with_request_timeout(PIECES_REQUEST_TIMEOUT)
                        .with_max_concurrent_streams(MAX_PIECES_STREAMS),
                )),
                holdings: DirectOnly::new(request_response::Behaviour::new(
                    [(HOLDINGS_PROTOCOL, ProtocolSupport::Full)],
                    request_response::Config::default()
                        .with_request_timeout(HOLDINGS_REQUEST_TIMEOUT)
                        .with_max_concurrent_streams(MAX_HOLDINGS_STREAMS),
                )),
                chat: DirectOnly::new(libp2p_stream::Behaviour::new()),
                // A node that does not serve it does not offer it: a client
                // only asks a node that does.
                gateway: DirectOnly::new(request_response::Behaviour::new(
                    [(
                        GATEWAY_PROTOCOL,
                        if config.gateway == Gateway::Serve {
                            ProtocolSupport::Full
                        } else {
                            ProtocolSupport::Outbound
                        },
                    )],
                    request_response::Config::default()
                        .with_request_timeout(STAGE_REQUEST_TIMEOUT)
                        .with_max_concurrent_streams(MAX_GATEWAY_STREAMS),
                )),
            })
        })?
        .with_swarm_config(|cfg| {
            cfg.with_idle_connection_timeout(IDLE_CONNECTION_TIMEOUT)
                .with_lazy_protocols(LAZY_PROTOCOLS)
        })
        .build();

    for addr in config.listen {
        let ipv6 = addr
            .iter()
            .next()
            .is_some_and(|p| matches!(p, Protocol::Ip6(_)));
        if let Err(e) = swarm.listen_on(addr.clone()) {
            // A PC without IPv6 must still start, on IPv4.
            if !ipv6 {
                return Err(e.into());
            }
            tracing::warn!(%addr, "cannot listen on IPv6: {e}");
        }
    }
    for addr in config.external {
        swarm.add_external_address(addr);
    }
    let amino_entry: Vec<(PeerId, Multiaddr)> = config
        .amino
        .into_iter()
        .filter_map(|addr| match addr.iter().last() {
            Some(Protocol::P2p(peer)) => Some((peer, addr)),
            _ => {
                tracing::warn!(%addr, "Amino entry node without its id ignored");
                None
            }
        })
        .collect();
    // Bootstrap peers named by id are redialed whenever they are away.
    let mut redial: HashMap<PeerId, Vec<Multiaddr>> = HashMap::new();
    let mut own_node = Vec::new();
    for addr in config.bootstrap {
        // Dialed at once, and again while it is away (`dial_own_node`).
        if config.gateway == Gateway::Use
            && nat::is_loopback(&addr)
            && !addr.iter().any(|p| matches!(p, Protocol::P2p(_)))
        {
            own_node.push(addr);
            continue;
        }
        if let Some(Protocol::P2p(peer)) = addr.iter().last()
            && peer != *swarm.local_peer_id()
        {
            redial.entry(peer).or_default().push(addr.clone());
        }
        swarm.dial(addr)?;
    }
    // Nodes seen on earlier runs: each dialed once, at all its addresses.
    // An address gone stale only fails this dial; it never stops the node.
    let me = *swarm.local_peer_id();
    let mut remembered: HashMap<PeerId, Vec<Multiaddr>> = HashMap::new();
    for addr in config.remembered {
        if let Some(Protocol::P2p(peer)) = addr.iter().last()
            && peer != me
            && !redial.contains_key(&peer)
        {
            remembered.entry(peer).or_default().push(addr);
        }
    }
    for (peer, addrs) in remembered {
        let dial = DialOpts::peer_id(peer)
            .condition(PeerCondition::DisconnectedAndNotDialing)
            .addresses(addrs)
            .build();
        if let Err(e) = swarm.dial(dial) {
            tracing::debug!(%peer, "dial of a remembered node failed: {e}");
        }
    }

    let (commands_tx, commands_rx) = mpsc::unbounded_channel();
    let (events_tx, events_rx) = mpsc::unbounded_channel();
    let mut chat = swarm.behaviour().chat.new_control();
    let questions = chat
        .accept(CHAT_PROTOCOL)
        .expect("the chat protocol is accepted once");
    let receipts = chat
        .accept(RECEIPT_PROTOCOL)
        .expect("the receipt protocol is accepted once");
    let signer = receipt::Signer {
        control: chat.clone(),
        keypair,
        ledgers: receipt::Ledgers {
            layers: config.ledger,
            pieces: config.piece_ledger,
        },
    };
    let handle = NodeHandle {
        peer_id: *swarm.local_peer_id(),
        commands: commands_tx,
        chat,
        signer: signer.clone(),
        scope: Scope::Everyone,
    };
    let own = OwnClients::default();
    let relay = chat::Relay {
        me: handle.peer_id,
        commands: handle.commands.downgrade(),
        chat: handle.chat.clone(),
    };
    tokio::spawn(chat::accept(
        questions,
        events_tx.clone(),
        own.clone(),
        relay,
    ));
    tokio::spawn(receipt::accept(
        receipts,
        handle.peer_id,
        signer.ledgers.clone(),
    ));
    let (respond_tx, respond_rx) = mpsc::unbounded_channel();
    tokio::spawn(
        EventLoop {
            swarm,
            events: events_tx,
            respond: respond_tx,
            pending: HashMap::new(),
            pending_experts: HashMap::new(),
            pending_pieces: HashMap::new(),
            holdings: config.holdings,
            holdings_seq: 0,
            resent: HashMap::new(),
            peers: HashMap::new(),
            announced: HashSet::new(),
            links: Links::default(),
            dialed: HashMap::new(),
            redial,
            own_node,
            own_dials: HashSet::new(),
            own_restarted: false,
            reachability: Reachability::default(),
            nat: config.nat,
            relay_candidates: HashMap::new(),
            reservations: HashMap::new(),
            relay_failed: HashSet::new(),
            relay_next: HashMap::new(),
            identified: HashMap::new(),
            unverified_reservations: HashSet::new(),
            waiting_punch: HashMap::new(),
            direct_addrs: HashMap::new(),
            amino_entry,
            amino_search_found: HashMap::new(),
            amino_found: HashSet::new(),
            provided_with: HashSet::new(),
            last_provide: None,
            externals: HashSet::new(),
            externals_since: Instant::now(),
            gateway: config.gateway,
            signer,
            loopback: HashMap::new(),
            own,
            pieces_in_hand: HashMap::new(),
            pending_gateway: HashMap::new(),
            gateway_peer: None,
            polling: None,
            via_gateway: HashMap::new(),
            pending_via_gateway: HashMap::new(),
            unreached: links::Unreached::default(),
            outside: HashMap::new(),
            watch: online::Watch::default(),
            told_offline: None,
        }
        .run(commands_rx, respond_rx),
    );
    Ok((handle, events_rx))
}

/// The UPnP behaviour, asking the router of each local network first. The system
/// is asked for them off the startup path, before each search: it may take
/// seconds to answer.
fn searching_for_router() -> upnp::tokio::Behaviour {
    let logged = std::sync::Mutex::new(None);
    upnp::tokio::Behaviour::searching(move || {
        let lans = lan::find();
        let mut logged = logged.lock().unwrap_or_else(|e| e.into_inner());
        if logged.as_ref() != Some(&lans) {
            if lans.is_empty() {
                tracing::info!(
                    "UPnP: no router known on the local network; searching by multicast"
                );
            }
            for (local, router) in &lans {
                tracing::info!("UPnP: asking the router at {router} from {local}");
            }
            *logged = Some(lans.clone());
        }
        lans
    })
}

/// An IAMule node of this network's version. One of another version may share
/// protocol names with this one and still not understand it.
fn is_iamule(info: &identify::Info) -> bool {
    info.agent_version.starts_with("iamule/") && info.protocol_version == PROTOCOL_VERSION
}

/// The network version an IAMule node of another network announces (identify's
/// agent and protocol versions), if that is what it is.
fn other_network<'a>(agent: &str, protocol: &'a str) -> Option<&'a str> {
    let version = protocol.strip_prefix("/iamule/")?;
    (agent.starts_with("iamule/") && version != NETWORK_VERSION).then_some(version)
}

/// The app version an IAMule node announces in identify's agent, if not this one's.
fn other_app(agent: &str) -> Option<&str> {
    agent
        .strip_prefix("iamule/")
        .filter(|version| *version != env!("CARGO_PKG_VERSION"))
}

fn is_loopback(addr: &Multiaddr) -> bool {
    addr.iter().any(|p| match p {
        Protocol::Ip4(ip) => ip.is_loopback(),
        Protocol::Ip6(ip) => ip.is_loopback(),
        _ => false,
    })
}

/// Whether a connection comes from this machine: not through a relay, and
/// with a loopback address at the other end. Nobody elsewhere can open a
/// connection from a loopback address.
fn from_this_machine(endpoint: &libp2p::core::ConnectedPoint) -> bool {
    let remote = endpoint.get_remote_address();
    !endpoint.is_relayed() && lan_only::one_host(remote) && nat::is_loopback(remote)
}

/// The connections this node accepted from processes on this PC: its owner's.
/// One it dialed does not count, however local the address looks: somebody
/// told it that address.
#[derive(Clone, Default)]
pub(crate) struct OwnClients(Arc<Mutex<HashMap<ConnectionId, PeerId>>>);

impl OwnClients {
    fn opened(&self, connection: ConnectionId, peer: PeerId, endpoint: &ConnectedPoint) {
        if endpoint.is_listener() && from_this_machine(endpoint) {
            self.lock().insert(connection, peer);
        }
    }

    fn closed(&self, connection: ConnectionId) {
        self.lock().remove(&connection);
    }

    pub(crate) fn contains(&self, peer: &PeerId) -> bool {
        self.lock().values().any(|p| p == peer)
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<ConnectionId, PeerId>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// What identify and the holdings protocol have told this node about a peer.
#[derive(Default)]
struct PeerState {
    /// The last round trip measured to the peer over a direct connection.
    rtt: Option<Duration>,
    /// Set by identify: the peer is an IAMule node, listening here.
    addrs: Option<Vec<Multiaddr>>,
    /// Set by the holdings protocol; may arrive before identify.
    holdings: Option<Holdings>,
    /// Sequence number of the announcement `holdings` came from. The state
    /// lives as long as the peer stays connected and starts over when it
    /// reconnects, which is also when the peer's counter may have restarted.
    holdings_seq: Option<u64>,
}

impl PeerState {
    /// Takes an announcement unless it is not newer than the one already held
    /// (messages can overtake each other on different connections). Returns
    /// whether the holdings changed.
    fn accept(&mut self, seq: u64, holdings: Option<Holdings>) -> bool {
        if self.holdings_seq.is_some_and(|held| seq <= held) {
            return false;
        }
        self.holdings_seq = Some(seq);
        let changed = self.holdings != holdings;
        self.holdings = holdings;
        changed
    }
}

struct EventLoop {
    swarm: Swarm<Behaviour>,
    events: mpsc::UnboundedSender<NetEvent>,
    /// Answers to inbound stage requests, sent by the tasks waiting on `reply`.
    respond: mpsc::UnboundedSender<Command>,
    pending: HashMap<OutboundRequestId, oneshot::Sender<StageResponse>>,
    pending_experts: HashMap<OutboundRequestId, oneshot::Sender<ExpertResponse>>,
    pending_pieces: HashMap<OutboundRequestId, oneshot::Sender<PieceResponse>>,
    /// What this node announces, and the sequence number of that announcement.
    holdings: Option<Holdings>,
    holdings_seq: u64,
    /// The announcement last sent again to each peer after it was lost: each is
    /// sent again once, so a peer that never takes it is not asked for ever.
    resent: HashMap<PeerId, u64>,
    /// What is known of each connected peer.
    peers: HashMap<PeerId, PeerState>,
    /// The peers the consumer was told of with `PeerConnected`: IAMule nodes
    /// of this version, with a direct connection, that identified themselves.
    announced: HashSet<PeerId>,
    /// Which connections are direct: only those carry IAMule traffic.
    links: Links,
    /// The direct connections this node dialed itself, and to which peer at
    /// which address: an address proven to work.
    dialed: HashMap<ConnectionId, (PeerId, Multiaddr)>,
    /// Bootstrap peers and their addresses, dialed again while disconnected.
    redial: HashMap<PeerId, Vec<Multiaddr>>,
    /// Using: where the node on this PC listens, given without its name.
    own_node: Vec<Multiaddr>,
    /// The dials of `own_node` on their way.
    own_dials: HashSet<ConnectionId>,
    /// The node on this PC came back over an address that is not loopback, while the
    /// connection to its old process still looks alive: it does not know its owner until
    /// dialed again.
    own_restarted: bool,
    /// How others can reach this node, as last emitted.
    reachability: Reachability,
    /// Whether this node reserves slots on relays and punches (`NodeConfig::nat`).
    nat: bool,
    /// Connected peers that serve as relays: whether each is an IAMule node,
    /// and the addresses to reserve on it at ([`nat::relay_addrs`]).
    relay_candidates: HashMap<PeerId, (bool, Vec<Multiaddr>)>,
    /// The relays this node holds or has asked for a reservation on.
    reservations: HashMap<PeerId, ListenerId>,
    /// Relays whose reservation failed or closed: not asked again until the
    /// next `REDIAL_EVERY`, or a relay that refuses would be asked for ever.
    relay_failed: HashSet<PeerId>,
    /// For each relay, which of its addresses to reserve on next: the next
    /// one after a reservation fails.
    relay_next: HashMap<PeerId, usize>,
    /// Connected peers that identified themselves: whether each is an IAMule
    /// node of this version.
    identified: HashMap<PeerId, bool>,
    /// Peers this node took a reservation from before they identified
    /// themselves: dropped if they turn out not to be IAMule nodes.
    unverified_reservations: HashSet<PeerId>,
    /// Peers reached only through a relay, and since when, while `dcutr` has
    /// not said how punching went.
    waiting_punch: HashMap<PeerId, Instant>,
    /// The addresses each IAMule peer announced, but not its circuits: where a
    /// request dials a peer that is not connected.
    direct_addrs: HashMap<PeerId, Vec<Multiaddr>>,
    /// Amino's entry nodes, added to its table whenever that is empty.
    amino_entry: Vec<(PeerId, Multiaddr)>,
    /// The IAMule nodes each running search in Amino has found so far.
    amino_search_found: HashMap<kad::QueryId, HashSet<PeerId>>,
    /// The IAMule nodes found in Amino.
    amino_found: HashSet<PeerId>,
    /// This node's external addresses when it last announced itself in Amino.
    provided_with: HashSet<Multiaddr>,
    /// When it last did.
    last_provide: Option<Instant>,
    /// Its external addresses as last seen, and since when they are so.
    externals: HashSet<Multiaddr>,
    externals_since: Instant,
    /// Whether this node serves the gateway, uses one, or neither.
    gateway: Gateway,
    /// The connections that come from this machine ([`from_this_machine`]),
    /// and to which peer. A client takes a gateway only from one; the
    /// gateway is served by `own` alone.
    loopback: HashMap<ConnectionId, PeerId>,
    /// Those of them this node accepted.
    own: OwnClients,
    /// The piece requests being answered: each holds its bytes until written.
    pieces_in_hand: HashMap<InboundRequestId, PeerId>,
    /// Serving the gateway: stage requests sent for a client, and where to
    /// send their answers.
    pending_gateway: HashMap<OutboundRequestId, Relayed>,
    /// Using the gateway: the node on this PC that carries this one's requests.
    gateway_peer: Option<PeerId>,
    /// The `Peers` request on its way to the gateway, if any: a slow answer
    /// does not pile up requests.
    polling: Option<OutboundRequestId>,
    /// The nodes the gateway has a direct connection to, as it last said.
    via_gateway: HashMap<PeerId, GatewayPeer>,
    /// Those the consumer was told have no direct connection to this node.
    unreached: links::Unreached,
    /// The direct connections to addresses outside the local network.
    outside: HashMap<ConnectionId, PeerId>,
    /// Whether this PC still has its network and its internet, and what of it
    /// the consumer was told.
    watch: online::Watch,
    told_offline: Option<Offline>,
    /// Stage requests sent through the gateway, and who waits for each.
    pending_via_gateway: HashMap<OutboundRequestId, oneshot::Sender<StageResponse>>,
    /// Its ledgers count what this node answers for its peers; it signs for
    /// what it carries for the clients on its PC.
    signer: receipt::Signer,
}

/// A stage call the gateway carries for a client on its PC. The node on the
/// other end sees this one ask, so this one counts the work and signs for it.
struct Relayed {
    channel: ResponseChannel<GatewayResponse>,
    peer: PeerId,
    rows: u32,
    units: u64,
    /// The model and session of the turn, if the call says it is over.
    over: Option<(String, u64)>,
}

impl EventLoop {
    async fn run(
        mut self,
        mut commands: mpsc::UnboundedReceiver<Command>,
        mut responses: mpsc::UnboundedReceiver<Command>,
    ) {
        let mut handles_alive = true;
        let mut redial = tokio::time::interval(REDIAL_EVERY);
        let mut punch_check = tokio::time::interval(PUNCH_CHECK_EVERY);
        let later = |every| tokio::time::interval_at(tokio::time::Instant::now() + every, every);
        let mut keepalive = later(KEEPALIVE);
        // Amino is joined before anything is announced there: an announcement
        // goes to the nodes in the table when it starts. The first one waits
        // for the external addresses to settle (`provide_if_changed`).
        let amino_on = self.swarm.behaviour().amino.is_enabled();
        let mut last_search = tokio::time::Instant::now();
        if amino_on {
            self.update_reachability(|r| r.amino = Some(AminoState::default()));
            self.search_amino();
        }
        self.externals = self.swarm.external_addresses().cloned().collect();
        self.externals_since = Instant::now();
        let mut amino_search = later(amino::SEARCH_EVERY);
        let mut amino_provide = later(amino::PROVIDE_EVERY);
        let mut provide_check = later(amino::PROVIDE_CHECK_EVERY);
        let mut gateway_poll = tokio::time::interval(GATEWAY_POLL);
        let mut online_check = later(ONLINE_CHECK_EVERY);
        while handles_alive || !self.events.is_closed() {
            tokio::select! {
                _ = redial.tick() => {
                    self.redial_bootstrap();
                    self.relay_failed.clear();
                    self.reserve_relays();
                }
                _ = punch_check.tick() => self.check_punches(),
                _ = keepalive.tick() => self.keep_alive(),
                at = amino_search.tick() => {
                    let found = !self.amino_found.is_empty();
                    let since = at.saturating_duration_since(last_search);
                    if amino::search_due(since, found, self.has_iamule_peer_elsewhere()) {
                        last_search = at;
                        self.search_amino();
                    }
                }
                _ = amino_provide.tick() => self.provide_in_amino(),
                _ = provide_check.tick(), if amino_on => self.provide_if_changed(),
                _ = gateway_poll.tick() => {
                    self.dial_own_node();
                    self.poll_gateway();
                }
                at = online_check.tick(), if amino_on => {
                    if self.check_online() {
                        last_search = at;
                    }
                }
                event = self.swarm.select_next_some() => {
                    self.on_swarm_event(event);
                    self.on_own_addresses();
                }
                command = commands.recv(), if handles_alive => match command {
                    Some(command) => self.on_command(command),
                    None => handles_alive = false,
                },
                Some(command) = responses.recv() => self.on_command(command),
            }
        }
    }

    /// Whether a node of IAMule outside the local network is connected.
    fn has_outside_peer(&self) -> bool {
        (self.outside.values()).any(|peer| self.announced.contains(peer))
    }

    /// Looks whether this PC still has its network and its internet, searching
    /// the public network when only that can tell: `true` if it does.
    fn check_online(&mut self) -> bool {
        let search = self
            .watch
            .look(online::has_route(), self.has_outside_peer(), Instant::now());
        if search {
            self.search_amino();
        }
        self.tell_offline();
        search
    }

    fn tell_offline(&mut self) {
        if self.told_offline != self.watch.offline() {
            self.told_offline = self.watch.offline();
            self.emit(NetEvent::Offline(self.told_offline));
        }
    }

    /// Using, and without a gateway: dials the node on this PC, whatever name it
    /// has now, unless it is connected at that address. Also once it started again.
    fn dial_own_node(&mut self) {
        let connected = self.gateway_peer.is_some() && !self.own_restarted;
        if connected || !self.own_dials.is_empty() {
            return;
        }
        for addr in &self.own_node {
            if !self.own_restarted && self.dialed.values().any(|(_, at)| at == addr) {
                continue;
            }
            let dial = DialOpts::unknown_peer_id().address(addr.clone()).build();
            let id = dial.connection_id();
            match self.swarm.dial(dial) {
                Ok(()) => {
                    self.own_dials.insert(id);
                }
                Err(e) => tracing::debug!(%addr, "dial of the node on this PC skipped: {e}"),
            }
        }
    }

    fn redial_bootstrap(&mut self) {
        let bootstrap: Vec<(PeerId, Vec<Multiaddr>)> = self
            .redial
            .iter()
            .map(|(peer, addrs)| (*peer, addrs.clone()))
            .collect();
        for (peer, addrs) in bootstrap {
            // The node on this PC knows its owner only by a connection over
            // loopback: any other direct one is not enough.
            if self.gateway == Gateway::Use
                && self.links.is_direct(&peer)
                && !self.loopback.values().any(|p| *p == peer)
            {
                let here = addrs.into_iter().filter(nat::is_loopback).collect();
                self.dial(peer, here, "dial of the node on this PC");
            } else {
                self.dial_for_direct(peer, addrs, "redial");
            }
        }
        // Those the gateway sees and this node has not reached: maybe now.
        let unreached = (self.via_gateway.keys())
            .filter(|peer| !self.links.is_direct(peer))
            .copied();
        for peer in self.unreached.retries(unreached) {
            if let Some(addrs) = self.direct_addrs.get(&peer).cloned() {
                self.dial_unreached(peer, addrs);
            }
        }
        self.find_peers();
    }

    /// Dials `peer` at `addrs` unless it already has a direct connection. A
    /// peer reached only through a relay is dialed too, for a direct
    /// connection, but not at its circuits: that would only open another
    /// connection through a relay.
    fn dial_for_direct(&mut self, peer: PeerId, mut addrs: Vec<Multiaddr>, what: &str) {
        if self.links.is_direct(&peer) {
            return;
        }
        if self.swarm.is_connected(&peer) {
            addrs.retain(|a| !nat::is_circuit(a));
        }
        self.dial(peer, addrs, what);
    }

    /// Dials `peer` at `addrs`, even if connected, unless a dial is on its way.
    fn dial(&mut self, peer: PeerId, addrs: Vec<Multiaddr>, what: &str) {
        if addrs.is_empty() {
            return;
        }
        let dial = DialOpts::peer_id(peer)
            .condition(PeerCondition::NotDialing)
            .addresses(addrs)
            .build();
        if let Err(e) = self.swarm.dial(dial) {
            tracing::debug!(%peer, "{what} skipped: {e}");
        }
    }

    /// Asks the nodes this one knows for the nodes they know.
    fn find_peers(&mut self) {
        if self.swarm.connected_peers().next().is_some() {
            let me = *self.swarm.local_peer_id();
            self.swarm.behaviour_mut().kad.get_closest_peers(me);
        }
    }

    /// Connects to every node the query turned up.
    fn on_peers_found(&mut self, found: Vec<kad::PeerInfo>) {
        for kad::PeerInfo { peer_id, addrs } in found {
            if peer_id != *self.swarm.local_peer_id() {
                self.dial_for_direct(peer_id, addrs, "dial of a found peer");
            }
        }
    }

    fn send_holdings(&mut self, peer: PeerId) {
        self.swarm.behaviour_mut().holdings.send_request(
            &peer,
            holdings::HoldingsMessage {
                seq: self.holdings_seq,
                holdings: self.holdings.clone(),
            },
        );
    }

    /// Tells the consumer what is known of `peer`, once it has identified itself
    /// and said what it holds (every node says so as soon as it connects). Not
    /// before: "nothing yet" followed at once by its holdings would look like a
    /// peer that just changed what it holds.
    fn emit_peer_info(&self, peer: PeerId) {
        if let Some(PeerState {
            addrs: Some(addrs),
            holdings,
            holdings_seq: Some(_),
            ..
        }) = self.peers.get(&peer)
        {
            self.emit(NetEvent::PeerInfo {
                peer,
                holdings: holdings.clone(),
                addrs: addrs.clone(),
            });
        }
    }

    fn emit(&self, event: NetEvent) {
        let _ = self.events.send(event);
    }

    /// Changes what is known of how others reach this node, and tells the
    /// consumer if that changed it.
    fn update_reachability(&mut self, change: impl FnOnce(&mut Reachability)) {
        let before = self.reachability.clone();
        change(&mut self.reachability);
        if self.reachability != before {
            self.emit(NetEvent::Reachability(self.reachability.clone()));
        }
    }

    /// Gets `peer` ready for a request, or says why it cannot be. A peer
    /// reached only through a relay is refused: the relay carries no IAMule
    /// traffic. A peer not connected at all is dialed here, at the addresses
    /// it announced that are not circuits. Request-response holds the request
    /// until a direct connection opens (`DirectOnly` hides relayed ones from
    /// it, even one that comes up first), and fails it if a dial fails. Its
    /// own dial is skipped while this one is under way: it could go through a
    /// relay only, and the request would then wait for ever.
    fn reach(&mut self, peer: PeerId) -> Result<(), String> {
        if self.links.is_direct(&peer) {
            return Ok(());
        }
        if self.swarm.is_connected(&peer) {
            return Err(format!("no direct connection to {peer}"));
        }
        let addrs = self.direct_addrs.get(&peer).cloned().unwrap_or_default();
        if addrs.is_empty() {
            return Err(format!("no direct address known for {peer}"));
        }
        // Whatever other dial is under way: it may be one through a relay.
        let dial = DialOpts::peer_id(peer)
            .condition(PeerCondition::Always)
            .addresses(addrs)
            .build();
        self.swarm
            .dial(dial)
            .map_err(|e| format!("cannot dial {peer}: {e}"))
    }

    /// Sends `request` to the stage on `peer`, once [`Self::reach`] has it
    /// ready. Both a request of this node's own and one of a client it
    /// serves the gateway to go this way.
    fn send_stage(
        &mut self,
        peer: PeerId,
        request: StageRequest,
    ) -> Result<OutboundRequestId, String> {
        // Checked again: a request relayed for a client did not go through a handle.
        if !request.scope.allows(&peer) {
            return Err(OUT_OF_SCOPE.into());
        }
        self.reach(peer)?;
        Ok(self
            .swarm
            .behaviour_mut()
            .stage
            .send_request(&peer, request))
    }

    fn on_command(&mut self, command: Command) {
        match command {
            Command::Forward {
                peer,
                request,
                reply,
            } => {
                // A node the gateway reaches: the gateway sends it on, even
                // over a direct connection, so the node sees this PC (the
                // gateway's id) and not this process. The gateway node
                // itself is never in `via_gateway`: those calls go direct.
                if let Some(gateway) = self.gateway_peer
                    && self.via_gateway.contains_key(&peer)
                {
                    let id = self
                        .swarm
                        .behaviour_mut()
                        .gateway
                        .send_request(&gateway, GatewayRequest::Stage { peer, request });
                    self.pending_via_gateway.insert(id, reply);
                    return;
                }
                match self.send_stage(peer, request) {
                    Ok(id) => {
                        self.pending.insert(id, reply);
                    }
                    Err(refused) => {
                        let _ = reply.send(Err(refused));
                    }
                }
            }
            Command::Experts {
                peer,
                request,
                reply,
            } => {
                if let Err(refused) = self.reach(peer) {
                    let _ = reply.send(Err(refused));
                    return;
                }
                let id = self
                    .swarm
                    .behaviour_mut()
                    .experts
                    .send_request(&peer, request);
                self.pending_experts.insert(id, reply);
            }
            Command::RespondExperts { channel, response } => {
                if self
                    .swarm
                    .behaviour_mut()
                    .experts
                    .send_response(channel, response)
                    .is_err()
                {
                    tracing::debug!("experts response dropped: the requester went away");
                }
            }
            Command::Piece {
                peer,
                request,
                reply,
            } => {
                if let Err(refused) = self.reach(peer) {
                    let _ = reply.send(Err(refused));
                    return;
                }
                let id = self
                    .swarm
                    .behaviour_mut()
                    .pieces
                    .send_request(&peer, request);
                self.pending_pieces.insert(id, reply);
            }
            Command::RespondPiece { channel, response } => {
                if self
                    .swarm
                    .behaviour_mut()
                    .pieces
                    .send_response(channel, response)
                    .is_err()
                {
                    tracing::debug!("piece response dropped: the requester went away");
                }
            }
            Command::Announce(holdings) => {
                self.holdings = holdings;
                self.holdings_seq += 1;
                let peers: Vec<PeerId> = self
                    .peers
                    .iter()
                    .filter(|(_, state)| state.addrs.is_some())
                    .map(|(peer, _)| *peer)
                    .collect();
                for peer in peers {
                    self.send_holdings(peer);
                }
            }
            Command::Reach { peer, reply } => {
                let _ = reply.send(self.reach(peer));
            }
            Command::Dial(addr) => {
                if let Err(e) = self.swarm.dial(addr) {
                    tracing::debug!("dial failed: {e}");
                }
            }
            Command::Connections { peer, reply } => {
                let _ = reply.send(self.links.connections_of(&peer));
            }
            Command::Respond { channel, response } => {
                if self
                    .swarm
                    .behaviour_mut()
                    .stage
                    .send_response(channel, response)
                    .is_err()
                {
                    tracing::debug!("stage response dropped: the requester went away");
                }
            }
        }
    }

    fn on_swarm_event(&mut self, event: SwarmEvent<BehaviourEvent>) {
        match event {
            SwarmEvent::NewListenAddr { address, .. } => self.emit(NetEvent::Listening(address)),
            // A peer counts as connected while it has a direct connection, once
            // it said it is an IAMule node; one through a relay carries no
            // IAMule traffic.
            SwarmEvent::ConnectionEstablished {
                peer_id,
                connection_id,
                endpoint,
                ..
            } => {
                self.unreached.ended(connection_id);
                self.own_dials.remove(&connection_id);
                self.own.opened(connection_id, peer_id, &endpoint);
                if nat::is_outside(endpoint.get_remote_address()) {
                    self.outside.insert(connection_id, peer_id);
                }
                let own_node = self.gateway == Gateway::Use
                    && self.loopback.values().any(|peer| *peer == peer_id);
                if from_this_machine(&endpoint) {
                    self.loopback.insert(connection_id, peer_id);
                    self.own_restarted = false;
                } else if own_node && !endpoint.is_relayed() {
                    // Until its old connection is found dead (seconds), this process would
                    // pass for a stranger: closed questions would be refused.
                    self.own_restarted = true;
                    self.dial_own_node();
                }
                // Dialed by this node, not opened by a hole punch (where the
                // address may be a router's mapping that only works for it).
                if let ConnectedPoint::Dialer {
                    address,
                    role_override: Endpoint::Dialer,
                    ..
                } = &endpoint
                    && !endpoint.is_relayed()
                {
                    self.dialed
                        .insert(connection_id, (peer_id, address.clone()));
                }
                match self
                    .links
                    .established(peer_id, connection_id, endpoint.is_relayed())
                {
                    // Not a peer for the consumer until it says it is an
                    // IAMule node (`on_identified`).
                    Opened::FirstDirect => self.direct_opened(peer_id),
                    // One more connection to a peer already connected. It may be the
                    // peer started again (same identity) while the connection to its
                    // old process has not been found dead yet: its counter starts
                    // over, so the next thing it announces is taken whatever its number.
                    Opened::Direct => {
                        if let Some(state) = self.peers.get_mut(&peer_id) {
                            state.holdings_seq = None;
                        }
                        self.direct_opened(peer_id);
                    }
                    // Request-response would spread requests over it too.
                    Opened::Relayed if self.links.is_direct(&peer_id) => {
                        tracing::debug!(%peer_id, "relayed connection to a direct peer closed");
                        self.swarm.close_connection(connection_id);
                    }
                    Opened::Relayed => {
                        tracing::debug!(%peer_id, "connected through a relay");
                        self.waiting_punch
                            .entry(peer_id)
                            .or_insert_with(Instant::now);
                    }
                }
            }
            SwarmEvent::ConnectionClosed {
                peer_id,
                connection_id,
                num_established,
                ..
            } => {
                self.dialed.remove(&connection_id);
                self.outside.remove(&connection_id);
                self.own.closed(connection_id);
                if self.links.closed(peer_id, connection_id) == Closed::LastDirect {
                    self.peers.remove(&peer_id);
                    self.resent.remove(&peer_id);
                    if self.announced.remove(&peer_id) {
                        // Still reached through the gateway: not gone for the
                        // consumer, which now hears what the gateway says of it.
                        match self.via_gateway.get(&peer_id).cloned() {
                            Some(seen) => self.report_via_gateway(&seen, None, false),
                            None => self.emit(NetEvent::PeerDisconnected(peer_id)),
                        }
                    }
                }
                if self.loopback.remove(&connection_id).is_some()
                    && self.gateway_peer == Some(peer_id)
                    && !self.loopback.values().any(|p| *p == peer_id)
                {
                    self.gateway_lost();
                }
                if num_established == 0 {
                    self.peer_gone(peer_id);
                }
            }
            // A round trip through a relay says nothing of the peer. The
            // consumer hears only of peers it was told are connected; the
            // first round trip, often measured before the peer identified
            // itself, is told along with `PeerConnected`.
            SwarmEvent::Behaviour(BehaviourEvent::Ping(ping::Event {
                peer,
                connection,
                result: Ok(rtt),
            })) if !self.links.is_relayed(&connection) => {
                // Kept for the clients this node serves the gateway to.
                if self.links.is_direct(&peer) {
                    self.peers.entry(peer).or_default().rtt = Some(rtt);
                }
                if self.announced.contains(&peer) {
                    self.emit(NetEvent::Rtt { peer, rtt })
                }
            }
            SwarmEvent::Behaviour(BehaviourEvent::Identify(identify::Event::Received {
                peer_id,
                info,
                ..
            })) => self.on_identified(peer_id, info),
            SwarmEvent::Behaviour(BehaviourEvent::Mdns(mdns::Event::Discovered(found))) => {
                // A peer is found once per interface: dial it once, with every
                // address, instead of opening a connection per address.
                let mut by_peer: HashMap<PeerId, Vec<Multiaddr>> = HashMap::new();
                for (peer, addr) in found {
                    self.swarm.add_peer_address(peer, addr.clone());
                    by_peer.entry(peer).or_default().push(addr);
                }
                for (peer, addrs) in by_peer {
                    self.dial_for_direct(peer, addrs, "mdns dial");
                }
            }
            SwarmEvent::Behaviour(BehaviourEvent::Stage(event)) => self.on_stage_event(event),
            SwarmEvent::Behaviour(BehaviourEvent::Experts(event)) => self.on_experts_event(event),
            SwarmEvent::Behaviour(BehaviourEvent::Pieces(event)) => self.on_pieces_event(event),
            SwarmEvent::Behaviour(BehaviourEvent::Holdings(event)) => self.on_holdings_event(event),
            SwarmEvent::Behaviour(BehaviourEvent::Gateway(event)) => self.on_gateway_event(event),
            SwarmEvent::Behaviour(BehaviourEvent::Kad(kad::Event::OutboundQueryProgressed {
                result: kad::QueryResult::GetClosestPeers(Ok(found)),
                ..
            })) => self.on_peers_found(found.peers),
            SwarmEvent::Behaviour(BehaviourEvent::Amino(event)) => self.on_amino_event(event),
            SwarmEvent::Behaviour(BehaviourEvent::Upnp(event)) => self.on_upnp_event(event),
            SwarmEvent::Behaviour(BehaviourEvent::Autonat(autonat::v1::Event::StatusChanged {
                new,
                ..
            })) => {
                self.update_reachability(|r| {
                    r.public = match new {
                        autonat::v1::NatStatus::Public(_) => Some(true),
                        autonat::v1::NatStatus::Private => Some(false),
                        autonat::v1::NatStatus::Unknown => None,
                    }
                });
                self.reserve_relays();
            }
            // The relay client confirms a circuit when the relay takes the
            // reservation: it is reported among the relays, not as an
            // address of this node. Whether relays are needed depends on
            // the confirmed addresses too (`nat::wants_relays`).
            SwarmEvent::ExternalAddrConfirmed { address } if !nat::is_circuit(&address) => {
                self.update_reachability(|r| {
                    if !r.confirmed.contains(&address) {
                        r.confirmed.push(address);
                    }
                });
                self.reserve_relays();
            }
            SwarmEvent::Behaviour(BehaviourEvent::RelayClient(
                relay::client::Event::ReservationReqAccepted {
                    relay_peer_id,
                    renewal: false,
                    ..
                },
            )) if self.reservations.contains_key(&relay_peer_id) => self.update_reachability(|r| {
                if !r.relays.contains(&relay_peer_id) {
                    r.relays.push(relay_peer_id);
                }
            }),
            SwarmEvent::ListenerClosed {
                listener_id,
                reason,
                ..
            } => self.on_listener_closed(listener_id, reason),
            SwarmEvent::Behaviour(BehaviourEvent::Relay(
                relay::Event::ReservationReqAccepted { src_peer_id, .. },
            )) => match self.identified.get(&src_peer_id) {
                Some(true) => {}
                Some(false) => self.refuse_relay_client(src_peer_id),
                None => {
                    self.unverified_reservations.insert(src_peer_id);
                }
            },
            SwarmEvent::Behaviour(BehaviourEvent::Dcutr(dcutr::Event {
                remote_peer_id,
                result,
            })) => self.on_punch(remote_peer_id, result),
            SwarmEvent::ExternalAddrExpired { address } => {
                self.update_reachability(|r| r.confirmed.retain(|a| *a != address));
                self.reserve_relays();
            }
            SwarmEvent::OutgoingConnectionError {
                connection_id,
                peer_id,
                error,
            } => {
                tracing::debug!(?peer_id, "outgoing connection failed: {error}");
                self.own_dials.remove(&connection_id);
                // Only its own dials of the addresses the gateway gave say that a
                // node cannot be reached: anyone can make this one dial others,
                // at addresses that do not answer.
                if let Some(peer) = self.unreached.ended(connection_id)
                    && self.via_gateway.contains_key(&peer)
                    && !self.links.is_direct(&peer)
                {
                    // Without the error: it names every address, and is not shown.
                    self.note_no_direct(peer, None);
                }
            }
            other => tracing::trace!(?other, "swarm event"),
        }
    }

    fn on_identified(&mut self, peer_id: PeerId, info: identify::Info) {
        if let Some(version) = other_app(&info.agent_version) {
            let _ = self.events.send(NetEvent::OtherApp {
                peer: peer_id,
                version: version.to_string(),
            });
        }
        let iamule = is_iamule(&info);
        self.identified.insert(peer_id, iamule);
        if self.unverified_reservations.remove(&peer_id) && !iamule {
            self.refuse_relay_client(peer_id);
        }
        self.note_relay(peer_id, iamule, &info);
        if !iamule {
            tracing::debug!(
                %peer_id,
                agent = %info.agent_version,
                version = %info.protocol_version,
                "not an IAMule node of this version"
            );
            if let Some(version) = other_network(&info.agent_version, &info.protocol_version) {
                let _ = self.events.send(NetEvent::OtherNetwork {
                    peer: peer_id,
                    version: version.to_string(),
                });
            }
            return;
        }
        // Remembered so a request can redial a peer whose connection was
        // closed in the meantime; never through a relay.
        let direct: Vec<Multiaddr> = info
            .listen_addrs
            .iter()
            .filter(|a| !nat::is_circuit(a))
            .take(MAX_DIAL_ADDRS)
            .cloned()
            .collect();
        for addr in &direct {
            self.swarm.add_peer_address(peer_id, addr.clone());
        }
        // Kept after the peer leaves, to redial it; peers that come and go
        // cannot grow it for ever: one no longer connected makes room.
        let mut room = true;
        if self.direct_addrs.len() >= MAX_REMEMBERED_PEERS
            && !self.direct_addrs.contains_key(&peer_id)
        {
            let gone = (self.direct_addrs.keys())
                .find(|p| !self.swarm.is_connected(p))
                .copied();
            // Every remembered peer still here: the newcomer is not kept for a
            // redial, so fresh identities cannot grow the map.
            room = gone.is_some_and(|gone| self.direct_addrs.remove(&gone).is_some());
        }
        if room {
            self.direct_addrs.insert(peer_id, direct);
        }
        // Reached only through a relay: nothing IAMule goes that way. Once a
        // direct connection is up, identify runs on it and gets here again.
        if !self.links.is_direct(&peer_id) {
            return;
        }
        // A long-running node goes into the shared peer table, under the
        // addresses other machines can reach.
        if info.protocols.contains(&DHT_PROTOCOL) {
            // Loopback addresses mean nothing to other machines; they are kept
            // only for a node that has no other.
            let local_only = info.listen_addrs.iter().all(is_loopback);
            for addr in &info.listen_addrs {
                if local_only || !is_loopback(addr) {
                    self.swarm
                        .behaviour_mut()
                        .kad
                        .add_address(&peer_id, addr.clone());
                }
            }
            self.find_peers();
        }
        // A direct connection to an IAMule node: now it is a peer for the
        // consumer, unless it already is one through the gateway. Its first
        // round trip came before this, most likely.
        if self.announced.insert(peer_id) {
            // Again, if it was said to have no direct connection.
            if self.unreached.clear(&peer_id) || !self.via_gateway.contains_key(&peer_id) {
                self.emit(NetEvent::PeerConnected(peer_id));
            }
            if let Some(rtt) = self.peers.get(&peer_id).and_then(|s| s.rtt) {
                self.emit(NetEvent::Rtt { peer: peer_id, rtt });
            }
        }
        // Identify comes again every few minutes, and whenever the peer's
        // addresses change: the consumer hears of it only in the second case.
        let state = self.peers.entry(peer_id).or_default();
        let changed = state.addrs.as_ref() != Some(&info.listen_addrs);
        state.addrs = Some(info.listen_addrs);
        if changed {
            self.emit_peer_info(peer_id);
        }
        // The peer is known to speak IAMule: tell it what we hold.
        self.send_holdings(peer_id);
        // The node on this PC, serving the gateway: it carries this client's
        // requests from now on.
        if self.gateway == Gateway::Use
            && self.gateway_peer.is_none()
            && info.protocols.contains(&GATEWAY_PROTOCOL)
            && self.loopback.values().any(|p| *p == peer_id)
        {
            tracing::debug!(%peer_id, "the node on this PC is the gateway");
            self.gateway_peer = Some(peer_id);
            self.poll_gateway();
        }
    }

    /// Whether a request that came in on `connection` is dropped: it came
    /// through a relay. Its channel is dropped with it, so the sender gets an
    /// error. A second guard: `DirectOnly` already keeps these protocols off
    /// relayed connections.
    fn through_relay(&self, peer: PeerId, connection: ConnectionId, what: &str) -> bool {
        let relayed = self.links.is_relayed(&connection);
        if relayed {
            tracing::debug!(%peer, "{what} through a relay dropped");
        }
        relayed
    }

    fn on_stage_event(&mut self, event: request_response::Event<StageRequest, StageResponse>) {
        use request_response::{Event, Message};
        match event {
            Event::Message {
                peer,
                connection_id,
                message:
                    Message::Request {
                        mut request,
                        channel,
                        ..
                    },
            } => {
                if self.through_relay(peer, connection_id, "stage request") {
                    return;
                }
                request.asker = peer;
                let units = layer_tokens(&request);
                let (reply, answer) = oneshot::channel();
                self.emit(NetEvent::StageRequest {
                    peer,
                    request,
                    reply,
                });
                let respond = self.respond.clone();
                let ledger = self.signer.ledgers.layers.clone();
                tokio::spawn(async move {
                    // A caller that gave up closes `channel`: dropping `answer` then
                    // tells the work loop to skip the call instead of computing it.
                    let gone = async {
                        while channel.is_open() {
                            tokio::time::sleep(CALLER_CHECK_EVERY).await;
                        }
                    };
                    let response = tokio::select! {
                        answer = answer => answer
                            .unwrap_or_else(|_| Err("this node does not serve a stage".into())),
                        () = gone => return,
                    };
                    if response.is_ok() {
                        ledger.serve(peer, units);
                    }
                    let _ = respond.send(Command::Respond { channel, response });
                });
            }
            Event::Message {
                message:
                    Message::Response {
                        request_id,
                        response,
                    },
                ..
            } => self.stage_answered(request_id, response),
            Event::OutboundFailure {
                request_id, error, ..
            } => self.stage_answered(request_id, Err(error.to_string())),
            Event::InboundFailure { peer, error, .. } => {
                tracing::debug!(%peer, "inbound stage request failed: {error}");
            }
            Event::ResponseSent { .. } => {}
        }
    }
}

impl EventLoop {
    /// A direct connection to `peer` is up: no punch is awaited, and the
    /// connections through a relay are closed, or request-response would
    /// spread requests over them too.
    fn direct_opened(&mut self, peer: PeerId) {
        self.waiting_punch.remove(&peer);
        for id in self.links.relayed_of(&peer) {
            self.swarm.close_connection(id);
        }
    }

    /// `peer` has no connection left.
    fn peer_gone(&mut self, peer: PeerId) {
        self.identified.remove(&peer);
        if !self.via_gateway.contains_key(&peer) {
            self.unreached.clear(&peer);
        }
        self.unverified_reservations.remove(&peer);
        self.waiting_punch.remove(&peer);
        self.relay_candidates.remove(&peer);
        self.relay_next.remove(&peer);
        if let Some(listener) = self.reservations.remove(&peer) {
            self.swarm.remove_listener(listener);
            self.update_reachability(|r| r.relays.retain(|p| *p != peer));
            self.reserve_relays();
        }
    }

    /// Notes whether `peer` serves as a relay this node could reserve on.
    fn note_relay(&mut self, peer: PeerId, iamule: bool, info: &identify::Info) {
        let dialed: Vec<Multiaddr> = self
            .dialed
            .values()
            .filter(|(p, _)| *p == peer)
            .map(|(_, addr)| addr.clone())
            .collect();
        let addrs = nat::relay_addrs(&info.listen_addrs, &dialed);
        if info.protocols.contains(&relay::HOP_PROTOCOL_NAME) && !addrs.is_empty() {
            self.relay_candidates.insert(peer, (iamule, addrs));
            self.reserve_relays();
        } else {
            self.relay_candidates.remove(&peer);
        }
    }

    /// While this node cannot be reached from outside, keeps reservations on
    /// up to `MAX_RELAYS` relays, so that others can reach it through them.
    /// Once it can, drops them all.
    fn reserve_relays(&mut self) {
        if !self.nat {
            return;
        }
        if !nat::wants_relays(&self.reachability) {
            for (_, listener) in self.reservations.drain() {
                self.swarm.remove_listener(listener);
            }
            self.update_reachability(|r| r.relays.clear());
            return;
        }
        let candidates: Vec<(PeerId, bool)> = self
            .relay_candidates
            .iter()
            .filter(|(peer, _)| !self.relay_failed.contains(peer))
            .map(|(peer, (iamule, _))| (*peer, *iamule))
            .collect();
        let current: Vec<PeerId> = self.reservations.keys().copied().collect();
        for relay in nat::pick_relays(&candidates, &current, nat::MAX_RELAYS) {
            let addrs = &self.relay_candidates[&relay].1;
            let next = self.relay_next.get(&relay).copied().unwrap_or(0);
            let mut circuit = addrs[next % addrs.len()].clone();
            if !matches!(circuit.iter().last(), Some(Protocol::P2p(_))) {
                circuit.push(Protocol::P2p(relay));
            }
            circuit.push(Protocol::P2pCircuit);
            match self.swarm.listen_on(circuit.clone()) {
                Ok(listener) => {
                    self.reservations.insert(relay, listener);
                }
                Err(e) => {
                    tracing::debug!(%circuit, "cannot reserve on the relay: {e}");
                    self.relay_failed.insert(relay);
                    *self.relay_next.entry(relay).or_default() += 1;
                }
            }
        }
    }

    /// A reservation ended, refused or lost: another relay is sought.
    fn on_listener_closed(&mut self, listener: ListenerId, reason: Result<(), std::io::Error>) {
        let Some(relay) = self
            .reservations
            .iter()
            .find_map(|(relay, id)| (*id == listener).then_some(*relay))
        else {
            return;
        };
        match reason {
            Ok(()) => tracing::debug!(%relay, "reservation closed"),
            Err(e) => {
                tracing::debug!(%relay, "reservation failed: {e}");
                // That address may be what failed: the next time, another.
                *self.relay_next.entry(relay).or_default() += 1;
            }
        }
        self.reservations.remove(&relay);
        self.relay_failed.insert(relay);
        self.update_reachability(|r| r.relays.retain(|p| *p != relay));
        self.reserve_relays();
    }

    /// This node, as a relay, serves only IAMule nodes: otherwise the IPFS
    /// nodes that find it would take its slots.
    fn refuse_relay_client(&mut self, peer: PeerId) {
        tracing::debug!(%peer, "relay reservation of a node that is not IAMule dropped");
        let _ = self.swarm.disconnect_peer_id(peer);
    }

    fn on_punch(&mut self, peer: PeerId, result: Result<ConnectionId, dcutr::Error>) {
        self.waiting_punch.remove(&peer);
        // Only IAMule nodes are reported, as in `check_punches`.
        if self.identified.get(&peer) != Some(&true) {
            return;
        }
        let link = match result {
            Ok(_) => Link::Punched,
            // A direct connection may have come the other way meanwhile.
            Err(_) if self.links.is_direct(&peer) => return,
            Err(e) => Link::RelayOnly {
                error: Some(e.to_string()),
            },
        };
        match link {
            Link::RelayOnly { error } => self.note_no_direct(peer, error),
            link => self.emit(NetEvent::Link { peer, link }),
        }
    }

    /// Reports the IAMule peers left with only a relayed connection for
    /// `PUNCH_WAIT` without `dcutr` saying anything.
    fn check_punches(&mut self) {
        let late: Vec<PeerId> = self
            .waiting_punch
            .iter()
            .filter(|(_, since)| since.elapsed() >= PUNCH_WAIT)
            .map(|(peer, _)| *peer)
            .collect();
        for peer in late {
            self.waiting_punch.remove(&peer);
            if self.identified.get(&peer) == Some(&true) && !self.links.is_direct(&peer) {
                self.note_no_direct(peer, None);
            }
        }
    }

    fn on_upnp_event(&mut self, event: upnp::Event) {
        match event {
            upnp::Event::NewExternalAddr { external_addr, .. } => self.update_reachability(|r| {
                r.upnp = Some(external_addr);
                r.upnp_failed = None;
            }),
            upnp::Event::ExpiredExternalAddr { external_addr, .. } => {
                self.update_reachability(|r| {
                    if r.upnp.as_ref() == Some(&external_addr) {
                        r.upnp = None;
                    }
                })
            }
            upnp::Event::GatewayNotFound => {
                let upnp = self.swarm.behaviour().upnp.as_ref();
                match upnp.and_then(|u| u.search_error()) {
                    Some(error) => tracing::info!("UPnP: no router answered ({error})"),
                    None => tracing::info!("UPnP: no router answered"),
                }
                self.update_reachability(|r| r.upnp_failed = Some(UpnpFailure::NoRouter));
            }
            upnp::Event::NonRoutableGateway => {
                tracing::info!("UPnP: the router is not on the internet itself");
                self.update_reachability(|r| r.upnp_failed = Some(UpnpFailure::NotOnInternet));
            }
            upnp::Event::MappingFailed { local_addr, error } => {
                tracing::info!("UPnP: the router refused to open {local_addr}: {error}");
                self.update_reachability(|r| r.upnp_failed = Some(UpnpFailure::Refused));
            }
        }
    }

    fn on_experts_event(&mut self, event: request_response::Event<ExpertRequest, ExpertResponse>) {
        use request_response::{Event, Message};
        match event {
            Event::Message {
                peer,
                connection_id,
                message:
                    Message::Request {
                        request, channel, ..
                    },
            } => {
                if self.through_relay(peer, connection_id, "experts request") {
                    return;
                }
                let (reply, answer) = oneshot::channel();
                self.emit(NetEvent::ExpertRequest {
                    peer,
                    request,
                    reply,
                });
                let respond = self.respond.clone();
                tokio::spawn(async move {
                    let response = answer
                        .await
                        .unwrap_or_else(|_| Err("this node does not serve experts".into()));
                    let _ = respond.send(Command::RespondExperts { channel, response });
                });
            }
            Event::Message {
                message:
                    Message::Response {
                        request_id,
                        response,
                    },
                ..
            } => {
                if let Some(reply) = self.pending_experts.remove(&request_id) {
                    let _ = reply.send(response);
                }
            }
            Event::OutboundFailure {
                request_id, error, ..
            } => {
                if let Some(reply) = self.pending_experts.remove(&request_id) {
                    let _ = reply.send(Err(error.to_string()));
                }
            }
            Event::InboundFailure { peer, error, .. } => {
                tracing::debug!(%peer, "inbound experts request failed: {error}");
            }
            Event::ResponseSent { .. } => {}
        }
    }

    fn on_pieces_event(&mut self, event: request_response::Event<PieceRequest, PieceResponse>) {
        use request_response::{Event, Message};
        match event {
            Event::Message {
                peer,
                connection_id,
                message:
                    Message::Request {
                        request_id,
                        request,
                        channel,
                    },
            } => {
                if self.through_relay(peer, connection_id, "piece request") {
                    return;
                }
                let theirs = self.pieces_in_hand.values().filter(|p| **p == peer);
                if self.pieces_in_hand.len() >= MAX_PIECES_IN_HAND
                    || theirs.count() >= MAX_PIECES_IN_HAND_PER_PEER
                {
                    let pieces = &mut self.swarm.behaviour_mut().pieces;
                    let _ = pieces.send_response(channel, Err(PIECES_BUSY.into()));
                    return;
                }
                self.pieces_in_hand.insert(request_id, peer);
                let (reply, answer) = oneshot::channel();
                self.emit(NetEvent::PieceRequest {
                    peer,
                    request,
                    reply,
                });
                let respond = self.respond.clone();
                tokio::spawn(async move {
                    let response = answer
                        .await
                        .unwrap_or_else(|_| Err("this node does not serve pieces".into()));
                    let _ = respond.send(Command::RespondPiece { channel, response });
                });
            }
            Event::Message {
                message:
                    Message::Response {
                        request_id,
                        response,
                    },
                ..
            } => {
                if let Some(reply) = self.pending_pieces.remove(&request_id) {
                    let _ = reply.send(response);
                }
            }
            Event::OutboundFailure {
                request_id, error, ..
            } => {
                if let Some(reply) = self.pending_pieces.remove(&request_id) {
                    let _ = reply.send(Err(error.to_string()));
                }
            }
            Event::InboundFailure {
                peer,
                request_id,
                error,
                ..
            } => {
                self.pieces_in_hand.remove(&request_id);
                tracing::debug!(%peer, "inbound piece request failed: {error}");
            }
            Event::ResponseSent { request_id, .. } => {
                self.pieces_in_hand.remove(&request_id);
            }
        }
    }

    fn on_holdings_event(&mut self, event: request_response::Event<holdings::HoldingsMessage, ()>) {
        use request_response::{Event, Message};
        match event {
            Event::Message {
                peer,
                connection_id,
                message:
                    Message::Request {
                        request, channel, ..
                    },
            } => {
                if self.through_relay(peer, connection_id, "holdings announcement") {
                    return;
                }
                // Acknowledged at once. A garbage message never gets here: the
                // codec turns it into an inbound failure.
                let _ = self
                    .swarm
                    .behaviour_mut()
                    .holdings
                    .send_response(channel, ());
                let state = self.peers.entry(peer).or_default();
                let first = state.holdings_seq.is_none();
                if state.accept(request.seq, request.holdings) || first {
                    // Held back until identify has said this is an IAMule node.
                    self.emit_peer_info(peer);
                }
            }
            Event::OutboundFailure { peer, error, .. } => {
                tracing::debug!(%peer, "holdings announcement failed: {error}");
                // Lost on the way (on a connection to a process that is gone, say)
                // while the peer is still connected: it must not be left without
                // knowing what this node holds.
                use request_response::OutboundFailure as Failure;
                let lost = matches!(
                    error,
                    Failure::Timeout | Failure::ConnectionClosed | Failure::Io(_)
                );
                let again = self.resent.get(&peer) != Some(&self.holdings_seq);
                if lost && again && self.links.is_direct(&peer) {
                    self.resent.insert(peer, self.holdings_seq);
                    self.send_holdings(peer);
                }
            }
            Event::InboundFailure { peer, error, .. } => {
                tracing::debug!(%peer, "inbound holdings message rejected: {error}");
            }
            Event::Message {
                message: Message::Response { .. },
                ..
            }
            | Event::ResponseSent { .. } => {}
        }
    }
}

/// The gateway: serving it to the clients on this PC, or using the node on it.
impl EventLoop {
    /// A stage answered (or failed) a request this node sent: for itself, or
    /// for a client it serves the gateway to.
    fn stage_answered(&mut self, request_id: OutboundRequestId, response: StageResponse) {
        if let Some(reply) = self.pending.remove(&request_id) {
            let _ = reply.send(response);
        } else if let Some(call) = self.pending_gateway.remove(&request_id) {
            self.count_relayed(&call, &response);
            self.respond_gateway(call.channel, GatewayResponse::Stage(response));
        }
    }

    /// Counts the work of a call carried for a client, and signs for it once the
    /// turn is over.
    fn count_relayed(&self, call: &Relayed, response: &StageResponse) {
        let peer = call.peer;
        let done = matches!(response, Ok(answer) if is_the_work(call.rows, None, answer));
        if !done || peer == *self.swarm.local_peer_id() {
            return;
        }
        self.signer.ledgers.layers.receive(peer, call.units);
        if let Some((model, session)) = call.over.clone() {
            let signer = self.signer.clone();
            tokio::spawn(async move {
                if let Err(e) = signer.send(Kind::Layers, peer, &model, session).await {
                    tracing::debug!(%peer, "receipt not sent: {e:#}");
                }
            });
        }
    }

    fn respond_gateway(
        &mut self,
        channel: ResponseChannel<GatewayResponse>,
        response: GatewayResponse,
    ) {
        if self
            .swarm
            .behaviour_mut()
            .gateway
            .send_response(channel, response)
            .is_err()
        {
            tracing::debug!("gateway response dropped: the client went away");
        }
    }

    /// The IAMule nodes this node has a direct connection to and has heard
    /// from, but `client`.
    fn gateway_peers(&self, client: PeerId) -> Vec<GatewayPeer> {
        self.peers
            .iter()
            .filter(|(peer, _)| **peer != client && self.links.is_direct(peer))
            .filter_map(|(peer, state)| match state {
                PeerState {
                    addrs: Some(addrs),
                    holdings,
                    holdings_seq: Some(_),
                    rtt,
                } => Some(GatewayPeer {
                    peer: *peer,
                    holdings: holdings.clone(),
                    addrs: addrs.clone(),
                    rtt: *rtt,
                }),
                _ => None,
            })
            .collect()
    }

    /// Serving: a client asks something. Only a client on this machine is
    /// answered in earnest; otherwise this node would carry anybody's traffic
    /// from the internet. A client is on this machine while it holds a
    /// direct connection this node accepted from loopback: the handshake proves who is at the
    /// other end of each connection, so that peer is a process on this PC,
    /// whichever of its connections a request takes (request-response
    /// spreads them over all).
    fn on_gateway_request(
        &mut self,
        client: PeerId,
        request: GatewayRequest,
        channel: ResponseChannel<GatewayResponse>,
    ) {
        let here = self.gateway == Gateway::Serve && self.own.contains(&client);
        if !here {
            tracing::debug!(%client, "gateway request from another machine refused");
        }
        match request {
            GatewayRequest::Peers => {
                let peers = if here {
                    self.gateway_peers(client)
                } else {
                    Vec::new()
                };
                self.respond_gateway(channel, GatewayResponse::Peers(peers));
            }
            GatewayRequest::Stage { .. } if !here => {
                let refused = GatewayResponse::Stage(Err(GATEWAY_ONLY_HERE.into()));
                self.respond_gateway(channel, refused);
            }
            // The node asked learns who the gateway is, not which of the
            // processes on this PC asked it: a request names no one.
            GatewayRequest::Stage { peer, request } => {
                let (rows, units) = (request.hidden.rows, layer_tokens(&request));
                let over = (rows == 0).then(|| (request.model.clone(), request.session));
                match self.send_stage(peer, request) {
                    Ok(id) => {
                        let call = Relayed {
                            channel,
                            peer,
                            rows,
                            units,
                            over,
                        };
                        self.pending_gateway.insert(id, call);
                    }
                    Err(refused) => {
                        self.respond_gateway(channel, GatewayResponse::Stage(Err(refused)));
                    }
                }
            }
        }
    }

    /// Using: asks the gateway which nodes it sees, unless it has not
    /// answered the last time yet.
    fn poll_gateway(&mut self) {
        if let Some(gateway) = self.gateway_peer
            && self.polling.is_none()
        {
            let id = self
                .swarm
                .behaviour_mut()
                .gateway
                .send_request(&gateway, GatewayRequest::Peers);
            self.polling = Some(id);
        }
    }

    /// Using: the gateway listed the nodes it sees. Those this node has not
    /// announced itself (`announced`) are told to the consumer as if they
    /// were connected; a direct connection, once announced, says it all.
    fn on_gateway_peers(&mut self, peers: Vec<GatewayPeer>) {
        let me = *self.swarm.local_peer_id();
        let gateway = self.gateway_peer;
        let fresh: HashMap<PeerId, GatewayPeer> = peers
            .into_iter()
            .filter(|p| p.peer != me && Some(p.peer) != gateway)
            .map(|p| (p.peer, p))
            .collect();
        let before = std::mem::replace(&mut self.via_gateway, fresh);
        for peer in before.keys() {
            if !self.via_gateway.contains_key(peer) {
                self.unreached.clear(peer);
                if !self.announced.contains(peer) {
                    self.emit(NetEvent::PeerDisconnected(*peer));
                }
            }
        }
        let mut unseen = Vec::new();
        for seen in self.via_gateway.values() {
            if !self.announced.contains(&seen.peer) {
                self.report_via_gateway(seen, before.get(&seen.peer), true);
                if before.get(&seen.peer).is_none_or(|b| b.addrs != seen.addrs) {
                    unseen.push((seen.peer, seen.addrs.clone()));
                }
            }
        }
        for (peer, addrs) in unseen {
            self.try_direct(peer, addrs);
        }
    }

    /// Using: a node seen through the gateway, never identified here, gets a
    /// dial of its own, so the consumer knows whether it can be asked anything
    /// but stage calls, and [`Self::reach`] has where to reach it.
    fn try_direct(&mut self, peer: PeerId, mut addrs: Vec<Multiaddr>) {
        if self.links.is_direct(&peer) {
            return;
        }
        addrs.retain(|a| !nat::is_circuit(a));
        addrs.truncate(MAX_DIAL_ADDRS);
        if addrs.is_empty() {
            self.note_no_direct(peer, None);
            return;
        }
        if self.direct_addrs.len() < MAX_REMEMBERED_PEERS || self.direct_addrs.contains_key(&peer) {
            self.direct_addrs.insert(peer, addrs.clone());
        }
        // One that failed waits for its next retry, or changing its addresses all
        // the time would have it dialed all the time.
        if self.unreached.contains(&peer) {
            return;
        }
        self.dial_unreached(peer, addrs);
    }

    /// Using: dials a node seen through the gateway to learn whether it can be
    /// reached, whatever other dial of it is under way.
    fn dial_unreached(&mut self, peer: PeerId, addrs: Vec<Multiaddr>) {
        if !self.unreached.may_dial(&peer) {
            return;
        }
        let dial = DialOpts::peer_id(peer)
            .condition(PeerCondition::Always)
            .addresses(addrs)
            .build();
        let id = dial.connection_id();
        match self.swarm.dial(dial) {
            Ok(()) => self.unreached.dialing(id, peer),
            Err(e) => {
                tracing::debug!(%peer, "dial of a node seen through the gateway: {e}");
                self.note_no_direct(peer, None);
            }
        }
    }

    /// Tells the consumer that `peer` has no direct connection to this node.
    fn note_no_direct(&mut self, peer: PeerId, error: Option<String>) {
        self.unreached.failed(peer);
        self.emit(NetEvent::Link {
            peer,
            link: Link::RelayOnly { error },
        });
    }

    /// Tells the consumer what changed of a node seen through the gateway
    /// since `before`: everything if `before` is `None`, saying it is
    /// connected first if `connect`.
    fn report_via_gateway(&self, seen: &GatewayPeer, before: Option<&GatewayPeer>, connect: bool) {
        if before.is_none() && connect {
            self.emit(NetEvent::PeerConnected(seen.peer));
            // Known already not to be reachable: that stands.
            if self.unreached.contains(&seen.peer) {
                self.emit(NetEvent::Link {
                    peer: seen.peer,
                    link: Link::RelayOnly { error: None },
                });
            }
        }
        if before.is_none_or(|b| b.holdings != seen.holdings || b.addrs != seen.addrs) {
            self.emit(NetEvent::PeerInfo {
                peer: seen.peer,
                holdings: seen.holdings.clone(),
                addrs: seen.addrs.clone(),
            });
        }
        if let Some(rtt) = seen.rtt
            && before.is_none_or(|b| b.rtt != seen.rtt)
        {
            self.emit(NetEvent::Rtt {
                peer: seen.peer,
                rtt,
            });
        }
    }

    /// Using: the gateway is gone, and with it every node seen only through it.
    fn gateway_lost(&mut self) {
        tracing::debug!(gateway = ?self.gateway_peer, "the gateway is gone");
        self.gateway_peer = None;
        self.polling = None;
        self.unreached.forget_failures();
        for (peer, _) in std::mem::take(&mut self.via_gateway) {
            if !self.announced.contains(&peer) {
                self.emit(NetEvent::PeerDisconnected(peer));
            }
        }
    }

    fn on_gateway_event(
        &mut self,
        event: request_response::Event<GatewayRequest, GatewayResponse>,
    ) {
        use request_response::{Event, Message};
        match event {
            Event::Message {
                peer,
                message:
                    Message::Request {
                        request, channel, ..
                    },
                ..
            } => self.on_gateway_request(peer, request, channel),
            Event::Message {
                message:
                    Message::Response {
                        request_id,
                        response,
                    },
                ..
            } => {
                if self.polling == Some(request_id) {
                    self.polling = None;
                    match response {
                        GatewayResponse::Peers(peers) => self.on_gateway_peers(peers),
                        GatewayResponse::Stage(_) => {
                            tracing::debug!("the gateway answered a list of peers with a stage")
                        }
                    }
                } else if let Some(reply) = self.pending_via_gateway.remove(&request_id) {
                    let _ = reply.send(match response {
                        GatewayResponse::Stage(response) => response,
                        GatewayResponse::Peers(_) => {
                            Err("the gateway answered a stage with a list of peers".into())
                        }
                    });
                }
            }
            Event::OutboundFailure {
                peer,
                request_id,
                error,
                ..
            } => {
                tracing::debug!(%peer, "gateway request failed: {error}");
                if self.polling == Some(request_id) {
                    self.polling = None;
                } else if let Some(reply) = self.pending_via_gateway.remove(&request_id) {
                    let _ = reply.send(Err(format!("through the gateway: {error}")));
                }
            }
            Event::InboundFailure { peer, error, .. } => {
                tracing::debug!(%peer, "inbound gateway request failed: {error}");
            }
            Event::ResponseSent { .. } => {}
        }
    }
}

/// Amino, and what keeps connections alive.
impl EventLoop {
    /// Looks for other IAMule nodes in Amino, putting its entry nodes in its
    /// table first if that is empty (at startup). The table holds nothing
    /// else (`amino::kad_config`): every lookup starts from them. kad starts
    /// a bootstrap by itself when they go in, which is cut short at once
    /// (`amino::cut_short`).
    fn search_amino(&mut self) {
        let entry = self.amino_entry.clone();
        let Some(amino) = self.swarm.behaviour_mut().amino.as_mut() else {
            return;
        };
        if amino.kbuckets().all(|bucket| bucket.num_entries() == 0) {
            tracing::debug!("Amino: joining");
            for (peer, addr) in entry {
                amino.add_address(&peer, addr);
            }
        }
        if !self.watch.start() {
            return;
        }
        let query = amino.get_providers(amino::rendezvous_key());
        tracing::debug!(?query, "Amino: looking for IAMule nodes");
    }

    /// Announces this node in Amino, if it has an address others can reach
    /// it at: a record without one would only lead to it through a node
    /// that already knows it.
    fn provide_in_amino(&mut self) {
        let externals: HashSet<Multiaddr> = self.swarm.external_addresses().cloned().collect();
        let Some(amino) = self.swarm.behaviour_mut().amino.as_mut() else {
            return;
        };
        if externals.is_empty() {
            return;
        }
        match amino.start_providing(amino::rendezvous_key()) {
            Ok(query) => tracing::debug!(?query, addrs = externals.len(), "Amino: announcing"),
            Err(e) => tracing::debug!("cannot announce this node in Amino: {e}"),
        }
        self.provided_with = externals;
        self.last_provide = Some(Instant::now());
    }

    /// Announces the external addresses again once they changed and have
    /// settled, at most once every `amino::PROVIDE_GAP`.
    fn provide_if_changed(&mut self) {
        let changed = !self.externals.is_empty() && self.externals != self.provided_with;
        if amino::provide_due(
            changed,
            self.externals_since.elapsed(),
            self.last_provide.map(|at| at.elapsed()),
        ) {
            self.provide_in_amino();
        }
    }

    /// Whether this node has a direct connection to an IAMule node on
    /// another machine; a client on this PC does not count.
    fn has_iamule_peer_elsewhere(&self) -> bool {
        self.announced
            .iter()
            .any(|peer| !self.loopback.values().any(|p| p == peer))
    }

    /// After every swarm event, which may have changed this node's addresses:
    /// IAMule peers hear of a change in what identify shares at once, not
    /// at the next periodic identify, and Amino gets a fresh announcement
    /// once the external addresses change and settle (`provide_if_changed`).
    fn on_own_addresses(&mut self) {
        if self.swarm.behaviour_mut().identify.take_changed() {
            let peers: Vec<PeerId> = self
                .identified
                .iter()
                .filter(|(peer, iamule)| **iamule && self.links.is_direct(peer))
                .map(|(peer, _)| *peer)
                .collect();
            self.swarm.behaviour_mut().identify.push(peers);
        }
        if self.swarm.behaviour().amino.is_enabled() {
            let externals: HashSet<&Multiaddr> = self.swarm.external_addresses().collect();
            if externals != self.externals.iter().collect() {
                let externals: HashSet<Multiaddr> = externals.into_iter().cloned().collect();
                tracing::debug!(
                    added = ?externals.difference(&self.externals).collect::<Vec<_>>(),
                    removed = ?self.externals.difference(&externals).collect::<Vec<_>>(),
                    "external addresses changed"
                );
                self.externals = externals;
                self.externals_since = Instant::now();
            }
        }
    }

    fn on_amino_event(&mut self, event: kad::Event) {
        let kad::Event::OutboundQueryProgressed {
            id,
            result,
            stats,
            step,
        } = event
        else {
            if let kad::Event::PendingRoutablePeer { peer, .. } = event {
                tracing::debug!(%peer, "Amino: bucket full, checking its oldest peer");
            }
            return;
        };
        let bootstrap = matches!(result, kad::QueryResult::Bootstrap(_));
        let search_ended = step.last && matches!(result, kad::QueryResult::GetProviders(_));
        // A search hears of every answer: only its end is worth a line.
        if step.last || bootstrap {
            tracing::debug!(
                query = ?id,
                kind = amino::query_kind(&result),
                step = step.count,
                last = step.last,
                requests = stats.num_requests(),
                successes = stats.num_successes(),
                failures = stats.num_failures(),
                duration = ?stats.duration(),
                "Amino query done"
            );
        }
        if search_ended {
            self.watch.searched(
                stats.num_successes() > 0,
                online::has_route(),
                self.has_outside_peer(),
                Instant::now(),
            );
            self.tell_offline();
        }
        if step.last {
            let cut = self
                .swarm
                .behaviour_mut()
                .amino
                .as_mut()
                .is_some_and(|amino| amino.was_cut(id));
            // The last step of a search reports no provider: those came before.
            let found = self.amino_search_found.remove(&id).map_or(0, |f| f.len());
            match &result {
                kad::QueryResult::GetProviders(_) => tracing::info!(
                    iamule_nodes = found,
                    requests = stats.num_requests(),
                    succeeded = stats.num_successes(),
                    failed = stats.num_failures(),
                    cut,
                    "Amino: search done"
                ),
                kad::QueryResult::StartProviding(Ok(_)) => tracing::info!(
                    told = amino::told_of(stats.num_successes()),
                    requests = stats.num_requests(),
                    cut,
                    "Amino: announcement done"
                ),
                kad::QueryResult::StartProviding(Err(e)) => tracing::info!(
                    requests = stats.num_requests(),
                    cut,
                    "Amino: announcement failed: {e}"
                ),
                _ => {}
            }
        }
        // Dialed here, while the query that found them still runs: Amino
        // gives the dial the addresses it learned on the way.
        if let kad::QueryResult::GetProviders(Ok(kad::GetProvidersOk::FoundProviders {
            providers,
            ..
        })) = result
        {
            let me = *self.swarm.local_peer_id();
            for peer in providers.into_iter().filter(|p| *p != me) {
                self.amino_found.insert(peer);
                self.amino_search_found.entry(id).or_default().insert(peer);
                if self.swarm.is_connected(&peer) {
                    continue;
                }
                let dial = DialOpts::peer_id(peer)
                    .condition(PeerCondition::DisconnectedAndNotDialing)
                    .build();
                if let Err(e) = self.swarm.dial(dial) {
                    tracing::debug!(%peer, "dial of a node found in Amino skipped: {e}");
                }
            }
        }
        // In Amino while its table holds a node and the last query got an
        // answer from someone: the entry nodes stay in the table even when
        // none of them can be reached. Not a bootstrap, which is cut short
        // before any answer.
        let connected = (step.last && !bootstrap).then(|| {
            stats.num_successes() > 0
                && self
                    .swarm
                    .behaviour_mut()
                    .amino
                    .as_mut()
                    .is_some_and(|amino| amino.kbuckets().any(|bucket| bucket.num_entries() > 0))
        });
        let found = self.amino_found.len();
        self.update_reachability(|r| {
            if let Some(state) = r.amino.as_mut() {
                state.connected = connected.unwrap_or(state.connected);
                state.found = found;
                state.searches += usize::from(search_ended);
            }
        });
    }

    /// Sends the announcement again to every IAMule peer with a direct
    /// connection, with its sequence number unchanged: the peer ignores it,
    /// and the connection does not go idle.
    fn keep_alive(&mut self) {
        let peers: Vec<PeerId> = self
            .peers
            .iter()
            .filter(|(peer, state)| state.addrs.is_some() && self.links.is_direct(peer))
            .map(|(peer, _)| *peer)
            .collect();
        for peer in peers {
            self.send_holdings(peer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn holds(layers: std::ops::Range<u32>) -> Option<Holdings> {
        Some(Holdings {
            model: "m".into(),
            tramos: vec![Tramo {
                layers,
                trunk: true,
                experts: 0..0,
            }],
            taking: Vec::new(),
            layer_micros: 0,
            ..Default::default()
        })
    }

    #[test]
    fn an_older_announcement_arriving_late_is_ignored() {
        let mut state = PeerState::default();
        // Announcements 1 and 2 overtake each other on the way.
        assert!(state.accept(2, holds(0..8)));
        assert!(!state.accept(1, holds(0..4)));
        assert_eq!(state.holdings, holds(0..8));
        // The same announcement again (identify resend) changes nothing.
        assert!(!state.accept(2, holds(0..8)));
        // A newer one is taken, including "holds nothing".
        assert!(state.accept(3, None));
        assert_eq!(state.holdings, None);
        assert!(!state.accept(0, holds(0..1)));
        assert_eq!(state.holdings, None);
    }

    #[test]
    fn nodes_of_another_app_version_are_told_apart() {
        assert_eq!(other_app("iamule/99.0.0"), Some("99.0.0"));
        assert_eq!(other_app(AGENT), None);
        assert_eq!(other_app("kubo/0.30"), None);
    }

    #[test]
    fn identify_carries_the_network_version() {
        assert_eq!(PROTOCOL_VERSION, format!("/iamule/{NETWORK_VERSION}"));
    }

    #[test]
    fn nodes_of_another_network_are_told_apart() {
        assert_eq!(
            other_network("iamule/99.0.0", "/iamule/99.0.0"),
            Some("99.0.0")
        );
        assert_eq!(other_network("iamule/0.12.0", PROTOCOL_VERSION), None);
        assert_eq!(other_network("kubo/0.30", "/iamule/99.0.0"), None);
        assert_eq!(other_network("iamule/99.0.0", "ipfs/0.1.0"), None);
    }

    #[test]
    fn the_network_version_is_that_of_a_release_up_to_this_one() {
        // It is raised to the release that changes the network, never ahead of
        // the app: a release that keeps the network keeps the number.
        let parse = |v: &str| -> Vec<u32> { v.split('.').map(|n| n.parse().unwrap()).collect() };
        let (network, app) = (parse(NETWORK_VERSION), parse(env!("CARGO_PKG_VERSION")));
        assert_eq!(network.len(), 3);
        assert!(network <= app, "{NETWORK_VERSION} is ahead of the app");
    }

    #[test]
    fn the_first_announcement_is_taken_whatever_its_number() {
        let mut state = PeerState::default();
        assert!(state.accept(0, holds(0..4)));
        assert_eq!(state.holdings, holds(0..4));
    }

    #[test]
    fn only_an_address_of_one_loopback_machine_is_this_machine() {
        let dialer = |address: &str| ConnectedPoint::Dialer {
            address: address.parse().unwrap(),
            role_override: Endpoint::Dialer,
            port_use: libp2p::core::transport::PortUse::Reuse,
        };
        assert!(from_this_machine(&dialer("/ip4/127.0.0.1/tcp/1")));
        assert!(!from_this_machine(&dialer(
            "/ip4/127.0.0.1/ip4/192.0.2.1/tcp/1"
        )));
    }

    /// Only a connection this node accepted can be the owner's: an address this
    /// node dialed is one somebody told it.
    #[test]
    fn the_owner_is_known_by_the_connections_accepted_from_this_machine() {
        let dialer = |address: &str| ConnectedPoint::Dialer {
            address: address.parse().unwrap(),
            role_override: Endpoint::Dialer,
            port_use: libp2p::core::transport::PortUse::Reuse,
        };
        let listener = |from: &str| ConnectedPoint::Listener {
            local_addr: "/ip4/127.0.0.1/tcp/4664".parse().unwrap(),
            send_back_addr: from.parse().unwrap(),
        };
        let owner = OwnClients::default();
        let peer = PeerId::random();
        owner.opened(
            ConnectionId::new_unchecked(1),
            peer,
            &dialer("/ip4/127.0.0.1/tcp/1"),
        );
        owner.opened(
            ConnectionId::new_unchecked(2),
            peer,
            &listener("/ip4/192.168.1.5/tcp/1"),
        );
        assert!(!owner.contains(&peer));
        owner.opened(
            ConnectionId::new_unchecked(3),
            peer,
            &listener("/ip4/127.0.0.1/tcp/1"),
        );
        assert!(owner.contains(&peer));
        owner.closed(ConnectionId::new_unchecked(3));
        assert!(!owner.contains(&peer));
    }
}
