//! The state `GET /api/status` shows to the local UI.
//!
//! It only reads what is already there: the node table, the ladder, the files and
//! pieces on this PC and the API's own client registry. Nothing here waits for the
//! network, downloads a model or changes the chosen model. Memory figures always
//! carry `bytes` and both explicit units (`gib` = 2^30, `gb` = 10^9).

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::Result;
use axum::http::HeaderMap;
use iamule_net::{Holdings, Tramo};
use serde::{Deserialize, Serialize};

use crate::asker::Asker;
use crate::catalogue;
use crate::client::{self, Needed};
use crate::clients;
use crate::ladder::{LADDER_MARGIN, LADDER_UP_MARGIN, Ladder, Rung, in_mask, offer_bytes};
use crate::library;
use crate::manifest::Manifest;
use crate::memory;
use crate::models::{self, ModelId, Stars};
use crate::models_dir::{self, ModelsDir};
use crate::node::{self, CacheStatus};
use crate::peers::{PeerTable, Preparing, read_status_json, status_json_file};
use crate::review::Reviewing;
use crate::store::{self, PieceStore};
use crate::ui_network::{self, Holder, NetworkModel, Vote};
use crate::unix_now;
use iamule_model::PieceId;

const GIB: f64 = (1u64 << 30) as f64;

/// The device of a node that does not say how it computes.
const UNKNOWN: &str = "unknown";

/// What `downloads.note` says about the states that cannot be read.
const DOWNLOADS_NOTE: &str =
    "downloading and failed only exist during a download; they are reported as 0";

/// An amount of memory or disk, with both units apart.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Memory {
    pub bytes: u64,
    pub gib: f64,
    pub gb: f64,
}

impl Memory {
    pub fn of(bytes: u64) -> Self {
        let rounded = |value: f64| (value * 1000.0).round() / 1000.0;
        Self {
            bytes,
            gib: rounded(bytes as f64 / GIB),
            gb: rounded(bytes as f64 / 1_000_000_000.0),
        }
    }
}

/// A progress: how many pieces or files there are and how many bytes, and what
/// percent of the total that is. The transient states that cannot be read from
/// outside a download (`downloading`, `failed`) are reported as zero.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Progress {
    pub count: usize,
    pub total: usize,
    pub bytes: Memory,
    pub total_bytes: Memory,
    pub percent: f64,
}

impl Progress {
    /// Counts `(bytes, here)` items; the ones that are `here` are the progress made.
    fn of(items: impl IntoIterator<Item = (u64, bool)>) -> Self {
        let (mut count, mut total, mut bytes, mut total_bytes) = (0, 0, 0u64, 0u64);
        for (size, here) in items {
            total += 1;
            total_bytes += size;
            if here {
                count += 1;
                bytes += size;
            }
        }
        Self {
            count,
            total,
            bytes: Memory::of(bytes),
            total_bytes: Memory::of(total_bytes),
            percent: percent(bytes, total_bytes),
        }
    }
}

pub(crate) fn percent(part: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        ((part as f64 / total as f64) * 1000.0).round() / 10.0
    }
}

/// Everything `GET /api/status` answers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Status {
    pub model: ModelState,
    pub nodes: Nodes,
    pub models: Vec<ModelPieces>,
    pub downloads: Downloads,
    pub contribution: Contribution,
    pub credits: Credits,
    pub clients: Vec<ClientStatus>,
    /// Where the models are kept and why that folder.
    pub models_dir: ModelsDir,
    /// What the network holds of each model, from what every node announces.
    #[serde(default)]
    pub network: Vec<NetworkModel>,
    /// What each node offers and votes for.
    #[serde(default)]
    pub votes: Vec<Vote>,
    /// This build's versions, and a newer network seen about.
    #[serde(default)]
    pub versions: Versions,
    /// A local GGUF being imported into a model's pieces, by any process of
    /// this node: nothing when none is.
    #[serde(default)]
    pub importing: Option<Importing>,
    /// The node's review of the models already on this PC: nothing without one.
    #[serde(default)]
    pub reviewing: Option<Reviewing>,
    /// The model this PC's node gets ready while it goes on serving another:
    /// nothing when none is.
    #[serde(default)]
    pub preparing: Option<Preparing>,
}

/// The progress of importing a local GGUF (`verifying` it, then `importing` its pieces).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Importing {
    pub model: String,
    pub phase: String,
    pub done: Memory,
    pub total: Memory,
    pub percent: f64,
    pub bytes_per_s: u64,
}

impl Importing {
    /// The import under way in the store of any of `ids`, from its progress file.
    fn of(ids: impl IntoIterator<Item = ModelId>) -> Option<Self> {
        let s = ids
            .into_iter()
            .find_map(|id| crate::local_import::running(&store::pieces_dir(id)))?;
        Some(Self {
            model: s.model,
            phase: s.phase,
            done: Memory::of(s.done),
            total: Memory::of(s.total),
            percent: percent(s.done, s.total),
            bytes_per_s: s.bytes_per_s,
        })
    }
}

/// The app's version and the network's ([`iamule_net::NETWORK_VERSION`]), which
/// moves only when nodes of the previous release could no longer follow.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Versions {
    pub app: String,
    pub network: String,
    /// The newest network version of the IAMule nodes about that are not peers
    /// because theirs is newer: this one should be updated to join them.
    pub newer_network: Option<String>,
    /// The newest app version a node about announces, if newer than this one: a hint
    /// for the app to ask GitHub for an update sooner.
    #[serde(default)]
    pub newer_app: Option<String>,
}

impl Versions {
    fn here(newer_network: Option<String>, newer_app: Option<String>) -> Self {
        Self {
            app: env!("CARGO_PKG_VERSION").into(),
            network: iamule_net::NETWORK_VERSION.into(),
            newer_network,
            newer_app,
        }
    }
}

/// The model an `auto` request would answer with, and the ladder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelState {
    pub chosen: Option<String>,
    /// The model an `auto` request with images would go to now; `None` when Auto does
    /// not choose or no model that sees is ready.
    #[serde(default)]
    pub chosen_images: Option<String>,
    pub ladder: Vec<LadderEntry>,
    /// What the nodes offer each catalogue model against what it needs.
    #[serde(default)]
    pub fits: Vec<NetworkFit>,
    /// A more capable model the network could serve than the one this PC's node
    /// serves and does not accept yet: what the app asks about.
    #[serde(default)]
    pub upgrade: Option<String>,
}

/// Whether the network can serve a model with the memory its nodes offer: the piece bytes
/// the accepting nodes offer (the sum the ladder counts) against what the model needs with
/// the keep margin ([`LADDER_MARGIN`]) and its reserve, the same as Auto's ladder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NetworkFit {
    pub id: String,
    pub offered: Memory,
    pub needed: Memory,
}

/// The offer for `model` against its need, from the peer table (the rule of `rung_offers`).
/// A rung of the ladder counts the nodes that would have to say yes too, so that it
/// agrees with [`upgrade_of`].
pub(crate) fn network_fit(table: &PeerTable, model: ModelId) -> NetworkFit {
    let (ladder, rung, mut offers) = crate::api::rung_offers(table, model);
    if Ladder::builtin().rung_of_id(model).is_some() {
        offers = table.offers_after_yes(Ladder::builtin());
    }
    NetworkFit {
        id: model.to_string(),
        offered: Memory::of(ladder.offered(&offers, rung)),
        needed: Memory::of(ladder.needed(rung, LADDER_MARGIN).ceil() as u64),
    }
}

/// The rung to ask the owner of `node` (this PC's) about, one it does not accept: the
/// most capable above its own that the network could serve, if every node that asks
/// said yes, or that most nodes in Auto serve; or else the one most of them serve,
/// whatever its size. Pinned nodes offer nothing and have no say, as in the node's
/// own choice. A node that states no rungs is never asked, nor one about a rung of
/// `no_room`, which it has no disk for: a yes would change nothing.
fn upgrade_of(table: &PeerTable, ladder: &Ladder, node: &Holdings, no_room: u8) -> Option<ModelId> {
    let served = ladder.rung_of(&node.model)?;
    if node.accepts == 0 {
        return None;
    }
    let affordable = ladder.affordable(&table.offers_after_yes(ladder));
    let used = ladder.network_rung(&table.offers(ladder));
    let bigger = affordable.into_iter().chain(used).min();
    (bigger.filter(|&rung| rung < served))
        .into_iter()
        .chain(used.filter(|&rung| rung != served))
        .find(|&rung| !in_mask(node.accepts | no_room, rung))
        .map(|rung| ladder.rungs[rung].id)
}

/// A rung: the pieces the nodes serve and the reserve to coordinate. The two
/// `*_gib` fields are a shortcut to the units of [`Memory`], for the panel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LadderEntry {
    pub id: String,
    pub need: Memory,
    pub need_gib: f64,
    pub reserve: Memory,
    pub reserve_gib: f64,
}

pub(crate) fn ladder_entries(ladder: &Ladder) -> Vec<LadderEntry> {
    ladder
        .rungs
        .iter()
        .map(|rung| {
            let need = Memory::of(rung.need);
            let reserve = Memory::of(rung.cache_reserve + rung.coordinator);
            LadderEntry {
                id: rung.id.to_string(),
                need_gib: need.gib,
                need,
                reserve_gib: reserve.gib,
                reserve,
            }
        })
        .collect()
}

/// The RAM, GPU and device of this machine and of every connected node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Nodes {
    pub local: NodeStatus,
    /// The nodes that serve layers (the ones with rows in `peers`).
    pub peers: Vec<NodeStatus>,
    /// Nodes connected now, whether or not they serve layers, without this machine's
    /// other process (the api next to the serve node).
    #[serde(default)]
    pub connected: u32,
    /// The connected nodes that are not in `peers` (they have said nothing of what they hold
    /// yet, or hold nothing): the same table as `connected`, so the two counts agree.
    #[serde(default)]
    pub idle: Vec<ConnectedPeer>,
}

/// A node connected to this one that serves no layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConnectedPeer {
    /// Public PeerId.
    pub peer: String,
    #[serde(default)]
    pub rtt_ms: Option<f64>,
    /// `direct`, `hole-punched` or `relay-only`.
    #[serde(default)]
    pub link: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeStatus {
    /// Public PeerId; no keys or personal paths.
    pub peer: String,
    pub device: String,
    pub ram: Ram,
    pub gpu: Option<GpuStatus>,
    pub caches: Option<Caches>,
    pub layers: Vec<LayerStatus>,
    /// Round trip to this node, in milliseconds; `null` for the local node.
    #[serde(default)]
    pub rtt_ms: Option<f64>,
    /// `direct`, `hole-punched` or `relay-only`; `null` for the local node.
    #[serde(default)]
    pub link: Option<String>,
    /// Microseconds the node says it takes per layer; 0 if it has not measured.
    #[serde(default)]
    pub layer_micros: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Ram {
    pub total: Memory,
    pub free: Memory,
    pub own: Memory,
    pub disk_free: Memory,
    /// RAM a remote node announces it is willing to offer; 0 if it says nothing.
    pub offered: Memory,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuStatus {
    pub name: String,
    pub integrated: bool,
    pub free: Memory,
    pub total: Memory,
}

/// The node's caches, as its work loop published them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Caches {
    pub held: Memory,
    pub coordinating: Memory,
    pub droppable: Memory,
    pub gpu_held: Memory,
    pub gpu_droppable: Memory,
    pub cache_memory: Option<Memory>,
    pub conversations: usize,
    pub over_share: usize,
}

impl From<CacheStatus> for Caches {
    fn from(status: CacheStatus) -> Self {
        Self {
            held: Memory::of(status.held),
            coordinating: Memory::of(status.coordinating),
            droppable: Memory::of(status.droppable),
            gpu_held: Memory::of(status.gpu_held),
            gpu_droppable: Memory::of(status.gpu_droppable),
            cache_memory: status.cache_memory.map(Memory::of),
            conversations: status.conversations,
            over_share: status.over_share,
        }
    }
}

/// The tramos a node serves or is taking, with their experts and their disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerStatus {
    pub model: String,
    pub tramos: Vec<TramoStatus>,
    pub disk: Vec<String>,
    pub taking: Vec<String>,
    pub disk_taking: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TramoStatus {
    pub tramo: String,
    pub experts: String,
    pub trunk: bool,
    pub on_gpu: bool,
}

pub(crate) fn layers_of(
    holdings: &iamule_net::Holdings,
    gpu: &[Range<u32>],
    gpu_trunk: &[Range<u32>],
) -> LayerStatus {
    let covered = |ranges: &[Range<u32>], t: &Tramo| {
        ranges
            .iter()
            .any(|r| r.start <= t.layers.start && t.layers.end <= r.end)
    };
    let tramo = |t: &Tramo| TramoStatus {
        tramo: range(&t.layers),
        experts: range(&t.experts),
        trunk: t.trunk,
        // Only the node itself knows which of its layers are on the GPU; what
        // the others publish does not say. A whole tramo also has its trunk on
        // the GPU; `gpu_trunk` is the case with the experts in RAM.
        on_gpu: covered(gpu, t) || (t.trunk && covered(gpu_trunk, t)),
    };
    LayerStatus {
        model: holdings.model.clone(),
        tramos: holdings.tramos.iter().map(tramo).collect(),
        disk: holdings.disk.iter().map(range).collect(),
        taking: holdings
            .taking
            .iter()
            .map(|t| {
                format!(
                    "{} ({})",
                    range(&t.layers),
                    if t.trunk { "trunk" } else { "experts" }
                )
            })
            .collect(),
        disk_taking: holdings.disk_taking.iter().map(range).collect(),
    }
}

fn range(r: &Range<u32>) -> String {
    format!("{}..{}", r.start, r.end)
}

/// Pieces served to the network and files downloaded on this PC, per model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPieces {
    pub id: String,
    pub pieces: Progress,
    pub downloaded: Progress,
    /// Why `downloaded` could not be worked out (a manifest without a piece, a
    /// draft model that cannot be resolved); `null` when it could.
    #[serde(default)]
    pub error: Option<String>,
    /// Client files and pieces with their size and whether they are here. The
    /// library needs them to add the main GGUF to the total, which `downloaded`
    /// does not include; it is still the same snapshot read.
    #[serde(default)]
    pub needed: Vec<(String, u64, bool)>,
    /// Bytes of the missing ones that no GGUF on disk holds.
    #[serde(default)]
    pub not_in_gguf: u64,
}

/// What is missing, being downloaded, done and failed. The only things that can
/// be seen without entering the download queue are what is missing and what is
/// already on disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Downloads {
    pub queued: Progress,
    pub downloading: Progress,
    pub done: Progress,
    pub failed: Progress,
    /// `downloading` and `failed` live only inside a download in progress; from
    /// outside they cannot be read without starting one, so they are zero.
    #[serde(skip_deserializing, default)]
    pub note: &'static str,
}

/// The node's real counters, shared with the coordinator and the piece server.
/// They are only written when an answer or a delivery succeeds.
#[derive(Default)]
pub(crate) struct Counters {
    turns_for_peers: AtomicU64,
    bytes_shared: AtomicU64,
    /// Turns the node's coordinator answered whole, with llama.cpp.
    turns_whole: AtomicU64,
}

impl Counters {
    /// A turn answered for another node.
    pub(crate) fn turn_for_peer(&self) {
        self.turns_for_peers.fetch_add(1, Ordering::Relaxed);
    }

    /// A turn answered whole, with llama.cpp.
    pub(crate) fn turn_whole(&self) {
        self.turns_whole.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn turns_whole(&self) -> u64 {
        self.turns_whole.load(Ordering::Relaxed)
    }

    /// Bytes delivered to another node, already read from the verified file.
    pub(crate) fn share_bytes(&self, bytes: u64) {
        self.bytes_shared.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(crate) fn turns_for_peers(&self) -> u64 {
        self.turns_for_peers.load(Ordering::Relaxed)
    }

    pub(crate) fn bytes_shared(&self) -> u64 {
        self.bytes_shared.load(Ordering::Relaxed)
    }
}

/// What the panel tells apart: requests to this API and work done for the
/// network. What does not come from a measurement is `null`, never zero.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Contribution {
    /// Chat requests made to this API since it started.
    pub requests_local: u64,
    /// Turns this node answered for others, per its status file.
    pub turns_for_peers: Option<u64>,
    /// Bytes of pieces delivered to others, per the same file.
    pub bytes_shared: Option<Memory>,
    /// Layers this PC serves to the network, per what it announces.
    pub layers: usize,
    /// Model pieces stored and verified on this PC.
    pub pieces: usize,
    /// Bytes of those pieces, ready to serve.
    pub bytes: Memory,
    /// When the node file the network counters come from was written.
    pub node_status_at: Option<u64>,
}

/// The counters the node publishes in `identity.status.json`.
struct NodeCounters {
    turns_for_peers: u64,
    bytes_shared: u64,
    updated: u64,
}

/// Reads the counters from the node's file. A missing or stale file, or one
/// without both figures, is not a zero: it is "not measured".
fn node_counters(json: &serde_json::Value) -> Option<NodeCounters> {
    let contribution = json.get("contribution")?;
    Some(NodeCounters {
        turns_for_peers: contribution.get("turns_for_peers")?.as_u64()?,
        bytes_shared: contribution.get("bytes_shared")?.as_u64()?,
        updated: json.get("updated")?.as_u64()?,
    })
}

/// Peer id of the node that writes `status_file`. The desktop app and `iamule ui` run
/// the node and the API as two processes with two peer ids: this PC's node reaches the
/// API as one more peer, and this is how it is told apart from nodes of others.
fn own_node_id(json: &serde_json::Value) -> Option<&str> {
    json.get("node")?.as_str()
}

/// Whether the node that writes `status_file` is running (its file is there and fresh).
pub(crate) fn node_running(status_file: &Path) -> bool {
    node_file(status_file).is_some()
}

/// The node's status file, read once per snapshot; `None` if it is missing or stale.
fn node_file(status_file: &Path) -> Option<serde_json::Value> {
    read_status_json(&status_json_file(status_file)).ok()
}

const CREDITS_FORMULA: &str = "1 crédito = 1 capa × 1 token que este nodo ejecutó para otro par";
const CREDITS_NOTE: &str = "contabilidad por par; los recibos firmados confirman parte de lo dado; quien más ha aportado a este nodo pasa antes en él; sin economía ni crédito canjeable";

/// What this node has given to and received from the network, in layer-tokens
/// (one layer over one position of a call), per its ledger. Without a running
/// node's ledger nothing is invented: every figure is `None`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Credits {
    /// Given: layer-tokens this node ran for other peers.
    pub value: Option<u64>,
    /// Of `value`, what the peers signed receipts for.
    pub confirmed: Option<u64>,
    /// Received: layer-tokens other peers ran for this node.
    pub received: Option<u64>,
    /// The busiest peers, with what each gave and received.
    #[serde(default)]
    pub peers: Vec<CreditPeer>,
    /// Model pieces, in bytes; `None` if the node does not count them.
    #[serde(default)]
    pub pieces: Option<PieceCredits>,
    #[serde(skip_deserializing, default)]
    pub formula: &'static str,
    #[serde(skip_deserializing, default)]
    pub note: &'static str,
}

/// What this node has given to and received from others of model pieces, in bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PieceCredits {
    pub given: u64,
    /// Of `given`, what the peers signed receipts for.
    pub confirmed: u64,
    pub received: u64,
}

impl PieceCredits {
    /// The totals of the pieces ledger in the node's status file.
    fn of(json: &serde_json::Value) -> Option<Self> {
        let figure = |key: &str| json.get(key)?.as_u64();
        Some(Self {
            given: figure("served")?,
            confirmed: figure("confirmed")?,
            received: figure("received")?,
        })
    }
}

/// The weight of a peer nobody says anything about: one with no history.
fn no_priority() -> u32 {
    1
}

/// One peer's account: its id only, as the peers list shows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreditPeer {
    pub peer: String,
    pub given: u64,
    pub confirmed: u64,
    pub received: u64,
    /// What it weighs in this node's queue and cache (`admission::weight`).
    #[serde(default = "no_priority")]
    pub priority_here: u32,
    /// What this node likely weighs there, by what that peer signed for.
    #[serde(default = "no_priority")]
    pub priority_there: u32,
}

impl Credits {
    /// The ledger in the node's status file; without it, nothing is known.
    fn of_node(json: Option<&serde_json::Value>) -> Self {
        let ledger = json.and_then(|json| json.get("ledger"));
        let figure = |key: &str| ledger?.get(key)?.as_u64();
        let priority = |peer: &serde_json::Value, key: &str| {
            let weight = peer.get(key).and_then(serde_json::Value::as_u64);
            weight
                .and_then(|w| u32::try_from(w).ok())
                .unwrap_or_else(no_priority)
        };
        let peers = ledger
            .and_then(|ledger| ledger.get("peers")?.as_array())
            .into_iter()
            .flatten()
            .filter_map(|p| {
                Some(CreditPeer {
                    peer: p.get("peer")?.as_str()?.to_string(),
                    given: p.get("served")?.as_u64()?,
                    confirmed: p.get("confirmed")?.as_u64()?,
                    received: p.get("received")?.as_u64()?,
                    priority_here: priority(p, "priority_here"),
                    priority_there: priority(p, "priority_there"),
                })
            })
            .collect();
        Self {
            value: figure("served"),
            confirmed: figure("confirmed"),
            received: figure("received"),
            peers,
            pieces: ledger.and_then(|ledger| PieceCredits::of(ledger.get("pieces")?)),
            formula: CREDITS_FORMULA,
            note: CREDITS_NOTE,
        }
    }
}

/// A client of the API, without keys or addresses: only its kind, the route it
/// used, when it last used it and how many times.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ClientStatus {
    #[serde(skip_deserializing, default)]
    pub kind: &'static str,
    #[serde(skip_deserializing, default)]
    pub endpoint: &'static str,
    pub last_seen: u64,
    pub requests: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClientKind {
    IamuleNode,
    OpenCode,
    VsCode,
    OpenAiApi,
}

impl ClientKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::IamuleNode => "iamule-node",
            Self::OpenCode => "opencode",
            Self::VsCode => "vscode",
            Self::OpenAiApi => "openai-api",
        }
    }

    /// The explicit header wins when it names a known kind; otherwise the
    /// User-Agent is looked at. Any other value is ignored: text sent by a
    /// client is never stored.
    pub fn from_headers(headers: &HeaderMap) -> Self {
        let named = headers
            .get("x-iamule-client")
            .and_then(|value| value.to_str().ok())
            .and_then(Self::named);
        if let Some(kind) = named {
            return kind;
        }
        let agent = headers
            .get("user-agent")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        match clients::ClientKind::of(agent) {
            clients::ClientKind::Iamule => Self::IamuleNode,
            clients::ClientKind::OpenCode => Self::OpenCode,
            clients::ClientKind::VSCode => Self::VsCode,
            clients::ClientKind::Other => Self::OpenAiApi,
        }
    }

    fn named(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "iamule-node" | "iamule" => Some(Self::IamuleNode),
            "opencode" => Some(Self::OpenCode),
            "vscode" | "visual studio code" => Some(Self::VsCode),
            "openai-api" => Some(Self::OpenAiApi),
            _ => None,
        }
    }
}

/// A kind of client and the fixed route it used.
type ClientRoute = (ClientKind, &'static str);

/// In-memory record of who uses the API: per kind and route, when it last did
/// and how many times. It keeps no headers, keys or IPs, and routes are static.
#[derive(Default)]
pub struct ClientRegistry {
    clients: Mutex<HashMap<ClientRoute, (u64, u64)>>,
}

impl ClientRegistry {
    pub fn note(&self, kind: ClientKind, endpoint: &'static str) {
        let mut clients = node::lock(&self.clients);
        let (last_seen, requests) = clients.entry((kind, endpoint)).or_default();
        *last_seen = unix_now();
        *requests += 1;
    }

    pub fn snapshot(&self) -> Vec<ClientStatus> {
        let clients = node::lock(&self.clients);
        let mut clients: Vec<_> = (clients.iter())
            .map(|(&(kind, endpoint), &(last_seen, requests))| ClientStatus {
                kind: kind.as_str(),
                endpoint,
                last_seen,
                requests,
            })
            .collect();
        clients.sort_by_key(|c| (c.kind, c.endpoint));
        clients
    }
}

/// The client files and pieces of one model as a download progress, adding each
/// to `unique` (by name: models share the tokenizer or the small draft model, so
/// the global total counts them once). An error is reported, not counted as done.
fn downloaded_of(
    needed: Result<Vec<Needed>>,
    unique: &mut HashMap<String, (u64, bool)>,
) -> (Progress, Option<String>) {
    match needed {
        Ok(needed) => {
            let progress = Progress::of(needed.iter().map(|item| (item.bytes, item.here)));
            for item in needed {
                let entry = unique.entry(item.name).or_insert((item.bytes, false));
                entry.1 |= item.here;
            }
            (progress, None)
        }
        Err(e) => (Progress::default(), Some(e.to_string())),
    }
}

/// Body of a model choice, shared by the panel and the API.
#[derive(Debug, Serialize, Deserialize)]
pub struct SelectionRequest {
    pub id: String,
}

/// Body of a download or deletion request; nothing happens without `confirm: true`.
#[derive(Debug, Serialize, Deserialize)]
pub struct ConfirmedRequest {
    pub id: String,
    #[serde(default)]
    pub confirm: bool,
    /// Download only what asking the model over the network needs (not for deletions).
    #[serde(default)]
    pub client_only: bool,
    /// Resume a stopped download: the API knows whether it was of the client part only.
    #[serde(default)]
    pub resume: bool,
}

/// Whether the request carries exactly the allowed origin (the panel's).
pub(crate) fn origin_ok(headers: &HeaderMap, expected: &str) -> bool {
    headers
        .get(axum::http::header::ORIGIN)
        .and_then(|value| value.to_str().ok())
        == Some(expected)
}

/// Whether the request carries the installation's local token (`x-iamule-local`),
/// compared in constant time.
pub(crate) fn token_ok(headers: &HeaderMap, token: &str) -> bool {
    headers
        .get(iamule_control::LOCAL_TOKEN_HEADER)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|sent| crate::agents::same_key(sent, token))
}

/// An empty id or `auto` means "follow the network's model".
pub fn is_auto(id: &str) -> bool {
    id.is_empty() || id == "auto"
}

/// This PC's memory, with the free disk that `iamule status` also shows.
fn local_ram() -> Ram {
    Ram {
        total: Memory::of(memory::total_ram().unwrap_or(0)),
        free: Memory::of(memory::free_ram().unwrap_or(0)),
        own: Memory::of(memory::own_ram().unwrap_or(0)),
        disk_free: Memory::of(memory::free_disk(&models::default_dir()).unwrap_or(0)),
        ..Ram::default()
    }
}

/// The disk reading the snapshot does for one model: the files and pieces the
/// client needs and the pieces served to the network. The API state and the
/// panel's library share it, so pieces are counted in one way only. Each client
/// file is added to `unique` (by name: models share the tokenizer or the small
/// draft model, so the global total counts them once).
fn model_pieces(id: ModelId, unique: &mut HashMap<String, (u64, bool)>) -> ModelPieces {
    // `inspect` creates no folders and removes no temporaries: it only reads.
    let inspected = PieceStore::inspect(store::pieces_dir(id), Manifest::builtin(id));
    // The same check as `client::lacking`, keeping the bytes of each file
    // and piece: it only looks at the disk, it downloads nothing.
    let needed = client::needed(id, &inspected);
    let items = (needed.as_ref().ok())
        .map(|needed| {
            (needed.iter())
                .map(|item| (item.name.clone(), item.bytes, item.here))
                .collect()
        })
        .unwrap_or_default();
    let not_in_gguf = (needed.iter().flatten())
        .filter(|item| !item.here && !item.in_gguf)
        .map(|item| item.bytes)
        .sum();
    let (downloaded, error) = downloaded_of(needed, unique);
    // One directory read per store, not one `metadata` per piece.
    let sizes = inspected.stored_sizes();
    let pieces = Progress::of(
        (inspected.manifest().node_pieces())
            .map(|(piece, info)| (info.bytes(), inspected.has_in(&sizes, &piece))),
    );
    ModelPieces {
        not_in_gguf,
        id: id.to_string(),
        pieces,
        downloaded,
        error,
        needed: items,
    }
}

/// What is read to build the state. All reads: `model` uses the current decision
/// without waiting, instead of `Asker::model`, which would block.
pub(crate) fn snapshot(
    asker: &Asker,
    requests_local: u64,
    clients: &ClientRegistry,
    status_file: &Path,
) -> Status {
    let ladder = Ladder::builtin();
    let chosen = asker.chosen().map(|model| model.to_string());
    let me = asker.me().to_string();
    let node_json = node_file(status_file);
    let own_node = node_json.as_ref().and_then(own_node_id);
    let is_mine = |peer: &str| peer == me || own_node == Some(peer);
    let mut ram = local_ram();
    // The node computes, and it says where in its status file; this process only knows
    // for itself (`api --local`).
    let engine = (node_json.as_ref())
        .and_then(|json| serde_json::from_value::<EngineGpu>(json.get("gpu")?.clone()).ok())
        .or_else(engine_gpu);
    let requested = crate::backends::requested();
    let local_device = device_of(engine.as_ref(), requested.as_deref());
    let local_gpu = engine.map(|engine| engine.gpu);

    let mut models = Vec::new();
    let mut unique: HashMap<String, (u64, bool)> = HashMap::new();
    for id in ladder.ids() {
        models.push(model_pieces(id, &mut unique));
    }
    let downloads = Downloads {
        queued: Progress::of(unique.values().map(|&(bytes, here)| (bytes, !here))),
        downloading: Progress::default(),
        done: Progress::of(unique.values().copied()),
        failed: Progress::default(),
        note: DOWNLOADS_NOTE,
    };

    let table = node::lock(asker.peers());
    let caches = table.caches().map(Caches::from);
    let (own_gpu, own_gpu_trunk) = table.own_gpu();
    let mut local_layers = Vec::new();
    let mut served_layers = 0usize;
    let connected_now = connected_peers(&table, is_mine);
    let mut peers = Vec::new();
    let mut holders = Vec::new();
    let mut local_micros = 0;
    for (peer, entry) in table.chain_peers() {
        let Some(Some(holdings)) = &entry.holdings else {
            continue;
        };
        let mine = is_mine(&peer.to_string());
        holders.push(Holder {
            peer: peer.to_string(),
            local: mine,
            holdings,
        });
        if mine {
            // What the node itself says it can give: its account, not this process's.
            ram.offered = Memory::of(offer_bytes(holdings.ram));
            local_micros = holdings.layer_micros;
            served_layers = (holdings.tramos.iter())
                .map(|t| (t.layers.end - t.layers.start) as usize)
                .sum();
            local_layers.push(layers_of(holdings, &own_gpu, &own_gpu_trunk));
            continue;
        }
        peers.push(NodeStatus {
            peer: peer.to_string(),
            // What a node announces does not say how it computes; not invented.
            device: UNKNOWN.to_string(),
            ram: Ram {
                offered: Memory::of(offer_bytes(holdings.ram)),
                ..Ram::default()
            },
            gpu: None,
            caches: None,
            layers: vec![layers_of(holdings, &[], &[])],
            rtt_ms: entry.rtt.map(|rtt| rtt.as_secs_f64() * 1e3),
            link: Some(table.link(peer).to_string()),
            layer_micros: holdings.layer_micros,
        });
    }
    peers.sort_by(|a, b| a.peer.cmp(&b.peer));
    let connected = connected_now.len() as u32;
    let idle = (connected_now.into_iter())
        .filter(|node| peers.iter().all(|listed| listed.peer != node.peer))
        .collect();
    let network = ui_network::network_models(&holders, ui_network::known_models());
    let rungs: Vec<String> = ladder
        .rungs
        .iter()
        .map(|rung| rung.id.to_string())
        .collect();
    let votes = ui_network::votes(&holders, &rungs);
    // What the node of this PC says (this process serves no layers).
    let own = (holders.iter())
        .find(|h| h.local && h.holdings.accepts != 0)
        .map(|h| h.holdings);
    let no_room = (node_json.as_ref())
        .and_then(|json| json.get("no_room")?.as_u64())
        .map_or(0, |mask| mask as u8);
    let upgrade = own
        .and_then(|node| upgrade_of(&table, ladder, node, no_room))
        .map(|model| model.to_string());
    let fits = (catalogue::entries().iter())
        .filter_map(|entry| entry.model)
        .map(|model| network_fit(&table, model))
        .collect();
    drop(table);

    let node = node_json.as_ref().and_then(node_counters);
    let turns_for_peers = node.as_ref().map(|node| node.turns_for_peers);
    let pieces: usize = models.iter().map(|m| m.pieces.count).sum();
    let pieces_bytes: u64 = models.iter().map(|m| m.pieces.bytes.bytes).sum();
    let contribution = Contribution {
        requests_local,
        turns_for_peers,
        bytes_shared: node.as_ref().map(|node| Memory::of(node.bytes_shared)),
        layers: served_layers,
        pieces,
        bytes: Memory::of(pieces_bytes),
        node_status_at: node.map(|node| node.updated),
    };
    let credits = Credits::of_node(node_json.as_ref());

    let node_text =
        |key: &str| (node_json.as_ref()).and_then(|json| json.get(key)?.as_str().map(String::from));
    Status {
        versions: Versions::here(node_text("newer_network"), node_text("newer_app")),
        model: ModelState {
            chosen,
            // Filled by the API, which knows what Auto sends each request to.
            chosen_images: None,
            ladder: ladder_entries(ladder),
            fits,
            upgrade,
        },
        nodes: Nodes {
            local: NodeStatus {
                peer: me.clone(),
                device: local_device,
                ram,
                gpu: local_gpu,
                caches,
                layers: local_layers,
                rtt_ms: None,
                link: None,
                layer_micros: local_micros,
            },
            peers,
            connected,
            idle,
        },
        models,
        downloads,
        contribution,
        credits,
        clients: clients.snapshot(),
        models_dir: models_dir::current().clone(),
        network,
        votes,
        importing: Importing::of(ladder.ids()),
        reviewing: crate::review::reviewing(status_file),
        preparing: (node_json.as_ref())
            .and_then(|json| serde_json::from_value(json.get("preparing")?.clone()).ok()),
    }
}

/// The nodes connected to this one, serving layers or not, minus the ones that are
/// this machine's own (`is_mine`): the table lists every link, this node's own
/// entry apart.
fn connected_peers(table: &PeerTable, is_mine: impl Fn(&str) -> bool) -> Vec<ConnectedPeer> {
    let mut others: Vec<_> = (table.peers())
        .filter(|(peer, _)| !is_mine(&peer.to_string()))
        .map(|(peer, entry)| ConnectedPeer {
            peer: peer.to_string(),
            rtt_ms: entry.rtt.map(|rtt| rtt.as_secs_f64() * 1e3),
            link: Some(table.link(peer).to_string()),
        })
        .collect();
    others.sort_by(|a, b| a.peer.cmp(&b.peer));
    others
}

/// The small draft has no pieces and no rung: it is a GGUF downloaded whole,
/// so it is not in `status.models`.
fn draft_pieces_at(dirs: &[PathBuf]) -> ModelPieces {
    let file = models::DRAFT;
    let here = !models::missing_in(dirs, &[file])
        .iter()
        .any(|missing| missing.name == file.name);
    ModelPieces {
        id: "qwen3-0.6b".into(),
        not_in_gguf: 0,
        needed: vec![(file.name.to_string(), file.size, here)],
        pieces: Progress::default(),
        downloaded: Progress::of([(file.size, here)]),
        error: None,
    }
}

/// A library model, with what is on this PC and on the network.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelView {
    /// Stable identifier for the model and download POSTs.
    pub id: String,
    pub label: String,
    pub role: ModelRole,
    /// `listo`, `en disco`, `cliente`, `parcial` or `no disponible`, from the
    /// snapshot's pieces and files ([`holding`]).
    pub status: Availability,
    /// Whether it is the model chosen now (the API's `chosen` or the panel's draft).
    pub selected: bool,
    /// Whether it has a rung a network question can go to.
    pub selectable: bool,
    /// Why it cannot be chosen as the network model, if it cannot.
    pub note: String,
    /// Whether the model is too big for this PC alone (its trunks and experts
    /// outweigh its RAM and video memory together): it only runs with other
    /// nodes in the network.
    #[serde(default)]
    pub needs_network: bool,
    /// Whether the nodes of the network can run it: others serve every layer, or there are
    /// others and the memory offered is enough.
    #[serde(default)]
    pub network_can: bool,
    /// Whether nodes other than this one serve every layer now.
    #[serde(default)]
    pub network_covers: bool,
    /// The model's layers, and how many some node (this one included) serves now.
    #[serde(default)]
    pub layers: u32,
    #[serde(default)]
    pub layers_covered: u32,
    /// Where it is being served from now: this PC, other nodes, or both.
    #[serde(default)]
    pub serving_here: bool,
    #[serde(default)]
    pub serving_net: bool,
    /// What of it is on this PC's disk and belongs to no other model.
    #[serde(default)]
    pub disk_bytes: Memory,
    /// The layers this PC's node serves of it (`0..18`).
    #[serde(default)]
    pub local_layers: Vec<String>,
    /// All the pieces its nodes could hold, and what of them is on this PC's disk: the
    /// measure of a node's take, whatever batch of layers it is on.
    #[serde(default)]
    pub pieces_bytes: Memory,
    #[serde(default)]
    pub pieces_total_bytes: Memory,
    pub downloaded: Memory,
    pub total: Memory,
    pub percent: f64,
    /// How much of what this PC needs (the client part; all of it if the model is
    /// on disk) it has, as a percent: not a share of the whole model.
    #[serde(default)]
    pub have_percent: f64,
    /// The client files and pieces this PC still lacks, by name.
    #[serde(default)]
    pub lacking: Vec<String>,
    /// What those occupy.
    #[serde(default)]
    pub lacking_bytes: Memory,
    /// What of them has to be downloaded: not the pieces the GGUF on disk holds,
    /// which are cut from it.
    #[serde(default)]
    pub to_download: Memory,
    /// Nodes that serve layers of it now (this one and the peers).
    #[serde(default)]
    pub nodes: usize,
    /// Pieces verified on this PC's disk.
    pub pieces_disk: usize,
    pub pieces_total: usize,
    /// Tramos the network serves from RAM (not counting those on the GPU).
    pub pieces_ram: usize,
    /// Tramos the network serves from the GPU.
    pub pieces_gpu: usize,
    /// Free space on this PC's disk, the same as `iamule status`.
    pub free: Memory,
    /// Pieces the network must offer to choose the model (1.30 margin and
    /// reserve included); `null` if it is not a rung.
    pub choose: Option<Memory>,
    /// Pieces it must offer to keep it (1.15 margin and reserve); `null` if
    /// it is not a rung.
    pub keep: Option<Memory>,
    /// The model's pieces without margin, as `iamule status` shows them;
    /// `null` if it is not a rung.
    pub need: Option<Memory>,
    /// Cache and coordinator reserve of the rung; `null` off the ladder.
    pub reserve: Option<Memory>,
    /// Files with their pinned SHA-256, to show them before downloading.
    pub files: Vec<FileView>,
    /// What the model keeps in memory to run whole: its ends plus the pieces its
    /// nodes serve.
    #[serde(default)]
    pub memory: Memory,
    /// Whether the API is downloading it now.
    #[serde(default)]
    pub downloading: bool,
    /// Whether something of it on this PC's disk can be deleted without touching
    /// another model.
    #[serde(default)]
    pub deletable: bool,
    /// What the nodes offer it against what it needs (see [`NetworkFit`]); `null` for the
    /// draft and for an API that does not say.
    #[serde(default)]
    pub network_fit: Option<NetworkFit>,
    /// The orientative rating (see [`ModelId::stars`]); no data for the draft.
    #[serde(default)]
    pub stars: Stars,
    /// Whether it reads images here: the model has vision and so does this platform.
    #[serde(default)]
    pub images: bool,
}

/// The three network rungs, the small draft and the test MoE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelRole {
    Ladder,
    Draft,
    Library,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Availability {
    /// Complete on this PC: every piece is cut and the client files are here.
    #[serde(rename = "listo")]
    Ready,
    /// The verified GGUF is on disk; the node cuts its pieces when it uses it.
    #[serde(rename = "en disco")]
    OnDisk,
    /// Only the client part (tokenizer, ends, draft) is here: the layers are served
    /// by the network.
    #[serde(rename = "cliente")]
    Client,
    #[serde(rename = "parcial")]
    Partial,
    #[serde(rename = "no disponible")]
    Missing,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileView {
    pub name: String,
    pub bytes: Memory,
    pub sha256: String,
    /// Whether the file is in `models/` with the manifest's size.
    pub here: bool,
}

impl FileView {
    fn of(file: models::ModelFile<'_>, here: bool) -> Self {
        Self {
            name: file.name.to_string(),
            bytes: Memory::of(file.size),
            sha256: file.sha256.to_string(),
            here,
        }
    }
}

/// Whether `model` is too big for this PC alone: the account the node makes when it takes
/// layers (`auto::decide`). The RAM it can give (what it announces, or else the memory
/// share of what is free), less the coordinator, at the factor of [`memory::Footprint`]
/// with the cache of each piece, plus the room of its own GPU, against the model's pieces.
/// `whole_here` says this PC holds every layer already ([`Served::whole_here`]).
fn needs_network(model: Option<ModelId>, local: &NodeStatus, whole_here: bool) -> bool {
    let Some(model) = model else { return false };
    // What it serves whole already evidently fits.
    if whole_here {
        return false;
    }
    let rung = Rung::builtin(model);
    let ram = match local.ram.offered.bytes {
        0 => memory::target(local.ram.free.bytes, local.ram.own.bytes),
        offered => offered,
    };
    let video = (local.gpu.as_ref())
        .filter(|gpu| !gpu.integrated)
        .map_or(0, |gpu| {
            // Free memory is short of what the node holds there already: then the whole
            // card is counted.
            let holds = (local.layers.iter()).any(|l| l.tramos.iter().any(|t| t.on_gpu));
            let bytes = if holds { gpu.total } else { gpu.free }.bytes;
            let target = memory::Hysteresis::new().for_gpu().target(bytes, 0);
            memory::Footprint::on_gpu(0).piece_budget(target, 0)
        });
    let room = memory::Footprint::new(0, model.is_moe()).node_room(
        ram,
        rung.coordinator,
        0,
        rung.cache_reserve as f64 / rung.need.max(1) as f64,
        video,
    );
    room < rung.need
}

/// The layers of `model` in `node`'s tramos with a trunk (and its disk tramos).
fn layers_on(node: &NodeStatus, model: ModelId) -> Vec<(u32, u32)> {
    let name = &Manifest::builtin(model).model;
    let parse = |text: &str| {
        let range = crate::parse_range::<u32>(text).ok()?;
        Some((range.start, range.end))
    };
    (node.layers.iter())
        .filter(|layer| layer.model == *name)
        .flat_map(|layer| {
            let trunks = layer.tramos.iter().filter(|t| t.trunk).map(|t| &t.tramo);
            trunks.chain(&layer.disk).filter_map(|text| parse(text))
        })
        .collect()
}

fn layer_count(model: ModelId) -> Option<u32> {
    let name = &Manifest::builtin(model).model;
    (ui_network::known_models().iter())
        .find(|known| known.name == *name)
        .map(|known| known.layers)
}

fn covered(ranges: &[(u32, u32)], total: u32) -> u32 {
    ui_network::union_len(ranges.iter().copied(), total)
}

/// Where the layers of a model are now, seen from this PC.
#[derive(Debug, Default)]
struct Served {
    total: u32,
    covered: u32,
    here: bool,
    net: bool,
    /// Every layer is on this PC.
    whole_here: bool,
}

/// `mine` are the layers this PC holds ([`layers_on`]).
fn served_by(status: &Status, model: Option<ModelId>, mine: &[(u32, u32)]) -> Served {
    let Some((model, total)) = model.and_then(|m| Some((m, layer_count(m)?))) else {
        return Served::default();
    };
    let others: Vec<(u32, u32)> = (status.nodes.peers.iter())
        .flat_map(|peer| layers_on(peer, model))
        .collect();
    let all: Vec<(u32, u32)> = mine.iter().chain(&others).copied().collect();
    // Holding it whole, this PC needs nobody.
    let whole_here = total > 0 && covered(mine, total) == total;
    Served {
        total,
        covered: covered(&all, total),
        here: !mine.is_empty(),
        net: !others.is_empty() && !whole_here,
        whole_here,
    }
}

/// The bytes of `id` on this PC that deleting it would free: its own files (of those
/// `removable`), its node pieces and its client pieces.
fn disk_bytes(removable: &[PathBuf], id: ModelId, pieces: &ModelPieces) -> u64 {
    let files: u64 = (removable.iter())
        .filter_map(|path| std::fs::metadata(path).ok())
        .filter(|meta| meta.is_file())
        .map(|meta| meta.len())
        .sum();
    let prefix = format!("{id} ");
    let client: u64 = (pieces.needed.iter())
        .filter(|(name, _, here)| *here && name.starts_with(&prefix))
        .map(|(_, bytes, _)| bytes)
        .sum();
    files + pieces.pieces.bytes.bytes + client
}

/// What `model` keeps in memory to run whole: the ends of whoever embeds plus the
/// trunks and experts its nodes hold.
fn held_bytes(model: ModelId) -> u64 {
    let manifest = Manifest::builtin(model);
    let ends = manifest
        .piece(&PieceId::Ends)
        .map_or(0, |piece| piece.bytes());
    ends + Ladder::need(manifest)
}

/// The model the person chose by hand, saved in `file` (`MODEL_FILE`); `None` is
/// Auto. The API writes it and the node reads it, so the node serves what was
/// chosen even when it is not on the ladder.
pub fn chosen_model(file: &Path) -> Option<ModelId> {
    catalogue::find(&iamule_control::read_selected(file)).flatten()
}

/// The files to download to use the model, without counting twice those already
/// in `needed` (tokenizer and draft). The main GGUF is not in `downloaded`, so it
/// is added here: it is what the panel confirms.
fn download_of(pieces: &ModelPieces, files: &[FileView]) -> Progress {
    let mut items: HashMap<String, (u64, bool)> = HashMap::new();
    for (name, bytes, here) in &pieces.needed {
        items
            .entry(name.clone())
            .and_modify(|(_, present)| *present |= *here)
            .or_insert((*bytes, *here));
    }
    for file in files {
        items
            .entry(file.name.clone())
            .and_modify(|(_, present)| *present |= file.here)
            .or_insert((file.bytes.bytes, file.here));
    }
    Progress::of(items.values().copied())
}

/// What this PC holds of a model, worked out only from what is on disk.
#[derive(Debug, Clone, PartialEq)]
struct Holding {
    status: Availability,
    /// Of what this PC needs (the client part), not of the whole model.
    percent: f64,
    /// The client files and pieces still missing, with their size.
    lacking: Vec<(String, u64)>,
    /// The bytes of those a GGUF on disk does not hold.
    to_download: u64,
}

/// The state of a model on this PC. `gguf` is whether its verified GGUF is in the
/// models folder, `pieces` the node pieces cut from it and `client` the client
/// files and pieces (`name, bytes, here`), `not_in_gguf` the bytes of the missing
/// ones it does not hold. A GGUF on disk is never `Missing`: the
/// node cuts the pieces from it when it uses the model.
fn holding(
    gguf: bool,
    pieces: &Progress,
    client: &[(String, u64, bool)],
    not_in_gguf: u64,
) -> Holding {
    let need = Progress::of(client.iter().map(|&(_, bytes, here)| (bytes, here)));
    let client_ready = need.total > 0 && need.count == need.total;
    let cut = pieces.total > 0 && pieces.count == pieces.total;
    let (status, percent) = if client_ready && (cut || pieces.total == 0) {
        (Availability::Ready, 100.0)
    } else if gguf {
        // The node cuts the pieces from it; the tokenizer and small draft in `lacking`
        // are fetched when the model is used, if the person agrees (see `lacking`).
        (Availability::OnDisk, 100.0)
    } else if client_ready {
        (Availability::Client, 100.0)
    } else if need.count > 0 || pieces.count > 0 {
        (Availability::Partial, need.percent)
    } else {
        (Availability::Missing, 0.0)
    };
    let lacking: Vec<(String, u64)> = (client.iter())
        .filter(|(_, _, here)| !here)
        .map(|(name, bytes, _)| (name.clone(), *bytes))
        .collect();
    let to_download = match gguf {
        true => not_in_gguf,
        false => lacking.iter().map(|(_, bytes)| bytes).sum(),
    };
    Holding {
        to_download,
        status,
        percent,
        lacking,
    }
}

/// How many nodes (this one and the peers) serve layers of `id`.
fn serving_nodes(status: &Status, id: Option<ModelId>) -> usize {
    let Some(id) = id else { return 0 };
    let name = Manifest::builtin(id).model.as_str();
    let nodes = std::iter::once(&status.nodes.local).chain(status.nodes.peers.iter());
    nodes
        .filter(|node| {
            (node.layers.iter()).any(|layer| layer.model == name && !layer.tramos.is_empty())
        })
        .count()
}

/// Whether the GGUF(s) of `id` are in `dirs` whole (the draft is a single GGUF). A model
/// that only exists as pieces has none.
fn gguf_here(dirs: &[PathBuf], id: Option<ModelId>) -> bool {
    match id {
        Some(id) => !id.pieces_only() && models::missing_in(dirs, id.files()).is_empty(),
        None => models::missing_in(dirs, &[models::DRAFT]).is_empty(),
    }
}

/// The files to download, the full GGUF first: the panel shows them with their
/// SHA before asking for confirmation.
fn files_of_at(dirs: &[PathBuf], id: Option<ModelId>) -> Vec<FileView> {
    let files = models::model_files(id);
    let missing = models::missing_in(dirs, &files);
    files
        .into_iter()
        .map(|file| FileView::of(file, !missing.iter().any(|m| m.name == file.name)))
        .collect()
}

/// The tramos the nodes say they serve of a model, split into RAM and GPU.
fn served(status: &Status, id: Option<ModelId>) -> (usize, usize) {
    let Some(id) = id else {
        return (0, 0);
    };
    let name = Manifest::builtin(id).model.as_str();
    let mut ram = 0;
    let mut gpu = 0;
    let nodes = std::iter::once(&status.nodes.local).chain(status.nodes.peers.iter());
    for node in nodes {
        for layer in &node.layers {
            if layer.model == name {
                for tramo in &layer.tramos {
                    if tramo.on_gpu {
                        gpu += 1;
                    } else {
                        ram += 1;
                    }
                }
            }
        }
    }
    (ram, gpu)
}

/// Whether this node holds tramos of `id` now.
pub fn serves_locally(status: &Status, id: ModelId) -> bool {
    let name = Manifest::builtin(id).model.as_str();
    (status.nodes.local.layers.iter()).any(|l| l.model == name && !l.tramos.is_empty())
}

/// The library the panel asks for, computed over the same snapshot `/api/status`
/// answers. With the API stopped it uses only what is on disk.
pub fn model_views(status: &Status, selected: &str) -> Vec<ModelView> {
    model_views_at(status, selected, crate::models_dir::folders())
}

/// Like [`model_views`], with explicit models folders so the states can be
/// tested without touching this machine's GGUFs.
pub fn model_views_at(status: &Status, selected: &str, dirs: &[PathBuf]) -> Vec<ModelView> {
    let free = status.nodes.local.ram.disk_free;
    let ladder = Ladder::builtin();
    // One read of the folder and one cache of manifests for every row.
    let names: Vec<_> = dirs.iter().map(|dir| library::file_names(dir)).collect();
    let mut cache = HashMap::new();
    catalogue::entries()
        .iter()
        .map(|item| {
            let (id, model, role) = (item.id.as_str(), item.model, item.role);
            let mut pieces = match model {
                Some(id) => status
                    .models
                    .iter()
                    .find(|m| m.id == item.id)
                    .cloned()
                    .unwrap_or_else(|| model_pieces(id, &mut cache)),
                None => draft_pieces_at(dirs),
            };
            let (pieces_ram, pieces_gpu) = served(status, model);
            let files = files_of_at(dirs, model);
            // With a model still to be downloaded goes what reads its pictures. One
            // already here gets it at its first picture.
            let gguf = gguf_here(dirs, model);
            let vision = model.and_then(crate::image_encoder::file_to_fetch);
            if let Some(file) = vision
                && !gguf
                && pieces.needed.iter().any(|(_, _, here)| !here)
            {
                let here = models::missing_in(dirs, &[file]).is_empty();
                pieces.needed.push((file.name.to_string(), file.size, here));
            }
            let download = download_of(&pieces, &files);
            let held = holding(gguf, &pieces.pieces, &pieces.needed, pieces.not_in_gguf);
            let mine = model.map_or_else(Vec::new, |m| layers_on(&status.nodes.local, m));
            let serving = served_by(status, model, &mine);
            let needs_network = needs_network(model, &status.nodes.local, serving.whole_here);
            let removable: Vec<PathBuf> = model.map_or_else(Vec::new, |m| {
                (dirs.iter().zip(&names))
                    .flat_map(|(dir, names)| library::removable_among(dir, names, m))
                    .collect()
            });
            let fit = status.model.fits.iter().find(|fit| fit.id == id).cloned();
            let others = !status.nodes.peers.is_empty() || status.nodes.connected > 0;
            // Every layer served by someone, this PC or not: it can be asked over the network.
            let network_covers = serving.total > 0 && serving.covered == serving.total;
            let network_can = others
                && (network_covers
                    || (fit.as_ref()).is_some_and(|fit| fit.offered.bytes >= fit.needed.bytes));
            let (note, selectable) = match role {
                ModelRole::Ladder => (String::new(), true),
                ModelRole::Draft => (
                    "draft only: it does not change the network's model".into(),
                    false,
                ),
                ModelRole::Library if needs_network => (
                    "needs the network: it is far larger than this PC's memory; \
                     it answers once enough nodes serve it"
                        .into(),
                    true,
                ),
                ModelRole::Library => ("chosen by hand: it is not on Auto's ladder".into(), true),
            };
            let entry = model.and_then(|id| {
                let key = id.to_string();
                status.model.ladder.iter().find(|r| r.id == key)
            });
            let margins = model.and_then(|id| {
                let i = ladder.rung_of_id(id)?;
                Some((
                    Memory::of(ladder.needed(i, LADDER_UP_MARGIN).ceil() as u64),
                    Memory::of(ladder.needed(i, LADDER_MARGIN).ceil() as u64),
                ))
            });
            ModelView {
                selected: id == selected,
                selectable,
                status: held.status,
                downloaded: download.bytes,
                total: download.total_bytes,
                percent: download.percent,
                have_percent: held.percent,
                lacking_bytes: Memory::of(held.lacking.iter().map(|(_, bytes)| bytes).sum()),
                to_download: Memory::of(held.to_download),
                lacking: held.lacking.into_iter().map(|(name, _)| name).collect(),
                nodes: serving_nodes(status, model),
                pieces_bytes: pieces.pieces.bytes,
                pieces_total_bytes: pieces.pieces.total_bytes,
                pieces_disk: pieces.pieces.count,
                pieces_total: pieces.pieces.total,
                pieces_ram,
                pieces_gpu,
                free,
                choose: margins.as_ref().map(|(choose, _)| *choose),
                keep: margins.as_ref().map(|(_, keep)| *keep),
                need: entry.map(|r| r.need),
                reserve: entry.map(|r| r.reserve),
                files,
                needs_network,
                network_can,
                network_covers,
                layers: serving.total,
                layers_covered: serving.covered,
                serving_here: serving.here,
                serving_net: serving.net,
                disk_bytes: Memory::of(model.map_or(0, |m| disk_bytes(&removable, m, &pieces))),
                local_layers: (mine.iter())
                    .map(|(start, end)| format!("{start}..{end}"))
                    .collect(),
                memory: Memory::of(model.map_or(models::DRAFT.size, held_bytes)),
                downloading: false,
                // A model this node serves cannot be deleted (the API refuses it too).
                deletable: !removable.is_empty()
                    && model.is_some_and(|m| !serves_locally(status, m)),
                network_fit: fit,
                stars: model.map(ModelId::stars).unwrap_or_default(),
                images: model.is_some_and(ModelId::sees_images)
                    && crate::backends::VISION.is_some(),
                id: id.to_string(),
                label: item.label.clone(),
                role,
                note,
            }
        })
        .collect()
}

/// A snapshot without network, for the library when the API is stopped. Disk
/// figures are read the same; what only the API knows stays at zero.
pub fn offline_status() -> Status {
    let ram = local_ram();
    Status {
        versions: Versions::here(None, None),
        models_dir: models_dir::current().clone(),
        model: ModelState {
            chosen: None,
            chosen_images: None,
            ladder: ladder_entries(Ladder::builtin()),
            fits: Vec::new(),
            upgrade: None,
        },
        nodes: Nodes {
            local: NodeStatus {
                peer: String::new(),
                device: device_of(None, crate::backends::requested().as_deref()),
                ram,
                gpu: None,
                caches: None,
                layers: Vec::new(),
                rtt_ms: None,
                link: None,
                layer_micros: 0,
            },
            peers: Vec::new(),
            connected: 0,
            idle: Vec::new(),
        },
        models: Vec::new(),
        downloads: Downloads {
            queued: Progress::default(),
            downloading: Progress::default(),
            done: Progress::default(),
            failed: Progress::default(),
            note: "the API is not running",
        },
        contribution: Contribution {
            requests_local: 0,
            turns_for_peers: None,
            bytes_shared: None,
            layers: 0,
            pieces: 0,
            bytes: Memory::of(0),
            node_status_at: None,
        },
        credits: Credits {
            note: "the API is not running",
            ..Credits::default()
        },
        clients: Vec::new(),
        network: Vec::new(),
        votes: Vec::new(),
        importing: None,
        reviewing: None,
        preparing: None,
    }
}

/// The GPU the engine computes on and the backend that drives it (`vulkan`, `cuda`).
/// The node writes it into its status file; the API, a separate process in the app,
/// reads it from there.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct EngineGpu {
    pub backend: String,
    pub gpu: GpuStatus,
}

/// The device the node computes on, only as far as it is known: the graphics device
/// its engine loaded, or the CPU if it was asked for. Nothing is assumed otherwise.
fn device_of(gpu: Option<&EngineGpu>, requested: Option<&str>) -> String {
    if let Some(EngineGpu { backend, gpu }) = gpu {
        return format!("{backend}: {}", gpu.name);
    }
    // Without a GPU the engine computes on, the device variable can name a backend that
    // was not loaded, so it is not reported as active.
    match requested {
        Some("cpu") => "cpu".to_string(),
        _ => UNKNOWN.to_string(),
    }
}

/// The GPU this process's engine really computes on: the ggml device if one is loaded,
/// else the CUDA device candle settled on. A GPU that is merely present (the node runs
/// on the CPU) is not reported, and neither is one whose memory cannot be read: no
/// figure is invented. Nothing is loaded to find out.
pub(crate) fn engine_gpu() -> Option<EngineGpu> {
    if let Some(gpu) = iamule_model::ggml::get() {
        let (free, total) = gpu.memory();
        return Some(EngineGpu {
            backend: gpu.kind().name().to_ascii_lowercase(),
            gpu: GpuStatus {
                name: gpu.name().to_string(),
                integrated: gpu.is_integrated(),
                free: Memory::of(free),
                total: Memory::of(total),
            },
        });
    }
    let device = iamule_model::active_device().filter(|device| device.is_cuda())?;
    let (free, total) = iamule_model::gpu_memory(device).ok().flatten()?;
    // `detect` loads the driver and DLLs: once, and only when candle computes on CUDA.
    static NAME: OnceLock<Option<String>> = OnceLock::new();
    let name = NAME.get_or_init(|| match iamule_model::cuda::detect() {
        iamule_model::cuda::Gpu::Ready(name) => Some(name),
        _ => None,
    });
    Some(EngineGpu {
        backend: "cuda".into(),
        gpu: GpuStatus {
            name: name.clone()?,
            integrated: false,
            free: Memory::of(free),
            total: Memory::of(total),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;
    use iamule_net::{Holdings, NetEvent, PeerId};

    use clap::ValueEnum;

    fn needs(model: Option<ModelId>, local: &NodeStatus) -> bool {
        let model = model.unwrap();
        let total = layer_count(model).unwrap_or(0);
        let whole = total > 0 && covered(&layers_on(local, model), total) == total;
        needs_network(Some(model), local, whole)
    }

    #[test]
    fn a_saved_choice_that_is_not_a_catalogue_id_reads_as_auto() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("m.txt");
        for (text, model) in [
            ("qwen3.5-0.8b", Some(ModelId::Qwen35_0_8b)),
            ("spark-x2.6-4b", None),
            ("qwen3-0.6b", None), // the draft is not a network model
            ("garbage text", None),
        ] {
            std::fs::write(&file, text).unwrap();
            assert_eq!(chosen_model(&file), model, "{text}");
        }
    }

    #[test]
    fn a_status_from_an_older_api_still_parses() {
        let mut value = serde_json::to_value(status_with(Vec::new(), 1 << 30)).unwrap();
        let object = value.as_object_mut().unwrap();
        object.remove("network");
        object.remove("votes");
        let local = object["nodes"]["local"].as_object().cloned().unwrap();
        let mut old_local = local;
        for field in ["rtt_ms", "link", "layer_micros"] {
            old_local.remove(field);
        }
        object["nodes"]["local"] = serde_json::Value::Object(old_local);
        let status: Status = serde_json::from_value(value).unwrap();
        assert!(status.network.is_empty() && status.votes.is_empty());
        assert_eq!(status.nodes.local.rtt_ms, None);
        assert_eq!(status.nodes.local.layer_micros, 0);
    }

    /// The JSON the desktop app is written against. If the API changes what it
    /// serializes, this fails; `IAMULE_WRITE_FIXTURE=1` rewrites the file.
    #[test]
    fn the_status_fixture_is_what_the_api_serializes() {
        use crate::ui_network::Known;
        use iamule_net::{Holdings, Tramo};

        let name = "Qwen3-4B-Q4_K_M";
        let trunk = |layers: std::ops::Range<u32>| Tramo {
            layers,
            trunk: true,
            experts: 0..0,
        };
        let on = |tramos, micros| Holdings {
            model: name.into(),
            tramos,
            layer_micros: micros,
            ..Holdings::default()
        };
        let (mine, theirs) = (on(vec![trunk(0..18)], 1000), on(vec![trunk(18..36)], 3000));
        let voter = Holdings {
            offer: 85,
            ram: 37,
            accepts: 0b101,
            ..Holdings::default()
        };
        let holders = [
            Holder {
                peer: "12D3KooWtest".into(),
                local: true,
                holdings: &mine,
            },
            Holder {
                peer: "12D3KooWpeer".into(),
                local: false,
                holdings: &theirs,
            },
            Holder {
                peer: "12D3KooWvoter".into(),
                local: false,
                holdings: &voter,
            },
        ];
        let known = [Known {
            id: "qwen3-4b".into(),
            name: name.into(),
            layers: 36,
        }];
        let rungs = [
            "glm-4.7-flash".to_string(),
            "qwen3-14b".into(),
            "qwen3-4b".into(),
        ];

        let mut status = status_with(Vec::new(), 1 << 30);
        status.nodes.peers.push(NodeStatus {
            peer: "12D3KooWpeer".into(),
            device: UNKNOWN.into(),
            ram: Ram::default(),
            gpu: None,
            caches: None,
            layers: vec![layers_of(&theirs, &[], &[])],
            rtt_ms: Some(12.4),
            link: Some("relay-only".into()),
            layer_micros: 3000,
        });
        // The peer that serves and one more that holds nothing.
        status.nodes.connected = 2;
        status.nodes.idle = vec![ConnectedPeer {
            peer: "12D3KooWIdlePeerWithoutLayers".into(),
            rtt_ms: Some(41.0),
            link: Some("direct".into()),
        }];
        status.nodes.local.layer_micros = 1000;
        status.network = ui_network::network_models(&holders, &known);
        status.votes = ui_network::votes(&holders, &rungs);

        let mut value = serde_json::to_value(&status).unwrap();
        // The folder of the models is this PC's: pin a fixed path, keep the shape.
        value["models_dir"]["path"] = r"C:\Users\someone\AppData\Local\IAMule\models".into();
        // The versions move with each release: pin them, keep the shape.
        value["versions"] = serde_json::json!({ "app": "0.12.0", "network": "0.11.0", "newer_network": "0.13.0", "newer_app": "0.13.0" });
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../iamule-desktop/tests/fixtures/status.json"
        );
        if std::env::var_os("IAMULE_WRITE_FIXTURE").is_some() {
            std::fs::create_dir_all(std::path::Path::new(file).parent().unwrap()).unwrap();
            std::fs::write(file, serde_json::to_string_pretty(&value).unwrap() + "\n").unwrap();
        }
        let stored: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
        assert_eq!(
            stored, value,
            "run with IAMULE_WRITE_FIXTURE=1 to rewrite it"
        );
    }

    #[test]
    fn memory_carries_bytes_gib_and_gb() {
        let m = Memory::of(1 << 30);
        assert_eq!(m.bytes, 1_073_741_824);
        assert_eq!(m.gib, 1.0);
        assert_eq!(m.gb, 1.074);
        let json = serde_json::to_value(m).unwrap();
        assert_eq!(json["bytes"], 1_073_741_824u64);
        assert_eq!(json["gib"], 1.0);
        assert!(json.get("gb").is_some());
    }

    #[test]
    fn the_ladder_keeps_its_order_and_reserve() {
        let entries = ladder_entries(Ladder::builtin());
        assert_eq!(
            entries.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            vec![
                "qwen3.6-35b-a3b",
                "glm-4.7-flash",
                "qwen3-14b",
                "qwen3.5-9b",
                "qwen3-4b"
            ]
        );
        assert!(entries[0].reserve.bytes > 0);
        assert!(entries.iter().all(|r| r.need.bytes > 0 && r.need.gib > 0.0));
        assert_eq!(entries[0].need_gib, entries[0].need.gib);
        assert_eq!(entries[0].reserve_gib, entries[0].reserve.gib);
        let json = serde_json::to_value(&entries[0]).unwrap();
        assert_eq!(json["need_gib"], entries[0].need_gib);
        assert_eq!(json["reserve"]["bytes"], entries[0].reserve.bytes);
    }

    #[test]
    fn layers_keep_tramos_experts_disk_and_gpu() {
        let holdings = Holdings {
            model: "Qwen3-4B-Q4_K_M".into(),
            tramos: vec![Tramo {
                layers: 0..4,
                trunk: true,
                experts: 0..8,
            }],
            taking: vec![Tramo {
                layers: 4..6,
                trunk: false,
                experts: 8..16,
            }],
            disk: vec![10..12],
            disk_taking: vec![12..13],
            ..Holdings::default()
        };
        let whole = vec![0..4];
        let layers = layers_of(&holdings, &whole, &[]);
        assert_eq!(layers.tramos[0].tramo, "0..4");
        assert_eq!(layers.tramos[0].experts, "0..8");
        assert!(layers.tramos[0].on_gpu);
        assert!(layers_of(&holdings, &[], &whole).tramos[0].on_gpu);
        assert_eq!(layers.taking[0], "4..6 (experts)");
        assert_eq!(layers.disk, vec!["10..12"]);
        assert_eq!(layers.disk_taking, vec!["12..13"]);
        assert!(!layers_of(&holdings, &[], &[]).tramos[0].on_gpu);
    }

    #[test]
    fn downloads_count_what_is_here_and_what_is_missing() {
        let items = [(100u64, true), (300, false)];
        let done = Progress::of(items);
        let queued = Progress::of(items.map(|(bytes, here)| (bytes, !here)));
        assert_eq!((done.count, done.bytes.bytes, done.percent), (1, 100, 25.0));
        assert_eq!(
            (queued.count, queued.bytes.bytes, queued.percent),
            (1, 300, 75.0)
        );
        assert_eq!(Progress::default().percent, 0.0);
    }

    #[test]
    fn downloads_show_both_units_and_say_what_cannot_be_read() {
        let downloads = Downloads {
            queued: Progress::of([(100, false), (300, false)]),
            downloading: Progress::default(),
            done: Progress::of([(100, true), (300, true)]),
            failed: Progress::default(),
            note: DOWNLOADS_NOTE,
        };
        let json = serde_json::to_value(&downloads).unwrap();
        for state in ["queued", "downloading", "done", "failed"] {
            assert!(json[state]["bytes"]["bytes"].is_number());
            assert!(json[state]["bytes"]["gib"].is_number());
            assert!(json[state]["bytes"]["gb"].is_number());
            assert!(json[state]["total_bytes"]["bytes"].is_number());
            assert!(json[state]["percent"].is_number());
        }
        assert_eq!(json["queued"]["percent"], 0.0);
        assert_eq!(json["done"]["percent"], 100.0);
        assert_eq!(json["note"], DOWNLOADS_NOTE);
    }

    fn file(name: &str, bytes: u64, here: bool) -> Needed {
        Needed {
            name: name.into(),
            bytes,
            here,
            in_gguf: false,
        }
    }

    #[test]
    fn shared_files_count_once_and_an_error_is_not_a_complete_download() {
        let mut unique = HashMap::new();
        let (first, error) = downloaded_of(
            Ok(vec![file("tokenizer", 10, true), file("a ends", 90, false)]),
            &mut unique,
        );
        assert_eq!((first.count, first.total, error), (1, 2, None));
        let (second, error) = downloaded_of(
            Ok(vec![file("tokenizer", 10, true), file("b ends", 40, true)]),
            &mut unique,
        );
        assert_eq!((second.count, second.total, error), (2, 2, None));
        assert_eq!(unique.len(), 3);

        let (failed, error) = downloaded_of(Err(anyhow::anyhow!("no MTP piece")), &mut unique);
        assert_eq!((failed.count, failed.total, failed.percent), (0, 0, 0.0));
        assert_eq!(error.as_deref(), Some("no MTP piece"));
        assert_eq!(unique.len(), 3, "a failure adds nothing to the totals");
    }

    #[test]
    fn clients_are_classified_without_keeping_the_header() {
        let ua = |value: &str| {
            let mut headers = HeaderMap::new();
            headers.insert("user-agent", HeaderValue::from_str(value).unwrap());
            ClientKind::from_headers(&headers)
        };
        assert_eq!(ua("iamule/0.11"), ClientKind::IamuleNode);
        assert_eq!(ua("OpenCode/1.2"), ClientKind::OpenCode);
        assert_eq!(ua("Visual Studio Code 1.90"), ClientKind::VsCode);
        assert_eq!(ua("curl/8"), ClientKind::OpenAiApi);
        let mut headers = HeaderMap::new();
        headers.insert("user-agent", HeaderValue::from_static("curl/8"));
        headers.insert("x-iamule-client", HeaderValue::from_static("opencode"));
        assert_eq!(ClientKind::from_headers(&headers), ClientKind::OpenCode);
        headers.insert(
            "x-iamule-client",
            HeaderValue::from_static("C:\\secret\\token"),
        );
        assert_eq!(ClientKind::from_headers(&headers), ClientKind::OpenAiApi);
    }

    #[test]
    fn registry_counts_requests_without_secrets() {
        let registry = ClientRegistry::default();
        registry.note(ClientKind::VsCode, "/v1/chat/completions");
        registry.note(ClientKind::VsCode, "/v1/chat/completions");
        registry.note(ClientKind::OpenCode, "/v1/models");
        let clients = registry.snapshot();
        assert_eq!(clients.len(), 2);
        assert_eq!(clients[0].kind, "opencode");
        assert_eq!(clients[1].requests, 2);
        assert_eq!(clients[1].endpoint, "/v1/chat/completions");
        assert!(clients[1].last_seen > 0);
        let json = serde_json::to_string(&clients).unwrap();
        assert!(!json.contains("secret"));
        assert!(!json.contains("token"));
    }

    fn engine(backend: &str) -> EngineGpu {
        EngineGpu {
            backend: backend.into(),
            gpu: GpuStatus {
                name: "Test GPU".into(),
                integrated: false,
                free: Memory::of(1 << 30),
                total: Memory::of(8 << 30),
            },
        }
    }

    #[test]
    fn the_device_is_only_what_is_known() {
        // The prefix is the backend the engine really uses, whatever else is present.
        assert_eq!(device_of(Some(&engine("vulkan")), None), "vulkan: Test GPU");
        assert_eq!(
            device_of(Some(&engine("cuda")), Some("vulkan")),
            "cuda: Test GPU"
        );
        // Without a GPU the engine computes on, nothing is assumed about the backend.
        assert_eq!(device_of(None, Some("cpu")), "cpu");
        assert_eq!(device_of(None, None), "unknown");
        assert_eq!(device_of(None, Some("vulkan")), "unknown");
    }

    #[test]
    fn the_gpu_travels_through_the_node_status_file() {
        let json = serde_json::to_value(Some(engine("cuda"))).unwrap();
        let read: EngineGpu = serde_json::from_value(json).unwrap();
        assert_eq!(read.backend, "cuda");
        assert_eq!(read.gpu.total.bytes, 8 << 30);
        // A node on the CPU writes `null`: no GPU.
        assert!(serde_json::from_value::<EngineGpu>(serde_json::Value::Null).is_err());
    }

    #[test]
    fn a_process_that_loaded_no_engine_reports_no_gpu() {
        // The test process never loads ggml nor settles on a CUDA device: a GPU that is
        // merely present on this PC must not show up as the engine's.
        if iamule_model::ggml::get().is_none()
            && iamule_model::active_device().is_none_or(|d| !d.is_cuda())
        {
            assert!(engine_gpu().is_none());
        }
    }

    #[test]
    fn choosing_and_keeping_match_the_handbook() {
        use crate::ladder::{LADDER_MARGIN, LADDER_UP_MARGIN};
        let ladder = Ladder::builtin();
        let round = |bytes: f64| (bytes / GIB * 10.0).round() / 10.0;
        let figures = [
            (
                round(ladder.needed(0, LADDER_UP_MARGIN)),
                27.5,
                round(ladder.needed(0, LADDER_MARGIN)),
                24.5,
            ),
            (
                round(ladder.needed(1, LADDER_UP_MARGIN)),
                22.7,
                round(ladder.needed(1, LADDER_MARGIN)),
                20.2,
            ),
            (
                round(ladder.needed(2, LADDER_UP_MARGIN)),
                12.0,
                round(ladder.needed(2, LADDER_MARGIN)),
                10.9,
            ),
            (
                round(ladder.needed(3, LADDER_UP_MARGIN)),
                6.0,
                round(ladder.needed(3, LADDER_MARGIN)),
                5.4,
            ),
            (
                round(ladder.needed(4, LADDER_UP_MARGIN)),
                4.7,
                round(ladder.needed(4, LADDER_MARGIN)),
                4.4,
            ),
        ];
        for (choose, want_choose, keep, want_keep) in figures {
            assert_eq!(choose, want_choose);
            assert_eq!(keep, want_keep);
        }
    }

    fn progress(count: usize, total: usize, bytes: u64, total_bytes: u64) -> Progress {
        Progress {
            count,
            total,
            bytes: Memory::of(bytes),
            total_bytes: Memory::of(total_bytes),
            percent: percent(bytes, total_bytes),
        }
    }

    fn model_pieces_of(id: &str, files: (usize, usize), pieces: (usize, usize)) -> ModelPieces {
        ModelPieces {
            not_in_gguf: 0,
            id: id.into(),
            needed: ["a.gguf", "tokenizer.json", "pieza-extra"]
                .into_iter()
                .take(files.1)
                .enumerate()
                .map(|(i, name)| (name.into(), 100, i < files.0))
                .collect(),
            downloaded: progress(files.0, files.1, 100 * files.0 as u64, 100 * files.1 as u64),
            pieces: progress(
                pieces.0,
                pieces.1,
                10 * pieces.0 as u64,
                10 * pieces.1 as u64,
            ),
            error: None,
        }
    }

    fn client_items(here: &[bool]) -> Vec<(String, u64, bool)> {
        (here.iter().enumerate())
            .map(|(i, &here)| (format!("part{i}"), 100, here))
            .collect()
    }

    #[test]
    fn a_complete_model_has_its_pieces_and_its_client_files() {
        let held = holding(
            false,
            &progress(3, 3, 30, 30),
            &client_items(&[true, true]),
            0,
        );
        assert_eq!((held.status, held.percent), (Availability::Ready, 100.0));
        assert!(held.lacking.is_empty());
    }

    #[test]
    fn a_verified_gguf_is_on_disk_and_never_missing() {
        // Nothing cut and nothing of the client part: the node imports it when it uses it.
        let held = holding(
            true,
            &progress(0, 40, 0, 400),
            &client_items(&[false, false]),
            0,
        );
        assert_eq!((held.status, held.percent), (Availability::OnDisk, 100.0));
        // With part of the pieces cut it is still the GGUF that makes it usable.
        let held = holding(
            true,
            &progress(9, 40, 90, 400),
            &client_items(&[true, false]),
            0,
        );
        assert_eq!(held.status, Availability::OnDisk);
        // What is still missing (a tokenizer) is reported, so it can be downloaded.
        assert_eq!(held.lacking, vec![("part1".to_string(), 100)]);
    }

    #[test]
    fn only_what_the_gguf_does_not_hold_is_to_download() {
        let items = |names: &[&str]| -> Vec<(String, u64, bool)> {
            (names.iter())
                .map(|name| (name.to_string(), 100, false))
                .collect()
        };
        let needed = items(&["tokenizer.json", "m ends", "m ple", "m mtp"]);
        let pieces = progress(0, 40, 0, 400);
        let held = holding(true, &pieces, &needed, 200);
        assert_eq!((held.lacking.len(), held.to_download), (4, 200));
        assert_eq!(holding(false, &pieces, &needed, 200).to_download, 400);
    }

    #[test]
    fn a_client_with_its_files_is_ready_for_the_network() {
        let held = holding(
            false,
            &progress(0, 40, 0, 400),
            &client_items(&[true, true]),
            0,
        );
        assert_eq!((held.status, held.percent), (Availability::Client, 100.0));
        // Some pieces cut on top of the client part are still a client.
        let held = holding(
            false,
            &progress(5, 40, 50, 400),
            &client_items(&[true, true]),
            0,
        );
        assert_eq!(held.status, Availability::Client);
    }

    #[test]
    fn a_half_done_client_says_what_is_missing_and_counts_only_what_it_needs() {
        let held = holding(
            false,
            &progress(0, 40, 0, 400),
            &client_items(&[true, false, false]),
            0,
        );
        assert_eq!(held.status, Availability::Partial);
        assert_eq!(held.percent, 33.3);
        assert_eq!(
            held.lacking,
            vec![("part1".to_string(), 100), ("part2".to_string(), 100)]
        );
        // Pieces alone, without the client part, are also a partial state.
        let held = holding(
            false,
            &progress(3, 40, 30, 400),
            &client_items(&[false, false]),
            0,
        );
        assert_eq!((held.status, held.percent), (Availability::Partial, 0.0));
    }

    #[test]
    fn an_empty_network_offers_nothing_against_what_each_model_needs() {
        let table = PeerTable::new();
        for id in [ModelId::Qwen3_4b, ModelId::Qwen3_14b] {
            let fit = network_fit(&table, id);
            assert_eq!(fit.id, id.to_string());
            assert_eq!(fit.offered.bytes, 0);
            // At least the model's pieces with the keep margin.
            let rung = crate::ladder::Rung::builtin(id);
            let margin = rung.need as f64 * LADDER_MARGIN;
            assert!(fit.needed.bytes as f64 >= margin, "{fit:?}");
        }
    }

    #[test]
    fn the_upgrade_is_asked_only_while_the_node_holds_it_back() {
        let ladder = Ladder::builtin();
        let bottom = ladder.rungs.len() - 1;
        let node = |accepts: u8, would: u8, gib: u64| Holdings {
            model: ladder.rungs[bottom].name.clone(),
            offer: crate::ladder::offer_units(gib << 30),
            ram: crate::ladder::offer_units(gib << 30),
            accepts,
            would,
            ..Default::default()
        };
        let table_of = |node: &Holdings| {
            let mut table = PeerTable::new();
            let peer = iamule_net::PeerId::random();
            crate::node::tests::hear(&mut table, peer, Some(node.clone()));
            table
        };
        let upgrade = |node: Holdings| upgrade_of(&table_of(&node), ladder, &node, 0);
        let held_back = node(1 << bottom, u8::MAX, 100);
        assert_eq!(upgrade(held_back.clone()), Some(ladder.rungs[0].id));
        let no_disk = upgrade_of(&table_of(&held_back), ladder, &held_back, 1);
        assert_eq!(no_disk, None, "no room on disk for it");
        assert_eq!(upgrade(node(u8::MAX, 0, 100)), None, "accepted already");
        assert_eq!(
            upgrade(node(0, 0, 100)),
            None,
            "a node that states no rungs"
        );
        assert_eq!(
            upgrade(node(1 << bottom, u8::MAX, 4)),
            None,
            "nothing bigger fits"
        );
        let silent = node(1 << bottom, 0, 100);
        assert_eq!(
            upgrade(silent.clone()),
            None,
            "a 0.12.x node, or no download"
        );

        // What the other PCs in Auto serve is asked about too, bigger or smaller;
        // a pinned PC (no offer) does not count: the node decides without it.
        let serving = |rung: usize, offer_gib: u64| Holdings {
            model: ladder.rungs[rung].name.clone(),
            ..node(0, 0, offer_gib)
        };
        let asked = |mine: &Holdings, other: &Holdings| {
            let mut table = table_of(mine);
            for _ in 0..2 {
                let peer = iamule_net::PeerId::random();
                crate::node::tests::hear(&mut table, peer, Some(other.clone()));
            }
            upgrade_of(&table, ladder, mine, 0)
        };
        // The node's own memory is too little for anything bigger than it serves.
        let mine = node(1 << bottom, u8::MAX, 4);
        assert_eq!(asked(&mine, &serving(0, 0)), None, "pinned");
        let mine = Holdings {
            model: ladder.rungs[1].name.clone(),
            ..node(1 << 1, u8::MAX, 4)
        };
        let smaller = ladder.rungs[2].id;
        assert_eq!(asked(&mine, &serving(2, 4)), Some(smaller));
        assert_eq!(asked(&mine, &serving(2, 0)), None, "pinned");
        let accepting = Holdings {
            accepts: 0b110,
            ..mine.clone()
        };
        assert_eq!(asked(&accepting, &serving(2, 4)), None, "accepted already");

        // The library's bars agree with the question.
        let top = ladder.rungs[0].id;
        assert!(network_fit(&table_of(&held_back), top).offered.bytes > 0);
        assert_eq!(network_fit(&table_of(&silent), top).offered.bytes, 0);
    }

    #[test]
    fn the_library_shows_what_the_network_offers_each_model() {
        let mut status = status_of_16_gib();
        let fit = NetworkFit {
            id: "qwen3-4b".into(),
            offered: Memory::of(24 << 30),
            needed: Memory::of(17 << 30),
        };
        status.model.fits = vec![fit.clone()];
        let views = model_views_at(&status, "", &[]);
        let of = |id: &str| {
            views
                .iter()
                .find(|v| v.id == id)
                .unwrap()
                .network_fit
                .clone()
        };
        assert_eq!(of("qwen3-4b"), Some(fit));
        assert_eq!(of("qwen3-14b"), None);
    }

    #[test]
    fn a_model_without_anything_is_missing_and_a_whole_file_is_complete() {
        let held = holding(
            false,
            &progress(0, 40, 0, 400),
            &client_items(&[false, false]),
            0,
        );
        assert_eq!((held.status, held.percent), (Availability::Missing, 0.0));
        // The small draft has no pieces: its file is all there is.
        let held = holding(true, &Progress::default(), &client_items(&[true]), 0);
        assert_eq!(held.status, Availability::Ready);
    }

    /// The library over a folder with a verified GGUF of Qwen3.5-0.8B: never `Missing`, and
    /// `/api/models` carries the same state the app shows.
    #[test]
    fn the_library_shows_a_verified_gguf_as_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let model = ModelId::Qwen35_0_8b;
        let gguf = model.file();
        let path = dir.path().join(gguf.name);
        std::fs::File::create(&path)
            .unwrap()
            .set_len(gguf.size)
            .unwrap();
        std::fs::write(dir.path().join(format!("{}.verified", gguf.name)), "mark").unwrap();
        let views = model_views_at(&status_of_16_gib(), "", &[dir.path().to_path_buf()]);
        let view = views.iter().find(|v| v.id == model.to_string()).unwrap();
        assert_ne!(view.status, Availability::Missing);
        assert_eq!(view.have_percent, 100.0);
        let json = serde_json::to_value(view).unwrap();
        assert!(["en disco", "listo"].contains(&json["status"].as_str().unwrap()));
    }

    #[test]
    fn the_library_counts_the_nodes_that_serve_a_model() {
        let dir = tempfile::tempdir().unwrap();
        let views = model_views_at(&status_of_16_gib(), "", &[dir.path().to_path_buf()]);
        let of = |id: &str| views.iter().find(|v| v.id == id).unwrap();
        // `status_with` serves qwen3-4b from this node and nothing else.
        assert_eq!(of("qwen3-4b").nodes, 1);
        assert_eq!(of("qwen3-14b").nodes, 0);
    }

    fn status_with(models: Vec<ModelPieces>, disk_free: u64) -> Status {
        let layer = LayerStatus {
            model: Manifest::builtin(ModelId::Qwen3_4b).model.clone(),
            tramos: vec![
                TramoStatus {
                    tramo: "0..18".into(),
                    experts: "0..8".into(),
                    trunk: true,
                    on_gpu: true,
                },
                TramoStatus {
                    tramo: "18..36".into(),
                    experts: "8..16".into(),
                    trunk: false,
                    on_gpu: false,
                },
            ],
            disk: Vec::new(),
            taking: Vec::new(),
            disk_taking: Vec::new(),
        };
        Status {
            versions: Versions::here(None, None),
            models_dir: models_dir::current().clone(),
            model: ModelState {
                chosen: Some("qwen3-4b".into()),
                chosen_images: None,
                ladder: ladder_entries(Ladder::builtin()),
                fits: Vec::new(),
                upgrade: None,
            },
            nodes: Nodes {
                local: NodeStatus {
                    peer: "12D3KooWtest".into(),
                    device: "cpu".into(),
                    ram: Ram {
                        total: Memory::of(16 << 30),
                        free: Memory::of(8 << 30),
                        own: Memory::of(0),
                        disk_free: Memory::of(disk_free),
                        offered: Memory::of(0),
                    },
                    gpu: None,
                    caches: None,
                    layers: vec![layer],
                    rtt_ms: None,
                    link: None,
                    layer_micros: 0,
                },
                peers: Vec::new(),
                connected: 0,
                idle: Vec::new(),
            },
            models,
            downloads: Downloads {
                queued: Progress::default(),
                downloading: Progress::default(),
                done: Progress::default(),
                failed: Progress::default(),
                note: "",
            },
            contribution: Contribution {
                requests_local: 0,
                turns_for_peers: None,
                bytes_shared: None,
                layers: 1,
                pieces: 0,
                bytes: Memory::of(0),
                node_status_at: None,
            },
            credits: Credits::default(),
            clients: Vec::new(),
            network: Vec::new(),
            votes: Vec::new(),
            importing: None,
            reviewing: None,
            preparing: None,
        }
    }

    /// A status of a PC with 16 GiB of RAM and no GPU, for the "fits here" rows.
    fn status_of_16_gib() -> Status {
        let mut status = status_with(Vec::new(), 16 << 30);
        status.nodes.local.ram.total = Memory::of(16 << 30);
        status.nodes.local.ram.free = Memory::of(16 << 30);
        status.nodes.local.gpu = None;
        status
    }

    #[test]
    fn the_catalogue_has_a_row_for_every_model_with_its_size_and_memory() {
        let dir = tempfile::tempdir().unwrap();
        let status = status_of_16_gib();
        let views = model_views_at(&status, "", &[dir.path().to_path_buf()]);
        assert_eq!(views.len(), ModelId::value_variants().len() + 1);
        for view in views.iter().filter(|v| v.role != ModelRole::Draft) {
            assert!(view.total.bytes > 0, "{}", view.id);
            assert!(view.memory.bytes > 0, "{}", view.id);
            assert_eq!(view.status, Availability::Missing, "{}", view.id);
            assert!(
                view.selectable && !view.downloading && !view.deletable,
                "{}",
                view.id
            );
        }
    }

    #[test]
    fn sensenova_loop_is_listed_selectable_and_outside_the_ladder() {
        let dir = tempfile::tempdir().unwrap();
        let views = model_views_at(&status_of_16_gib(), "", &[dir.path().to_path_buf()]);
        let row = views
            .iter()
            .find(|v| v.id == "sensenova-loop-9b")
            .expect("the library lists SenseNova-Loop-9B");
        assert!(row.selectable && !row.deletable);
        assert_ne!(row.role, ModelRole::Ladder);
        assert_eq!(row.status, Availability::Missing);
    }

    #[test]
    fn a_model_larger_than_this_pc_needs_the_network_and_a_small_one_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let views = model_views_at(&status_of_16_gib(), "", &[dir.path().to_path_buf()]);
        let of = |id: &str| views.iter().find(|v| v.id == id).unwrap();
        assert!(of("qwen3.5-397b-a17b").needs_network);
        assert!(of("hy3").needs_network);
        assert!(of("hy3").note.contains("needs the network"));
        assert!(of("glm-5.3-flash").needs_network);
        assert!(of("glm-5.3-flash").note.contains("needs the network"));
        assert!(!of("qwen3.5-0.8b").needs_network);
        assert!(of("qwen3.5-0.8b").note.contains("not on Auto's ladder"));
        assert!(of("qwen3-4b").note.is_empty());
    }

    #[test]
    fn a_model_on_disk_is_ready_and_deletable() {
        let dir = tempfile::tempdir().unwrap();
        // Sparse files of the manifest's sizes: `missing` only checks the length.
        for file in models::model_files(Some(ModelId::Qwen35_0_8b)) {
            let f = std::fs::File::create(dir.path().join(file.name)).unwrap();
            f.set_len(file.size).unwrap();
        }
        let views = model_views_at(&status_of_16_gib(), "", &[dir.path().to_path_buf()]);
        let view = views.iter().find(|v| v.id == "qwen3.5-0.8b").unwrap();
        assert!(view.deletable);
        assert_ne!(view.status, Availability::Missing);
    }

    #[test]
    fn the_library_uses_the_snapshot_and_names_no_paths() {
        let dir = tempfile::tempdir().unwrap();
        let status = status_with(
            vec![
                model_pieces_of("glm-4.7-flash", (2, 3), (0, 9)),
                model_pieces_of("qwen3-14b", (0, 3), (0, 9)),
                model_pieces_of("qwen3-4b", (3, 3), (9, 9)),
            ],
            7 << 30,
        );
        let views = model_views_at(&status, "qwen3-4b", &[dir.path().to_path_buf()]);
        assert_eq!(
            views.iter().map(|v| v.id.as_str()).collect::<Vec<_>>(),
            catalogue::entries()
                .iter()
                .map(|e| e.id.as_str())
                .collect::<Vec<_>>()
        );
        let four = &views[4];
        assert!(four.selected);
        // Every piece and client file is in the snapshot: complete on this PC.
        assert_eq!(four.status, Availability::Ready);
        assert_eq!(
            four.downloaded.bytes, 300,
            "solo lo que está en la snapshot"
        );
        assert!(
            four.total.bytes > 300,
            "el total incluye el GGUF principal que muestra el diálogo"
        );
        assert_eq!(
            (four.pieces_ram, four.pieces_gpu, four.pieces_total),
            (1, 1, 9)
        );
        assert_eq!(four.free.bytes, 7 << 30);
        let round = |value: f64| (value * 10.0).round() / 10.0;
        assert_eq!(
            (
                round(four.choose.unwrap().gib),
                round(four.keep.unwrap().gib)
            ),
            (4.7, 4.4)
        );
        assert_eq!(four.need, Some(status.model.ladder[4].need));
        assert_eq!(four.reserve, Some(status.model.ladder[4].reserve));
        assert_eq!(views[5].role, ModelRole::Draft);
        assert!(!views[5].selectable);
        assert_eq!(views[6].role, ModelRole::Library);
        assert!(views[6].selectable, "el MoE se puede fijar directamente");
        assert!(views[6].reserve.is_none());
        assert!(
            views
                .iter()
                .all(|v| v.files.iter().all(|f| f.sha256.len() == 64))
        );

        let json = serde_json::to_string(&views).unwrap();
        assert!(!json.contains(&dir.path().display().to_string()));
        assert!(!json.contains("C:\\"));
        assert!(!json.contains("secret"));
        for field in ["bytes", "gib", "gb", "choose", "keep"] {
            assert!(json.contains(&format!("\"{field}\"")));
        }
    }

    /// The row of Qwen4 counts what a client downloads: the first GGUF (the
    /// header), the tokenizer, the ends and the 153 pieces of the PLE table.
    #[test]
    fn the_library_lists_qwen4_with_its_client_files_and_the_ple_table() {
        let dir = tempfile::tempdir().unwrap();
        let status = status_with(Vec::new(), 7 << 30);
        let views = model_views_at(&status, "qwen3-4b", &[dir.path().to_path_buf()]);
        let qwen4 = views.iter().find(|v| v.id == "qwen4-35b-a3b").unwrap();
        assert_eq!(qwen4.label, "Qwen4-35B-A3B");
        assert_eq!(qwen4.role, ModelRole::Library);
        assert!(qwen4.selectable);
        let names: Vec<&str> = qwen4.files.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
                "Qwen4-35B-A3B-tokenizer.json"
            ]
        );
        let ple = 11_520_258_048;
        assert!(
            (ple..ple + 2_000_000_000).contains(&qwen4.total.bytes),
            "{} bytes",
            qwen4.total.bytes
        );
    }

    #[test]
    fn a_model_bigger_than_this_pc_is_marked_as_needing_the_network() {
        let dir = tempfile::tempdir().unwrap();
        // 16 GiB of RAM and 8 GiB of video memory.
        let mut status = status_with(Vec::new(), 7 << 30);
        status.nodes.local.gpu = Some(GpuStatus {
            name: "test".into(),
            integrated: false,
            free: Memory::of(8 << 30),
            total: Memory::of(8 << 30),
        });
        let needs = |status: &Status| -> Vec<(String, bool)> {
            model_views_at(status, "qwen3-4b", &[dir.path().to_path_buf()])
                .into_iter()
                .map(|v| (v.id, v.needs_network))
                .collect()
        };
        let table = needs(&status);
        let of = |id: &str| table.iter().find(|(key, _)| key == id).unwrap().1;
        assert!(
            of("qwen4-35b-a3b"),
            "20 GiB of nodes on 11 GiB of RAM and 8 of video memory"
        );
        assert!(!of("qwen3-4b"));
        assert!(!of("qwen3-0.6b"), "the draft has no nodes");
        assert!(of("hy3"), "182 GB of GGUF on this PC");
        // With memory for all of it the mark goes away.
        status.nodes.local.ram.free = Memory::of(1024 << 30);
        assert!(!needs(&status).iter().any(|(_, needs)| *needs));
    }

    #[test]
    fn the_library_offers_hy3_by_pieces() {
        assert_eq!(catalogue::find("hy3"), Some(Some(ModelId::Hy3)));
        let dir = tempfile::tempdir().unwrap();
        let views = model_views_at(&offline_status(), "", &[dir.path().to_path_buf()]);
        let view = views.iter().find(|v| v.id == "hy3").expect("no row");
        assert_eq!(view.label, "Hy3");
        assert!(view.selectable);
        // Nothing whole to download but the tokenizer: no GGUF among its files.
        assert!(
            view.files.iter().all(|f| !f.name.ends_with(".gguf")),
            "{:?}",
            view.files
        );
        let tokenizer = view
            .files
            .iter()
            .find(|f| f.name == "Hy3-tokenizer.json")
            .unwrap();
        assert_eq!(
            tokenizer.sha256,
            "446e0b59cd941637c0ddfd84e12ee1f49480fd12097f86a9d2fec8ebd0c7ff6c"
        );
        // The node pieces: the manifest's 15 442 minus the header piece.
        assert_eq!(view.pieces_total, 15_441);
    }

    /// What the panel downloads for Hy3 is the tokenizer and the piece with the
    /// ends of the model, never the five parts.
    #[test]
    fn hy3_download_from_the_panel_stays_under_2_gb() {
        let dir = tempfile::tempdir().unwrap();
        let views = model_views_at(&offline_status(), "", &[dir.path().to_path_buf()]);
        let view = views.iter().find(|v| v.id == "hy3").expect("no row");
        let bytes: u64 = view.files.iter().map(|f| f.bytes.bytes).sum();
        assert!(bytes < 2_000_000_000, "{bytes}");
        assert!(
            view.files
                .iter()
                .all(|f| !f.name.ends_with("-of-00005.gguf"))
        );
    }

    #[test]
    fn a_model_far_larger_than_this_pc_needs_the_network() {
        let mut local = offline_status().nodes.local;
        local.gpu = None;
        for gib in [0, 15, 64, 128] {
            local.ram.free = Memory::of(gib << 30);
            assert!(needs(Some(ModelId::Hy3), &local), "{gib} GiB");
        }
        local.ram.free = Memory::of(1024 << 30);
        assert!(!needs(Some(ModelId::Hy3), &local));
        // The small ones fit in a 15 GB PC.
        local.ram.free = Memory::of(15 << 30);
        assert!(!needs(Some(ModelId::Qwen3_4b), &local));
    }

    /// The node's account, not the model's size against the RAM: the weights are
    /// repacked, each piece keeps its cache and the coordinator takes its room.
    #[test]
    fn fitting_here_is_the_account_the_node_makes() {
        let mut local = offline_status().nodes.local;
        local.gpu = None;
        let model = ModelId::Qwen3_4b;
        let rung = Rung::builtin(model);
        let held = held_bytes(model);
        // 16 GiB free: the pieces alone are far under 70 % of it, and so it fits.
        local.ram.free = Memory::of(16 << 30);
        assert!(!needs(Some(model), &local));
        // 1.3 times the pieces free looked enough against the file size; it is not
        // for the node.
        local.ram.free = Memory::of(held * 13 / 10);
        assert!(needs(Some(model), &local));
        // What the node announces it can give wins over this process's own reading.
        local.ram.offered = Memory::of(rung.need * 8);
        assert!(!needs(Some(model), &local));
        local.ram.offered = Memory::of(rung.coordinator + rung.need * 2);
        assert!(needs(Some(model), &local));
        // A card with room for the pieces adds to it.
        local.gpu = Some(GpuStatus {
            name: "test".into(),
            integrated: false,
            free: Memory::of(8 << 30),
            total: Memory::of(8 << 30),
        });
        assert!(!needs(Some(model), &local));
    }

    fn peer_with(model: ModelId, layers: &str) -> NodeStatus {
        NodeStatus {
            peer: "12D3KooWpeer".into(),
            device: UNKNOWN.into(),
            ram: Ram::default(),
            gpu: None,
            caches: None,
            layers: vec![LayerStatus {
                model: Manifest::builtin(model).model.clone(),
                tramos: vec![TramoStatus {
                    tramo: layers.into(),
                    experts: "0..0".into(),
                    trunk: true,
                    on_gpu: false,
                }],
                disk: Vec::new(),
                taking: Vec::new(),
                disk_taking: Vec::new(),
            }],
            rtt_ms: None,
            link: None,
            layer_micros: 0,
        }
    }

    #[test]
    fn the_library_says_what_the_network_can_do_and_who_serves() {
        let dir = tempfile::tempdir().unwrap();
        let view_of = |status: &Status| {
            model_views_at(status, "", &[dir.path().to_path_buf()])
                .into_iter()
                .find(|v| v.id == "qwen3-4b")
                .unwrap()
        };
        // This node serves the first half, nobody else anything.
        let mut status = status_of_16_gib();
        status.nodes.local.layers[0].tramos[1].trunk = false;
        let alone = view_of(&status);
        assert_eq!((alone.layers, alone.layers_covered), (36, 18));
        assert!(alone.serving_here && !alone.serving_net);
        assert!(!alone.network_can && !alone.network_covers);
        // Memory offered alone is only this PC's: it is not "the network" without others.
        status.model.fits = vec![NetworkFit {
            id: "qwen3-4b".into(),
            offered: Memory::of(24 << 30),
            needed: Memory::of(17 << 30),
        }];
        assert!(!view_of(&status).network_can);
        // With another node the offer counts, though it serves nothing yet.
        status.nodes.connected = 1;
        let offered = view_of(&status);
        assert!(offered.network_can && !offered.network_covers);
        // It serves the other half: both of them serve it.
        status.model.fits.clear();
        status.nodes.peers = vec![peer_with(ModelId::Qwen3_4b, "18..36")];
        let shared = view_of(&status);
        assert_eq!(shared.layers_covered, 36);
        assert!(shared.serving_here && shared.serving_net);
        // For asking over the network it does not matter who holds which part.
        assert!(shared.network_covers && shared.network_can);
        // Others hold it whole.
        status.nodes.peers = vec![peer_with(ModelId::Qwen3_4b, "0..36")];
        let covered = view_of(&status);
        assert!(covered.network_covers && covered.network_can);
    }

    #[test]
    fn the_library_counts_what_a_model_takes_on_this_disk() {
        let dir = tempfile::tempdir().unwrap();
        let model = ModelId::Qwen35_0_8b;
        let gguf = model.file();
        let file = std::fs::File::create(dir.path().join(gguf.name)).unwrap();
        file.set_len(gguf.size).unwrap();
        let views = model_views_at(&status_of_16_gib(), "", &[dir.path().to_path_buf()]);
        let of = |id: &str| views.iter().find(|v| v.id == id).unwrap();
        assert!(of(&model.to_string()).disk_bytes.bytes >= gguf.size);
        assert_eq!(of("hy3").disk_bytes.bytes, 0);
    }

    #[test]
    fn the_note_says_when_this_pc_cannot_hold_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let note_with_ram = |gib: u64| {
            let mut status = offline_status();
            status.nodes.local.ram.free = Memory::of(gib << 30);
            let views = model_views_at(&status, "", &[dir.path().to_path_buf()]);
            let view = views.into_iter().find(|v| v.id == "hy3").unwrap();
            assert!(view.selectable);
            view.note
        };
        assert!(note_with_ram(15).starts_with("needs the network:"));
        assert!(note_with_ram(1024).starts_with("chosen by hand:"));
    }

    #[test]
    fn connected_counts_links_that_serve_nothing_but_not_this_machines_own_node() {
        let (mine, other, bootstrap) = (PeerId::random(), PeerId::random(), PeerId::random());
        let mut table = PeerTable::new();
        for peer in [mine, other, bootstrap] {
            table.apply(&NetEvent::PeerInfo {
                peer,
                holdings: None,
                addrs: Vec::new(),
            });
        }
        let mine = mine.to_string();
        let others = connected_peers(&table, |peer| peer == mine);
        assert_eq!(others.len(), 2);
        assert!(others.iter().all(|node| node.peer != mine));
        assert_eq!(connected_peers(&table, |_| false).len(), 3);
        assert!(connected_peers(&PeerTable::new(), |_| false).is_empty());
    }

    #[test]
    fn a_status_of_an_earlier_node_reads_without_connected() {
        let mut json = serde_json::to_value(status_with(Vec::new(), 1 << 30)).unwrap();
        json["nodes"].as_object_mut().unwrap().remove("connected");
        let old: Status = serde_json::from_value(json).unwrap();
        assert_eq!(old.nodes.connected, 0);
    }

    #[test]
    fn a_table_with_one_peer_shows_its_layers() {
        let mut table = PeerTable::new();
        table.apply(&NetEvent::PeerInfo {
            peer: PeerId::random(),
            holdings: Some(Holdings {
                model: "Qwen3-4B-Q4_K_M".into(),
                tramos: vec![Tramo {
                    layers: 0..36,
                    trunk: true,
                    experts: 0..64,
                }],
                ..Holdings::default()
            }),
            addrs: Vec::new(),
        });
        // Assuming nothing: only what the table says.
        let layers = table
            .chain_peers()
            .flat_map(|(_, entry)| entry.holdings.as_ref().and_then(|h| h.as_ref()))
            .flat_map(|h| layers_of(h, &[], &[]).tramos)
            .collect::<Vec<_>>();
        assert_eq!(layers.len(), 1);
        assert_eq!(layers[0].tramo, "0..36");
        assert_eq!(layers[0].experts, "0..64");
    }

    #[test]
    fn the_node_counters_are_absent_without_a_fresh_status_file() {
        let dir = tempfile::tempdir().unwrap();
        let status = dir.path().join("identity.status");
        assert!(
            node_file(&status)
                .as_ref()
                .and_then(node_counters)
                .is_none()
        );
        let json = status_json_file(&status);
        let now = unix_now();
        let text = serde_json::json!({
            "updated": now,
            "contribution": { "turns_for_peers": 3, "bytes_shared": 4096 },
        })
        .to_string();
        std::fs::write(&json, text).unwrap();
        let counters = node_file(&status).as_ref().and_then(node_counters).unwrap();
        assert_eq!(counters.turns_for_peers, 3);
        assert_eq!(counters.bytes_shared, 4096);
        assert_eq!(counters.updated, now);
        std::fs::write(&json, r#"{"updated":0,"contribution":{}}"#).unwrap();
        assert!(
            node_file(&status)
                .as_ref()
                .and_then(node_counters)
                .is_none()
        );
    }

    #[test]
    fn the_own_node_is_the_one_that_writes_the_status_file() {
        let dir = tempfile::tempdir().unwrap();
        let status = dir.path().join("identity.status");
        assert_eq!(node_file(&status).as_ref().and_then(own_node_id), None);
        let json = status_json_file(&status);
        let fresh = serde_json::json!({ "updated": unix_now(), "node": "12D3KooWnode" });
        std::fs::write(&json, fresh.to_string()).unwrap();
        assert_eq!(
            node_file(&status).as_ref().and_then(own_node_id),
            Some("12D3KooWnode")
        );
        // A node that stopped writing is not running: nobody is "this PC".
        std::fs::write(&json, r#"{"updated":0,"node":"12D3KooWnode"}"#).unwrap();
        assert_eq!(node_file(&status).as_ref().and_then(own_node_id), None);
    }

    #[test]
    fn what_is_not_measured_is_null_and_credits_are_not_invented() {
        let contribution = Contribution {
            requests_local: 4,
            turns_for_peers: None,
            bytes_shared: None,
            layers: 2,
            pieces: 7,
            bytes: Memory::of(1000),
            node_status_at: None,
        };
        let json = serde_json::to_value(&contribution).unwrap();
        assert_eq!(json["requests_local"], 4);
        assert!(json["turns_for_peers"].is_null());
        assert!(json["bytes_shared"].is_null());
        assert!(json["node_status_at"].is_null());
        let credits = Credits::of_node(None);
        assert_eq!(credits.value, None);
        assert!(credits.peers.is_empty());
    }

    #[test]
    fn the_credits_are_read_from_the_ledger_of_the_node() {
        let json = serde_json::json!({
            "ledger": {
                "served": 120, "confirmed": 80, "received": 30,
                "peers": [
                    { "peer": "12D3KooWa", "served": 120, "confirmed": 80, "received": 0,
                      "priority_here": 3, "priority_there": 2 },
                    { "peer": "12D3KooWb", "served": 1, "confirmed": 0, "received": 0 },
                    { "peer": "broken" },
                ],
            },
        });
        let credits = Credits::of_node(Some(&json));
        assert_eq!(
            (credits.value, credits.confirmed, credits.received),
            (Some(120), Some(80), Some(30))
        );
        assert_eq!(
            credits.peers,
            [
                CreditPeer {
                    peer: "12D3KooWa".into(),
                    given: 120,
                    confirmed: 80,
                    received: 0,
                    priority_here: 3,
                    priority_there: 2,
                },
                // A node that says nothing about priority has nobody ahead.
                CreditPeer {
                    peer: "12D3KooWb".into(),
                    given: 1,
                    confirmed: 0,
                    received: 0,
                    priority_here: 1,
                    priority_there: 1,
                }
            ]
        );
        assert!(credits.note.contains("sin economía"));
        // A status file from a node without a ledger says nothing.
        let old = Credits::of_node(Some(&serde_json::json!({ "updated": 1 })));
        assert_eq!((old.value, old.confirmed, old.received), (None, None, None));
    }

    #[test]
    fn the_piece_credits_are_read_from_the_node() {
        let json = serde_json::json!({
            "ledger": { "pieces": { "served": 10, "confirmed": 4, "received": 7 } },
        });
        assert_eq!(
            Credits::of_node(Some(&json)).pieces,
            Some(PieceCredits {
                given: 10,
                confirmed: 4,
                received: 7,
            })
        );
        let old = serde_json::json!({ "ledger": { "served": 1 } });
        assert_eq!(Credits::of_node(Some(&old)).pieces, None);
    }

    #[test]
    fn the_chosen_model_is_read_from_the_saved_choice() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(iamule_control::MODEL_FILE);
        assert_eq!(chosen_model(&file), None);
        for (text, model) in [
            ("nemotron-bolt-e2b", Some(ModelId::NemotronBoltE2b)),
            ("", None),
            ("not-a-model", None),
        ] {
            std::fs::write(&file, text).unwrap();
            assert_eq!(chosen_model(&file), model, "{text:?}");
        }
    }
}
