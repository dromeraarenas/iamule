//! Pieces between nodes: a node serves the pieces it stores (`PieceLane`) and asks other
//! nodes for the ones it lacks (`NetPieces`, a source of `PieceStore::fetch_all`).
//!
//! What a node announces only says whom to ask. Whatever a node answers is checked by
//! `PieceStore` against the manifest of the executable before it is stored, like any
//! download; a node that fails, or sends bytes that do not pass, is set aside for the
//! rest of the call and the piece goes to another source. The failure also costs it
//! priority for 60 s in later downloads of the same node.
//!
//! Both sides note the bytes in their ledger of pieces: the sender as it hands them
//! over, the receiver once a piece passes the check. When a download ends, the
//! receiver signs for them (`iamule_net`'s receipts). Accounting only: it gives no
//! priority.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use iamule_model::PieceId;
use iamule_net::{
    Holdings, Ledger, NodeHandle, PIECE_NOT_STORED, PIECES_BUSY, PeerId, PieceRequest,
    PieceResponse, is_pieces_busy,
};
use tokio::sync::oneshot;
use tracing::{debug, info, warn};

use crate::node::lock;
use crate::peers::{PeerEntry, PeerTable};
use crate::store::{PeerPieces, PieceStore};
use crate::transfers::{self, PeerRow};
use crate::ui_status::Counters;

/// Set to `0` to download from the HTTP sources only (diagnostics).
const PEER_PIECES_VAR: &str = "IAMULE_PEER_PIECES";

/// Bytes asked of a node per request: with the 60 s the network waits for an answer,
/// a link of 70 kB/s still gets one through, and a failure costs little.
#[cfg(not(test))]
const PEER_CHUNK: u64 = 4 << 20;
/// Small in tests, so that a piece takes several requests.
#[cfg(test)]
const PEER_CHUNK: u64 = 1000;

/// Requests this node answers at once: serving must not slow its own work.
const MAX_SERVING: usize = 2;

/// How often a node that serves pieces says so in the log.
const SERVING_LOG_EVERY: Duration = Duration::from_secs(30);

/// A node that fails or sends bad bytes is set aside for the rest of the call, and
/// loses priority for this long in later downloads of this process.
const FAILURE_WINDOW: Duration = Duration::from_secs(60);

/// Recent failures of piece senders, shared by the downloads of one node.
pub(crate) type PeerFailures = Arc<Mutex<HashMap<PeerId, Instant>>>;

/// Drops the failures older than [`FAILURE_WINDOW`].
fn forget_stale(failures: &mut HashMap<PeerId, Instant>) {
    let now = Instant::now();
    failures.retain(|_, at| now.duration_since(*at) < FAILURE_WINDOW);
}

// ---- Serving ----

/// Answers the peers' requests for pieces from the stores of this node.
#[derive(Clone)]
pub(crate) struct PieceLane {
    /// The stores of the models the node holds (none for a node of fixed layers).
    stores: Arc<[Arc<PieceStore>]>,
    /// Requests being answered.
    serving: Arc<AtomicUsize>,
    served: Arc<Mutex<Given>>,
    /// What this node has given to others, published in its status.
    counters: Arc<Counters>,
    /// The bytes given to each peer.
    ledger: Ledger,
}

/// What the lane has given since it last said so.
struct Given {
    since: Instant,
    bytes: u64,
    peers: HashSet<PeerId>,
}

impl Given {
    fn new() -> Self {
        Self {
            since: Instant::now(),
            bytes: 0,
            peers: HashSet::new(),
        }
    }
}

/// Counts one request in `serving` until dropped.
struct Slot(Arc<AtomicUsize>);

impl Slot {
    /// A slot, unless `MAX_SERVING` requests are being answered already.
    fn take(serving: &Arc<AtomicUsize>) -> Option<Self> {
        if serving.fetch_add(1, Ordering::AcqRel) >= MAX_SERVING {
            serving.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        Some(Self(serving.clone()))
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl PieceLane {
    /// One node's lane: adds delivered bytes to the shared counters.
    pub(crate) fn new(
        stores: Vec<Arc<PieceStore>>,
        counters: Arc<Counters>,
        ledger: Ledger,
    ) -> Self {
        Self {
            stores: stores.into(),
            serving: Arc::new(AtomicUsize::new(0)),
            served: Arc::new(Mutex::new(Given::new())),
            counters,
            ledger,
        }
    }

    /// Reads the range `request` asks for and answers through `reply`; off the caller's
    /// task, and without reading anything when the node is busy or the request is not
    /// for a piece it can have. Not checked against the SHA-256: whoever receives the
    /// whole piece does it.
    pub(crate) fn answer(
        &self,
        peer: PeerId,
        request: PieceRequest,
        reply: oneshot::Sender<PieceResponse>,
    ) {
        let (store, id) = match self.lookup(&request) {
            Ok(found) => found,
            Err(refused) => {
                let _ = reply.send(Err(refused));
                return;
            }
        };
        let Some(slot) = Slot::take(&self.serving) else {
            let _ = reply.send(Err(PIECES_BUSY.to_string()));
            return;
        };
        let lane = self.clone();
        tokio::spawn(async move {
            let _slot = slot;
            let result = tokio::task::spawn_blocking(move || read_range(&store, &id, &request))
                .await
                .unwrap_or_else(|e| Err(format!("the read failed: {e}")));
            debug!(%peer, ok = result.is_ok(), "piece request");
            let len = result.as_ref().map_or(0, |bytes| bytes.len() as u64);
            // Only what reached the peer counts as shared.
            if reply.send(result).is_ok() && len > 0 {
                lane.count(peer, len);
            }
        });
    }

    /// The store and the piece `request` names, or why it is refused.
    fn lookup(&self, request: &PieceRequest) -> Result<(Arc<PieceStore>, PieceId), String> {
        let store = (self.stores.iter())
            .find(|s| s.manifest().model == request.model)
            .ok_or(PIECE_NOT_STORED)?;
        // Only what a node may hold: the ends and the MTP are for clients.
        match PieceId::parse(&request.key) {
            Some(id @ (PieceId::Trunk(_) | PieceId::Expert { .. })) => Ok((store.clone(), id)),
            _ => Err(format!("{:?} is not a piece a node serves", request.key)),
        }
    }

    /// Adds `bytes` given to `peer` and, every `SERVING_LOG_EVERY`, says how much.
    fn count(&self, peer: PeerId, bytes: u64) {
        self.counters.share_bytes(bytes);
        self.ledger.serve(peer, bytes);
        transfers::global().gave(&short_peer(&peer), bytes);
        let mut served = lock(&self.served);
        served.bytes += bytes;
        served.peers.insert(peer);
        if served.since.elapsed() >= SERVING_LOG_EVERY {
            info!(
                mb = served.bytes >> 20,
                peers = served.peers.len(),
                "serving pieces"
            );
            *served = Given::new();
        }
    }
}

/// The last 8 characters of a peer id: how the screens name a node.
pub(crate) fn short_peer(peer: &PeerId) -> String {
    let text = peer.to_string();
    text[text.len().saturating_sub(8)..].to_string()
}

/// The bytes of `request` from a piece stored in `store`, or the reason they are not given.
fn read_range(store: &PieceStore, id: &PieceId, request: &PieceRequest) -> Result<Vec<u8>, String> {
    if !store.has(id) {
        return Err(PIECE_NOT_STORED.to_string());
    }
    let end = request
        .offset
        .checked_add(u64::from(request.len))
        .ok_or("the range is too long")?;
    store
        .read_trusted(id, request.offset..end)
        .map_err(|e| format!("{e:#}"))
}

// ---- Asking ----

/// Whether the node that announced `holdings` says it has piece `id`: in a tramo it
/// serves (a trunk if the tramo has trunks, an expert if its layers and experts say so)
/// or in a layer it runs from disk. What it is only taking does not count.
fn announces(holdings: &Holdings, id: &PieceId) -> bool {
    let on_disk = |layer: u32| holdings.disk.iter().any(|run| run.contains(&layer));
    match *id {
        PieceId::Trunk(layer) => {
            on_disk(layer) || (holdings.tramos.iter()).any(|t| t.trunk && t.layers.contains(&layer))
        }
        PieceId::Expert { layer, expert } => {
            on_disk(layer)
                || (holdings.tramos.iter())
                    .any(|t| t.layers.contains(&layer) && t.experts.contains(&expert))
        }
        PieceId::Ends | PieceId::Mtp | PieceId::Ple(_) => false,
    }
}

/// The nodes of the network as a source of pieces.
///
/// `fetch` blocks on the network, so it is only called from the thread the store gives
/// the nodes (never from a task of the runtime). It keeps no lock while it waits.
pub(crate) struct NetPieces {
    node: NodeHandle,
    peers: Arc<Mutex<PeerTable>>,
    rt: tokio::runtime::Handle,
    model: String,
    state: Mutex<Asked>,
    failures: PeerFailures,
}

#[derive(Default)]
struct Asked {
    /// The nodes that failed or sent bad bytes: not asked again in this call.
    aside: HashSet<PeerId>,
    /// Who gave each piece last, to set it aside if the piece is bad.
    from: HashMap<PieceId, PeerId>,
    /// What this download got from each node, for the choice and the closing log.
    given: HashMap<PeerId, PeerStats>,
}

/// What this download has seen of one node. The SHA-256 of the manifest still decides
/// whether the bytes are kept.
#[derive(Clone, Copy, Default)]
struct PeerStats {
    pieces: u32,
    bytes: u64,
    nanos: u128,
    /// Its last answer was `pieces-busy`: ask the others first until it serves one.
    busy: bool,
}

impl Asked {
    /// The peer that sent a piece whose SHA-256 did not pass: set aside for the rest
    /// of this download. `NetPieces::rejected` records the failure for later ones.
    fn reject(&mut self, id: &PieceId) -> Option<PeerId> {
        let peer = self.from.remove(id)?;
        self.aside.insert(peer);
        Some(peer)
    }
}

impl PeerStats {
    /// A measured transfer, from `took` (never zero, so a test chunk still counts).
    fn note_ok(&mut self, bytes: u64, took: Duration) {
        self.busy = false;
        self.pieces += 1;
        self.bytes += bytes;
        self.nanos += took.as_nanos().max(1);
    }

    /// The order in which peers are asked: nodes without a recent failure first, then
    /// those not busy at their last answer, then those not measured yet (each gets a
    /// first piece, so speed can decide later), then the fastest observed, then the
    /// shortest RTT. The peer id only breaks exact ties, so the choice is stable
    /// across runs.
    fn rank(
        &self,
        peer: PeerId,
        rtt: Option<Duration>,
        failed: bool,
    ) -> (bool, bool, bool, Reverse<u64>, Duration, PeerId) {
        let speed = (self.bytes as u128 * 1_000_000)
            .checked_div(self.nanos)
            .unwrap_or(0) as u64;
        (
            failed,
            self.busy,
            self.pieces > 0,
            Reverse(speed),
            rtt.unwrap_or(Duration::MAX),
            peer,
        )
    }
}

impl NetPieces {
    fn new(
        node: NodeHandle,
        peers: Arc<Mutex<PeerTable>>,
        model: &str,
        failures: PeerFailures,
    ) -> Arc<Self> {
        Arc::new(Self {
            node,
            peers,
            rt: tokio::runtime::Handle::current(),
            model: model.to_string(),
            state: Mutex::default(),
            failures,
        })
    }

    /// The nodes as a source for one download of `model`, unless `IAMULE_PEER_PIECES=0`.
    /// Called inside the runtime, which the source later blocks on. `failures` lives
    /// with the node, so a bad peer loses priority in later downloads too.
    pub(crate) fn source(
        node: NodeHandle,
        peers: Arc<Mutex<PeerTable>>,
        model: &str,
        failures: PeerFailures,
    ) -> Option<Arc<dyn PeerPieces>> {
        if std::env::var(PEER_PIECES_VAR).is_ok_and(|v| v == "0") {
            return None;
        }
        Some(Self::new(node, peers, model, failures))
    }

    /// Remembers that `peer` did not serve a piece, or sent bytes the manifest refused.
    fn record_failure(&self, peer: PeerId) {
        lock(&self.failures).insert(peer, Instant::now());
    }

    /// Whether `peer` announces `id`, serves the same model and is not set aside.
    fn asks(
        &self,
        aside: &HashSet<PeerId>,
        peer: &PeerId,
        entry: &PeerEntry,
        id: &PieceId,
    ) -> bool {
        !aside.contains(peer)
            && matches!(&entry.holdings, Some(Some(h))
                if h.model == self.model && announces(h, id))
    }

    /// The node that announces `id` and is not set aside, ranked by recent failures,
    /// then unmeasured first, observed speed and RTT.
    fn best(&self, id: &PieceId) -> Option<PeerId> {
        let state = lock(&self.state);
        let mut failures = lock(&self.failures);
        forget_stale(&mut failures);
        lock(&self.peers)
            .peers()
            .filter(|(peer, entry)| self.asks(&state.aside, peer, entry, id))
            .min_by_key(|(peer, entry)| {
                let stats = state.given.get(peer).copied().unwrap_or_default();
                stats.rank(**peer, entry.rtt, failures.contains_key(*peer))
            })
            .map(|(peer, _)| *peer)
    }

    /// `len` bytes of piece `id` from `peer`, a chunk per request.
    fn ask(
        &self,
        peer: PeerId,
        id: &PieceId,
        len: u64,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(len as usize);
        while (bytes.len() as u64) < len {
            ensure!(!stop(), "stopped");
            let n = PEER_CHUNK.min(len - bytes.len() as u64);
            let request = PieceRequest {
                model: self.model.clone(),
                key: id.key(),
                offset: bytes.len() as u64,
                len: n as u32,
            };
            let chunk = self.rt.block_on(self.node.piece(peer, request))?;
            ensure!(
                chunk.len() as u64 == n,
                "asked for {n} bytes and got {}",
                chunk.len()
            );
            bytes.extend_from_slice(&chunk);
        }
        Ok(bytes)
    }
}

impl PeerPieces for NetPieces {
    fn any_offers(&self) -> bool {
        let state = lock(&self.state);
        lock(&self.peers).peers().any(|(peer, entry)| {
            !state.aside.contains(peer)
                && matches!(&entry.holdings, Some(Some(h)) if h.model == self.model)
        })
    }

    fn offers(&self, id: &PieceId) -> bool {
        let state = lock(&self.state);
        lock(&self.peers)
            .peers()
            .any(|(peer, entry)| self.asks(&state.aside, peer, entry, id))
    }

    fn fetch(&self, id: &PieceId, len: u64, stop: &dyn Fn() -> bool) -> Result<Vec<u8>> {
        let peer = self.best(id).context("no node announces the piece")?;
        let began = Instant::now();
        match self.ask(peer, id, len, stop) {
            Ok(bytes) => {
                let mut state = lock(&self.state);
                state
                    .given
                    .entry(peer)
                    .or_default()
                    .note_ok(len, began.elapsed());
                state.from.insert(*id, peer);
                Ok(bytes)
            }
            // The piece is not needed any more: nothing to record.
            Err(e) if stop() => Err(e),
            // The node is only busy (the queue counts the failure and tries again): it
            // did nothing wrong, but the others are asked before it next time.
            Err(e) if is_pieces_busy(&e.to_string()) => {
                lock(&self.state).given.entry(peer).or_default().busy = true;
                Err(e)
            }
            Err(e) => {
                lock(&self.state).aside.insert(peer);
                self.record_failure(peer);
                warn!(
                    %peer,
                    "peer announced piece {} and did not serve it: {e:#}; set aside",
                    id.key()
                );
                Err(e)
            }
        }
    }

    fn given(&self) -> Vec<PeerRow> {
        let state = lock(&self.state);
        let mut rows: Vec<PeerRow> = state
            .given
            .iter()
            .map(|(peer, stats)| PeerRow {
                peer: short_peer(peer),
                pieces: stats.pieces,
                bytes: stats.bytes,
                bytes_per_s: (stats.bytes as u128 * 1_000_000_000)
                    .checked_div(stats.nanos)
                    .unwrap_or(0) as u64,
                failed: state.aside.contains(peer),
            })
            .collect();
        // A node that failed before giving anything is listed too.
        rows.extend(
            state
                .aside
                .iter()
                .filter(|p| !state.given.contains_key(*p))
                .map(|peer| PeerRow {
                    peer: short_peer(peer),
                    pieces: 0,
                    bytes: 0,
                    bytes_per_s: 0,
                    failed: true,
                }),
        );
        rows.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.peer.cmp(&b.peer)));
        rows
    }

    fn accepted(&self, id: &PieceId, bytes: u64) {
        // Taken out: a piece counts once.
        if let Some(peer) = lock(&self.state).from.remove(id) {
            self.node.piece_ledger().receive(peer, bytes);
        }
    }

    fn rejected(&self, id: &PieceId) {
        let Some(peer) = lock(&self.state).reject(id) else {
            return;
        };
        self.record_failure(peer);
        warn!(
            %peer,
            "peer sent piece {} with a wrong SHA-256; set aside",
            id.key()
        );
    }
}

/// The summary of the call, and the receipts for what it gave, when its last thread
/// lets go of the source.
impl Drop for NetPieces {
    fn drop(&mut self) {
        for (peer, got) in &lock(&self.state).given {
            let mb = got.bytes as f64 / (1 << 20) as f64;
            let secs = (got.nanos as f64 / 1e9).max(0.001);
            info!(
                %peer,
                pieces = got.pieces,
                mb = mb as u64,
                mb_per_s = format!("{:.1}", mb / secs),
                "fetched from peer"
            );
            // Nothing is sent to a node none of whose pieces passed.
            let (node, model, peer) = (self.node.clone(), self.model.clone(), *peer);
            self.rt.spawn(async move {
                if let Err(e) = node.send_piece_receipt(peer, &model).await {
                    debug!(%peer, "receipt for pieces not sent: {e:#}");
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use iamule_net::{NetEvent, Tramo};

    use super::*;
    use crate::bench::{listening_addr, loopback};
    use crate::manifest::{self, Manifest, SourceFormat, SourceSpec};
    use crate::node::tests::{TINY, tiny_file};

    fn tramo(layers: std::ops::Range<u32>, trunk: bool, experts: std::ops::Range<u32>) -> Tramo {
        Tramo {
            layers,
            trunk,
            experts,
        }
    }

    fn holds(tramos: Vec<Tramo>) -> Holdings {
        Holdings {
            model: TINY.into(),
            tramos,
            ..Default::default()
        }
    }

    const EXPERT: PieceId = PieceId::Expert {
        layer: 2,
        expert: 3,
    };

    #[test]
    fn a_node_announces_what_it_serves_and_not_what_it_takes() {
        let serves = holds(vec![tramo(2..4, true, 0..0), tramo(5..6, false, 2..5)]);
        for (id, announced) in [
            (PieceId::Trunk(2), true),
            (PieceId::Trunk(3), true),
            (PieceId::Trunk(4), false),
            // A helper with experts only has no trunk.
            (PieceId::Trunk(5), false),
            (
                PieceId::Expert {
                    layer: 5,
                    expert: 4,
                },
                true,
            ),
            (
                PieceId::Expert {
                    layer: 5,
                    expert: 5,
                },
                false,
            ),
            (
                PieceId::Expert {
                    layer: 4,
                    expert: 3,
                },
                false,
            ),
            // A trunk without experts does not have them.
            (EXPERT, false),
            (PieceId::Ends, false),
            (PieceId::Mtp, false),
        ] {
            assert_eq!(announces(&serves, &id), announced, "{id:?}");
        }

        let on_disk = Holdings {
            disk: vec![1..3],
            ..holds(vec![])
        };
        assert!(announces(&on_disk, &PieceId::Trunk(2)));
        assert!(announces(&on_disk, &EXPERT));
        assert!(!announces(&on_disk, &PieceId::Trunk(3)));

        let taking = Holdings {
            taking: vec![tramo(0..8, true, 0..8)],
            disk_taking: vec![0..8],
            ..holds(vec![])
        };
        assert!(!announces(&taking, &PieceId::Trunk(2)));
        assert!(!announces(&taking, &EXPERT));
    }

    /// The tiny model, with a store holding all its pieces (`full`) or none.
    fn tiny_store(dir: &tempfile::TempDir, name: &str, full: bool) -> Arc<PieceStore> {
        static MANIFEST: std::sync::OnceLock<&'static Manifest> = std::sync::OnceLock::new();
        let path = tiny_file(dir);
        let manifest = *MANIFEST.get_or_init(|| {
            let sha = {
                use sha2::{Digest, Sha256};
                let file = std::fs::read(&path).unwrap();
                Sha256::digest(&file)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect()
            };
            let spec = SourceSpec {
                path: &path,
                format: SourceFormat::Gguf,
                url: String::new(),
                name: String::new(),
                sha256: sha,
            };
            Box::leak(Box::new(manifest::generate(TINY, &[spec]).unwrap()))
        });
        let store = PieceStore::open(dir.path().join(name), manifest).unwrap();
        if full {
            store.import_file(&path).unwrap();
        }
        Arc::new(store)
    }

    fn node_pieces(store: &PieceStore) -> Vec<PieceId> {
        store.manifest().node_pieces().map(|(id, _)| id).collect()
    }

    fn request(store: &PieceStore, id: &PieceId, offset: u64, len: u32) -> PieceRequest {
        PieceRequest {
            model: store.manifest().model.clone(),
            key: id.key(),
            offset,
            len,
        }
    }

    fn test_lane(stores: Vec<Arc<PieceStore>>) -> PieceLane {
        PieceLane::new(stores, Arc::default(), Ledger::default())
    }

    async fn ask_lane(lane: &PieceLane, request: PieceRequest) -> PieceResponse {
        let (reply, answer) = oneshot::channel();
        lane.answer(PeerId::random(), request, reply);
        answer.await.unwrap()
    }

    #[tokio::test]
    async fn a_lane_gives_the_bytes_of_a_stored_piece_and_refuses_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let empty = tiny_store(&dir, "empty", false);
        let id = node_pieces(&full)[0];
        let whole = full.read(&id).unwrap();
        let lane = test_lane(vec![full.clone()]);

        // A slice, and the whole piece.
        assert_eq!(
            ask_lane(&lane, request(&full, &id, 3, 5)).await.unwrap(),
            whole[3..8]
        );
        let all = ask_lane(&lane, request(&full, &id, 0, whole.len() as u32)).await;
        assert_eq!(all.unwrap(), whole);

        for (bad, why) in [
            (
                PieceRequest {
                    model: "other".into(),
                    ..request(&full, &id, 0, 1)
                },
                PIECE_NOT_STORED,
            ),
            (
                PieceRequest {
                    key: "t".into(),
                    ..request(&full, &id, 0, 1)
                },
                "not a piece",
            ),
            (request(&full, &PieceId::Ends, 0, 1), "not a piece"),
            (request(&full, &id, 0, whole.len() as u32 + 1), "bytes"),
            (request(&full, &id, u64::MAX, 2), "too long"),
            (request(&full, &PieceId::Trunk(99), 0, 1), PIECE_NOT_STORED),
        ] {
            let err = ask_lane(&lane, bad).await.unwrap_err();
            assert!(err.contains(why), "{err}");
        }

        // A lane with the piece's store empty says so.
        let lane = test_lane(vec![empty]);
        let err = ask_lane(&lane, request(&full, &id, 0, 1))
            .await
            .unwrap_err();
        assert_eq!(err, PIECE_NOT_STORED);
        // And one without stores (a node of fixed layers) too.
        let err = ask_lane(&test_lane(Vec::new()), request(&full, &id, 0, 1))
            .await
            .unwrap_err();
        assert_eq!(err, PIECE_NOT_STORED);
    }

    #[tokio::test]
    async fn only_the_bytes_actually_delivered_are_counted() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let id = node_pieces(&full)[0];
        let whole = full.read(&id).unwrap();
        let counters = Arc::new(Counters::default());
        let lane = PieceLane::new(vec![full.clone()], counters.clone(), Ledger::default());

        let slice = ask_lane(&lane, request(&full, &id, 3, 5)).await.unwrap();
        assert_eq!(counters.bytes_shared(), slice.len() as u64);
        let err = ask_lane(&lane, request(&full, &PieceId::Trunk(99), 0, 1))
            .await
            .unwrap_err();
        assert_eq!(err, PIECE_NOT_STORED);
        assert_eq!(counters.bytes_shared(), slice.len() as u64);
        let all = ask_lane(&lane, request(&full, &id, 0, whole.len() as u32))
            .await
            .unwrap();
        assert_eq!(counters.bytes_shared(), (slice.len() + all.len()) as u64);
        // A peer that left before the answer was sent got nothing.
        let (reply, gone) = oneshot::channel();
        drop(gone);
        lane.answer(PeerId::random(), request(&full, &id, 0, 1), reply);
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert_eq!(counters.bytes_shared(), (slice.len() + all.len()) as u64);
    }

    #[tokio::test]
    async fn bytes_given_are_noted_in_the_piece_ledger() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let id = node_pieces(&full)[0];
        let ledger = Ledger::default();
        let lane = PieceLane::new(vec![full.clone()], Arc::default(), ledger.clone());
        let peer = PeerId::random();
        let (reply, answer) = oneshot::channel();
        lane.answer(peer, request(&full, &id, 3, 5), reply);
        answer.await.unwrap().unwrap();
        assert_eq!(ledger.account(&peer).served, 5);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_verified_piece_is_noted_as_received_from_its_sender() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let server = serve_pieces(Some(full.clone()), all_layers()).await;
        let asker = asker(&[&server]).await;
        let source = asker.source();
        let id = node_pieces(&full)[0];
        let got = fetch(&source, &full, id).await.unwrap();
        let ledger = asker.node.piece_ledger();
        let from = server.node.peer_id();
        assert_eq!(ledger.account(&from).received, 0, "not checked yet");
        source.accepted(&id, got.len() as u64);
        assert_eq!(ledger.account(&from).received, got.len() as u64);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_piece_with_bad_bytes_is_never_signed_for() {
        let asker = asker(&[]).await;
        let peer = PeerId::random();
        let source = NetPieces::new(
            asker.node.clone(),
            asker.table.clone(),
            TINY,
            asker.failures.clone(),
        );
        lock(&source.state).from.insert(EXPERT, peer);
        source.rejected(&EXPERT);
        source.accepted(&EXPERT, 10);
        assert_eq!(asker.node.piece_ledger().account(&peer).received, 0);
        assert_eq!(asker.node.piece_ledger().unreceipted(peer), None);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_download_ends_with_a_receipt_for_the_verified_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let server = serve_pieces(Some(full.clone()), all_layers()).await;
        let asker = asker(&[&server]).await;
        let source = asker.source();
        let id = node_pieces(&full)[0];
        let len = fetch(&source, &full, id).await.unwrap().len() as u64;
        source.accepted(&id, len);
        drop(source);
        let (given, to) = (server.node.piece_ledger(), asker.node.peer_id());
        tokio::time::timeout(Duration::from_secs(10), async {
            while given.account(&to).confirmed != len {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("no receipt for the download");
    }

    #[tokio::test]
    async fn bytes_given_to_a_peer_show_in_the_uploads() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let id = node_pieces(&full)[0];
        let lane = test_lane(vec![full.clone()]);
        let before = transfers::global().uploads().total;
        let slice = ask_lane(&lane, request(&full, &id, 3, 5)).await.unwrap();
        // Other tests may serve at the same time: at least these bytes were added.
        assert!(transfers::global().uploads().total >= before + slice.len() as u64);
    }

    #[tokio::test]
    async fn a_lane_refuses_a_third_request_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let id = node_pieces(&full)[0];
        let lane = test_lane(vec![full.clone()]);
        let held: Vec<Slot> = (0..MAX_SERVING)
            .map(|_| Slot::take(&lane.serving).expect("a free slot"))
            .collect();
        let err = ask_lane(&lane, request(&full, &id, 0, 1))
            .await
            .unwrap_err();
        assert_eq!(err, PIECES_BUSY);
        drop(held);
        assert!(ask_lane(&lane, request(&full, &id, 0, 1)).await.is_ok());
    }

    /// A node on loopback that serves the pieces of `store` and holds `holdings`.
    struct Server {
        node: NodeHandle,
        addr: iamule_net::Multiaddr,
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for Server {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    async fn serve_pieces(store: Option<Arc<PieceStore>>, holdings: Holdings) -> Server {
        serve_lane(test_lane(store.into_iter().collect()), holdings).await
    }

    async fn serve_lane(lane: PieceLane, holdings: Holdings) -> Server {
        // The node takes receipts for what its lane gives.
        let config = iamule_net::NodeConfig {
            piece_ledger: lane.ledger.clone(),
            ..loopback(vec![])
        };
        let (node, mut events) = iamule_net::spawn(config).unwrap();
        let addr = listening_addr(&mut events).await.unwrap();
        node.announce(Some(holdings));
        let task = tokio::spawn(async move {
            while let Some(event) = events.recv().await {
                if let NetEvent::PieceRequest {
                    peer,
                    request,
                    reply,
                } = event
                {
                    lane.answer(peer, request, reply);
                }
            }
        });
        Server { node, addr, task }
    }

    /// The asking side: a node dialing `servers` with a table that hears them.
    struct Asker {
        node: NodeHandle,
        table: Arc<Mutex<PeerTable>>,
        failures: PeerFailures,
        _task: tokio::task::JoinHandle<()>,
    }

    async fn asker(servers: &[&Server]) -> Asker {
        let bootstrap = (servers.iter())
            .map(|s| {
                s.addr
                    .clone()
                    .with(iamule_net::Protocol::P2p(s.node.peer_id()))
            })
            .collect();
        let (node, mut events) = iamule_net::spawn(loopback(bootstrap)).unwrap();
        let table = Arc::new(Mutex::new(PeerTable::new()));
        let heard = table.clone();
        let task = tokio::spawn(async move {
            while let Some(event) = events.recv().await {
                lock(&heard).apply(&event);
            }
        });
        let asker = Asker {
            node,
            table,
            failures: Arc::default(),
            _task: task,
        };
        // Until every server said what it holds.
        tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                let known = lock(&asker.table)
                    .peers()
                    .filter(|(_, e)| matches!(e.holdings, Some(Some(_))))
                    .count();
                if known == servers.len() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the asker hears the servers");
        asker
    }

    impl Asker {
        fn source(&self) -> Arc<dyn PeerPieces> {
            NetPieces::source(
                self.node.clone(),
                self.table.clone(),
                TINY,
                self.failures.clone(),
            )
            .unwrap()
        }
    }

    /// `fetch` on the blocking pool, as the store calls it.
    async fn fetch(
        source: &Arc<dyn PeerPieces>,
        store: &PieceStore,
        id: PieceId,
    ) -> Result<Vec<u8>> {
        let (source, len) = (source.clone(), store.manifest().piece(&id).unwrap().bytes());
        tokio::task::spawn_blocking(move || source.fetch(&id, len, &|| false))
            .await
            .unwrap()
    }

    fn all_layers() -> Holdings {
        holds(vec![tramo(0..64, true, 0..64)])
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_piece_comes_whole_from_the_node_that_announces_it() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let a = serve_pieces(Some(full.clone()), all_layers()).await;
        let asker = asker(&[&a]).await;
        let source = asker.source();
        let mut several_chunks = false;
        for id in node_pieces(&full) {
            assert!(source.offers(&id));
            let got = fetch(&source, &full, id).await.unwrap();
            assert_eq!(got, full.read(&id).unwrap(), "{id:?}");
            several_chunks |= got.len() as u64 > PEER_CHUNK;
        }
        assert!(several_chunks, "every piece fit in a single chunk");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_that_announces_and_lacks_the_piece_is_set_aside() {
        let dir = tempfile::tempdir().unwrap();
        let (full, empty) = (tiny_store(&dir, "full", true), tiny_store(&dir, "e", false));
        let id = node_pieces(&full)[0];
        let a = serve_pieces(Some(empty), all_layers()).await;
        let asker = asker(&[&a]).await;
        let source = asker.source();
        assert!(source.offers(&id));
        let err = fetch(&source, &full, id).await.unwrap_err();
        assert!(format!("{err:#}").contains(PIECE_NOT_STORED), "{err:#}");
        assert!(!source.offers(&id), "the node is still offered");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_next_node_is_asked_when_one_fails() {
        let dir = tempfile::tempdir().unwrap();
        let (full, empty) = (tiny_store(&dir, "full", true), tiny_store(&dir, "e", false));
        let id = node_pieces(&full)[0];
        let a = serve_pieces(Some(empty), all_layers()).await;
        let c = serve_pieces(Some(full.clone()), all_layers()).await;
        let asker = asker(&[&a, &c]).await;
        let source = asker.source();
        let mut tried = 0;
        // Whichever is asked first, the second try gets it from the other.
        let got = loop {
            tried += 1;
            assert!(tried <= 2, "two nodes, two tries");
            if let Ok(got) = fetch(&source, &full, id).await {
                break got;
            }
        };
        assert_eq!(got, full.read(&id).unwrap());
    }

    /// A node that answers `pieces-busy` does not hide the one that serves: after its
    /// first refusal the others are asked before it, whichever of them was tried first.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_busy_node_does_not_block_the_one_that_serves() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let lane = test_lane(vec![full.clone()]);
        let _held: Vec<Slot> = (0..MAX_SERVING)
            .map(|_| Slot::take(&lane.serving).expect("a free slot"))
            .collect();
        let busy = serve_lane(lane, all_layers()).await;
        let ok = serve_pieces(Some(full.clone()), all_layers()).await;
        let asker = asker(&[&busy, &ok]).await;
        let source = asker.source();
        let mut refused = 0;
        for id in node_pieces(&full).into_iter().take(3) {
            let mut tried = 0;
            let got = loop {
                tried += 1;
                assert!(tried <= 2, "two nodes, two tries");
                match fetch(&source, &full, id).await {
                    Ok(got) => break got,
                    Err(_) => refused += 1,
                }
            };
            assert_eq!(got, full.read(&id).unwrap());
        }
        assert!(refused <= 1, "the busy node is asked once: {refused}");
        assert!(lock(&asker.failures).is_empty(), "busy is no failure");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn what_a_node_is_taking_is_not_asked_of_it() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let taking = Holdings {
            taking: vec![tramo(0..64, true, 0..64)],
            disk_taking: vec![0..64],
            ..holds(vec![])
        };
        let a = serve_pieces(Some(full.clone()), taking).await;
        let asker = asker(&[&a]).await;
        let source = asker.source();
        assert!(node_pieces(&full).iter().all(|id| !source.offers(id)));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_of_another_model_is_not_asked() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let other = Holdings {
            model: "another-model".into(),
            ..all_layers()
        };
        let a = serve_pieces(Some(full.clone()), other).await;
        let asker = asker(&[&a]).await;
        let source = asker.source();
        assert!(node_pieces(&full).iter().all(|id| !source.offers(id)));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn stop_ends_a_fetch_between_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let a = serve_pieces(Some(full.clone()), all_layers()).await;
        let asker = asker(&[&a]).await;
        let source = asker.source();
        let id = node_pieces(&full)[0];
        let len = full.manifest().piece(&id).unwrap().bytes();
        let chunks = std::sync::atomic::AtomicU32::new(0);
        let failures = asker.failures.clone();
        let err = tokio::task::spawn_blocking(move || {
            source.fetch(&id, len, &|| chunks.fetch_add(1, Ordering::Relaxed) >= 1)
        })
        .await
        .unwrap()
        .unwrap_err();
        assert!(err.to_string().contains("stopped"), "{err:#}");
        assert!(
            lock(&failures).is_empty(),
            "stop is not a failure of the sender"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_real_transfer_feeds_the_speed_without_a_failure() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let server = serve_pieces(Some(full.clone()), all_layers()).await;
        let asker = asker(&[&server]).await;
        let source = NetPieces::new(
            asker.node.clone(),
            asker.table.clone(),
            TINY,
            asker.failures.clone(),
        );
        let id = node_pieces(&full)[0];
        let len = full.manifest().piece(&id).unwrap().bytes();
        let (fetcher, wanted) = (source.clone(), id);
        let got = tokio::task::spawn_blocking(move || fetcher.fetch(&wanted, len, &|| false))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(got, full.read(&id).unwrap());
        let state = lock(&source.state);
        let (peer, got) = state.given.iter().next().expect("a measured transfer");
        assert!(got.pieces > 0 && got.bytes > 0 && got.nanos > 0);
        assert!(state.from.contains_key(&id) && !state.aside.contains(peer));
        drop(state);
        assert!(
            lock(&asker.failures).is_empty(),
            "a good transfer is not a failure"
        );
    }

    /// Forgets failures older than the window, then says whether `peer` failed recently.
    fn failed_recently(failures: &PeerFailures, peer: &PeerId) -> bool {
        let mut failures = lock(failures);
        forget_stale(&mut failures);
        failures.contains_key(peer)
    }

    /// Every node that announces a piece gets a first one before speed decides; then
    /// the faster of the measured wins, whatever the RTT.
    #[tokio::test(flavor = "multi_thread")]
    async fn best_measures_every_node_then_prefers_the_faster() {
        let dir = tempfile::tempdir().unwrap();
        let full = tiny_store(&dir, "full", true);
        let a = serve_pieces(Some(full.clone()), all_layers()).await;
        let b = serve_pieces(Some(full.clone()), all_layers()).await;
        let asker = asker(&[&a, &b]).await;
        let source = NetPieces::new(
            asker.node.clone(),
            asker.table.clone(),
            TINY,
            asker.failures.clone(),
        );
        let id = node_pieces(&full)[0];
        let len = full.manifest().piece(&id).unwrap().bytes();

        let first = source.best(&id).expect("a node announces it");
        let fetcher = source.clone();
        tokio::task::spawn_blocking(move || fetcher.fetch(&id, len, &|| false))
            .await
            .unwrap()
            .unwrap();
        let second = source.best(&id).expect("another node announces it");
        assert_ne!(
            second, first,
            "the unmeasured node is asked before a repeat"
        );

        // Measured: `first` slow, `second` fast. Speed decides now, not the RTT.
        let mut slow = PeerStats::default();
        slow.note_ok(1_000, Duration::from_secs(10));
        let mut fast = PeerStats::default();
        fast.note_ok(1_000_000, Duration::from_millis(10));
        {
            let mut state = lock(&source.state);
            state.given.insert(first, slow);
            state.given.insert(second, fast);
        }
        assert_eq!(source.best(&id), Some(second));
    }

    #[test]
    fn the_fastest_node_is_asked_first_and_an_unmeasured_one_keeps_the_rtt_order() {
        let (fast, slow) = (PeerId::random(), PeerId::random());
        let mut faster = PeerStats::default();
        faster.note_ok(2_000_000, Duration::from_secs(1));
        let mut slower = PeerStats::default();
        slower.note_ok(1_000_000, Duration::from_secs(1));
        assert!(
            faster.rank(fast, Some(Duration::from_millis(200)), false)
                < slower.rank(slow, Some(Duration::from_millis(1)), false),
            "the faster node wins even with a worse RTT"
        );

        let fresh = PeerStats::default();
        assert!(
            fresh.rank(slow, Some(Duration::from_millis(1)), false)
                < fresh.rank(fast, Some(Duration::from_millis(200)), false),
            "before measuring, RTT still decides"
        );
        assert!(
            fresh.rank(fast, Some(Duration::from_millis(200)), false)
                < slower.rank(slow, Some(Duration::from_millis(1)), false),
            "an unmeasured node is asked before a measured one"
        );
    }

    #[test]
    fn a_recent_failure_puts_a_node_behind_one_that_never_failed() {
        let (failed, good) = (PeerId::random(), PeerId::random());
        let mut bad = PeerStats::default();
        bad.note_ok(2_000_000, Duration::from_secs(1));
        let mut better = PeerStats::default();
        better.note_ok(1_000_000, Duration::from_secs(2));
        assert!(
            better.rank(good, Some(Duration::from_millis(500)), false)
                < bad.rank(failed, Some(Duration::from_millis(1)), true),
            "the failure outweighs both speed and RTT"
        );

        let failures: PeerFailures = Arc::default();
        lock(&failures).insert(failed, Instant::now());
        assert!(failed_recently(&failures, &failed));
        lock(&failures).insert(
            failed,
            Instant::now() - FAILURE_WINDOW - Duration::from_secs(1),
        );
        assert!(!failed_recently(&failures, &failed));
    }

    #[test]
    fn bad_bytes_set_the_sender_aside_without_keeping_them() {
        let peer = PeerId::random();
        let mut asked = Asked {
            from: HashMap::from([(EXPERT, peer)]),
            ..Asked::default()
        };
        asked
            .given
            .entry(peer)
            .or_default()
            .note_ok(1_000, Duration::from_millis(1));
        assert_eq!(asked.reject(&EXPERT), Some(peer));
        assert!(asked.aside.contains(&peer));
        assert_eq!(asked.given[&peer].pieces, 1);
        assert!(asked.from.is_empty());
        assert_eq!(asked.reject(&EXPERT), None);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn bad_bytes_are_remembered_for_the_next_download() {
        let asker = asker(&[]).await;
        let peer = PeerId::random();
        let source = NetPieces::new(
            asker.node.clone(),
            asker.table.clone(),
            TINY,
            asker.failures.clone(),
        );
        lock(&source.state).from.insert(EXPERT, peer);
        source.rejected(&EXPERT);
        assert!(failed_recently(&asker.failures, &peer));
        assert!(lock(&source.state).aside.contains(&peer));
    }
}
