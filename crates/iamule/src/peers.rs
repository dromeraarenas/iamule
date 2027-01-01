//! The peers a node is connected to and what each of them serves.
//!
//! A running node keeps the table up to date from its network events and
//! mirrors it into a small text file, which `iamule status` prints: that is
//! how another process (or a person) can see the state of a running node.

use std::collections::HashMap;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, bail};
use iamule_net::{
    Account, Holdings, Ledger, Link, Multiaddr, NetEvent, Next, Offline, PeerId, Protocol,
    Reachability, Tramo, UpnpFailure,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tracing::info;

use crate::admission;
use crate::choose;
use crate::ladder::{LADDER_MARGIN, LADDER_UP_MARGIN, Ladder, Offer, offer_bytes};
use crate::memory::{RESERVED_CONVERSATIONS, RESERVED_TOKENS};
use crate::models::human;
use crate::node::CacheStatus;
use crate::remembered::Remembered;
use crate::ui_status::Counters;

use crate::drain::Drain;
use iamule_control::{STALE_AFTER, Startup, human_age, status_age, write_startup};
pub use iamule_control::{read_status_json, status_json_file};

/// The token of whoever started this node (the panel or the desktop app). It
/// reaches the GPU build too: a relayed process inherits the environment.
fn control_token() -> Option<String> {
    std::env::var(iamule_control::CONTROL_ENV).ok()
}
/// Peers whose link is kept, and the characters of why one failed.
const MAX_LINKS: usize = 1024;
const MAX_LINK_ERROR: usize = 200;

/// How often a running node rewrites its status file when nothing happens.
pub const HEARTBEAT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PeerEntry {
    pub rtt: Option<Duration>,
    /// `None` until the peer has introduced itself; `Some(None)` once it has
    /// said it holds nothing. Every tramo it announced is kept.
    pub holdings: Option<Option<Holdings>>,
    /// Where the peer says it listens.
    pub addrs: Vec<Multiaddr>,
    /// When it last announced holdings other than those it had announced before.
    /// What a peer already held or was taking when this node first heard of it is
    /// not a change: it chose before this node did.
    pub changed: Option<Instant>,
    /// When the holdings it has now reached this node, first or changed.
    pub heard: Option<Instant>,
}

impl PeerEntry {
    /// Whether the peer has announced at least one tramo, in RAM or on disk.
    pub fn holds_something(&self) -> bool {
        matches!(&self.holdings, Some(Some(h)) if h.serves())
    }
}

/// What getting `next` ready of `model` amounts to, as holdings.
fn of_next(model: &str, next: &Next) -> Holdings {
    Holdings {
        model: model.to_string(),
        tramos: next.tramos.clone(),
        disk: next.disk.clone(),
        ..Default::default()
    }
}

/// `holdings` with only what is served: nothing being taken.
pub(crate) fn served_only(holdings: &Holdings) -> Holdings {
    Holdings {
        taking: Vec::new(),
        disk_taking: Vec::new(),
        ..holdings.clone()
    }
}

/// A phase to write to the startup file. A later one may be written first: then
/// this one is not.
pub(crate) struct PhaseWrite {
    file: PathBuf,
    phase: Startup,
    /// Which phase said it is, from 1.
    number: u64,
    /// The number of the last one written.
    written: Arc<Mutex<u64>>,
}

impl PhaseWrite {
    pub(crate) fn write(self) {
        let mut written = self.written.lock().unwrap_or_else(PoisonError::into_inner);
        if *written < self.number {
            write_startup(&self.file, &self.phase);
            *written = self.number;
        }
    }
}

/// The model a node gets ready while it serves another, for the status file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Preparing {
    /// The model it serves meanwhile and the one it gets ready, as nodes announce
    /// them.
    pub serving: String,
    pub model: String,
    /// The catalogue id of the one it gets ready (that of `--model-id`), if it is one
    /// of the catalogue.
    #[serde(default)]
    pub id: Option<String>,
    /// The bytes of the pieces it needs that are on disk, and all of them; 0 and 0
    /// until it chose what to take.
    pub done_bytes: u64,
    pub total_bytes: u64,
    /// Whether it has all it needs and waits to change.
    pub ready: bool,
}

/// What the other peers hold of one model ([`PeerTable::network`]).
#[derive(Debug, Default)]
pub struct Network {
    /// What the peers serve and take together, one entry per peer, as the disk tramos
    /// count it: whether a tramo is glued to a trunk is judged per entry. A rival's
    /// entry is what it serves.
    pub disk: Vec<Holdings>,
    /// What each serves: loaded, so it counts as held.
    pub served: Vec<Holdings>,
    /// What each peer that is not a rival is taking, as `tramos` and `disk`.
    pub taking: Vec<Holdings>,
    /// What each peer that may be choosing now is taking.
    pub rivals: Vec<(PeerId, Holdings)>,
}

pub struct PeerTable {
    peers: HashMap<PeerId, PeerEntry>,
    /// How others can reach this node, as the network last said.
    reach: Option<Reachability>,
    /// Whether this PC lost its network or its internet.
    offline: Option<Offline>,
    /// The port this node listens on, once it has said.
    port: Option<u16>,
    /// What came of hole punching with each peer.
    links: HashMap<PeerId, Link>,
    /// How this node's KV caches stand, once its work loop has said.
    caches: Option<CacheStatus>,
    /// The newest network version seen on IAMule nodes that are not peers
    /// because theirs is newer than this one's: time to update.
    newer_network: Option<String>,
    /// The newest app version seen on IAMule nodes about, if newer than this one's:
    /// the app asks GitHub for an update sooner (nothing is downloaded from peers).
    newer_app: Option<String>,
    /// What this node's ladder says of the network's model ([`render_network`]),
    /// once it has chosen; without it the status works it out from the peers.
    network: Option<String>,
    /// This node, when the table is published to a status file.
    publish: Option<Published>,
    /// This node, and what it serves as its own chains see it
    /// ([`PeerTable::chain_peers`]): at no distance. `None` for a client's table.
    own: Option<(PeerId, PeerEntry)>,
    /// Which of this node's trunk layers run on a GPU, whole and trunk-only: only
    /// for its `Serving:` line.
    own_gpu: Vec<Range<u32>>,
    own_gpu_trunk: Vec<Range<u32>>,
    /// What this node has done for others, published in the status JSON.
    counters: Arc<Counters>,
    /// What this node and each peer have done for each other, published in the
    /// status JSON and saved next to the status file.
    ledger: Ledger,
    /// The same for model pieces, in bytes.
    piece_ledger: Ledger,
    /// The last startup phase said, for the app's startup screen.
    startup: Option<Startup>,
    /// How many phases were to be written to the startup file, and which of them
    /// was last: see [`PhaseWrite`].
    said: AtomicU64,
    written: Arc<Mutex<u64>>,
    /// The model the node gets ready while it serves another ([`Preparing`]).
    preparing: Option<Preparing>,
    /// The rungs of the ladder this node found no room on disk for.
    no_room: u8,
    /// What the node is answering, shared with its work loop and its coordinator.
    drain: Arc<Drain>,
}

struct Published {
    file: PathBuf,
    /// The nodes seen, saved at the next heartbeat after they change.
    remembered: Remembered,
    unsaved: bool,
}

impl PeerTable {
    /// A table kept in memory only.
    pub fn new() -> Self {
        Self {
            peers: HashMap::new(),
            reach: None,
            offline: None,
            port: None,
            links: HashMap::new(),
            caches: None,
            newer_network: None,
            newer_app: None,
            network: None,
            publish: None,
            own: None,
            own_gpu: Vec::new(),
            own_gpu_trunk: Vec::new(),
            counters: Arc::new(Counters::default()),
            ledger: Ledger::default(),
            piece_ledger: Ledger::default(),
            startup: None,
            said: AtomicU64::new(0),
            written: Arc::default(),
            preparing: None,
            no_room: 0,
            drain: Arc::default(),
        }
    }

    /// Says what the node is doing while it starts, beside the status file if the
    /// table is published.
    pub fn set_startup(&mut self, phase: Startup) {
        if let Some(write) = self.note_startup(phase) {
            write.write();
        }
    }

    /// [`PeerTable::set_startup`], leaving the file to be written once the table is
    /// free; `None` if there is nothing to write.
    pub(crate) fn note_startup(&mut self, phase: Startup) -> Option<PhaseWrite> {
        if self.startup.as_ref() == Some(&phase) {
            return None;
        }
        self.startup = Some(phase);
        self.phase_write()
    }

    /// Writes the phase for the app: while the node lets the turns under way finish
    /// before starting over, that, whatever else it says it does.
    pub(crate) fn publish_startup(&self) {
        if let Some(write) = self.phase_write() {
            write.write();
        }
    }

    fn phase_write(&self) -> Option<PhaseWrite> {
        let publish = self.publish.as_ref()?;
        let phase = match &self.startup {
            _ if self.drain.changing_model() => Startup::Switching,
            Some(phase) => phase.clone(),
            None => Startup::Ready,
        };
        Some(PhaseWrite {
            file: publish.file.clone(),
            phase,
            number: self.said.fetch_add(1, Ordering::Relaxed) + 1,
            written: self.written.clone(),
        })
    }

    pub(crate) fn drain(&self) -> Arc<Drain> {
        self.drain.clone()
    }

    /// The last phase said.
    pub(crate) fn startup(&self) -> Option<&Startup> {
        self.startup.as_ref()
    }

    /// The counters the node shares with this table (tests read them).
    #[cfg(test)]
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn counters(&self) -> Arc<Counters> {
        self.counters.clone()
    }

    /// Shares the node's real counters with the table that publishes the JSON.
    pub fn set_counters(&mut self, counters: Arc<Counters>) {
        self.counters = counters;
    }

    /// Shares the node's ledgers with this table: published, and saved at the heartbeat.
    pub fn set_ledgers(&mut self, ledger: Ledger, pieces: Ledger) {
        self.piece_ledger = pieces;
        self.ledger = ledger;
    }

    /// A table of node `me`, kept in memory only (tests).
    #[cfg(test)]
    pub fn of_node(me: PeerId) -> Self {
        Self {
            own: Some(own_entry(me, None)),
            ..Self::new()
        }
    }

    /// A table of node `node`, holding `holdings`, that logs changes and mirrors
    /// itself into `file`.
    pub fn published(file: PathBuf, node: PeerId, holdings: Option<Holdings>) -> Self {
        let table = Self {
            own: Some(own_entry(node, holdings)),
            publish: Some(Published {
                remembered: Remembered::load(&file.with_extension("nodes"), SystemTime::now()),
                unsaved: false,
                file,
            }),
            ..Self::new()
        };
        table.write();
        table
    }

    pub fn peers(&self) -> impl Iterator<Item = (&PeerId, &PeerEntry)> {
        self.peers.iter()
    }

    /// Whether `peer` is connected now.
    pub fn is_connected(&self, peer: &PeerId) -> bool {
        self.peers.contains_key(peer)
    }

    /// Latency to `peer`, if measured.
    pub fn rtt(&self, peer: &PeerId) -> Option<Duration> {
        self.peers.get(peer)?.rtt
    }

    /// Whether `peer` can be asked nothing but stage calls: only a relay or the
    /// node on this PC reaches it, or a dial to it failed.
    pub(crate) fn no_direct(&self, peer: &PeerId) -> bool {
        matches!(self.links.get(peer), Some(Link::RelayOnly { .. }))
    }

    /// The nodes a chain may go through: the peers, and this node itself once it
    /// said what it serves ([`PeerTable::set_own`]).
    pub fn chain_peers(&self) -> impl Iterator<Item = (&PeerId, &PeerEntry)> {
        (self.peers.iter()).chain(self.own.as_ref().map(|(peer, entry)| (peer, entry)))
    }

    /// The peers whose holdings of `model` (what they serve and what they are
    /// taking) reached this node after `since`.
    pub fn changed_since(&self, model: &str, since: Instant) -> Vec<(PeerId, Holdings)> {
        self.peers
            .iter()
            .filter(|(_, entry)| entry.heard.is_some_and(|at| at > since))
            .filter_map(|(peer, entry)| match &entry.holdings {
                Some(Some(h)) if h.model == model => Some((*peer, h.clone())),
                _ => None,
            })
            .collect()
    }

    /// What the other peers hold of `model` or are taking, in three parts. Served:
    /// what they serve, loaded and so chosen before whatever this node chooses now.
    /// Taking: what peers that settled on it are taking, still being fetched, which
    /// only keeps this node from choosing the same. Rivals': what peers whose holdings
    /// changed within `window` before `now` are taking, since they may be choosing at
    /// the same time as this node.
    pub fn network(&self, model: &str, now: Instant, window: Duration) -> Network {
        self.network_of(model, None, now, window)
    }

    /// [`PeerTable::network`] of `model`; with its `rung` of the ladder, counting
    /// too what the peers that still serve another one are getting ready of it
    /// ([`Holdings::next`]): none of it served, all of it being taken.
    pub(crate) fn network_of(
        &self,
        model: &str,
        rung: Option<usize>,
        now: Instant,
        window: Duration,
    ) -> Network {
        let mut network = Network::default();
        for (peer, entry) in &self.peers {
            let Some(Some(holdings)) = &entry.holdings else {
                continue;
            };
            let recent = entry
                .changed
                .is_some_and(|at| now.saturating_duration_since(at) < window);
            if holdings.model != model {
                let next =
                    (holdings.next.as_ref()).filter(|next| rung == Some(usize::from(next.rung)));
                let Some(next) = next else {
                    continue;
                };
                let takes = of_next(model, next);
                if recent {
                    let rival = Holdings {
                        disk: Vec::new(),
                        disk_taking: next.disk.clone(),
                        ..takes
                    };
                    network.rivals.push((*peer, rival));
                } else {
                    network.disk.push(takes.clone());
                    network.taking.push(takes);
                }
                continue;
            }
            let served = served_only(holdings);
            network.served.push(served.clone());
            if holdings.taking.is_empty() && holdings.disk_taking.is_empty() {
                network.disk.push(served);
                continue;
            }
            // What a peer is taking is not served yet: a node that sheds what it
            // serves counting it would leave a hole if the peer never finishes.
            if recent {
                network.disk.push(Holdings {
                    layer_micros: 0,
                    ..served
                });
                network.rivals.push((
                    *peer,
                    Holdings {
                        model: holdings.model.clone(),
                        tramos: holdings.taking.clone(),
                        disk_taking: holdings.disk_taking.clone(),
                        ..Default::default()
                    },
                ));
            } else {
                network.disk.push(holdings.with_taking());
                network.taking.push(Holdings {
                    model: holdings.model.clone(),
                    tramos: holdings.taking.clone(),
                    disk: holdings.disk_taking.clone(),
                    ..Default::default()
                });
            }
        }
        network
    }

    /// What the other peers offer the network, for the ladder: those that announced
    /// an offer, each on the rung of the model it announces.
    pub fn offers(&self, ladder: &Ladder) -> Vec<Offer> {
        self.announced()
            .filter(|(_, h)| h.offer > 0)
            .map(|(peer, h)| offer_of(ladder, peer, h))
            .collect()
    }

    /// [`PeerTable::offers`] as if every owner had said yes to what their node asks
    /// about; a node that does not say counts for what it accepts now.
    pub fn offers_after_yes(&self, ladder: &Ladder) -> Vec<Offer> {
        self.announced()
            .filter(|(_, h)| h.offer > 0)
            .map(|(peer, h)| Offer {
                accepts: h.after_yes(),
                ..offer_of(ladder, peer, h)
            })
            .collect()
    }

    /// The peers that have the model on rung `rung`, `model`, ready to load, each
    /// with what it will take of it.
    pub(crate) fn ready_for(&self, model: &str, rung: usize) -> Vec<(PeerId, Holdings)> {
        self.announced()
            .filter_map(|(peer, h)| {
                let next = (h.next.as_ref())
                    .filter(|next| next.ready && usize::from(next.rung) == rung)?;
                // Nothing is counted on from a disk before the change.
                let takes = Holdings {
                    disk: Vec::new(),
                    ..of_next(model, next)
                };
                Some((*peer, takes))
            })
            .collect()
    }

    /// Tells the table of the node `me`, as a node's table is made.
    #[cfg(test)]
    pub(crate) fn knows(&mut self, me: PeerId) {
        self.own = Some(own_entry(me, None));
    }

    /// The model this node gets ready, written with the status at the next heartbeat.
    pub(crate) fn set_preparing(&mut self, preparing: Option<Preparing>) {
        self.preparing = preparing;
    }

    /// The rungs without room on disk, written with the status at the next
    /// heartbeat.
    pub(crate) fn set_no_room(&mut self, rungs: u8) {
        self.no_room = rungs;
    }

    /// What [`iamule_control::read_level`] takes to say how far the owner lets a
    /// question go, as the API beside this node reads it; none for a table of its
    /// own, which goes to the whole network. To read without holding the table.
    pub(crate) fn level_base(&self) -> Option<PathBuf> {
        (self.publish.as_ref()).map(|published| published.file.clone())
    }

    /// Forgets which node the table is of, so that a test says by the peers it
    /// hears alone whether a model runs.
    #[cfg(test)]
    pub(crate) fn forgets_me(&mut self) {
        self.own = None;
    }

    /// The announced RAM (real bytes) and id of every peer in `peers` that serves
    /// something of `model`: one that only takes pieces cannot coordinate
    /// (`Held::holds_any`), however much RAM it has.
    fn rams_of<'a>(
        peers: impl Iterator<Item = (&'a PeerId, &'a PeerEntry)> + 'a,
        model: &'a str,
    ) -> impl Iterator<Item = (u64, PeerId)> + 'a {
        peers.filter_map(move |(peer, entry)| match &entry.holdings {
            Some(Some(h)) if h.model == model && entry.holds_something() => {
                Some((offer_bytes(h.ram), *peer))
            }
            _ => None,
        })
    }

    /// The one with the most RAM to give, the lowest `PeerId` on a tie.
    fn largest(rams: impl Iterator<Item = (u64, PeerId)>) -> Option<PeerId> {
        rams.min_by_key(|&(ram, peer)| (std::cmp::Reverse(ram), peer))
            .map(|(_, peer)| peer)
    }

    /// The node that holds the coordinator of `model` for the network: among the peers
    /// that serve something of `model` and this node (`me`, which can give `my_ram` real
    /// bytes), the one with the most RAM to give, the lowest `PeerId` on a tie. Every
    /// node works out the same one from what is announced.
    pub fn coordinator_host(&self, model: &str, me: PeerId, my_ram: u64) -> Option<PeerId> {
        Self::largest(Self::rams_of(self.peers.iter(), model).chain([(my_ram, me)]))
    }

    /// The host of the coordinator of `model` as a client sees it: among the nodes it
    /// can reach that `allowed` takes, its own included (`chain_peers`). A node that
    /// announces no RAM (an older build, or one that says none) is no host.
    pub(crate) fn serving_host_where(
        &self,
        model: &str,
        allowed: impl Fn(&PeerId) -> bool,
    ) -> Option<PeerId> {
        let peers = self.chain_peers().filter(|(peer, _)| allowed(peer));
        Self::largest(Self::rams_of(peers, model).filter(|&(ram, _)| ram > 0))
    }

    /// The list of its owner's PCs, beside the status file it is published to.
    pub(crate) fn own_list(&self) -> Option<PathBuf> {
        let published = self.publish.as_ref()?;
        Some(crate::own_peers::file(&published.file))
    }

    /// Whether this node holds the coordinator of `model`, counting itself even before
    /// it serves anything (it reserves the room for its first choice of pieces); the
    /// peers that serve nothing do not count. The role is sticky only for the node that
    /// has it (`was_host`): it keeps it unless a peer gives more than a tenth over its
    /// RAM; any other node takes it only as the plain largest
    /// ([`PeerTable::coordinator_host`]). So the largest always holds it and no view of
    /// the network leaves the coordinator with nobody.
    pub fn hosts_coordinator(&self, model: &str, me: PeerId, my_ram: u64, was_host: bool) -> bool {
        if was_host {
            let keeps = my_ram + my_ram / 10;
            !Self::rams_of(self.peers.iter(), model).any(|(ram, _)| ram > keeps)
        } else {
            self.coordinator_host(model, me, my_ram) == Some(me)
        }
    }

    /// The peers that vote for a model of the ladder, one vote each: those that
    /// offer memory and those that serve something of it, in memory or from disk,
    /// whatever they offer (a node of a fixed model, or on a GPU, offers nothing).
    pub fn votes(&self, ladder: &Ladder) -> Vec<Offer> {
        self.announced()
            .filter(|(_, h)| h.offer > 0 || h.serves())
            // What it serves, not what it gets ready: a question goes to the former.
            .map(|(peer, h)| Offer {
                rung: ladder.rung_of(&h.model),
                ..offer_of(ladder, peer, h)
            })
            .filter(|o| o.rung.is_some())
            .collect()
    }

    /// The rung of `ladder` most peers vote for ([`PeerTable::votes`]), or else what
    /// `otherwise` makes of their offers ([`PeerTable::offers`]).
    pub fn network_rung(
        &self,
        ladder: &Ladder,
        otherwise: impl FnOnce(&[Offer]) -> Option<usize>,
    ) -> Option<usize> {
        (ladder.network_rung(&self.votes(ladder))).or_else(|| otherwise(&self.offers(ladder)))
    }

    /// The holdings the peers announced.
    fn announced(&self) -> impl Iterator<Item = (&PeerId, &Holdings)> {
        self.peers
            .iter()
            .filter_map(|(peer, entry)| match &entry.holdings {
                Some(Some(h)) => Some((peer, h)),
                _ => None,
            })
    }

    /// When the holdings of the peer last heard of whose trunk of `model` touches
    /// `layers` last changed; `None` if no peer's does.
    pub fn glued_since(&self, model: &str, layers: &Range<u32>) -> Option<Instant> {
        let glued = |h: &Holdings| {
            h.model == model
                && !h.cannot_run_disk()
                && choose::trunks(h).any(|t| choose::touches(t, layers))
        };
        (self.peers.values())
            .filter(|entry| matches!(&entry.holdings, Some(Some(h)) if glued(h)))
            .filter_map(|entry| entry.heard)
            .max()
    }

    /// What this node now holds: for the status file, and for the chains of its
    /// coordinator ([`PeerTable::chain_peers`]). Nothing for a table that does not
    /// know its node.
    pub fn set_own(&mut self, holdings: Option<Holdings>) {
        if let Some((_, entry)) = &mut self.own {
            entry.holdings = Some(holdings);
        }
        self.write();
    }

    /// Which of this node's trunk layers run on a GPU, whole and with their experts
    /// in RAM, for its `Serving:` line. A local detail: it goes to the status file,
    /// never to the network. Empty ranges leave the text as it is without a GPU.
    pub fn set_own_gpu(&mut self, whole: Vec<Range<u32>>, trunk: Vec<Range<u32>>) {
        let whole: Vec<_> = whole.into_iter().filter(|r| !r.is_empty()).collect();
        let trunk: Vec<_> = trunk.into_iter().filter(|r| !r.is_empty()).collect();
        if self.own_gpu == whole && self.own_gpu_trunk == trunk {
            return;
        }
        self.own_gpu = whole;
        self.own_gpu_trunk = trunk;
        self.write();
    }

    /// How this node's KV caches stand, for the status file. It only remembers:
    /// the next heartbeat writes it.
    pub fn set_caches(&mut self, status: CacheStatus) {
        self.caches = Some(status);
    }

    /// What this node's ladder says of the network's model, for the status file
    /// ([`render_network`]). It only remembers: the next heartbeat writes it.
    pub fn set_network(&mut self, lines: String) {
        self.network = Some(lines);
    }

    /// The network's model as the peers announce it, for a node without a ladder
    /// (or one still listening): the rung most of them serve, or else the most
    /// capable their offers afford. Empty while there is none.
    fn network_from_peers(&self) -> String {
        let ladder = Ladder::builtin();
        match self.network_rung(ladder, |offers| ladder.affordable(offers)) {
            Some(rung) => render_network(ladder, rung, &self.offers(ladder), None),
            None => String::new(),
        }
    }

    /// How this node's KV caches stand, as last set.
    pub fn caches(&self) -> Option<CacheStatus> {
        self.caches
    }

    /// Which of this node's layers run on a GPU (whole and trunk-only), as a
    /// snapshot: the API state reads it without touching the network.
    pub fn own_gpu(&self) -> (Vec<Range<u32>>, Vec<Range<u32>>) {
        (self.own_gpu.clone(), self.own_gpu_trunk.clone())
    }

    /// Keeps how `peer` is reached. A node may be said to be out of reach and
    /// never connect nor leave, so both their number and what each says are capped.
    fn note_link(&mut self, peer: PeerId, link: &Link) {
        if self.links.len() >= MAX_LINKS && !self.links.contains_key(&peer) {
            let absent = (self.links.keys()).find(|p| !self.peers.contains_key(p));
            match absent.copied() {
                Some(absent) => self.links.remove(&absent),
                None => return,
            };
        }
        let mut link = link.clone();
        if let Link::RelayOnly { error: Some(error) } = &mut link
            && let Some((end, _)) = error.char_indices().nth(MAX_LINK_ERROR)
        {
            error.truncate(end);
        }
        self.links.insert(peer, link);
    }

    pub fn apply(&mut self, event: &NetEvent) {
        let announce = self.publish.is_some();
        match event {
            NetEvent::PeerConnected(peer) => {
                self.peers.entry(*peer).or_default();
                // Connected now: whatever punching failed before is over.
                if matches!(self.links.get(peer), Some(Link::RelayOnly { .. })) {
                    self.links.remove(peer);
                }
                if announce {
                    info!(%peer, "peer connected ({} now)", self.peers.len());
                }
            }
            NetEvent::PeerDisconnected(peer) => {
                self.peers.remove(peer);
                self.links.remove(peer);
                if announce {
                    info!(%peer, "peer disconnected ({} now)", self.peers.len());
                }
            }
            NetEvent::Rtt { peer, rtt } => {
                self.peers.entry(*peer).or_default().rtt = Some(*rtt);
            }
            NetEvent::PeerInfo {
                peer,
                holdings,
                addrs,
            } => {
                let entry = self.peers.entry(*peer).or_default();
                entry.addrs = addrs.clone();
                if let Some(p) = &mut self.publish {
                    p.unsaved |= p.remembered.saw(*peer, addrs, SystemTime::now());
                }
                let known = entry.holdings.is_some();
                // An offer that moved is no news about what the peer holds: it does
                // not make the peer a rival choosing now (`network`).
                let changed = !matches!(&entry.holdings, Some(was) if same_pieces(was, holdings));
                entry.holdings = Some(holdings.clone());
                if changed {
                    let now = Instant::now();
                    entry.heard = Some(now);
                    if known {
                        entry.changed = Some(now);
                    }
                }
                if announce && changed {
                    info!(%peer, "peer holds {}", describe(holdings.as_ref()));
                }
            }
            NetEvent::OtherNetwork { peer, version } => {
                let ours = iamule_net::NETWORK_VERSION;
                if newer_version(version, ours, self.newer_network.as_deref()) {
                    if announce {
                        info!(%peer, "a node of network {version} is about: update IAMule to join it");
                    }
                    self.newer_network = Some(version.clone());
                }
            }
            NetEvent::OtherApp { version, .. } => {
                let ours = env!("CARGO_PKG_VERSION");
                if newer_version(version, ours, self.newer_app.as_deref()) {
                    self.newer_app = Some(version.clone());
                }
            }
            NetEvent::Reachability(reach) => self.reach = Some(reach.clone()),
            NetEvent::Offline(offline) => {
                if announce {
                    match offline {
                        Some(Offline::NoNetwork) => info!("this PC has no network"),
                        Some(Offline::NoInternet) => info!("this PC has no internet"),
                        None => info!("this PC is online again"),
                    }
                }
                self.offline = *offline;
            }
            NetEvent::Link { peer, link } => self.note_link(*peer, link),
            // Not loopback's, and not the relay's of a circuit address.
            NetEvent::Listening(addr) if !is_loopback(addr) => {
                if addr.iter().any(|p| p == Protocol::P2pCircuit) {
                    return;
                }
                self.port = self.port.or_else(|| {
                    addr.iter().find_map(|p| match p {
                        Protocol::Tcp(port) | Protocol::Udp(port) => Some(port),
                        _ => None,
                    })
                });
            }
            NetEvent::Listening(_)
            | NetEvent::StageRequest { .. }
            | NetEvent::ExpertRequest { .. }
            | NetEvent::PieceRequest { .. }
            | NetEvent::ChatRequest { .. } => return,
        }
        self.write();
    }

    /// Rewrites the status file so readers can tell the node is alive, and
    /// saves the nodes seen if there is news.
    pub fn heartbeat(&mut self) {
        if let Some(p) = &mut self.publish
            && p.unsaved
        {
            match p.remembered.save() {
                Ok(()) => p.unsaved = false,
                Err(e) => tracing::debug!("could not save the nodes seen: {e:#}"),
            }
        }
        if let Some(p) = &self.publish {
            for (ledger, extension) in [
                (&self.ledger, "ledger"),
                (&self.piece_ledger, "pieces.ledger"),
            ] {
                if let Err(e) = ledger.save_if_changed(&p.file.with_extension(extension)) {
                    tracing::debug!("could not save the {extension}: {e}");
                }
            }
        }
        self.write();
    }

    /// How others can reach this node now: not at all while this PC is offline,
    /// whatever was last seen.
    fn reach_now(&self) -> Option<Reachability> {
        let mut reach = self.reach.clone()?;
        if self.offline.is_some() {
            reach.public = Some(false);
            reach.upnp = None;
            reach.relays.clear();
            if let Some(amino) = &mut reach.amino {
                amino.connected = false;
            }
        }
        Some(reach)
    }

    fn write(&self) {
        // A published table knows its node.
        let (Some(p), Some((node, own))) = (&self.publish, &self.own) else {
            return;
        };
        let holdings = own.holdings.as_ref().and_then(Option::as_ref);
        let now = crate::unix_now();
        let network = match &self.network {
            Some(lines) => lines.clone(),
            None => self.network_from_peers(),
        };
        let text = format!(
            "updated={now}\n{}",
            render(
                *node,
                holdings,
                self.caches.as_ref(),
                &network,
                &self.peers,
                self.reach_now().as_ref(),
                &self.links,
                &self.own_gpu,
                &self.own_gpu_trunk
            )
        );
        if let Err(e) = fs::write(&p.file, text) {
            tracing::debug!(file = %p.file.display(), "could not write the status file: {e}");
        }
        let _ = fs::write(
            known_peers_file(&p.file),
            dialable(&self.peers).join(
                "
",
            ),
        );
        self.write_json(&p.file, now, &network, holdings);
    }

    /// How the connection to `peer` goes: `direct`, `hole-punched` or `relay-only`.
    pub fn link(&self, peer: &PeerId) -> &'static str {
        match self.links.get(peer) {
            Some(Link::Punched) => "hole-punched",
            Some(Link::RelayOnly { .. }) => "relay-only",
            None => "direct",
        }
    }

    /// The same state as the text file, for the UI. It does not replace it:
    /// `iamule status` keeps its format and whoever only wants the JSON does not
    /// have to parse the lines people read.
    fn write_json(&self, file: &Path, now: u64, network: &str, holdings: Option<&Holdings>) {
        let mut rows: Vec<_> = self.peers.iter().collect();
        rows.sort_by_key(|(peer, _)| peer.to_string());
        let peers: Vec<Value> = rows
            .into_iter()
            .map(|(peer, entry)| {
                json!({
                    "id": peer.to_string(),
                    "addrs": entry.addrs.iter().map(ToString::to_string).collect::<Vec<_>>(),
                    "link": self.link(peer),
                    "rtt": entry.rtt.map(|rtt| rtt.as_secs_f64() * 1e3),
                    "holdings": match &entry.holdings {
                        Some(holdings) => describe(holdings.as_ref()),
                        None => "(has not said what it holds yet)".into(),
                    },
                    "holds": entry.holdings.as_ref().map(|h| holds_json(h.as_ref())),
                })
            })
            .collect();
        let reach = self.reach_now();
        let json = json!({
            "updated": now,
            "control": control_token(),
            "node": self.own.as_ref().map(|(peer, _)| peer.to_string()),
            "offline": self.offline.map(|offline| match offline {
                Offline::NoNetwork => "network",
                Offline::NoInternet => "internet",
            }),
            "reach": reach.as_ref().and_then(|reach| reach.public),
            "upnp": reach.as_ref().and_then(upnp_outcome),
            "public_dht": reach.as_ref().and_then(|reach| reach.amino.as_ref()).map(|amino| {
                json!({ "connected": amino.connected, "found": amino.found, "searches": amino.searches })
            }),
            "relays": reach.as_ref().map_or_else(Vec::new, |reach| {
                reach.relays.iter().map(ToString::to_string).collect::<Vec<_>>()
            }),
            "port": self.port,
            // Nodes of IAMule seen through a relay that could not be connected to.
            "unreached": (self.links.iter())
                .filter(|(peer, link)| {
                    matches!(link, Link::RelayOnly { .. }) && !self.peers.contains_key(peer)
                })
                .count(),
            "model": network.lines().next().unwrap_or_default(),
            "network": network,
            "serving": describe_with_gpu(holdings, &self.own_gpu, &self.own_gpu_trunk),
            "holds": holds_json(holdings),
            "preparing": self.preparing,
            "no_room": self.no_room,
            "contribution": {
                "turns_for_peers": self.counters.turns_for_peers(),
                "bytes_shared": self.counters.bytes_shared(),
            },
            "turns_whole": self.counters.turns_whole(),
            "ledger": ledger_json(&self.ledger, &self.piece_ledger),
            "newer_network": self.newer_network,
            "newer_app": self.newer_app,
            // Where this node's engine computes, for the API (another process).
            "gpu": crate::ui_status::engine_gpu(),
            // The runs of layers this node runs whole on a GPU, for the API.
            "gpu_layers": self.own_gpu,
            "caches": self.caches.as_ref().map(|caches| json!({
                "held": caches.held,
                "memory": caches.cache_memory,
                "conversations": caches.conversations,
                "over_share": caches.over_share,
            })),
            "peers": peers,
        });
        let file = status_json_file(file);
        match serde_json::to_string(&json) {
            Ok(text) => {
                if let Err(e) = crate::write_atomic(&file, &text) {
                    tracing::debug!("{e:#}");
                }
            }
            Err(e) => tracing::debug!("could not render the status JSON: {e}"),
        }
    }
}

/// The model a node holds layers of, and which: what `iamule status` draws.
fn holds_json(holdings: Option<&Holdings>) -> Value {
    let layers: Vec<[u32; 2]> = holdings.map_or_else(Vec::new, |h| {
        (h.tramos.iter().filter(|t| t.trunk).map(|t| &t.layers))
            .chain(&h.disk)
            .map(|layers| [layers.start, layers.end])
            .collect()
    });
    json!({
        "model": holdings.map_or("", |h| h.model.as_str()),
        "layers": layers,
        "helps": holdings.is_some_and(|h| h.tramos.iter().any(|t| !t.trunk)),
        "taking": holdings.is_some_and(|h| !h.taking.is_empty() || !h.disk_taking.is_empty()),
    })
}

/// Node `me` holding `holdings`, as its own chains see it: at no distance.
fn own_entry(me: PeerId, holdings: Option<Holdings>) -> (PeerId, PeerEntry) {
    let entry = PeerEntry {
        rtt: Some(Duration::ZERO),
        holdings: Some(holdings),
        ..PeerEntry::default()
    };
    (me, entry)
}

fn known_peers_file(status: &Path) -> PathBuf {
    status.with_extension("peers")
}

fn is_loopback(addr: &Multiaddr) -> bool {
    addr.iter().any(|p| match p {
        Protocol::Ip4(ip) => ip.is_loopback(),
        Protocol::Ip6(ip) => ip.is_loopback(),
        _ => false,
    })
}

/// The addresses of the peers that serve something, one per line, each ending
/// in the peer's id. Loopback addresses are left out: they only mean something
/// on the peer's own machine. So are circuits through a relay: a client
/// would only open connections through someone else's relay that carry
/// nothing, while it reaches those nodes through the node on its PC.
fn dialable(peers: &HashMap<PeerId, PeerEntry>) -> Vec<String> {
    let mut out = Vec::new();
    for (peer, entry) in peers {
        if !entry.holds_something() {
            continue;
        }
        for addr in &entry.addrs {
            let loopback = is_loopback(addr);
            let has_id = addr.iter().any(|p| matches!(p, Protocol::P2p(_)));
            let circuit = addr.iter().any(|p| p == Protocol::P2pCircuit);
            if loopback || circuit {
                continue;
            }
            out.push(if has_id {
                addr.to_string()
            } else {
                format!("{addr}/p2p/{peer}")
            });
        }
    }
    out.sort();
    out
}

/// The node using the status file `status`, and the runs of layers it runs
/// whole on a GPU. `None` when that node is not running.
pub(crate) fn own_gpu_node(status: &Path) -> Option<(PeerId, Vec<Range<u32>>)> {
    let json = read_status_json(&status_json_file(status)).ok()?;
    let node = json.get("node")?.as_str()?.parse().ok()?;
    let runs = serde_json::from_value(json.get("gpu_layers")?.clone()).ok()?;
    Some((node, runs))
}

/// The node running with the status file `status`: this PC's. `None` when it is
/// not running.
pub(crate) fn own_node(status: &Path) -> Option<PeerId> {
    let json = read_status_json(&status_json_file(status)).ok()?;
    json.get("node")?.as_str()?.parse().ok()
}

/// The serving peers the node using the status file `status` is connected to,
/// so a command on the same machine can reach them too. Empty when that node
/// is not running.
pub fn known_peers(status: &Path) -> Vec<Multiaddr> {
    let file = known_peers_file(status);
    let fresh = fs::metadata(&file)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|at| at.elapsed().ok())
        .is_some_and(|age| age < STALE_AFTER);
    if !fresh {
        return Vec::new();
    }
    fs::read_to_string(&file)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| line.trim().parse().ok())
        .collect()
}

fn describe_tramo(t: &Tramo) -> String {
    let kind = if t.trunk { "trunk" } else { "helper" };
    let mut out = format!("{kind} layers {}..{}", t.layers.start, t.layers.end);
    if !t.experts.is_empty() {
        out.push_str(&format!(" experts {}..{}", t.experts.start, t.experts.end));
    }
    out
}

/// `22..23 and 26..47`: runs of layers, as the status and the log say them.
pub fn show_layers(runs: &[std::ops::Range<u32>]) -> String {
    show_runs(runs, " and ")
}

/// Runs of layers, `sep` between them: `22..23, 26..47`.
pub fn show_runs(runs: &[std::ops::Range<u32>], sep: &str) -> String {
    let runs: Vec<String> = runs
        .iter()
        .map(|r| format!("{}..{}", r.start, r.end))
        .collect();
    runs.join(sep)
}

/// `m.gguf: trunk layers 0..12 experts 0..128; helper layers 12..24 experts 64..128`
pub fn describe(holdings: Option<&Holdings>) -> String {
    describe_with_gpu(holdings, &[], &[])
}

/// [`describe`], saying too which layers of the trunk run on a GPU and which of those
/// keep their experts in RAM. Where they run is local to this node: text for people,
/// never part of the announced `Holdings`. Each range is a set of layers that run there.
pub fn describe_with_gpu(
    holdings: Option<&Holdings>,
    whole: &[Range<u32>],
    trunk: &[Range<u32>],
) -> String {
    let Some(h) = holdings else {
        return "nothing".into();
    };
    let mut parts = Vec::new();
    if !h.tramos.is_empty() {
        let whole: Vec<String> = whole
            .iter()
            .filter(|r| !r.is_empty())
            .map(|r| format!("{}..{}", r.start, r.end))
            .collect();
        let trunk: Vec<String> = trunk
            .iter()
            .filter(|r| !r.is_empty())
            .map(|r| format!("{}..{}", r.start, r.end))
            .collect();
        let mut phrases = Vec::new();
        if !whole.is_empty() {
            phrases.push(format!("{} on the GPU", whole.join(" and ")));
        }
        if !trunk.is_empty() {
            phrases.push(format!(
                "{} on the GPU with their experts in RAM",
                trunk.join(" and ")
            ));
        }
        let on_gpu = (!phrases.is_empty()).then(|| phrases.join(", "));
        let tramos: Vec<String> = h
            .tramos
            .iter()
            .map(|t| {
                let mut text = describe_tramo(t);
                if t.trunk
                    && let Some(runs) = &on_gpu
                {
                    text.push_str(&format!(" ({runs})"));
                }
                text
            })
            .collect();
        let speed = match h.layer_micros {
            0 => String::new(),
            micros => format!(" ({:.1} ms per layer)", f64::from(micros) / 1e3),
        };
        parts.push(format!("{}{speed}", tramos.join("; ")));
    }
    if !h.taking.is_empty() {
        let tramos: Vec<String> = h.taking.iter().map(describe_tramo).collect();
        parts.push(format!("taking {}", tramos.join("; ")));
    }
    if h.cannot_run_disk() {
        parts.push("cannot run disk layers".into());
    }
    if !h.disk.is_empty() {
        let speed = match h.disk_micros {
            0 => String::new(),
            micros => format!(" ({:.1} s per layer)", f64::from(micros) / 1e6),
        };
        parts.push(format!("on disk: layers {}{speed}", show_layers(&h.disk)));
    }
    if !h.disk_taking.is_empty() {
        parts.push(format!(
            "taking layers {} to run from disk",
            show_layers(&h.disk_taking)
        ));
    }
    if parts.is_empty() {
        "nothing".into()
    } else {
        format!("{}: {}", h.model, parts.join(", "))
    }
}

/// `81.2.3.4:4664` for `/ip4/81.2.3.4/udp/4664/quic-v1`; the address itself
/// when it has no IP.
fn short_addr(addr: &Multiaddr) -> String {
    let mut host = None;
    let mut port = None;
    for p in addr.iter() {
        match p {
            Protocol::Ip4(ip) if host.is_none() => host = Some(ip.to_string()),
            Protocol::Ip6(ip) if host.is_none() => host = Some(format!("[{ip}]")),
            Protocol::Udp(n) | Protocol::Tcp(n) if port.is_none() => port = Some(n),
            _ => {}
        }
    }
    match (host, port) {
        (Some(h), Some(n)) => format!("{h}:{n}"),
        (Some(h), None) => h,
        _ => addr.to_string(),
    }
}

/// What became of asking the router to open the port; `None` while nothing is known.
fn upnp_outcome(reach: &Reachability) -> Option<&'static str> {
    match reach.upnp_failed {
        _ if reach.upnp.is_some() => Some("opened"),
        Some(UpnpFailure::NoRouter) => Some("no_router"),
        Some(UpnpFailure::NotOnInternet) => Some("not_on_internet"),
        Some(UpnpFailure::Refused) => Some("refused"),
        None => None,
    }
}

/// The lines saying how the node is reached, from the network's last report.
fn render_reach(reach: Option<&Reachability>) -> String {
    let Some(reach) = reach else {
        return "Reachable: not known yet\nRelays: none\n".into();
    };
    // An IPv4 address first: most nodes can only dial those.
    let ipv4 = reach
        .confirmed
        .iter()
        .find(|a| matches!(a.iter().next(), Some(Protocol::Ip4(_))));
    let via = reach
        .upnp
        .as_ref()
        .map(|a| format!("UPnP {}", short_addr(a)))
        .or_else(|| ipv4.or(reach.confirmed.first()).map(short_addr));
    let relays: Vec<String> = reach.relays.iter().map(|r| r.to_string()).collect();
    // Nodes with IPv4 alone cannot dial it: they come through its relays.
    let ipv6_only = match reach.reachable_over_ipv6_only() {
        true => " (IPv6 only)",
        false => "",
    };
    let mut out = match reach.public {
        Some(true) => match via {
            Some(via) => format!("Reachable: yes ({via}){ipv6_only}\n"),
            None => format!("Reachable: yes{ipv6_only}\n"),
        },
        Some(false) => {
            let mut why = Vec::new();
            if !relays.is_empty() {
                why.push(format!("waiting behind relay {}", relays.join(", ")));
            }
            if reach.upnp.is_some() {
                why.push("the Windows firewall may be blocking IAMule".to_string());
            }
            match why.is_empty() {
                true => "Reachable: no\n".into(),
                false => format!("Reachable: no ({})\n", why.join("; ")),
            }
        }
        None => "Reachable: not known yet\n".into(),
    };
    out.push_str(&match relays.is_empty() {
        true => "Relays: none\n".to_string(),
        false => format!("Relays: {}\n", relays.join(", ")),
    });
    match &reach.amino {
        Some(a) if a.connected => out.push_str(&format!(
            "Public DHT: joined, {} IAMule nodes found\n",
            a.found
        )),
        Some(_) => out.push_str("Public DHT: not connected\n"),
        None => out.push_str("Public DHT: off\n"),
    }
    out
}

fn render_caches(caches: &CacheStatus) -> String {
    // No cache memory before it was measured.
    let memory = caches.cache_memory.map_or("unlimited".into(), human);
    format!(
        "Caches: {} of {memory} ({} conversations, {} PCs over their share)
",
        human(caches.held),
        caches.conversations,
        caches.over_share,
    )
}

/// The lines of the status saying which model the network serves (`rung` of
/// `ladder`), the piece bytes `offers` give it against what it needs to stay
/// ([`LADDER_MARGIN`]), what the next model up needs to be chosen
/// ([`LADDER_UP_MARGIN`]), and the move `pending`, if any: the rung and how long
/// until.
pub fn render_network(
    ladder: &Ladder,
    rung: usize,
    offers: &[Offer],
    pending: Option<(usize, Duration)>,
) -> String {
    // With the network split, each side decides on its own offers: only those of
    // the side on `rung` are added up here.
    let split = ladder.split(offers);
    let apart = |fast: bool| -> Vec<Offer> {
        let side = offers.iter().copied();
        side.filter(|o| split.fast_keys.contains(&o.key) == fast)
            .collect()
    };
    let (counted, other) = match split.fast {
        Some(fast) => {
            let on_fast = fast == rung;
            let theirs = if on_fast { split.capable } else { split.fast };
            (apart(on_fast), theirs.map(|i| (i, apart(!on_fast).len())))
        }
        None => (offers.to_vec(), None),
    };
    let offers = &counted[..];
    let with = |i: usize, margin: f64| human(ladder.needed(i, margin) as u64);
    // What a rung needs includes its reserve: say so, in real bytes as the user
    // reads RAM, and when only the RAM to coordinate it is lacking.
    let reserve = |i: usize| {
        let rung = &ladder.rungs[i];
        match rung.cache_reserve + rung.coordinator {
            0 => String::new(),
            reserved => format!(
                ", {} of RAM reserved for {RESERVED_CONVERSATIONS} conversations of {RESERVED_TOKENS} tokens and a coordinator of {}",
                human(reserved),
                human(rung.coordinator)
            ),
        }
    };
    let lacking = |i: usize, margin: f64| match ladder.lacks_coordinator(offers, i, margin) {
        true => format!(
            "; no node has the {} of RAM to coordinate it",
            human(ladder.rungs[i].coordinator)
        ),
        false => String::new(),
    };
    let mut out = format!(
        "Network model: {} (offered {} of pieces, needs {} to stay{}){}\n",
        ladder.rungs[rung].id,
        human(ladder.offered(offers, rung)),
        with(rung, LADDER_MARGIN),
        reserve(rung),
        lacking(rung, LADDER_MARGIN),
    );
    if let Some(up) = rung.checked_sub(1) {
        out.push_str(&format!(
            "  up: {} needs {} to be chosen{} (offered {}){}\n",
            ladder.rungs[up].id,
            with(up, LADDER_UP_MARGIN),
            reserve(up),
            human(ladder.offered(offers, up)),
            lacking(up, LADDER_UP_MARGIN),
        ));
    }
    if let Some((other, computers)) = other {
        out.push_str(&format!(
            "  apart: {computers} computer(s) on the {} side decide on their own; not counted above\n",
            ladder.rungs[other].id,
        ));
    }
    if let Some((to, wait)) = pending {
        let way = if to > rung { "down" } else { "up" };
        out.push_str(&format!(
            "  moving {way} to {} in {} if it stays so\n",
            ladder.rungs[to].id,
            human_wait(wait)
        ));
    }
    out
}

/// The most peers the status lists in its ledger: the busiest ones.
const LEDGER_PEERS_SHOWN: usize = 50;

/// The ledgers for the status JSON: that of layer-tokens, with the priority of
/// each peer, and under `pieces` that of the bytes of model pieces.
fn ledger_json(ledger: &Ledger, pieces: &Ledger) -> Value {
    let mut json = accounts_json(ledger, |entry, a| {
        // Its weight here, and likely ours there: what it signed for is what it
        // was given.
        entry["priority_here"] = admission::weight(a.receipted).into();
        entry["priority_there"] = admission::weight(a.confirmed).into();
    });
    json["pieces"] = accounts_json(pieces, |_, _| {});
    json
}

/// The totals of `ledger`, and each peer's account with whatever `more` adds.
fn accounts_json(ledger: &Ledger, more: impl Fn(&mut Value, &Account)) -> Value {
    let total = ledger.total();
    let mut accounts = ledger.accounts();
    accounts.sort_by_key(|(_, a)| std::cmp::Reverse(a.served.saturating_add(a.received)));
    accounts.truncate(LEDGER_PEERS_SHOWN);
    let peers = accounts.iter().map(|(peer, a)| {
        let mut entry = json!({
            "peer": peer.to_string(),
            "served": a.served,
            "confirmed": a.confirmed,
            "received": a.received,
        });
        more(&mut entry, a);
        entry
    });
    json!({
        "served": total.served,
        "confirmed": total.confirmed,
        "received": total.received,
        "peers": peers.collect::<Vec<_>>(),
    })
}

// The local GPU ranges are one more thing to show, not one more thing to decide.
#[allow(clippy::too_many_arguments)]
fn render(
    node: PeerId,
    holdings: Option<&Holdings>,
    caches: Option<&CacheStatus>,
    network: &str,
    peers: &HashMap<PeerId, PeerEntry>,
    reach: Option<&Reachability>,
    links: &HashMap<PeerId, Link>,
    own_gpu: &[Range<u32>],
    own_gpu_trunk: &[Range<u32>],
) -> String {
    let serving_count = peers.values().filter(|e| e.holds_something()).count();
    let mut out = format!("Node {node}\n{}", render_reach(reach));
    out.push_str(&format!(
        "Serving: {}\n",
        describe_with_gpu(holdings, own_gpu, own_gpu_trunk)
    ));
    // Only a node that serves keeps caches.
    if let (Some(_), Some(caches)) = (holdings, caches) {
        out.push_str(&render_caches(caches));
    }
    out.push_str(network);
    out.push_str(&format!(
        "Peers connected: {} ({serving_count} serving a model)\n",
        peers.len(),
    ));
    let mut rows: Vec<_> = peers.iter().collect();
    rows.sort_by_key(|(peer, _)| peer.to_string());
    for (peer, entry) in rows {
        let rtt = entry.rtt.map_or("?".into(), |rtt| {
            format!("{:.1} ms", rtt.as_secs_f64() * 1e3)
        });
        let held = match &entry.holdings {
            Some(holdings) => describe(holdings.as_ref()),
            None => "(has not said what it holds yet)".into(),
        };
        let offer = match &entry.holdings {
            Some(Some(h)) if h.offer > 0 => {
                format!(", offers {} of pieces", human(offer_bytes(h.offer)))
            }
            _ => String::new(),
        };
        let punched = match links.get(peer) {
            Some(Link::Punched) => " (hole-punched)",
            _ => "",
        };
        out.push_str(&format!("  {peer}  rtt {rtt:>9}  {held}{offer}{punched}\n"));
    }
    let mut stuck: Vec<(String, String)> = links
        .iter()
        .filter(|(peer, _)| !peers.contains_key(peer))
        .filter_map(|(peer, link)| match link {
            Link::RelayOnly { error } => Some((
                peer.to_string(),
                match error {
                    Some(e) => format!("hole punching failed: {e}"),
                    None => "hole punching failed".into(),
                },
            )),
            Link::Punched => None,
        })
        .collect();
    if !stuck.is_empty() {
        stuck.sort();
        out.push_str("Seen but not connected:\n");
        for (peer, why) in stuck {
            out.push_str(&format!("  {peer}  {why}\n"));
        }
    }
    out
}

/// What `iamule status` prints: the status file of the node using `file`.
pub fn read_status(file: &Path) -> Result<String> {
    let text = match fs::read_to_string(file) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            bail!("no IAMule node has run here yet (no {})", file.display())
        }
        Err(e) => return Err(e).with_context(|| format!("reading {}", file.display())),
    };
    let (first, rest) = text.split_once('\n').unwrap_or((&text, ""));
    let updated: u64 = first
        .strip_prefix("updated=")
        .and_then(|v| v.parse().ok())
        .with_context(|| format!("{} is not a status file", file.display()))?;
    let age = status_age(updated)?;
    Ok(format!("{rest}(updated {} ago)\n", human_age(age)))
}

/// `45 s`, `3 min`: how long until something, the minutes rounded up.
fn human_wait(wait: Duration) -> String {
    match wait.as_secs() {
        s if s < 120 => format!("{s} s"),
        s => format!("{} min", s.div_ceil(60)),
    }
}

/// A stable u64 key of a peer: the first 8 bytes of the SHA-256 of its id.
pub(crate) fn peer_key(peer: &PeerId) -> u64 {
    let digest = Sha256::digest(peer.to_bytes());
    let mut key = [0; 8];
    key.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(key)
}

/// What one peer offers the network, on the rung it chose: the one it is getting
/// ready, or else that of the model it announces.
fn offer_of(ladder: &Ladder, peer: &PeerId, h: &Holdings) -> Offer {
    let preparing = (h.next.as_ref())
        .map(|next| usize::from(next.rung))
        .filter(|&rung| rung < ladder.rungs.len());
    Offer {
        rung: preparing.or_else(|| ladder.rung_of(&h.model)),
        bytes: offer_bytes(h.offer),
        key: peer_key(peer),
        accepts: h.accepts,
        ram: offer_bytes(h.ram),
    }
}

/// Whether `a` and `b` say the same of what the peer holds and takes: all of it
/// but its offer and the rungs it accepts.
fn same_pieces(a: &Option<Holdings>, b: &Option<Holdings>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            let Holdings {
                model,
                tramos,
                taking,
                layer_micros,
                disk,
                disk_taking,
                disk_micros,
                offer: _,
                ram: _,
                accepts: _,
                would: _,
                vision: _,
                next,
            } = a;
            *model == b.model
                && *tramos == b.tramos
                && *taking == b.taking
                && *layer_micros == b.layer_micros
                && *disk == b.disk
                && *disk_taking == b.disk_taking
                && *disk_micros == b.disk_micros
                && *next == b.next
        }
        _ => false,
    }
}

/// Whether `version` is newer than `ours` and than `seen`, the newest one noted so
/// far. Versions are `x.y.z`; anything else is not newer.
fn newer_version(version: &str, ours: &str, seen: Option<&str>) -> bool {
    let parse = |v: &str| -> Option<Vec<u32>> {
        let parts: Option<Vec<u32>> = v.split('.').map(|n| n.parse().ok()).collect();
        parts.filter(|p| p.len() == 3)
    };
    let Some(new) = parse(version) else {
        return false;
    };
    let ours = parse(ours);
    let seen = seen.and_then(parse);
    ours.is_some_and(|ours| new > ours) && seen.is_none_or(|seen| new > seen)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_status_says_what_the_router_did() {
        let none = Reachability::default();
        assert_eq!(upnp_outcome(&none), None);
        for (failed, said) in [
            (UpnpFailure::NoRouter, "no_router"),
            (UpnpFailure::NotOnInternet, "not_on_internet"),
            (UpnpFailure::Refused, "refused"),
        ] {
            let reach = Reachability {
                upnp_failed: Some(failed),
                ..Reachability::default()
            };
            assert_eq!(upnp_outcome(&reach), Some(said));
        }
        let opened = Reachability {
            upnp: Some("/ip4/81.2.3.4/udp/4664/quic-v1".parse().unwrap()),
            ..Reachability::default()
        };
        assert_eq!(upnp_outcome(&opened), Some("opened"));
    }

    #[test]
    fn a_published_table_writes_the_startup_phase_beside_its_status() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        let mut table = PeerTable::published(file.clone(), PeerId::random(), None);
        table.set_startup(iamule_control::Startup::Ready);
        assert_eq!(
            iamule_control::read_startup(&file),
            Some(iamule_control::Startup::Ready)
        );
    }

    #[test]
    fn only_a_newer_network_is_news() {
        use super::newer_version;
        let ours = iamule_net::NETWORK_VERSION;
        assert!(newer_version("9.0.0", ours, None));
        assert!(!newer_version(ours, ours, None));
        assert!(!newer_version("0.1.0", ours, None));
        assert!(!newer_version("9.0.0", ours, Some("9.1.0")));
        assert!(newer_version("9.2.0", ours, Some("9.1.0")));
        assert!(!newer_version("nonsense", ours, None));
        assert!(!newer_version("9.0.0-rc1", ours, None));
    }

    use super::*;
    use crate::node::tests::hear;

    use iamule_net::{AminoState, OFFER_UNIT};
    use serde_json::json;

    use crate::models::ModelId;

    #[test]
    fn the_status_lists_the_priority_of_each_peer() {
        let ledger = Ledger::default();
        let (gave, took) = (PeerId::random(), PeerId::random());
        ledger.receive(gave, admission::FIRST_STEP);
        ledger.receipted(gave, admission::FIRST_STEP);
        ledger.serve(took, 10 * admission::FIRST_STEP);
        ledger.confirm(took, 10 * admission::FIRST_STEP).unwrap();
        let json = ledger_json(&ledger, &Ledger::default());
        let priority = |peer: PeerId| {
            let peers = json["peers"].as_array().unwrap();
            let entry = peers.iter().find(|p| p["peer"] == peer.to_string());
            let entry = entry.unwrap();
            (
                entry["priority_here"].as_u64(),
                entry["priority_there"].as_u64(),
            )
        };
        assert_eq!(priority(gave), (Some(2), Some(1)));
        assert_eq!(priority(took), (Some(1), Some(3)));
    }

    #[test]
    fn the_status_lists_the_piece_ledger() {
        let pieces = Ledger::default();
        let peer = PeerId::random();
        pieces.serve(peer, 10);
        pieces.confirm(peer, 4).unwrap();
        pieces.receive(peer, 7);
        let json = ledger_json(&Ledger::default(), &pieces);
        let listed = &json["pieces"];
        let figures = |v: &Value| ["served", "confirmed", "received"].map(|k| v[k].as_u64());
        assert_eq!(figures(listed), [Some(10), Some(4), Some(7)]);
        assert_eq!(listed["peers"][0]["peer"], peer.to_string());
        assert_eq!(figures(&listed["peers"][0]), [Some(10), Some(4), Some(7)]);
    }

    /// `n` GB of RAM, in the units an offer counts.
    fn gb(n: u64) -> u32 {
        u32::try_from((n << 30) / OFFER_UNIT).unwrap()
    }

    fn dense(layers: std::ops::Range<u32>) -> Option<Holdings> {
        Some(Holdings {
            model: "m.gguf".into(),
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
    fn the_coordinator_host_is_the_largest_ram() {
        let mut ids = [PeerId::random(), PeerId::random(), PeerId::random()];
        ids.sort();
        let [low, high, me] = ids;
        let say = |table: &mut PeerTable, peer, ram| {
            let holdings = Holdings {
                ram,
                ..dense(0..1).unwrap()
            };
            hear(table, peer, Some(holdings));
        };
        let mut table = PeerTable::new();
        say(&mut table, low, gb(8));
        say(&mut table, high, gb(8));
        // `me` has 4 GB: of the two with 8, the lower id.
        assert_eq!(table.coordinator_host("m.gguf", me, 4 << 30), Some(low));
        // The winner's RAM drops to 2 GB: the other 8 takes over.
        say(&mut table, low, gb(2));
        assert_eq!(table.coordinator_host("m.gguf", me, 4 << 30), Some(high));
        // Another model's peers do not count.
        assert_eq!(table.coordinator_host("other", me, 4 << 30), Some(me));
    }

    #[test]
    fn only_a_node_that_serves_hosts_the_coordinator() {
        let mut ids = [PeerId::random(), PeerId::random(), PeerId::random()];
        ids.sort();
        let [serving, taker, me] = ids;
        let mut table = PeerTable::new();
        let say =
            |table: &mut PeerTable, peer, holdings: Holdings| hear(table, peer, Some(holdings));
        say(
            &mut table,
            serving,
            Holdings {
                ram: gb(4),
                ..dense(0..1).unwrap()
            },
        );
        // The biggest peer only takes its pieces so far: it serves nothing.
        say(
            &mut table,
            taker,
            Holdings {
                model: "m.gguf".into(),
                taking: dense(0..1).unwrap().tramos,
                ram: gb(16),
                ..Default::default()
            },
        );
        assert_eq!(table.coordinator_host("m.gguf", me, 2 << 30), Some(serving));
        // This node, with more RAM than any serving peer, hosts even before it serves.
        assert!(table.hosts_coordinator("m.gguf", me, 8 << 30, false));
        assert!(table.hosts_coordinator("m.gguf", me, 8 << 30, true));
        // The taker's RAM does not count against it: only a serving peer's does.
        assert!(!table.hosts_coordinator("m.gguf", me, 2 << 30, false));
    }

    /// A lone node, or one that has just switched models, sees no one serving: it is
    /// the host and reserves the coordinator on its first choice.
    #[test]
    fn a_node_alone_hosts_the_coordinator_before_it_serves() {
        let table = PeerTable::new();
        let me = PeerId::random();
        assert!(table.hosts_coordinator("m.gguf", me, 8 << 30, false));
    }

    #[test]
    fn a_client_counts_its_own_node_for_the_host() {
        let (own, peer) = (PeerId::random(), PeerId::random());
        let mut table = PeerTable::of_node(own);
        hear(
            &mut table,
            peer,
            Some(Holdings {
                ram: gb(4),
                ..dense(0..1).unwrap()
            }),
        );
        assert_eq!(table.serving_host_where("m.gguf", |_| true), Some(peer));
        table.set_own(Some(Holdings {
            ram: gb(8),
            ..dense(0..1).unwrap()
        }));
        assert_eq!(table.serving_host_where("m.gguf", |_| true), Some(own));
        assert_eq!(table.serving_host_where("other", |_| true), None);
    }

    #[test]
    fn the_coordinator_host_keeps_its_role_against_noise() {
        let say = |table: &mut PeerTable, peer, ram| {
            let holdings = Holdings {
                ram,
                ..dense(0..1).unwrap()
            };
            hear(table, peer, Some(holdings));
        };
        let (a, b) = (PeerId::random(), PeerId::random());
        // `a` (8 GB) sees `b` (8.5 GB), and the other way round, as a node does.
        let mut seen_by_a = PeerTable::new();
        say(&mut seen_by_a, b, gb(17) / 2);
        let mut seen_by_b = PeerTable::new();
        say(&mut seen_by_b, a, gb(8));
        let (ram_a, ram_b) = (8 << 30, 17 << 29);
        let hosts = |was_a, was_b| {
            (
                seen_by_a.hosts_coordinator("m.gguf", a, ram_a, was_a),
                seen_by_b.hosts_coordinator("m.gguf", b, ram_b, was_b),
            )
        };
        // (a) `a` was the host: it keeps the role within a tenth, and `b`, the plain
        // largest, takes it too: never none.
        assert_eq!(hosts(true, false), (true, true));
        // (c) Neither was: only the largest.
        assert_eq!(hosts(false, false), (false, true));
        // (d) Whatever each remembers, the largest hosts.
        for (was_a, was_b) in [(false, false), (false, true), (true, false), (true, true)] {
            assert!(hosts(was_a, was_b).1, "{was_a} {was_b}");
        }
        // (b) `b` at 9 GB, over a tenth more than `a`: `a` stops.
        say(&mut seen_by_a, b, gb(9));
        assert!(!seen_by_a.hosts_coordinator("m.gguf", a, ram_a, true));
        // Another model's peers do not count.
        assert!(seen_by_a.hosts_coordinator("other", a, ram_a, true));
    }

    #[test]
    fn follows_peers_as_they_come_and_go() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let mut table = PeerTable::new();
        table.apply(&NetEvent::PeerConnected(a));
        table.apply(&NetEvent::PeerConnected(b));
        table.apply(&NetEvent::PeerInfo {
            peer: a,
            holdings: dense(0..36),
            addrs: vec!["/ip4/10.0.0.7/tcp/4664".parse().unwrap()],
        });
        table.apply(&NetEvent::Rtt {
            peer: a,
            rtt: Duration::from_millis(12),
        });
        let peers: HashMap<_, _> = table.peers().map(|(p, e)| (*p, e.clone())).collect();
        assert_eq!(peers[&a].holdings, Some(dense(0..36)));
        assert_eq!(peers[&a].rtt, Some(Duration::from_millis(12)));
        assert_eq!(peers[&b], PeerEntry::default());

        table.apply(&NetEvent::PeerDisconnected(a));
        assert_eq!(table.peers().count(), 1);
    }

    #[test]
    fn only_serving_peers_are_shared_and_never_by_loopback_or_a_relay() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let mut table = PeerTable::new();
        let circuit = format!("/ip4/81.2.3.4/udp/4001/quic-v1/p2p/{b}/p2p-circuit/p2p/{a}");
        table.apply(&NetEvent::PeerInfo {
            peer: a,
            holdings: dense(0..36),
            addrs: vec![
                "/ip4/127.0.0.1/tcp/4664".parse().unwrap(),
                "/ip4/10.0.0.7/tcp/4664".parse().unwrap(),
                circuit.parse().unwrap(),
            ],
        });
        table.apply(&NetEvent::PeerInfo {
            peer: b,
            holdings: None,
            addrs: vec!["/ip4/10.0.0.8/tcp/4664".parse().unwrap()],
        });
        assert_eq!(
            dialable(&table.peers),
            vec![format!("/ip4/10.0.0.7/tcp/4664/p2p/{a}")]
        );
    }

    #[test]
    fn a_peer_with_only_a_disk_tramo_is_dialable_and_serving() {
        let a = PeerId::random();
        let mut table = PeerTable::new();
        table.apply(&NetEvent::PeerInfo {
            peer: a,
            holdings: Some(Holdings {
                model: "m.gguf".into(),
                disk: vec![25..47],
                ..Default::default()
            }),
            addrs: vec!["/ip4/10.0.0.7/tcp/4664".parse().unwrap()],
        });
        assert_eq!(
            dialable(&table.peers),
            vec![format!("/ip4/10.0.0.7/tcp/4664/p2p/{a}")]
        );
        assert!(table.peers().all(|(_, e)| e.holds_something()));
    }

    #[test]
    fn peers_that_offer_memory_are_offers_on_the_rung_they_announce() {
        let ladder = Ladder::builtin();
        let mut table = PeerTable::new();
        let mut peers = Vec::new();
        let mut announce = |holdings| {
            let peer = PeerId::random();
            peers.push(peer);
            hear(&mut table, peer, holdings);
        };
        announce(Some(Holdings {
            model: ladder.rungs[1].name.clone(),
            offer: 40,
            accepts: 0b011,
            ..Default::default()
        }));
        announce(Some(Holdings {
            model: "elsewhere".into(),
            offer: 10,
            ..Default::default()
        }));
        // No offer: not counted, even if it holds something.
        announce(dense(0..36));
        announce(None);
        let mut offers = table.offers(ladder);
        offers.sort_by_key(|o| o.bytes);
        assert_eq!(
            offers,
            [
                Offer {
                    rung: None,
                    bytes: 10 * OFFER_UNIT,
                    key: peer_key(&peers[1]),
                    accepts: 0,
                    ram: 0
                },
                Offer {
                    rung: Some(1),
                    bytes: 40 * OFFER_UNIT,
                    key: peer_key(&peers[0]),
                    accepts: 0b011,
                    ram: 0
                },
            ]
        );
        // A node that holds nothing but offers memory does not serve.
        assert_eq!(
            table.peers().filter(|(_, e)| e.holds_something()).count(),
            1
        );
    }

    /// A peer whose offer moves is not one whose holdings changed: it does not become
    /// a rival, as one choosing now would.
    #[test]
    fn a_moving_offer_is_no_change_of_holdings() {
        let peer = PeerId::random();
        let mut table = PeerTable::new();
        let mut announce = |offer| {
            hear(
                &mut table,
                peer,
                Some(Holdings {
                    model: "m.gguf".into(),
                    offer,
                    // Taking a layer: a rival would keep it out of what is settled.
                    taking: vec![Tramo {
                        layers: 12..24,
                        trunk: true,
                        experts: 0..0,
                    }],
                    ..dense(0..12).unwrap()
                }),
            )
        };
        announce(10);
        let after = Instant::now();
        announce(20);
        assert!(table.changed_since("m.gguf", after).is_empty());
        let network = table.network("m.gguf", Instant::now(), Duration::from_secs(10));
        assert!(network.rivals.is_empty());
        assert_eq!(network.served.len(), 1);
        assert_eq!(table.offers(Ladder::builtin()).len(), 1);
    }

    #[test]
    fn every_tramo_is_kept_and_described() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let mixed = Holdings {
            model: "m.gguf".into(),
            tramos: vec![
                Tramo {
                    layers: 0..12,
                    trunk: true,
                    experts: 0..128,
                },
                Tramo {
                    layers: 12..24,
                    trunk: false,
                    experts: 64..128,
                },
            ],
            taking: Vec::new(),
            layer_micros: 0,
            ..Default::default()
        };
        let mut table = PeerTable::new();
        hear(&mut table, a, Some(mixed.clone()));
        let peers: HashMap<_, _> = table.peers().map(|(p, e)| (*p, e.clone())).collect();
        assert_eq!(peers[&a].holdings, Some(Some(mixed.clone())));
        assert_eq!(
            describe(Some(&mixed)),
            "m.gguf: trunk layers 0..12 experts 0..128; helper layers 12..24 experts 64..128"
        );
        assert_eq!(
            describe(dense(0..36).as_ref()),
            "m.gguf: trunk layers 0..36"
        );
        assert_eq!(describe(None), "nothing");
        let loading = Holdings {
            model: "m.gguf".into(),
            taking: dense(0..32).unwrap().tramos,
            ..Default::default()
        };
        assert_eq!(
            describe(Some(&loading)),
            "m.gguf: taking trunk layers 0..32"
        );
        // The disk tramo is shown apart, with or without a trunk.
        let disk_only = Holdings {
            model: "m.gguf".into(),
            disk: vec![25..47],
            disk_micros: 1_800_000,
            disk_taking: vec![47..60],
            ..Default::default()
        };
        assert_eq!(
            describe(Some(&disk_only)),
            "m.gguf: on disk: layers 25..47 (1.8 s per layer), \
             taking layers 47..60 to run from disk"
        );
        let with_trunk = Holdings {
            tramos: vec![Tramo {
                layers: 0..25,
                experts: 0..0,
                trunk: true,
            }],
            disk: vec![25..47],
            ..disk_only
        };
        assert!(describe(Some(&with_trunk)).contains("trunk layers 0..25, on disk: layers 25..47"));
        // The office case: disk tramos on both sides of the trunk, together.
        let both_sides = Holdings {
            tramos: vec![Tramo {
                layers: 23..26,
                experts: 0..0,
                trunk: true,
            }],
            disk: vec![22..23, 26..47],
            disk_taking: vec![],
            ..with_trunk.clone()
        };
        assert_eq!(
            describe(Some(&both_sides)),
            "m.gguf: trunk layers 23..26, on disk: layers 22..23 and 26..47 (1.8 s per layer)"
        );
        // A peer that announced only an empty set holds nothing.
        hear(
            &mut table,
            b,
            Some(Holdings {
                model: "m.gguf".into(),
                tramos: vec![],
                taking: Vec::new(),
                layer_micros: 0,
                ..Default::default()
            }),
        );
        assert!(
            !table
                .peers()
                .find(|(p, _)| **p == b)
                .unwrap()
                .1
                .holds_something()
        );
    }

    #[test]
    fn the_announcement_text_says_which_layers_run_on_the_gpu() {
        let mut h = dense(0..36).unwrap();
        h.layer_micros = 1500;
        assert_eq!(
            describe_with_gpu(Some(&h), &[0..10, 12..16], &[]),
            "m.gguf: trunk layers 0..36 (0..10 and 12..16 on the GPU) (1.5 ms per layer)"
        );
        assert_eq!(
            describe_with_gpu(Some(&h), &[0..10], &[10..16]),
            "m.gguf: trunk layers 0..36 (0..10 on the GPU, 10..16 on the GPU with their experts in RAM) (1.5 ms per layer)"
        );
        assert_eq!(
            describe_with_gpu(Some(&h), &[], &[]),
            "m.gguf: trunk layers 0..36 (1.5 ms per layer)"
        );
    }

    #[test]
    fn the_status_says_which_layers_run_on_the_gpu() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        let mut h = dense(0..36).unwrap();
        h.layer_micros = 1500;
        let mut table = PeerTable::published(file.clone(), PeerId::random(), Some(h.clone()));
        // The local GPU ranges are text: not part of the announced holdings.
        table.set_own_gpu(vec![0..10], vec![10..16]);
        let status = read_status(&file).unwrap();
        assert!(
            status.contains(
                "Serving: m.gguf: trunk layers 0..36 (0..10 on the GPU, 10..16 on the GPU with their experts in RAM) (1.5 ms per layer)\n"
            ),
            "{status}"
        );
        // What the peer heard is unchanged: the GPU is only in this node's text.
        assert_eq!(h.layer_micros, 1500);

        // Without a GPU, the text is what it was; a range going away restores it.
        table.set_own_gpu(vec![], vec![]);
        let status = read_status(&file).unwrap();
        assert!(
            status.contains("Serving: m.gguf: trunk layers 0..36 (1.5 ms per layer)\n"),
            "{status}"
        );
    }

    #[test]
    fn status_file_roundtrips_and_goes_stale() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        assert!(
            read_status(&file)
                .unwrap_err()
                .to_string()
                .contains("has run here yet")
        );

        let (me, peer) = (PeerId::random(), PeerId::random());
        let mut table = PeerTable::published(file.clone(), me, dense(0..36));
        table.apply(&NetEvent::PeerConnected(peer));
        hear(&mut table, peer, None);
        let status = read_status(&file).unwrap();
        assert!(status.contains(&format!("Node {me}")), "{status}");
        assert!(
            status.contains("Serving: m.gguf: trunk layers 0..36\n"),
            "{status}"
        );
        assert!(
            status.contains("Peers connected: 1 (0 serving a model)"),
            "{status}"
        );
        assert!(
            status.contains(&format!("{peer}  rtt         ?  nothing")),
            "{status}"
        );

        // The JSON goes with the same state, without changing the text.
        let json = read_status_json(&status_json_file(&file)).unwrap();
        assert_eq!(json["node"], me.to_string());
        assert_eq!(json["serving"], "m.gguf: trunk layers 0..36");
        let peers = json["peers"].as_array().unwrap();
        assert_eq!(peers.len(), 1);
        assert_eq!(peers[0]["id"], peer.to_string());
        assert_eq!(peers[0]["link"], "direct");
        assert!(peers[0]["rtt"].is_null());

        // A file last written long ago means the node is gone.
        let text = fs::read_to_string(&file).unwrap();
        let (_, rest) = text.split_once('\n').unwrap();
        fs::write(&file, format!("updated=1000\n{rest}")).unwrap();
        let err = read_status(&file).unwrap_err().to_string();
        assert!(err.contains("no IAMule node is running"), "{err}");

        // The JSON expires the same way, even if the node keeps writing the text on time.
        let json_file = status_json_file(&file);
        let mut old = read_status_json(&json_file).unwrap();
        old["updated"] = json!(1000);
        fs::write(&json_file, old.to_string()).unwrap();
        let err = read_status_json(&json_file).unwrap_err().to_string();
        assert!(err.contains("no IAMule node is running"), "{err}");
    }

    #[test]
    fn a_pc_without_internet_is_not_said_to_be_reachable() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        let mut table = PeerTable::published(file.clone(), PeerId::random(), None);
        table.apply(&NetEvent::Reachability(Reachability {
            public: Some(true),
            amino: Some(AminoState {
                connected: true,
                found: 3,
                searches: 2,
            }),
            ..Default::default()
        }));
        table.apply(&NetEvent::Offline(Some(Offline::NoInternet)));
        let read = || {
            let text = fs::read_to_string(&file).unwrap();
            (text, read_status_json(&status_json_file(&file)).unwrap())
        };
        let (text, json) = read();
        assert!(!text.contains("Reachable: yes"), "{text}");
        assert!(text.contains("Public DHT: not connected"), "{text}");
        assert_eq!(json["offline"], "internet");
        assert_eq!(json["reach"], false);
        table.apply(&NetEvent::Offline(None));
        let (text, json) = read();
        assert!(text.contains("Reachable: yes"), "{text}");
        assert!(json["offline"].is_null());
    }

    #[test]
    fn the_status_json_counts_the_dht_searches() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        let mut table = PeerTable::published(file.clone(), PeerId::random(), None);
        table.apply(&NetEvent::Reachability(Reachability {
            amino: Some(AminoState {
                connected: true,
                found: 0,
                searches: 2,
            }),
            ..Default::default()
        }));
        let json = read_status_json(&status_json_file(&file)).unwrap();
        assert_eq!(json["public_dht"]["searches"], 2);
    }

    #[test]
    fn status_json_carries_the_control_token_of_whoever_started_the_node() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        let _table = PeerTable::published(file.clone(), PeerId::random(), None);
        let value = read_status_json(&status_json_file(&file)).unwrap();
        // The field is always there: null for a node started by hand.
        assert_eq!(value.get("control"), Some(&json!(control_token())));
    }

    #[test]
    fn status_json_is_written_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        let mut table = PeerTable::published(file.clone(), PeerId::random(), dense(0..36));
        let json_file = status_json_file(&file);
        let tmp = iamule_control::tmp_path(&json_file);

        let value = read_status_json(&json_file).unwrap();
        assert_eq!(value["serving"], "m.gguf: trunk layers 0..36");
        assert!(
            !tmp.exists(),
            "the temporary file must not remain after writing"
        );

        table.set_own(None);
        let value = read_status_json(&json_file).unwrap();
        assert_eq!(value["serving"], "nothing");
        assert!(
            !tmp.exists(),
            "the temporary file must not remain after rewriting"
        );
        let text = fs::read_to_string(&json_file).unwrap();
        serde_json::from_str::<Value>(&text).unwrap();
    }

    #[test]
    fn status_json_publishes_the_counters_shared_with_the_node() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        let counters = Arc::new(Counters::default());
        let mut table = PeerTable::published(file.clone(), PeerId::random(), dense(0..36));
        table.set_counters(counters.clone());
        counters.turn_for_peer();
        counters.share_bytes(4096);
        counters.turn_whole();
        counters.turn_whole();
        table.heartbeat();
        let value = read_status_json(&status_json_file(&file)).unwrap();
        assert_eq!(value["turns_whole"], 2);
        assert_eq!(value["contribution"]["turns_for_peers"], 1);
        assert_eq!(value["contribution"]["bytes_shared"], 4096);
    }

    #[test]
    fn status_shows_the_caches_of_a_serving_node() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        let status = CacheStatus {
            held: 3 << 30,
            droppable: 3 << 30,
            cache_memory: Some(6 << 30),
            conversations: 4,
            over_share: 1,
            ..Default::default()
        };

        let mut table = PeerTable::published(file.clone(), PeerId::random(), dense(0..36));
        assert!(!fs::read_to_string(&file).unwrap().contains("Caches:"));
        // Kept in memory: the write waits for the heartbeat, off the request path.
        table.set_caches(status);
        assert!(!fs::read_to_string(&file).unwrap().contains("Caches:"));
        table.heartbeat();
        let text = fs::read_to_string(&file).unwrap();
        assert!(
            text.contains(
                "Serving: m.gguf: trunk layers 0..36\n\
                 Caches: 3.00 GB of 6.00 GB (4 conversations, 1 PCs over their share)\n"
            ),
            "{text}"
        );

        // Not measured yet: no number to show.
        table.set_caches(CacheStatus {
            cache_memory: None,
            ..status
        });
        table.heartbeat();
        let text = fs::read_to_string(&file).unwrap();
        assert!(text.contains("Caches: 3.00 GB of unlimited ("), "{text}");

        // A node that serves nothing has no caches to show.
        table.set_own(None);
        assert!(!fs::read_to_string(&file).unwrap().contains("Caches:"));
    }

    #[test]
    fn glued_since_is_when_the_latest_glued_peer_was_heard() {
        use crate::node::tests::{announce, tramo};
        let mut table = PeerTable::new();
        assert_eq!(table.glued_since("m", &(35..40)), None);
        let (a, b) = (PeerId::random(), PeerId::random());
        announce(&mut table, a, "m", vec![tramo(0..19, true, 0..0)]);
        assert_eq!(table.glued_since("m", &(35..40)), None);
        announce(&mut table, b, "m", vec![tramo(19..35, true, 0..0)]);
        let heard = table.peers[&b].heard;
        assert!(heard.is_some());
        assert_eq!(table.glued_since("m", &(35..40)), heard);
        assert_eq!(table.glued_since("other", &(35..40)), None);
    }

    /// What a node announces that serves layers 0..36 of `model` and gets layers
    /// 0..12 and 12..24 on disk of the model on rung `rung` ready.
    fn preparing(model: &str, rung: usize) -> Holdings {
        use crate::node::tests::tramo;
        Holdings {
            model: model.into(),
            offer: 100,
            next: Some(iamule_net::Next {
                rung: u8::try_from(rung).unwrap(),
                tramos: vec![tramo(0..12, true, 0..0)],
                disk: vec![12..24],
                ready: false,
            }),
            ..dense(0..36).unwrap()
        }
    }

    #[test]
    fn the_vote_is_the_rung_served_and_the_offer_the_one_chosen() {
        let ladder = Ladder::builtin();
        let served = ladder.rungs.len() - 1;
        let mut table = PeerTable::new();
        hear(
            &mut table,
            PeerId::random(),
            Some(preparing(&ladder.rungs[served].name, 0)),
        );
        assert_eq!(table.votes(ladder)[0].rung, Some(served));
        assert_eq!(table.offers(ladder)[0].rung, Some(0));
    }

    #[test]
    fn prepared_pieces_count_as_being_taken() {
        let mut table = PeerTable::new();
        let peer = PeerId::random();
        hear(&mut table, peer, Some(preparing("old", 0)));
        let window = Duration::from_secs(10);
        let later = Instant::now() + window * 2;
        let network = table.network_of("new", Some(0), later, window);
        assert!(network.served.is_empty() && network.rivals.is_empty());
        assert_eq!(network.taking[0].model, "new");
        assert_eq!(network.taking[0].tramos[0].layers, 0..12);
        assert_eq!(network.taking[0].disk, vec![12..24]);
        // Of another rung it says nothing.
        assert!((table.network_of("other", Some(1), later, window).taking).is_empty());
        // Just chosen, it is a rival's.
        let mut again = preparing("old", 0);
        again.next.as_mut().unwrap().ready = true;
        hear(&mut table, peer, Some(again));
        let network = table.network_of("new", Some(0), Instant::now(), window);
        assert_eq!(network.rivals[0].1.tramos[0].layers, 0..12);
        assert_eq!(network.rivals[0].1.disk_taking, vec![12..24]);
    }

    #[test]
    fn a_prepared_model_gets_no_questions() {
        let mut table = PeerTable::new();
        hear(&mut table, PeerId::random(), Some(preparing("old", 0)));
        let network = table.network("new", Instant::now(), Duration::ZERO);
        assert!(network.served.is_empty() && network.taking.is_empty());
        assert_eq!(table.serving_host_where("new", |_| true), None);
        assert!(
            table
                .changed_since("new", Instant::now() - Duration::from_secs(1))
                .is_empty()
        );
    }

    #[test]
    fn the_status_shows_what_is_served_and_what_is_prepared() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        let mut table = PeerTable::published(file.clone(), PeerId::random(), dense(0..36));
        let preparing = Preparing {
            serving: "m.gguf".into(),
            model: "next.gguf".into(),
            id: Some("qwen3-4b".into()),
            done_bytes: 1,
            total_bytes: 4,
            ready: false,
        };
        table.set_preparing(Some(preparing.clone()));
        table.heartbeat();
        let json = read_status_json(&status_json_file(&file)).unwrap();
        assert_eq!(json["preparing"], serde_json::to_value(&preparing).unwrap());
        assert!(
            json["serving"].as_str().unwrap().contains("m.gguf"),
            "{json}"
        );
        table.set_preparing(None);
        table.heartbeat();
        let json = read_status_json(&status_json_file(&file)).unwrap();
        assert!(json["preparing"].is_null(), "{json}");
    }

    #[test]
    fn a_node_that_cannot_run_disk_is_said_so() {
        let h = Holdings {
            model: "m".into(),
            disk_micros: iamule_net::NO_DISK_MICROS,
            ..Default::default()
        };
        assert!(describe(Some(&h)).contains("cannot run disk layers"));
        assert!(
            !describe(Some(&Holdings {
                disk_micros: 1_800_000,
                ..h
            }))
            .contains("cannot run disk layers")
        );
    }

    #[test]
    fn glued_since_ignores_a_node_that_cannot_run_disk() {
        use crate::node::tests::{announce, tramo};
        let mut table = PeerTable::new();
        let (a, b) = (PeerId::random(), PeerId::random());
        announce(&mut table, a, "m", vec![tramo(19..35, true, 0..0)]);
        let heard = table.peers[&a].heard;
        assert!(heard.is_some());
        let broken = Holdings {
            model: "m".into(),
            tramos: vec![tramo(19..35, true, 0..0)],
            disk_micros: iamule_net::NO_DISK_MICROS,
            ..Default::default()
        };
        hear(&mut table, b, Some(broken));
        assert_eq!(table.glued_since("m", &(35..40)), heard);
    }

    #[test]
    fn the_network_model_is_shown_with_its_memory_and_the_move_pending() {
        const GB: u64 = 1 << 30;
        let rung = |id, need| crate::ladder::Rung {
            id,
            name: format!("{id:?}"),
            need,
            cache_reserve: 0,
            coordinator: 0,
        };
        let ladder = Ladder {
            rungs: vec![
                rung(ModelId::Glm47Flash, 18 * GB),
                rung(ModelId::Qwen3_14b, 9 * GB),
                rung(ModelId::Qwen3_4b, 5 * GB / 2),
            ],
        };
        let offers = [
            Offer {
                rung: Some(1),
                bytes: 12 * GB,
                key: 0,
                accepts: 0,
                ram: u64::MAX,
            },
            // Not an acceptor of the 14B: its offer does not count for it.
            Offer {
                rung: Some(2),
                bytes: 2 * GB,
                key: 0,
                accepts: 0b100,
                ram: u64::MAX,
            },
        ];
        assert_eq!(
            render_network(&ladder, 1, &offers, None),
            "Network model: qwen3-14b (offered 12.00 GB of pieces, needs 10.35 GB to stay)\n  \
             up: glm-4.7-flash needs 23.40 GB to be chosen (offered 0.0 MB)\n"
        );
        let down = render_network(&ladder, 1, &offers, Some((2, Duration::from_secs(170))));
        assert!(
            down.ends_with("\n  moving down to qwen3-4b in 3 min if it stays so\n"),
            "{down}"
        );
        let up = render_network(&ladder, 1, &offers, Some((0, Duration::from_secs(45))));
        assert!(
            up.ends_with("\n  moving up to glm-4.7-flash in 45 s if it stays so\n"),
            "{up}"
        );
    }

    #[test]
    fn the_network_model_adds_up_only_the_offers_of_the_side_that_decides() {
        const GB: u64 = 1 << 30;
        let ladder = Ladder::builtin();
        let rung = |id| ladder.rungs.iter().position(|r| r.id == id).unwrap();
        let (nine, four) = (rung(ModelId::Qwen35_9b), rung(ModelId::Qwen3_4b));
        // One computer holds the 9B alone, so the other two serve the 4B apart.
        let offer = |key, bytes, accepts| Offer {
            rung: Some(nine),
            bytes,
            key,
            accepts,
            ram: u64::MAX,
        };
        let all = 0xff;
        let offers = [
            offer(1, 13 * GB / 10, all),
            offer(2, 72 * GB / 10, all),
            offer(3, 55 * GB / 10, 1 << four),
        ];
        assert_eq!(ladder.split(&offers).fast_keys.len(), 2);
        let small = render_network(ladder, four, &offers, None);
        assert!(small.contains("(offered 6.80 GB of pieces"), "{small}");
        assert!(
            small.contains("apart: 1 computer(s) on the qwen3.5-9b side"),
            "{small}"
        );
        let big = render_network(ladder, nine, &offers, None);
        assert!(big.contains("(offered 7.20 GB of pieces"), "{big}");
        assert!(
            big.contains("apart: 2 computer(s) on the qwen3-4b side"),
            "{big}"
        );
    }

    #[test]
    fn the_network_model_shows_its_reserve_and_the_ram_it_lacks() {
        const GB: u64 = 1 << 30;
        let rung = |id, need, cache_reserve, coordinator| crate::ladder::Rung {
            id,
            name: format!("{id:?}"),
            need,
            cache_reserve,
            coordinator,
        };
        let ladder = Ladder {
            rungs: vec![
                rung(ModelId::Qwen3_14b, 9 * GB, 2 * GB, 3 * GB),
                rung(ModelId::Qwen3_4b, 2 * GB, 0, 0),
            ],
        };
        let offer = |ram| Offer {
            rung: Some(1),
            bytes: 40 * GB,
            key: 0,
            accepts: 0b11,
            ram,
        };
        // The pieces are plenty, but no node has the RAM to coordinate the 14B.
        let lacking = render_network(&ladder, 1, &[offer(GB)], None);
        assert!(
            lacking.contains("needs 13.78 GB to be chosen, 5.00 GB of RAM reserved for 2 conversations of 8192 tokens and a coordinator of 3.00 GB"),
            "{lacking}"
        );
        assert!(
            lacking.contains("no node has the 3.00 GB of RAM to coordinate it"),
            "{lacking}"
        );
        // One that has it: only the reserve is shown.
        let able = render_network(&ladder, 1, &[offer(4 * GB)], None);
        assert!(!able.contains("no node has"), "{able}");
        assert!(able.contains("of RAM reserved for"), "{able}");
        // A rung that reserves nothing says nothing of it.
        let small = Ladder {
            rungs: vec![ladder.rungs[1].clone()],
        };
        assert!(!render_network(&small, 0, &[offer(GB)], None).contains("reserved"));
    }

    #[test]
    fn status_shows_the_network_model_and_what_each_peer_offers() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        let ladder = Ladder::builtin();
        let middle = ladder.rungs[1].clone();
        // A node without a ladder (`join`) works the network's model out from its peers.
        let mut table = PeerTable::published(file.clone(), PeerId::random(), None);
        let peer = PeerId::random();
        table.apply(&NetEvent::PeerConnected(peer));
        hear(
            &mut table,
            peer,
            Some(Holdings {
                model: middle.name.clone(),
                offer: 64,
                ..dense(0..20).unwrap()
            }),
        );
        let text = fs::read_to_string(&file).unwrap();
        assert!(
            text.contains(&format!(
                "Network model: {} (offered 6.25 GB of pieces, needs ",
                middle.id
            )),
            "{text}"
        );
        assert!(
            text.contains("trunk layers 0..20, offers 6.25 GB of pieces\n"),
            "{text}"
        );

        // A node with a ladder says what its own choice says, at the next heartbeat.
        let lines = render_network(ladder, 1, &[], Some((2, Duration::from_secs(180))));
        table.set_network(lines.clone());
        table.heartbeat();
        let text = fs::read_to_string(&file).unwrap();
        assert!(text.contains(&lines), "{text}");
        assert!(
            text.contains(&format!(
                "  moving down to {} in 3 min if it stays so\n",
                ladder.rungs[2].id
            )),
            "{text}"
        );
    }

    #[test]
    fn network_keeps_the_disk_tramo() {
        let [a, b] = [(); 2].map(|_| PeerId::random());
        let mut table = PeerTable::new();
        let info = |table: &mut PeerTable, peer, holdings| hear(table, peer, Some(holdings));
        let disk = |disk: Option<std::ops::Range<u32>>,
                    disk_taking: Option<std::ops::Range<u32>>| Holdings {
            disk: disk.into_iter().collect(),
            disk_taking: disk_taking.into_iter().collect(),
            disk_micros: 1_800_000,
            ..dense(0..18).unwrap()
        };
        // Heard for the first time: settled, disk and all.
        info(&mut table, a, disk(Some(25..47), None));
        info(&mut table, b, disk(None, None));
        let window = Duration::from_secs(10);
        let network = table.network("m.gguf", Instant::now(), window);
        assert!(network.rivals.is_empty());
        assert!(network.served.contains(&disk(Some(25..47), None)));
        // `b` then takes a disk tramo: it is a rival's, and not served yet.
        info(&mut table, b, disk(None, Some(47..60)));
        let network = table.network("m.gguf", Instant::now(), window);
        let rival = Holdings {
            model: "m.gguf".into(),
            disk_taking: vec![47..60],
            ..Default::default()
        };
        assert_eq!(network.rivals, vec![(b, rival)]);
        assert!(network.served.contains(&disk(Some(25..47), None)));
        assert!(network.served.contains(&disk(None, None)));
    }

    /// The disk view keeps one entry per peer, serving and taking together: a peer
    /// that serves a disk tramo and takes a trunk in RAM is one entry with both.
    #[test]
    fn the_disk_view_joins_what_each_peer_serves_and_takes() {
        let peer = PeerId::random();
        let mut table = PeerTable::new();
        let both = Holdings {
            model: "m.gguf".into(),
            disk: vec![20..25],
            taking: dense(0..10).unwrap().tramos,
            ..Default::default()
        };
        hear(&mut table, peer, Some(both.clone()));
        let network = table.network("m.gguf", Instant::now(), Duration::from_secs(10));
        assert_eq!(network.disk, [both.with_taking()]);
        assert_eq!(network.served.len(), 1);
        assert!(network.served[0].tramos.is_empty());
        assert_eq!(network.taking.len(), 1);
    }

    #[test]
    fn peers_whose_holdings_just_changed_are_rivals() {
        let [a, b, other, empty] = [(); 4].map(|_| PeerId::random());
        let mut table = PeerTable::new();
        let info = |table: &mut PeerTable, peer, holdings| hear(table, peer, holdings);
        info(&mut table, a, dense(0..18));
        info(&mut table, b, dense(18..36));
        let mut elsewhere = dense(0..36).unwrap();
        elsewhere.model = "other.gguf".into();
        info(&mut table, other, Some(elsewhere));
        info(&mut table, empty, None);
        table.apply(&NetEvent::PeerConnected(PeerId::random()));
        let window = Duration::from_secs(10);

        // What peers held when this node first heard of them was chosen before it
        // chose anything: settled, however recent the news.
        let network = table.network("m.gguf", Instant::now(), window);
        assert!(network.rivals.is_empty() && network.taking.is_empty());
        let mut got = network.served.clone();
        got.sort_by_key(|h| h.tramos[0].layers.start);
        assert_eq!(got, vec![dense(0..18).unwrap(), dense(18..36).unwrap()]);
        assert!(table.peers[&a].heard.is_some() && table.peers[&a].changed.is_none());

        // `b` then announces something else and is a rival for a while, while
        // repeating the same holdings changes nothing. What it says it is taking
        // is not served.
        let a_changed = table.peers[&a].changed;
        info(&mut table, a, dense(0..18));
        assert_eq!(table.peers[&a].changed, a_changed);
        let mut taking = dense(18..30).unwrap();
        taking.taking = dense(30..36).unwrap().tramos;
        info(&mut table, b, Some(taking));
        // What `b` serves counts at once (it is loaded: it chose first); only
        // what it is taking is a rival's.
        let mut network = table.network("m.gguf", Instant::now(), window);
        network.served.sort_by_key(|h| h.tramos[0].layers.start);
        assert_eq!(
            network.served,
            vec![dense(0..18).unwrap(), dense(18..30).unwrap()]
        );
        assert!(network.taking.is_empty());
        assert_eq!(network.rivals, vec![(b, dense(30..36).unwrap())]);
        // A peer that just changed what it serves, and takes nothing, is no rival.
        info(&mut table, a, dense(0..16));
        let network = table.network("m.gguf", Instant::now(), window);
        assert!(network.served.contains(&dense(0..16).unwrap()));
        assert_eq!(network.rivals.len(), 1);
        info(&mut table, a, dense(0..18));
        // Later on `b` is no rival: what it takes is still not served.
        let later = Instant::now() + Duration::from_secs(11);
        let network = table.network("m.gguf", later, window);
        assert_eq!(network.served.len(), 2);
        assert!(network.served.iter().all(|h| h.taking.is_empty()));
        assert_eq!(network.taking, vec![dense(30..36).unwrap()]);
        assert!(network.rivals.is_empty());
        // The disk tramos count what is taken too.
        assert_eq!(network.disk.len(), 2);
        // Whoever was heard of after a moment, changed or new.
        let before = Instant::now().checked_sub(Duration::from_secs(60)).unwrap();
        let mut since: Vec<PeerId> = table
            .changed_since("m.gguf", before)
            .into_iter()
            .map(|(peer, _)| peer)
            .collect();
        since.sort();
        let mut both = vec![a, b];
        both.sort();
        assert_eq!(since, both);
        assert!(table.changed_since("m.gguf", Instant::now()).is_empty());
    }

    fn rendered(
        reach: Reachability,
        connected: &[(PeerId, Option<Link>)],
        absent: &[(PeerId, Link)],
    ) -> String {
        let mut table = PeerTable::new();
        table.apply(&NetEvent::Reachability(reach));
        for (peer, link) in connected {
            table.apply(&NetEvent::PeerConnected(*peer));
            if let Some(link) = link {
                table.apply(&NetEvent::Link {
                    peer: *peer,
                    link: link.clone(),
                });
            }
        }
        for (peer, link) in absent {
            table.apply(&NetEvent::Link {
                peer: *peer,
                link: link.clone(),
            });
        }
        render(
            PeerId::random(),
            None,
            None,
            "",
            &table.peers,
            table.reach.as_ref(),
            &table.links,
            &[],
            &[],
        )
    }

    #[test]
    fn status_json_says_the_port_and_the_nodes_seen_but_not_connected() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.status");
        let mut table = PeerTable::published(file.clone(), PeerId::random(), None);
        let relay = format!(
            "/ip4/81.2.3.4/tcp/4001/p2p/{}/p2p-circuit",
            PeerId::random()
        );
        table.apply(&NetEvent::Listening(relay.parse().unwrap()));
        table.apply(&NetEvent::Listening(
            "/ip4/127.0.0.1/tcp/5555".parse().unwrap(),
        ));
        table.apply(&NetEvent::Listening(
            "/ip4/192.168.1.5/tcp/4670".parse().unwrap(),
        ));
        let link = Link::RelayOnly { error: None };
        table.apply(&NetEvent::Link {
            peer: PeerId::random(),
            link,
        });
        let json = read_status_json(&status_json_file(&file)).unwrap();
        assert_eq!(json["port"], 4670, "not the relay's, nor loopback's");
        assert_eq!(json["unreached"], 1);
    }

    #[test]
    fn status_says_how_the_node_is_reached() {
        let relay = PeerId::random();
        let upnp: Multiaddr = "/ip4/81.2.3.4/udp/4664/quic-v1".parse().unwrap();
        let out = rendered(
            Reachability {
                upnp_failed: None,
                upnp: Some(upnp.clone()),
                public: Some(true),
                confirmed: vec![upnp.clone()],
                relays: vec![],
                amino: Some(AminoState {
                    connected: true,
                    found: 3,
                    searches: 1,
                }),
            },
            &[],
            &[],
        );
        assert!(out.contains("Reachable: yes (UPnP 81.2.3.4"), "{out}");
        assert!(
            out.contains("Public DHT: joined, 3 IAMule nodes found"),
            "{out}"
        );

        let out = rendered(
            Reachability {
                public: Some(false),
                relays: vec![relay],
                ..Default::default()
            },
            &[],
            &[],
        );
        assert!(
            out.contains(&format!("Reachable: no (waiting behind relay {relay})")),
            "{out}"
        );
        assert!(!out.contains("firewall"), "{out}");

        let out = rendered(
            Reachability {
                upnp: Some(upnp),
                public: Some(false),
                ..Default::default()
            },
            &[],
            &[],
        );
        assert!(
            out.contains("the Windows firewall may be blocking IAMule"),
            "{out}"
        );

        let (punched, stuck) = (PeerId::random(), PeerId::random());
        let out = rendered(
            Reachability::default(),
            &[(punched, Some(Link::Punched))],
            &[(
                stuck,
                Link::RelayOnly {
                    error: Some("timeout".into()),
                },
            )],
        );
        let row = out
            .lines()
            .find(|l| l.contains(&punched.to_string()))
            .unwrap();
        assert!(row.ends_with("(hole-punched)"), "{out}");
        assert!(
            out.contains(&format!(
                "Seen but not connected:
  {stuck}  hole punching failed: timeout"
            )),
            "{out}"
        );
    }

    #[test]
    fn status_says_when_the_node_is_reachable_over_ipv6_only() {
        let v6: Multiaddr = "/ip6/2001:db8::1/udp/4664/quic-v1".parse().unwrap();
        let relay = PeerId::random();
        let out = rendered(
            Reachability {
                public: Some(true),
                confirmed: vec![v6.clone()],
                relays: vec![relay],
                ..Default::default()
            },
            &[],
            &[],
        );
        assert!(
            out.contains("Reachable: yes ([2001:db8::1]:4664) (IPv6 only)"),
            "{out}"
        );
        assert!(out.contains(&format!("Relays: {relay}")), "{out}");

        // With an IPv4 address too, that one is shown, and nothing is said.
        let v4: Multiaddr = "/ip4/81.2.3.4/udp/4664/quic-v1".parse().unwrap();
        let out = rendered(
            Reachability {
                public: Some(true),
                confirmed: vec![v6, v4],
                ..Default::default()
            },
            &[],
            &[],
        );
        assert!(out.contains("Reachable: yes (81.2.3.4:4664)\n"), "{out}");
    }

    #[test]
    fn what_is_known_of_links_does_not_outlive_or_outnumber_peers() {
        let relay_only = |peer| NetEvent::Link {
            peer,
            link: Link::RelayOnly {
                error: Some("x".repeat(10_000)),
            },
        };
        let mut table = PeerTable::new();
        let peer = PeerId::random();
        table.apply(&NetEvent::PeerConnected(peer));
        table.apply(&relay_only(peer));
        let Some(Link::RelayOnly { error: Some(error) }) = table.links.get(&peer) else {
            panic!("not noted");
        };
        assert!(error.len() <= 200, "{}", error.len());
        table.apply(&NetEvent::PeerDisconnected(peer));
        assert!(table.links.is_empty());
        for _ in 0..2000 {
            table.apply(&relay_only(PeerId::random()));
        }
        assert_eq!(table.links.len(), 1024);
        // A connected peer still gets its entry.
        table.apply(&NetEvent::PeerConnected(peer));
        table.apply(&relay_only(peer));
        assert!(table.no_direct(&peer));
    }

    #[test]
    fn a_failed_punch_is_forgotten_once_the_peer_connects() {
        let peer = PeerId::random();
        let mut table = PeerTable::new();
        table.apply(&NetEvent::Link {
            peer,
            link: Link::RelayOnly { error: None },
        });
        table.apply(&NetEvent::PeerConnected(peer));
        assert!(table.links.is_empty());
        // A punch that worked is kept: the row says so.
        table.apply(&NetEvent::Link {
            peer,
            link: Link::Punched,
        });
        table.apply(&NetEvent::PeerConnected(peer));
        assert_eq!(table.links.get(&peer), Some(&Link::Punched));
    }
}
