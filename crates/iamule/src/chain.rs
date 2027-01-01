//! Which nodes run a model for a client: a chain of trunks that covers every
//! layer, on a network that holds every expert of every layer.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use iamule_model::{ModelConfig, PieceId};
use iamule_net::{Holdings, PeerId, Scope, Tramo};
use tokio::time::Instant;

use crate::choose::{apart, overlap, span};
use crate::ladder::{Rung, offer_bytes};
use crate::manifest::Manifest;
use crate::models::ModelId;
use crate::node::lock;
use crate::peers::{PeerEntry, PeerTable, show_runs};
use crate::preference::Tier;

/// How long a client waits for the network to cover the model before failing,
/// unless what the nodes announce of it keeps changing.
pub const COVERAGE_WAIT: Duration = Duration::from_secs(120);
/// How long a client waits at most while the nodes announce more and more of the
/// model: the network is switching to it (red estable 5.2).
pub const SWITCH_WAIT: Duration = Duration::from_secs(15 * 60);
/// A client still waiting after this long says what it is waiting for.
const NOTICE_AFTER: Duration = Duration::from_secs(8);
/// And again this often, for as long as it waits.
pub(crate) const NOTICE_EVERY: Duration = Duration::from_secs(15);
pub(crate) const POLL: Duration = Duration::from_millis(100);

/// The nodes that run the layers, in order, each with the tramo it runs. A tramo of
/// no trunk is a detached visit: disk layers away from the node's trunk, which the
/// chain may visit for its trunk too.
pub type Chain = Vec<(PeerId, Tramo)>;

/// A node left out of a chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LeftOut {
    /// It runs nothing of the chain: no trunk, no disk layer (the experts it holds
    /// still count).
    Node(PeerId),
    /// It is visited once at most: it lends no detached stop.
    Detached(PeerId),
}

/// Nodes that failed as coordinators and are left out of questions and chains
/// for a while. The asker and the reserve that answers when no node can share
/// it: a node that just fell must not be picked to run the layers either.
#[derive(Clone, Debug, Default)]
pub struct Cooling(Arc<Mutex<HashMap<PeerId, Instant>>>);

impl Cooling {
    /// How long a node that failed is left out.
    const FOR: Duration = Duration::from_secs(60);

    fn cold(at: &Instant) -> bool {
        at.elapsed() < Self::FOR
    }

    /// Leave `peer` out for a while (and forget those already back).
    pub fn cool(&self, peer: PeerId) {
        let mut left_out = lock(&self.0);
        left_out.retain(|_, at| Self::cold(at));
        left_out.insert(peer, Instant::now());
    }

    /// Whether `peer` is still left out.
    pub fn contains(&self, peer: &PeerId) -> bool {
        lock(&self.0).get(peer).is_some_and(Self::cold)
    }

    /// The nodes still left out, the last one cooled first.
    fn latest_first(&self) -> Vec<PeerId> {
        let left_out = lock(&self.0);
        let mut cold: Vec<_> = (left_out.iter().filter(|(_, at)| Self::cold(at))).collect();
        cold.sort_by_key(|(_, at)| std::cmp::Reverse(**at));
        cold.into_iter().map(|(peer, _)| *peer).collect()
    }

    /// The nodes left out of a chain, as [`ChainFinder::wait_without`] takes them.
    pub fn without(&self) -> HashSet<LeftOut> {
        let left_out = lock(&self.0);
        let cold = left_out.iter().filter(|(_, at)| Self::cold(at));
        cold.map(|(peer, _)| LeftOut::Node(*peer)).collect()
    }
}

/// What the reachable nodes lack of a model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Missing {
    /// Layers no node holds the trunk of.
    pub layers: Vec<u32>,
    /// `(layer, expert)` no node holds.
    pub experts: Vec<(u32, u32)>,
}

/// A request failed because the reachable nodes do not cover its model: what
/// to tell the user. The network may have moved to another model.
#[derive(Debug)]
pub struct Uncovered(pub String);

impl fmt::Display for Uncovered {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Uncovered {}

/// What the user of this PC is told to do about nodes that do not cover the
/// model, after the facts. It means nothing to a remote client, which gets the
/// facts alone ([`Uncovered::facts`]).
pub const NO_CHAIN_ADVICE: &str = " Start `iamule` on more machines of this network, or list one in peers.txt. To reach nodes over the internet, the node on this PC has to be running too: start `iamule` (or `iamule join`) in another window and leave it open";

impl Uncovered {
    /// The `Uncovered` that `e`, or what caused it, is, if any.
    pub fn cause_of(e: &anyhow::Error) -> Option<&Uncovered> {
        e.chain()
            .find_map(|cause| cause.downcast_ref::<Uncovered>())
    }

    /// Whether `e`, or what caused it, is that the nodes do not cover the model.
    pub fn is_cause_of(e: &anyhow::Error) -> bool {
        Self::cause_of(e).is_some()
    }

    /// What is wrong, without what the user of this PC could do about it.
    pub fn facts(&self) -> &str {
        self.0.strip_suffix(NO_CHAIN_ADVICE).unwrap_or(&self.0)
    }
}

/// A notice for [`ChainFinder::wait`] that passes on only the first time it is
/// called, whatever it says after: for what is to be said once while waiting.
pub(crate) fn first_only(mut f: impl FnMut(&Missing)) -> impl FnMut(&Missing, bool) {
    let mut told = false;
    move |missing, _| {
        if !std::mem::replace(&mut told, true) {
            f(missing);
        }
    }
}

/// A node that serves the model, as [`ChainFinder::coordinators`] ranks it.
struct Holder {
    peer: PeerId,
    /// Its time per layer.
    layer: Duration,
    /// Its latency.
    rtt: Duration,
    /// Whether it holds the model whole.
    whole: bool,
    /// The memory it offers.
    offer: u32,
    /// Whether it can coordinate.
    able: bool,
}

/// Why [`ChainFinder::wait_without`] found no chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NoChain {
    /// The reachable nodes lack this.
    Missing(Missing),
    /// Only through the nodes left out: they are there, and waiting would
    /// bring no other.
    OnlyThroughThem,
}

/// `[3, 4, 4, 5, 9]` → `3..6, 9..10`. The numbers come in ascending order.
pub(crate) fn runs(sorted: impl IntoIterator<Item = u32>) -> Vec<Range<u32>> {
    let mut out: Vec<Range<u32>> = Vec::new();
    for n in sorted {
        match out.last_mut() {
            Some(last) if last.end > n => {}
            Some(last) if last.end == n => last.end = n + 1,
            _ => out.push(n..n + 1),
        }
    }
    out
}

impl fmt::Display for Missing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut parts = Vec::new();
        if !self.layers.is_empty() {
            parts.push(format!(
                "no node runs layers {}",
                show_runs(&runs(self.layers.iter().copied()), ", ")
            ));
        }
        // Layers that lack the same experts are said together.
        let mut by_experts: Vec<(Vec<Range<u32>>, Vec<u32>)> = Vec::new();
        for layer in runs(self.experts.iter().map(|(layer, _)| *layer))
            .into_iter()
            .flatten()
        {
            let lacking = runs(
                self.experts
                    .iter()
                    .filter(|(l, _)| *l == layer)
                    .map(|(_, e)| *e),
            );
            match by_experts.iter_mut().find(|(e, _)| *e == lacking) {
                Some((_, layers)) => layers.push(layer),
                None => by_experts.push((lacking, vec![layer])),
            }
        }
        for (experts, layers) in by_experts {
            parts.push(format!(
                "no node holds experts {} of layers {}",
                show_runs(&experts, ", "),
                show_runs(&runs(layers), ", ")
            ));
        }
        write!(f, "{}", parts.join("; "))
    }
}

/// What a trip to a node costs besides its latency: packing, sending and unpacking
/// the hidden states (measured on a LAN: 30 to 70 ms per call at 5 ms of latency).
const HOP_OVERHEAD: Duration = Duration::from_millis(20);
/// Latency assumed for a node whose latency has not been measured yet.
pub(crate) const UNKNOWN_RTT: Duration = Duration::from_millis(20);
/// Time per layer assumed for a node that has not said its own: a modest CPU.
const UNKNOWN_LAYER: Duration = Duration::from_millis(5);
/// Time per layer assumed for a disk layer whose node has not measured it yet: high,
/// so a layer goes through disk only where there is no other way.
const UNKNOWN_DISK_LAYER: Duration = Duration::from_secs(2);

/// Picks the nodes that run `0..layers` of `model` fastest between them. A node costs
/// its time per layer (as it announces it) for each layer it runs, plus one trip:
/// its latency and a fixed overhead. So a GPU is preferred to a CPU for the layers
/// both hold, and a far or slow node is used only for what nobody else has. Where
/// nodes hold the same layers, each runs its share: the tramo of each hop is what it
/// is asked to run. Every expert of every layer must be held by some node too (a
/// trunk asks helpers for the ones it lacks); `experts` is 0 for a dense model,
/// and the first `dense_layers` have none (GLM's first block).
/// The nodes of `without` run no trunk of the chain, but the experts they hold
/// still count: serving experts to another trunk takes no cache ([`LeftOut`]).
///
/// A layer nobody holds in memory may go through a node's disk tramo, at its
/// announced time per disk layer (or [`UNKNOWN_DISK_LAYER`]). A chain visits a node
/// once, so a node with a trunk lends only the disk layers right before and right
/// after its trunk, and the three are one stop; a node with no trunk lends one run
/// of them.
///
/// Only when that leaves layers missing (red estable 5.4, b: someone took RAM right
/// where a disk tramo was glued to its trunk), a node with a trunk lends each disk
/// tramo glued to it whole, across layers others hold in memory.
///
/// Only when that still leaves layers missing, a node with a trunk lends its disk
/// layers away from it too, as a stop of their own: the chain visits that node twice
/// (a node glued to the gap may lack the memory to run it, and another took it
/// detached). The client calls each visit as a session of its own.
pub fn choose_chain<'a>(
    peers: impl Iterator<Item = (&'a PeerId, &'a PeerEntry)>,
    without: &HashSet<LeftOut>,
    model: &str,
    layers: u32,
    experts: u32,
    dense_layers: u32,
) -> Result<Chain, Missing> {
    let peers: Vec<_> = peers.collect();
    let pick = |lending| {
        pick_chain(
            &peers,
            without,
            model,
            layers,
            experts,
            dense_layers,
            lending,
        )
    };
    // The bridge and the detached stops are transient (the network soon serves the
    // layers on disk where a chain reaches them in one visit), so their chains may
    // well ignore speeds: through a node twice where it may not, `fastest` gives
    // way to `furthest`.
    let strict = match pick(Lending::Strict) {
        Ok(chain) => return Ok(chain),
        Err(short) => short,
    };
    let mut short = match pick(Lending::Bridge) {
        Ok(chain) => return Ok(chain),
        Err(short) => short,
    };
    if strict.apart {
        short = match pick(Lending::Detached) {
            Ok(chain) => return Ok(chain),
            Err(short) => short,
        };
    }
    Err(short.missing(layers, experts, dense_layers))
}

/// What a pass of [`pick_chain`] covered when it fell short.
struct Short {
    /// Each layer some stop runs.
    has_trunk: Vec<bool>,
    /// Each `(layer, expert)` some node holds, `layer * experts + expert`.
    held: Vec<bool>,
    /// Some node with a trunk has disk layers away from it, which it did not lend.
    apart: bool,
}

impl Short {
    /// Whether every layer has a trunk, and each past the first `dense_layers` every
    /// one of its `experts`.
    fn covers(&self, experts: u32, dense_layers: u32) -> bool {
        let layers = self.has_trunk.len() as u32;
        self.has_trunk.iter().all(|t| *t)
            && (dense_layers.min(layers)..layers)
                .all(|l| (0..experts).all(|e| self.held[(l * experts + e) as usize]))
    }

    /// What it lacks, as [`Missing`].
    fn missing(&self, layers: u32, experts: u32, dense_layers: u32) -> Missing {
        Missing {
            layers: (0..layers)
                .filter(|l| !self.has_trunk[*l as usize])
                .collect(),
            experts: (dense_layers.min(layers)..layers)
                .flat_map(|l| (0..experts).map(move |e| (l, e)))
                .filter(|(l, e)| !self.held[(l * experts + e) as usize])
                .collect(),
        }
    }
}

/// How a node with a trunk lends its disk layers to a chain ([`choose_chain`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lending {
    /// Those glued to its trunk, up to a layer someone holds in memory.
    Strict,
    /// Each disk tramo glued to its trunk whole, across layers others hold in memory.
    Bridge,
    /// As `Strict`, and the others each as a stop of their own.
    Detached,
}

/// [`choose_chain`], with the disk layers lent as `lending` says.
fn pick_chain(
    peers: &[(&PeerId, &PeerEntry)],
    without: &HashSet<LeftOut>,
    model: &str,
    layers: u32,
    experts: u32,
    dense_layers: u32,
    lending: Lending,
) -> Result<Chain, Short> {
    let mut stops: Vec<Stop> = Vec::new();
    // The disk tramos, each with its node's trip and time per layer.
    let mut disks: Vec<(PeerId, &[Range<u32>], Duration, Duration)> = Vec::new();
    let mut has_trunk = vec![false; layers as usize];
    let mut held = vec![false; layers as usize * experts as usize];
    for &(peer, entry) in peers {
        let Some(Some(holdings)) = &entry.holdings else {
            continue;
        };
        if holdings.model != model {
            continue;
        }
        let runs_trunks = !without.contains(&LeftOut::Node(*peer));
        let trip = entry.rtt.unwrap_or(UNKNOWN_RTT) + HOP_OVERHEAD;
        for tramo in &holdings.tramos {
            let trunk = tramo.trunk && runs_trunks;
            if tramo.layers.end > layers || tramo.layers.is_empty() {
                continue;
            }
            for layer in tramo.layers.clone() {
                has_trunk[layer as usize] |= trunk;
                for expert in tramo.experts.start..tramo.experts.end.min(experts) {
                    held[(layer * experts + expert) as usize] = true;
                }
            }
            if trunk {
                let layer = per_layer(holdings.layer_micros, UNKNOWN_LAYER);
                stops.push(Stop::new(*peer, tramo.clone(), trip, layer));
            }
        }
        if runs_trunks && !holdings.disk.is_empty() {
            let layer = per_layer(holdings.disk_micros, UNKNOWN_DISK_LAYER);
            disks.push((*peer, &holdings.disk, trip, layer));
        }
    }
    // Disk layers only where nobody holds the layer in memory; bridging, a node with a
    // trunk lends them where only its own trunk does.
    let in_memory = has_trunk.clone();
    let mut apart_seen = false;
    for (peer, disk, trip, layer) in disks {
        let own = (stops.iter().find(|s| s.peer == peer)).map(|s| s.tramo.layers.clone());
        let taken = |l: &u32| match &own {
            Some(trunk) if lending == Lending::Bridge => trunk.contains(l),
            _ => in_memory[*l as usize],
        };
        let free = (disk.iter().filter(|d| d.end <= layers))
            .flat_map(|d| runs(d.clone().filter(|l| !taken(l))));
        let lent: Vec<Range<u32>> = match stops.iter_mut().find(|s| s.peer == peer) {
            // The runs glued to either end of its trunk, at most one at each; lending
            // them detached, the largest of the others as a stop of its own (one: a
            // node runs one detached tramo, and a chain visits it twice at most).
            Some(stop) => {
                let mut lent = Vec::new();
                let mut away: Option<Range<u32>> = None;
                for run in free {
                    if !apart(&run, &stop.tramo.layers) {
                        stop.lend(run.clone(), layer);
                        lent.push(run);
                    } else if away.as_ref().is_none_or(|a| run.len() >= a.len()) {
                        away = Some(run);
                    }
                }
                apart_seen |= away.is_some();
                let lends =
                    lending == Lending::Detached && !without.contains(&LeftOut::Detached(peer));
                if let Some(run) = away.filter(|_| lends) {
                    stops.push(Stop::from_disk(
                        peer,
                        run.clone(),
                        experts,
                        trip,
                        layer,
                        true,
                    ));
                    lent.push(run);
                }
                lent
            }
            None => (free.max_by_key(|run| run.len()))
                .inspect(|run| {
                    stops.push(Stop::from_disk(
                        peer,
                        run.clone(),
                        experts,
                        trip,
                        layer,
                        false,
                    ))
                })
                .into_iter()
                .collect(),
        };
        // A disk layer is whole: its trunk and every expert.
        for l in lent.into_iter().flatten() {
            has_trunk[l as usize] = true;
            held[(l * experts) as usize..((l + 1) * experts) as usize].fill(true);
        }
    }
    let short = Short {
        has_trunk,
        held,
        apart: apart_seen,
    };
    if !short.covers(experts, dense_layers) {
        return Err(short);
    }
    // In a fixed order, so equal costs are settled the same way every time.
    stops.sort_by_key(|s| (s.peer.to_string(), s.tramo.layers.start));
    Ok(fastest(&stops, layers).unwrap_or_else(|| furthest(&stops, layers)))
}

/// A node's time per layer, as it announces it in `micros`; `unknown` if it has not.
fn per_layer(micros: u32, unknown: Duration) -> Duration {
    match micros {
        0 => unknown,
        micros => Duration::from_micros(micros.into()),
    }
}

/// A stop a chain can make: a node and the layers it can run in one call, its trunk
/// and the disk layers next to it, with the cost of a trip to it and of each layer.
struct Stop {
    peer: PeerId,
    tramo: Tramo,
    trip: Duration,
    /// Each layer it runs in memory.
    layer: Duration,
    /// The layers it runs from disk, at either end of `tramo.layers` (or all of them).
    disk: Vec<Range<u32>>,
    /// Each layer it runs from disk.
    disk_layer: Duration,
}

impl Stop {
    fn new(peer: PeerId, tramo: Tramo, trip: Duration, layer: Duration) -> Self {
        Self {
            peer,
            tramo,
            trip,
            layer,
            disk: Vec::new(),
            disk_layer: Duration::ZERO,
        }
    }

    /// A stop that runs `run` from disk alone, `layer` each: a node without a trunk,
    /// or a node's disk layers `detached` from its trunk (a tramo of no trunk).
    fn from_disk(
        peer: PeerId,
        run: Range<u32>,
        experts: u32,
        trip: Duration,
        layer: Duration,
        detached: bool,
    ) -> Self {
        let tramo = Tramo {
            layers: run.clone(),
            trunk: !detached,
            experts: 0..experts,
        };
        let mut stop = Stop::new(peer, tramo, trip, layer);
        stop.lend(run, layer);
        stop
    }

    /// Disk layers away from the node's trunk: a visit of their own to a node the
    /// chain may visit for its trunk too.
    fn detached(&self) -> bool {
        !self.tramo.trunk
    }

    /// Runs the layers of `disk` from disk too, `layer` each, next to the others: at one
    /// end of them (called once per end).
    fn lend(&mut self, disk: Range<u32>, layer: Duration) {
        self.tramo.layers = span(&self.tramo.layers, &disk);
        self.disk.push(disk);
        self.disk_layer = layer;
    }

    /// One trip to run `layers`, a part of what it runs.
    fn cost(&self, layers: Range<u32>) -> Duration {
        let on_disk: u32 = self.disk.iter().map(|d| overlap(&layers, d)).sum();
        self.trip + self.layer * (layers.len() as u32 - on_disk) + self.disk_layer * on_disk
    }
}

/// The cheapest way through the layers, each node running one stretch of them;
/// `None` if the cheapest way would visit a node twice (a node keeps one
/// conversation through one run of its layers), but for a detached stop: its
/// own visit, apart from the trunk's.
fn fastest(stops: &[Stop], layers: u32) -> Option<Chain> {
    let n = layers as usize;
    // best[j]: the cheapest cost of layers 0..j, the hops it takes, and its last hop.
    let mut best: Vec<Option<(Duration, usize, usize, usize)>> = vec![None; n + 1];
    best[0] = Some((Duration::ZERO, 0, 0, 0));
    for j in 1..=n {
        for (t, stop) in stops.iter().enumerate() {
            let (start, end) = (
                stop.tramo.layers.start as usize,
                stop.tramo.layers.end as usize,
            );
            if j <= start || j > end {
                continue;
            }
            for i in start..j {
                let Some((before, hops, ..)) = best[i] else {
                    continue;
                };
                let cost = before + stop.cost(i as u32..j as u32);
                let better = best[j].is_none_or(|(c, h, ..)| (cost, hops + 1) < (c, h));
                if better {
                    best[j] = Some((cost, hops + 1, i, t));
                }
            }
        }
    }
    let mut chain = Chain::new();
    let mut visits: Vec<(PeerId, bool)> = Vec::new();
    let mut j = n;
    while j > 0 {
        let (_, _, i, t) = best[j]?;
        let stop = &stops[t];
        let Stop { peer, tramo, .. } = stop;
        if visits.contains(&(*peer, stop.detached())) {
            return None;
        }
        visits.push((*peer, stop.detached()));
        chain.push((
            *peer,
            Tramo {
                layers: i as u32..j as u32,
                ..tramo.clone()
            },
        ));
        j = i;
    }
    chain.reverse();
    Some(chain)
}

/// The chain of fewest nodes: at each layer, on with the node that holds the trunk
/// furthest from there. Never visits a node twice, but for a detached stop.
fn furthest(stops: &[Stop], layers: u32) -> Chain {
    let mut chain = Chain::new();
    let mut next = 0;
    while next < layers {
        // Every layer has a trunk, so some node goes on from here.
        let Stop { peer, tramo, .. } = stops
            .iter()
            .filter(|s| s.tramo.layers.contains(&next))
            .min_by_key(|s| {
                (
                    std::cmp::Reverse(s.tramo.layers.end),
                    s.trip,
                    s.peer.to_string(),
                )
            })
            .expect("a trunk holds every layer");
        chain.push((
            *peer,
            Tramo {
                layers: next..tramo.layers.end,
                ..tramo.clone()
            },
        ));
        next = tramo.layers.end;
    }
    chain
}

/// How many layers of `chain` its nodes run from disk, as `peers` announce it.
fn disk_layers<'a>(
    chain: &Chain,
    peers: impl Iterator<Item = (&'a PeerId, &'a PeerEntry)>,
    model: &str,
) -> u32 {
    peers
        .filter_map(|(peer, entry)| match &entry.holdings {
            Some(Some(h)) if h.model == model => Some((peer, &h.disk)),
            _ => None,
        })
        .flat_map(|(peer, disk)| {
            (chain.iter())
                .filter(move |(hop, _)| hop == peer)
                .flat_map(move |(_, tramo)| disk.iter().map(|d| overlap(&tramo.layers, d)))
        })
        .sum()
}

/// Looks for a chain of one model among the peers a client is connected to (and,
/// for a node's coordinator, the node itself).
#[derive(Clone)]
pub struct ChainFinder {
    pub peers: Arc<Mutex<PeerTable>>,
    /// The model, as nodes announce it.
    pub model: String,
    pub layers: u32,
    /// Experts per layer; 0 for a dense model.
    pub experts: u32,
    /// Leading layers with no experts (`ModelConfig::leading_dense`).
    pub dense_layers: u32,
    /// The real bytes a node needs to coordinate the model
    /// ([`crate::ladder::coordinator_bytes`]); 0 when not known, which lets
    /// every node coordinate.
    pub coordinator: u64,
    /// The first layer of the run `tail..layers` that must stay on one node
    /// (`ModelConfig::shared_tail`): its layers read the keys of earlier ones, so
    /// a hop cannot start inside it. `None` if no layer is tied to another.
    pub tail: Option<u32>,
    /// The only nodes it may choose among: those of the question it serves
    /// ([`ChainFinder::within`]).
    pub scope: Scope,
}

/// A node's layers as the finder sees them when layers `tail..layers` must run
/// on one node: the tail becomes the single layer `tail`. A node holding only
/// part of the tail offers none of it.
fn collapse(range: &Range<u32>, tail: u32, layers: u32) -> Range<u32> {
    if range.end < layers {
        let end = range.end.min(tail);
        range.start.min(end)..end
    } else if range.start <= tail {
        range.start..tail + 1
    } else {
        tail..tail
    }
}

/// The inverse, for a hop of the chain found over `tail + 1` layers.
fn expand(range: &Range<u32>, tail: u32, layers: u32) -> Range<u32> {
    let end = if range.end > tail { layers } else { range.end };
    range.start..end
}

impl ChainFinder {
    /// A copy that chooses only among the nodes `scope` allows too, for one
    /// question: the finder shared by the questions of a model stays as it is.
    pub fn within(&self, scope: &Scope) -> Self {
        Self {
            scope: self.scope.narrowed(scope),
            ..self.clone()
        }
    }

    /// The nodes of `table` a chain or a coordinator may be chosen among. Every
    /// choice reads them from here.
    fn nodes<'a>(
        &'a self,
        table: &'a PeerTable,
    ) -> impl Iterator<Item = (&'a PeerId, &'a PeerEntry)> {
        let chain = table.chain_peers();
        chain.filter(|(peer, _)| self.scope.allows(peer))
    }

    /// The chain that would run the model right now with no trunk on any of
    /// `without` (they may still serve their experts).
    pub fn find(&self, without: &HashSet<LeftOut>) -> Result<Chain, Missing> {
        let Some(tail) = self.tail else {
            return choose_chain(
                self.nodes(&lock(&self.peers)),
                without,
                &self.model,
                self.layers,
                self.experts,
                self.dense_layers,
            );
        };
        // Look for a chain over `tail + 1` layers, the whole tail being the last,
        // and give the hops their real layers back. The cost of the tail is
        // counted as one layer: a limitation (it only matters between chains).
        let layers = self.layers;
        let collapsed: Vec<(PeerId, PeerEntry)> = (self.nodes(&lock(&self.peers)))
            .map(|(peer, entry)| {
                let mut entry = entry.clone();
                if let Some(Some(holdings)) = &mut entry.holdings {
                    for tramo in &mut holdings.tramos {
                        tramo.layers = collapse(&tramo.layers, tail, layers);
                    }
                    for run in &mut holdings.disk {
                        *run = collapse(run, tail, layers);
                    }
                }
                (*peer, entry)
            })
            .collect();
        let chain = choose_chain(
            collapsed.iter().map(|(peer, entry)| (peer, entry)),
            without,
            &self.model,
            tail + 1,
            self.experts,
            self.dense_layers,
        );
        match chain {
            Ok(mut chain) => {
                for (_, tramo) in &mut chain {
                    tramo.layers = expand(&tramo.layers, tail, layers);
                }
                Ok(chain)
            }
            Err(mut missing) => {
                missing.layers = missing
                    .layers
                    .into_iter()
                    .flat_map(|l| if l == tail { tail..layers } else { l..l + 1 })
                    .collect();
                Err(missing)
            }
        }
    }

    /// Whether every layer of the model is served right now: by a node that holds it
    /// whole, or by a chain. Never waits.
    pub(crate) fn covered(&self) -> bool {
        self.find(&HashSet::new()).is_ok()
    }

    /// Whether the chain it would take now runs no layer from disk.
    pub(crate) fn covered_in_memory(&self) -> bool {
        self.find(&HashSet::new()).is_ok_and(|chain| {
            disk_layers(&chain, self.nodes(&lock(&self.peers)), &self.model) == 0
        })
    }

    /// What to tell the user when `chain` runs layers from disk: answers will be
    /// slow. `None` when it runs every layer in memory.
    pub fn slow_notice(&self, chain: &Chain) -> Option<String> {
        let n = disk_layers(chain, self.nodes(&lock(&self.peers)), &self.model);
        let (layers, run) = if n == 1 {
            ("layer", "runs")
        } else {
            ("layers", "run")
        };
        (n > 0)
            .then(|| format!("{n} {layers} {run} from disk on other nodes: answers will be slow"))
    }

    /// Waits up to `patience` for the network to cover the model, then `settle`
    /// longer for closer nodes to show up. If the wait gets long, `notice` hears
    /// what is missing, and again every [`NOTICE_EVERY`]; it hears too whether
    /// the network is assembling it ([`ChainFinder::assembling`]).
    pub async fn wait(
        &self,
        patience: Duration,
        settle: Duration,
        notice: impl FnMut(&Missing, bool),
    ) -> Result<Chain, Missing> {
        match self
            .wait_without(patience, settle, HashSet::new, notice)
            .await
        {
            Ok(chain) => Ok(chain),
            Err(NoChain::Missing(missing)) => Err(missing),
            Err(NoChain::OnlyThroughThem) => unreachable!("no node is left out"),
        }
    }

    /// Whether some node is taking pieces of the model that fill part of what is
    /// `missing`: the network is assembling it. A node that takes them for long
    /// keeps a client waiting too, but never past [`SWITCH_WAIT`]; one taking
    /// pieces the network already has does not.
    fn assembling(&self, missing: &Missing) -> bool {
        let fills = |h: &Holdings| {
            let tramo_fills = |t: &Tramo| {
                (missing.layers.iter()).any(|l| t.trunk && t.layers.contains(l))
                    || (missing.experts.iter())
                        .any(|(l, e)| t.layers.contains(l) && t.experts.contains(e))
            };
            // A disk layer runs whole: its trunk and every expert.
            let disk_fills = |d: &Range<u32>| {
                let mut lacking =
                    (missing.layers.iter()).chain(missing.experts.iter().map(|(l, _)| l));
                lacking.any(|l| d.contains(l))
            };
            h.taking.iter().any(tramo_fills) || h.disk_taking.iter().any(disk_fills)
        };
        self.nodes(&lock(&self.peers)).any(|(_, entry)| {
            matches!(&entry.holdings, Some(Some(h)) if h.model == self.model && fills(h))
        })
    }

    /// `full`, and of the nodes of `cooling` as many as the model can do without,
    /// the last cooled first: leaving one out is a preference, and a node that
    /// alone holds a layer is still used.
    pub fn sparing(&self, full: &HashSet<LeftOut>, cooling: &Cooling) -> HashSet<LeftOut> {
        let mut without = full.clone();
        for peer in cooling.latest_first() {
            let left_out = LeftOut::Node(peer);
            if without.insert(left_out) && self.find(&without).is_err() {
                without.remove(&left_out);
            }
        }
        without
    }

    /// As [`ChainFinder::wait`], for a chain through none of the nodes `without`
    /// returns. The set is asked again on every poll: a node may fail while the
    /// client is still waiting, and the chain must not go through it either.
    /// Gives up at once when only those nodes could make a chain: they are
    /// there, and waiting would bring no other. While the network is assembling
    /// the model (it lacks less and less of it, or some node is taking pieces it
    /// lacks: it is switching to it) it waits on past `patience`, until neither has
    /// happened for `patience`, up to [`SWITCH_WAIT`].
    pub async fn wait_without(
        &self,
        patience: Duration,
        settle: Duration,
        without: impl Fn() -> HashSet<LeftOut>,
        mut notice: impl FnMut(&Missing, bool),
    ) -> Result<Chain, NoChain> {
        let started = Instant::now();
        let mut found_at: Option<Instant> = None;
        // How long into the wait the next notice is due.
        let mut notice_at = NOTICE_AFTER.min(patience / 2);
        // The least the network lacked so far, and when it last went forward.
        let mut least = usize::MAX;
        let mut forward = started;
        loop {
            let left_out = without();
            match self.find(&left_out) {
                Ok(chain) => {
                    let at = *found_at.get_or_insert_with(Instant::now);
                    if at.elapsed() >= settle {
                        return Ok(chain);
                    }
                }
                Err(missing) => {
                    found_at = None;
                    if !left_out.is_empty() && self.find(&HashSet::new()).is_ok() {
                        return Err(NoChain::OnlyThroughThem);
                    }
                    let lacking = missing.layers.len() + missing.experts.len();
                    if lacking < least || self.assembling(&missing) {
                        least = least.min(lacking);
                        forward = Instant::now();
                    }
                    let waited = started.elapsed();
                    if waited >= patience
                        && (forward.elapsed() >= patience || waited >= SWITCH_WAIT)
                    {
                        return Err(NoChain::Missing(missing));
                    }
                    if waited >= notice_at {
                        notice_at = waited + NOTICE_EVERY;
                        notice(&missing, self.assembling(&missing));
                    }
                }
            }
            tokio::time::sleep(POLL).await;
        }
    }

    /// The finder of the model `id` of `config`, announced as `name`, among `peers`.
    pub fn of_config(
        peers: Arc<Mutex<PeerTable>>,
        id: ModelId,
        name: String,
        config: &ModelConfig,
    ) -> Self {
        Self {
            peers,
            model: name,
            layers: config.trunk_len() as u32,
            experts: config.expert_count as u32,
            dense_layers: config.leading_dense as u32,
            coordinator: Rung::builtin(id).coordinator,
            tail: config.shared_tail().map(|t| t as u32),
            scope: Scope::Everyone,
        }
    }

    /// The finder of the built-in model `id`, among `peers`: its shape read from
    /// the pieces of its manifest, none of its files needed.
    pub fn of_manifest(peers: Arc<Mutex<PeerTable>>, id: ModelId) -> Self {
        let manifest = Manifest::builtin(id);
        let (mut layers, mut experts, mut first_experts) = (0, 0, u32::MAX);
        for (id, _) in manifest.node_pieces() {
            match id {
                PieceId::Trunk(layer) => layers = layers.max(layer + 1),
                PieceId::Expert { layer, expert } => {
                    experts = experts.max(expert + 1);
                    first_experts = first_experts.min(layer);
                }
                PieceId::Ends | PieceId::Mtp | PieceId::Ple(_) => {}
            }
        }
        Self {
            peers,
            model: manifest.model.clone(),
            layers,
            experts,
            dense_layers: first_experts.min(layers),
            coordinator: Rung::builtin(id).coordinator,
            tail: id.shared_tail(),
            scope: Scope::Everyone,
        }
    }

    /// The nodes that could coordinate an answer of the model (cliente ligero,
    /// 3.1), the best first: those holding it whole, by what a token costs
    /// through them (every layer at their time per layer, and their latency);
    /// then those of the fastest chain now, the fastest per layer first; then
    /// the others holding something of it, the host of the coordinator first
    /// ([`PeerTable::serving_host_where`]) and then those offering more memory.
    /// Among the last two groups, the nodes with the RAM a coordinator needs
    /// go before the rest, and the host first of them: it is the one that left
    /// the room for it. Ties go to the nearest.
    ///
    /// Each comes with its [`Tier`]: where it stands whatever it says of its
    /// speed.
    pub(crate) fn coordinators_by_tier(&self) -> Vec<(PeerId, Tier)> {
        let (holders, host) = {
            let table = lock(&self.peers);
            let holders: Vec<Holder> = (self.nodes(&table))
                .filter_map(|(peer, entry)| match &entry.holdings {
                    Some(Some(h)) if h.model == self.model && entry.holds_something() => {
                        Some(Holder {
                            peer: *peer,
                            layer: per_layer(h.layer_micros, UNKNOWN_LAYER),
                            rtt: entry.rtt.unwrap_or(UNKNOWN_RTT),
                            whole: self.holds_whole(h),
                            offer: h.offer,
                            able: offer_bytes(h.ram) >= self.coordinator,
                        })
                    }
                    _ => None,
                })
                .collect();
            // The host of the coordinator, among the nodes that serve the model,
            // this PC's own node included.
            let host = table.serving_host_where(&self.model, |peer| self.scope.allows(peer));
            (holders, host)
        };
        // The chain only matters when nobody holds the model whole.
        let chain = match holders.iter().any(|h| h.whole) {
            true => Vec::new(),
            false => self.find(&HashSet::new()).unwrap_or_default(),
        };
        let mut ranked: Vec<_> = (holders.into_iter())
            .map(|h| {
                // Those that cannot coordinate go after those that can.
                let unable = u8::from(!h.able);
                let not_host = u8::from(host != Some(h.peer));
                let rank = if h.whole {
                    (0, 0, 0, h.layer * self.layers + h.rtt, 0)
                } else if chain.iter().any(|(p, _)| *p == h.peer) {
                    (1, unable, not_host, h.layer, 0)
                } else {
                    (2, unable, not_host, Duration::ZERO, u32::MAX - h.offer)
                };
                (rank, h.rtt, h.peer)
            })
            .collect();
        ranked.sort();
        (ranked.into_iter())
            .map(|((group, unable, not_host, ..), _, peer)| (peer, (group, unable, not_host)))
            .collect()
    }

    /// [`ChainFinder::coordinators_by_tier`], without the tiers.
    #[cfg(test)]
    pub fn coordinators(&self) -> Vec<PeerId> {
        let ranked = self.coordinators_by_tier();
        ranked.into_iter().map(|(peer, _)| peer).collect()
    }

    /// Whether `holdings` has a trunk of every layer of the model, with every expert.
    pub(crate) fn holds_whole(&self, holdings: &Holdings) -> bool {
        (holdings.tramos.iter()).any(|t| {
            t.trunk && t.layers == (0..self.layers) && t.experts.len() as u32 >= self.experts
        })
    }
}

#[cfg(test)]
impl ChainFinder {
    /// A finder of `m.gguf` among dense nodes, each `(peer, layers, rtt in ms)`.
    pub fn over(layers: u32, nodes: &[(PeerId, Range<u32>, u64)]) -> Self {
        use crate::node::tests::{announce, rtt, tramo};
        let mut table = PeerTable::new();
        for (peer, held, ms) in nodes {
            announce(
                &mut table,
                *peer,
                "m.gguf",
                vec![tramo(held.clone(), true, 0..0)],
            );
            rtt(&mut table, *peer, *ms);
        }
        Self {
            peers: Arc::new(Mutex::new(table)),
            model: "m.gguf".into(),
            layers,
            experts: 0,
            dense_layers: 0,
            coordinator: 0,
            tail: None,
            scope: Scope::Everyone,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::tests::hear;
    use iamule_net::Holdings;

    use crate::node::tests::tramo;

    /// The advice is one line of prose: no gaps left by a flattened continuation.
    #[test]
    fn the_advice_reads_as_plain_sentences() {
        assert!(!NO_CHAIN_ADVICE.contains("  "), "{NO_CHAIN_ADVICE}");
        assert!(NO_CHAIN_ADVICE.contains("list one in peers.txt."));
        assert!(NO_CHAIN_ADVICE.contains("too: start `iamule`"));
        let uncovered = Uncovered(format!("the facts.{NO_CHAIN_ADVICE}"));
        assert_eq!(uncovered.facts(), "the facts.");
    }

    fn holding(model: &str, tramos: Vec<Tramo>, rtt_ms: u64) -> PeerEntry {
        PeerEntry {
            rtt: Some(Duration::from_millis(rtt_ms)),
            holdings: Some(Some(Holdings {
                model: model.into(),
                tramos,
                taking: Vec::new(),
                layer_micros: 0,
                ..Default::default()
            })),
            ..PeerEntry::default()
        }
    }

    /// A dense node: a trunk and no experts.
    fn entry(model: &str, layers: Range<u32>, rtt_ms: u64) -> PeerEntry {
        holding(model, vec![tramo(layers, true, 0..0)], rtt_ms)
    }

    fn peers(entries: Vec<PeerEntry>) -> Vec<(PeerId, PeerEntry)> {
        entries.into_iter().map(|e| (PeerId::random(), e)).collect()
    }

    fn choose(
        peers: &[(PeerId, PeerEntry)],
        layers: u32,
        experts: u32,
    ) -> Result<Vec<usize>, Missing> {
        let chain = choose_chain(
            peers.iter().map(|(p, e)| (p, e)),
            &HashSet::new(),
            "m.gguf",
            layers,
            experts,
            0,
        )?;
        Ok(chain
            .iter()
            .map(|(peer, _)| peers.iter().position(|(p, _)| p == peer).unwrap())
            .collect())
    }

    fn chain_of(peers: &[(PeerId, PeerEntry)]) -> Option<Vec<usize>> {
        choose(peers, 36, 0).ok()
    }

    #[test]
    fn prefers_the_closest_node_holding_the_whole_model() {
        let p = peers(vec![
            entry("m.gguf", 0..36, 40),
            entry("m.gguf", 0..36, 5),
            entry("m.gguf", 0..18, 1),
            entry("m.gguf", 18..36, 1),
        ]);
        assert_eq!(chain_of(&p), Some(vec![1]));
    }

    #[test]
    fn chains_nodes_whose_ranges_tile_the_model() {
        let p = peers(vec![
            entry("m.gguf", 18..36, 9),
            entry("m.gguf", 0..18, 30),
            entry("m.gguf", 0..18, 3),
        ]);
        assert_eq!(chain_of(&p), Some(vec![2, 0]));
    }

    #[test]
    fn nodes_that_hold_the_same_layers_each_run_their_share() {
        // What three automatic nodes ended up with: the last one also holds
        // layers of the second.
        let p = peers(vec![
            entry("m.gguf", 0..14, 1),
            entry("m.gguf", 14..28, 1),
            entry("m.gguf", 22..36, 1),
        ]);
        let chain = choose_chain(
            p.iter().map(|(p, e)| (p, e)),
            &HashSet::new(),
            "m.gguf",
            36,
            0,
            0,
        )
        .unwrap();
        let run: Vec<Range<u32>> = chain.iter().map(|(_, t)| t.layers.clone()).collect();
        // The second and the third share 22..28 between them, wherever the cut falls.
        assert_eq!(run.len(), 3);
        assert_eq!(run[0], 0..14);
        assert_eq!((run[1].start, run[2].end), (14, 36));
        assert_eq!(run[1].end, run[2].start);
        assert!((22..=28).contains(&run[1].end), "{run:?}");
        let order: Vec<PeerId> = chain.iter().map(|(peer, _)| *peer).collect();
        assert_eq!(order, vec![p[0].0, p[1].0, p[2].0]);
        // Two trips, not three; and of the two ways, the one through the closer node.
        let p = peers(vec![
            entry("m.gguf", 0..24, 9),
            entry("m.gguf", 0..18, 1),
            entry("m.gguf", 12..36, 9),
        ]);
        let chain = choose_chain(
            p.iter().map(|(p, e)| (p, e)),
            &HashSet::new(),
            "m.gguf",
            36,
            0,
            0,
        )
        .unwrap();
        let run: Vec<Range<u32>> = chain.iter().map(|(_, t)| t.layers.clone()).collect();
        assert_eq!(run.len(), 2);
        assert_eq!((run[0].start, run[1].end), (0, 36));
        assert_eq!(run[0].end, run[1].start);
        assert_eq!((chain[0].0, chain[1].0), (p[1].0, p[2].0));
    }

    /// A node that says how fast it is: `micros` per layer and position.
    fn timed(layers: Range<u32>, rtt_ms: u64, micros: u32) -> PeerEntry {
        let mut entry = entry("m.gguf", layers, rtt_ms);
        if let Some(Some(holdings)) = &mut entry.holdings {
            holdings.layer_micros = micros;
        }
        entry
    }

    #[test]
    fn layers_go_through_the_faster_nodes() {
        let run = |p: &[(PeerId, PeerEntry)]| -> Vec<(usize, Range<u32>)> {
            choose_chain(
                p.iter().map(|(p, e)| (p, e)),
                &HashSet::new(),
                "m.gguf",
                36,
                0,
                0,
            )
            .unwrap()
            .iter()
            .map(|(peer, t)| {
                (
                    p.iter().position(|(q, _)| q == peer).unwrap(),
                    t.layers.clone(),
                )
            })
            .collect()
        };
        // A GPU (0.4 ms per layer) holds 0..21, a CPU (5.6 ms per layer) everything:
        // the GPU runs all it holds and the CPU only the rest, though the CPU alone
        // would be one trip less.
        let p = peers(vec![timed(0..21, 1, 400), timed(0..36, 5, 5600)]);
        assert_eq!(run(&p), vec![(0, 0..21), (1, 21..36)]);
        // A GPU that holds everything runs everything, however near the CPU is.
        let p = peers(vec![timed(0..36, 30, 400), timed(0..36, 1, 5600)]);
        assert_eq!(run(&p), vec![(0, 0..36)]);
        // A trip costs too: one layer more on a slow node beats a trip to a fast one
        // far away for that layer alone.
        let p = peers(vec![timed(0..36, 1, 5600), timed(35..36, 400, 400)]);
        assert_eq!(run(&p), vec![(0, 0..36)]);
        // The cheapest way would come back to the slow node after the fast one: a
        // node runs one stretch, so the chain of fewest nodes is taken instead.
        let p = peers(vec![timed(0..36, 1, 5600), timed(10..20, 1, 100)]);
        assert_eq!(run(&p), vec![(0, 0..36)]);
    }

    #[test]
    fn helper_tramos_never_enter_a_chain() {
        let p = peers(vec![holding(
            "m.gguf",
            vec![tramo(0..36, false, 0..128)],
            1,
        )]);
        let missing = choose(&p, 36, 128).unwrap_err();
        assert_eq!(missing.layers, (0..36).collect::<Vec<_>>());
        assert!(missing.experts.is_empty());
    }

    #[test]
    fn no_chain_without_full_coverage_of_the_right_model() {
        // A gap (18..20 missing), another model, and peers that serve nothing.
        let mut p = peers(vec![
            entry("m.gguf", 0..18, 1),
            entry("m.gguf", 20..36, 1),
            entry("other.gguf", 0..36, 1),
        ]);
        p.push((PeerId::random(), PeerEntry::default()));
        p.push((
            PeerId::random(),
            PeerEntry {
                rtt: None,
                holdings: Some(None),
                ..PeerEntry::default()
            },
        ));
        assert_eq!(choose(&p, 36, 0).unwrap_err().layers, vec![18, 19]);
        assert_eq!(
            choose(&[], 2, 0).unwrap_err(),
            Missing {
                layers: vec![0, 1],
                experts: Vec::new()
            }
        );
    }

    #[test]
    fn chain_needs_every_expert_of_every_layer() {
        // A trunk with half the experts of its layers, alone: no chain.
        let trunk = holding("m.gguf", vec![tramo(0..4, true, 0..64)], 1);
        let p = peers(vec![trunk.clone()]);
        let missing = choose(&p, 4, 128).unwrap_err();
        assert!(missing.layers.is_empty());
        assert_eq!(missing.experts.len(), 4 * 64);
        assert_eq!(missing.experts[0], (0, 64));

        // A helper with the other half of only some layers is not enough...
        let mut p = peers(vec![
            trunk.clone(),
            holding("m.gguf", vec![tramo(0..3, false, 64..128)], 1),
        ]);
        let missing = choose(&p, 4, 128).unwrap_err();
        assert_eq!(
            missing.experts,
            (64..128).map(|e| (3, e)).collect::<Vec<_>>()
        );
        // ...until someone holds the rest: the chain is the trunk alone, since
        // it is the trunk that asks the helpers.
        p.extend(peers(vec![holding(
            "m.gguf",
            vec![tramo(3..4, false, 64..128)],
            1,
        )]));
        assert_eq!(choose(&p, 4, 128), Ok(vec![0]));
        // A node's own helper tramo next to its trunk counts as well.
        let both = holding(
            "m.gguf",
            vec![tramo(0..4, true, 0..64), tramo(0..4, false, 64..128)],
            1,
        );
        assert_eq!(choose(&peers(vec![both]), 4, 128), Ok(vec![0]));
    }

    /// GLM's first block is dense: no node needs to hold experts of it.
    #[test]
    fn leading_dense_layers_need_no_experts() {
        // `serve --layers 0..24 --experts 0..32` and
        // `serve --helper --layers 1..24 --experts 32..64`.
        let p = peers(vec![
            holding("m.gguf", vec![tramo(0..24, true, 0..32)], 1),
            holding("m.gguf", vec![tramo(1..24, false, 32..64)], 1),
        ]);
        let glm = |dense_layers| {
            choose_chain(
                p.iter().map(|(p, e)| (p, e)),
                &HashSet::new(),
                "m.gguf",
                24,
                64,
                dense_layers,
            )
        };
        assert_eq!(glm(1).map(|chain| chain.len()), Ok(1));
        // Counted as a model whose every block has experts, layer 0 lacks some.
        let missing = glm(0).unwrap_err();
        assert_eq!(
            missing.experts,
            (32..64).map(|e| (0, e)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn missing_lists_what_is_absent() {
        let p = peers(vec![
            holding("m.gguf", vec![tramo(0..12, true, 0..128)], 1),
            holding("m.gguf", vec![tramo(12..24, true, 0..64)], 1),
            holding("m.gguf", vec![tramo(12..20, false, 64..128)], 1),
        ]);
        let missing = choose(&p, 48, 128).unwrap_err();
        assert_eq!(missing.layers, (24..48).collect::<Vec<_>>());
        assert_eq!(
            missing.to_string(),
            "no node runs layers 24..48; no node holds experts 64..128 of layers 20..24; \
             no node holds experts 0..128 of layers 24..48"
        );
    }

    // ---- Layers run from disk ----

    /// `entry` running `disk` from disk too (one more disk tramo), `micros` per layer (0:
    /// not measured).
    fn on_disk(mut entry: PeerEntry, disk: Range<u32>, micros: u32) -> PeerEntry {
        if let Some(Some(holdings)) = &mut entry.holdings {
            holdings.disk.push(disk);
            holdings.disk_micros = micros;
        }
        entry
    }

    /// The same node after saying it can no longer run disk layers.
    fn without_disk(mut entry: PeerEntry) -> PeerEntry {
        if let Some(Some(holdings)) = &mut entry.holdings {
            holdings.mark_no_disk();
        }
        entry
    }

    /// A node with nothing in memory and `disk` on disk.
    fn disk_only(disk: Range<u32>, rtt_ms: u64, micros: u32) -> PeerEntry {
        on_disk(holding("m.gguf", Vec::new(), rtt_ms), disk, micros)
    }

    /// The chain over `peers` as (index of the peer, layers it runs).
    fn stops(peers: &[(PeerId, PeerEntry)], layers: u32, experts: u32) -> Vec<(usize, Range<u32>)> {
        lent_stops(peers, layers, experts, None)
    }

    /// [`stops`], with the disk layers lent as `lending` says (`None`: as
    /// [`choose_chain`] does).
    fn lent_stops(
        peers: &[(PeerId, PeerEntry)],
        layers: u32,
        experts: u32,
        lending: Option<Lending>,
    ) -> Vec<(usize, Range<u32>)> {
        let p = peers.iter().map(|(p, e)| (p, e));
        let chain = match lending {
            None => choose_chain(p, &HashSet::new(), "m.gguf", layers, experts, 0),
            Some(lending) => {
                let p: Vec<_> = p.collect();
                pick_chain(&p, &HashSet::new(), "m.gguf", layers, experts, 0, lending)
                    .map_err(|short| short.missing(layers, experts, 0))
            }
        };
        chain
            .unwrap()
            .iter()
            .map(|(peer, t)| {
                (
                    peers.iter().position(|(q, _)| q == peer).unwrap(),
                    t.layers.clone(),
                )
            })
            .collect()
    }

    /// The finder of a client that sees `peers`.
    #[test]
    fn a_model_is_covered_only_when_every_layer_is_served() {
        let (a, b) = (PeerId::random(), PeerId::random());
        assert!(ChainFinder::over(4, &[(a, 0..4, 1)]).covered());
        assert!(ChainFinder::over(4, &[(a, 0..2, 1), (b, 2..4, 1)]).covered());
        assert!(!ChainFinder::over(4, &[(a, 0..2, 1), (b, 3..4, 1)]).covered());
        assert!(!ChainFinder::over(4, &[]).covered());
    }

    #[test]
    fn collapsing_a_tail_keeps_whole_holders_and_drops_partial_ones() {
        assert_eq!(collapse(&(0..42), 22, 42), 0..23);
        assert_eq!(collapse(&(10..42), 22, 42), 10..23);
        // A partial tail is unusable.
        assert_eq!(collapse(&(0..30), 22, 42), 0..22);
        // Only tail layers, and not all of them: nothing.
        assert!(collapse(&(30..42), 22, 42).is_empty());
        assert_eq!(collapse(&(0..10), 22, 42), 0..10);
        assert_eq!(expand(&(10..23), 22, 42), 10..42);
        assert_eq!(expand(&(0..22), 22, 42), 0..22);
    }

    #[test]
    fn a_chain_never_splits_the_shared_tail() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let with_tail = |nodes: &[(PeerId, Range<u32>, u64)]| {
            let mut finder = ChainFinder::over(42, nodes);
            finder.tail = Some(22);
            finder
        };
        // The tail cut in two: no chain, and the whole tail is what is missing.
        let missing = with_tail(&[(a, 0..30, 1), (b, 30..42, 1)])
            .find(&HashSet::new())
            .unwrap_err();
        assert_eq!(missing.layers, (22..42).collect::<Vec<_>>());
        // Cut where the tail begins: two hops.
        let chain = with_tail(&[(a, 0..22, 1), (b, 22..42, 1)])
            .find(&HashSet::new())
            .unwrap();
        let hops: Vec<_> = chain.iter().map(|(_, t)| t.layers.clone()).collect();
        assert_eq!(hops, [0..22, 22..42]);
        // Two nodes holding it all: some hop holds the whole tail.
        let chain = with_tail(&[(a, 0..42, 1), (b, 0..42, 1)])
            .find(&HashSet::new())
            .unwrap();
        assert!(
            chain
                .iter()
                .any(|(_, t)| t.layers.end == 42 && t.layers.start <= 22)
        );
    }

    #[test]
    fn a_model_that_needs_disk_is_not_covered_in_memory() {
        let whole = peers(vec![entry("m.gguf", 0..4, 1)]);
        assert!(finder_of(&whole, 4).covered_in_memory());
        let partly = peers(vec![on_disk(entry("m.gguf", 0..2, 1), 2..4, 1000)]);
        let finder = finder_of(&partly, 4);
        assert!(finder.covered() && !finder.covered_in_memory());
    }

    fn finder_of(peers: &[(PeerId, PeerEntry)], layers: u32) -> ChainFinder {
        let mut table = PeerTable::new();
        for (peer, entry) in peers {
            if let Some(holdings) = &entry.holdings {
                hear(&mut table, *peer, holdings.clone());
            }
        }
        ChainFinder {
            peers: Arc::new(Mutex::new(table)),
            model: "m.gguf".into(),
            layers,
            experts: 0,
            dense_layers: 0,
            coordinator: 0,
            tail: None,
            scope: Scope::Everyone,
        }
    }

    #[test]
    fn a_layer_on_disk_fills_a_gap() {
        // The office: 0..14 and 14..25 in memory, the second also 25..47 on disk.
        let p = peers(vec![
            entry("m.gguf", 0..14, 1),
            on_disk(entry("m.gguf", 14..25, 1), 25..47, 0),
        ]);
        // One stop runs its trunk and its disk layers in one call.
        assert_eq!(stops(&p, 47, 0), vec![(0, 0..14), (1, 14..47)]);
        let finder = finder_of(&p, 47);
        let chain = finder.find(&HashSet::new()).unwrap();
        assert_eq!(
            finder.slow_notice(&chain).as_deref(),
            Some("22 layers run from disk on other nodes: answers will be slow")
        );
        // The disk layers before the trunk, the same.
        let p = peers(vec![on_disk(entry("m.gguf", 20..47, 1), 0..20, 0)]);
        assert_eq!(stops(&p, 47, 0), vec![(0, 0..47)]);
        // A node with nothing in memory is one stop more.
        let p = peers(vec![
            entry("m.gguf", 0..20, 1),
            disk_only(20..30, 1, 0),
            entry("m.gguf", 30..36, 1),
        ]);
        assert_eq!(stops(&p, 36, 0), vec![(0, 0..20), (1, 20..30), (2, 30..36)]);
        let finder = finder_of(&p, 36);
        let chain = finder.find(&HashSet::new()).unwrap();
        assert!(
            finder
                .slow_notice(&chain)
                .unwrap()
                .starts_with("10 layers run from disk")
        );
    }

    /// A node that cannot use disk does not lend its layers: the chain is short and
    /// says nothing about disks, though its RAM is still a stop.
    #[test]
    fn an_incapable_node_does_not_lend_disk() {
        let p = peers(vec![
            entry("m.gguf", 0..14, 1),
            on_disk(entry("m.gguf", 14..25, 1), 25..47, 0),
        ]);
        assert_eq!(stops(&p, 47, 0), vec![(0, 0..14), (1, 14..47)]);
        let finder = finder_of(&p, 47);
        let chain = finder.find(&HashSet::new()).unwrap();
        assert!(finder.slow_notice(&chain).is_some());

        let broken = peers(vec![
            entry("m.gguf", 0..14, 1),
            without_disk(on_disk(entry("m.gguf", 14..25, 1), 25..47, 0)),
        ]);
        let missing = choose(&broken, 47, 0).unwrap_err();
        assert_eq!(missing.layers, (25..47).collect::<Vec<_>>());

        // What a node says it runs from disk does not warn when it says it cannot.
        let full = peers(vec![on_disk(entry("m.gguf", 0..47, 1), 25..47, 0)]);
        let finder = finder_of(&full, 47);
        let chain = finder.find(&HashSet::new()).unwrap();
        assert!(finder.slow_notice(&chain).is_some());
        let full = peers(vec![without_disk(on_disk(
            entry("m.gguf", 0..47, 1),
            25..47,
            0,
        ))]);
        let finder = finder_of(&full, 47);
        let chain = finder.find(&HashSet::new()).unwrap();
        assert!(finder.slow_notice(&chain).is_none());
    }

    /// The office of 2026-11-19, afternoon: 0..22 in memory; another node holds 23..26
    /// with the gaps on both sides on disk. It is one stop, through all three.
    #[test]
    fn a_node_lends_disk_on_both_sides_of_its_trunk() {
        let both = on_disk(entry("m.gguf", 23..26, 1), 22..23, 0);
        let p = peers(vec![entry("m.gguf", 0..22, 1), on_disk(both, 26..47, 0)]);
        assert_eq!(stops(&p, 47, 0), vec![(0, 0..22), (1, 22..47)]);
        let finder = finder_of(&p, 47);
        let chain = finder.find(&HashSet::new()).unwrap();
        assert_eq!(
            finder.slow_notice(&chain).as_deref(),
            Some("22 layers run from disk on other nodes: answers will be slow")
        );
        // A node without a trunk lends one disk tramo, the larger.
        let p = peers(vec![
            entry("m.gguf", 5..10, 1),
            on_disk(disk_only(0..5, 1, 0), 10..20, 0),
        ]);
        let missing = choose(&p, 20, 0).unwrap_err();
        assert_eq!(missing.layers, (0..5).collect::<Vec<_>>());
    }

    /// A stop through disk, trunk and disk costs one trip, each trunk layer at its
    /// speed and each disk layer at the disk's, every layer once.
    #[test]
    fn disk_on_both_sides_costs_each_layer_once() {
        let ms = Duration::from_millis;
        let mut stop = Stop::new(PeerId::random(), tramo(10..20, true, 0..0), ms(5), ms(1));
        stop.lend(0..10, ms(100));
        stop.lend(20..30, ms(100));
        assert_eq!(stop.tramo.layers, 0..30);
        assert_eq!(stop.cost(0..30), ms(5) + ms(1) * 10 + ms(100) * 20);
        assert_eq!(stop.cost(5..25), ms(5) + ms(1) * 10 + ms(100) * 10);
        assert_eq!(stop.cost(12..18), ms(5) + ms(1) * 6);
        assert_eq!(stop.cost(0..10), ms(5) + ms(100) * 10);
    }

    #[test]
    fn ram_beats_disk_for_the_same_layer() {
        // A runs 0..20 in memory and 20..36 from disk, however fast; B, far and
        // slow, holds 30..36 in memory: those go through B.
        let p = peers(vec![
            on_disk(timed(0..20, 1, 400), 20..36, 1),
            timed(30..36, 200, 9000),
        ]);
        assert_eq!(stops(&p, 36, 0), vec![(0, 0..30), (1, 30..36)]);
        // One layer in memory, in the middle of a disk tramo: the disk layers past
        // it are no longer next to A's trunk, and a chain goes through A once. With
        // no other way through them, A runs its whole disk tramo, that layer too.
        let p = peers(vec![
            on_disk(entry("m.gguf", 0..20, 1), 20..36, 1),
            entry("m.gguf", 30..31, 1),
        ]);
        assert_eq!(stops(&p, 36, 0), vec![(0, 0..36)]);
    }

    /// The glue point (red estable 5.4): Z runs trunk 14..25 and 25..47 on disk, and
    /// W came with 25..35 in RAM. Strictly, 35..47 is not next to Z's trunk any more;
    /// with no other way through it, Z lends its whole disk tramo.
    #[test]
    fn a_whole_disk_tramo_bridges_when_the_strict_chain_is_missing() {
        let p = peers(vec![
            entry("m.gguf", 0..14, 1),
            on_disk(entry("m.gguf", 14..25, 1), 25..47, 0),
            entry("m.gguf", 25..35, 1),
        ]);
        assert_eq!(stops(&p, 47, 0), vec![(0, 0..14), (1, 14..47)]);
        let finder = finder_of(&p, 47);
        let chain = finder.find(&HashSet::new()).unwrap();
        assert_eq!(
            finder.slow_notice(&chain).as_deref(),
            Some("22 layers run from disk on other nodes: answers will be slow")
        );
        // Its trunk grew into its disk tramo, not trimmed yet: the rest still bridges.
        let p = peers(vec![
            entry("m.gguf", 0..14, 1),
            on_disk(entry("m.gguf", 14..26, 1), 25..47, 0),
            entry("m.gguf", 26..35, 1),
        ]);
        assert_eq!(stops(&p, 47, 0), vec![(0, 0..14), (1, 14..47)]);
        // Still missing what no disk tramo covers whole, as the bridge sees it.
        let p = peers(vec![
            entry("m.gguf", 0..14, 1),
            on_disk(entry("m.gguf", 14..25, 1), 25..40, 0),
            entry("m.gguf", 25..35, 1),
        ]);
        let missing = choose(&p, 47, 0).unwrap_err();
        assert_eq!(missing.layers, (40..47).collect::<Vec<_>>());
    }

    #[test]
    fn the_bridge_is_not_used_when_the_strict_chain_exists() {
        // As at the glue point, but V serves 35..47 on disk: Z runs its trunk alone,
        // though its disk is far faster than V's (the bridge would run Z 14..47).
        let p = peers(vec![
            entry("m.gguf", 0..14, 1),
            on_disk(entry("m.gguf", 14..25, 1), 25..47, 1),
            entry("m.gguf", 25..35, 1),
            disk_only(35..47, 1, 1_900_000),
        ]);
        assert_eq!(
            stops(&p, 47, 0),
            vec![(0, 0..14), (1, 14..25), (2, 25..35), (3, 35..47)]
        );
    }

    #[test]
    fn disk_tramos_are_ignored_when_ram_covers() {
        let ram = || vec![timed(0..18, 5, 5600), timed(18..36, 5, 5600)];
        let before = stops(&peers(ram()), 36, 0);
        // Disk tramos announced next to a trunk and alone, faster than memory.
        let mut with = ram();
        with[0] = on_disk(with[0].clone(), 18..36, 1);
        with.push(disk_only(0..36, 1, 1));
        let p = peers(with);
        assert_eq!(stops(&p, 36, 0), before);
        let finder = finder_of(&p, 36);
        let chain = finder.find(&HashSet::new()).unwrap();
        assert_eq!(finder.slow_notice(&chain), None);
    }

    #[test]
    fn a_layer_nobody_holds_anywhere_is_missing() {
        let p = peers(vec![
            holding("m.gguf", vec![tramo(0..14, true, 0..4)], 1),
            on_disk(
                holding("m.gguf", vec![tramo(14..25, true, 0..4)], 1),
                25..40,
                0,
            ),
        ]);
        // The disk layers are whole: none of their experts is missing.
        let missing = choose(&p, 47, 4).unwrap_err();
        assert_eq!(missing.layers, (40..47).collect::<Vec<_>>());
        assert_eq!(
            missing.experts,
            (40..47)
                .flat_map(|l| (0..4).map(move |e| (l, e)))
                .collect::<Vec<_>>()
        );
        // A node left out runs no disk layer either.
        let left_out = HashSet::from([LeftOut::Node(p[1].0)]);
        let missing =
            choose_chain(p.iter().map(|(p, e)| (p, e)), &left_out, "m.gguf", 40, 4, 0).unwrap_err();
        assert_eq!(missing.layers, (14..40).collect::<Vec<_>>());
    }

    /// A node with two runs of disk layers away from its trunk lends only the larger
    /// detached: a chain visits it twice at most.
    #[test]
    fn a_node_lends_one_detached_stop() {
        let p = peers(vec![
            on_disk(on_disk(entry("m.gguf", 0..10, 1), 15..20, 0), 25..32, 0),
            entry("m.gguf", 10..15, 1),
            entry("m.gguf", 20..25, 1),
        ]);
        let missing = choose(&p, 32, 0).unwrap_err();
        assert_eq!(missing.layers, (15..20).collect::<Vec<_>>());
        // With 15..20 covered, a chain through the node twice.
        let mut p = p;
        p.push((PeerId::random(), entry("m.gguf", 15..20, 1)));
        let visits: Vec<usize> = stops(&p, 32, 0).into_iter().map(|(i, _)| i).collect();
        assert_eq!(visits, [0, 1, 3, 2, 0]);
    }

    /// The PCs of 2026-11-20: A holds 0..19 in memory and runs 35..40 on disk,
    /// detached; B holds 19..35. The chain visits A twice, the second time apart.
    #[test]
    fn a_detached_disk_tramo_is_a_second_visit() {
        let p = peers(vec![
            on_disk(entry("m.gguf", 0..19, 1), 35..40, 0),
            entry("m.gguf", 19..35, 1),
        ]);
        assert_eq!(stops(&p, 40, 0), vec![(0, 0..19), (1, 19..35), (0, 35..40)]);
        let finder = finder_of(&p, 40);
        let chain = finder.find(&HashSet::new()).unwrap();
        assert_eq!(
            finder.slow_notice(&chain).as_deref(),
            Some("5 layers run from disk on other nodes: answers will be slow")
        );
        // Only when needed: a node without a trunk that runs them, however slow,
        // spares the second visit.
        let mut p = p;
        p.push((PeerId::random(), disk_only(35..40, 500, 0)));
        assert_eq!(stops(&p, 40, 0), vec![(0, 0..19), (1, 19..35), (2, 35..40)]);
    }

    /// A second visit costs its own trip: lending detached, a node without a trunk
    /// nearer than A runs the gap instead.
    #[test]
    fn a_detached_stop_pays_its_trip() {
        let run = |a_rtt, c_rtt| {
            let p = peers(vec![
                on_disk(entry("m.gguf", 0..19, a_rtt), 35..40, 1000),
                entry("m.gguf", 19..35, 1),
                disk_only(35..40, c_rtt, 1000),
            ]);
            lent_stops(&p, 40, 0, Some(Lending::Detached))
                .last()
                .unwrap()
                .0
        };
        assert_eq!(run(1, 50), 0);
        assert_eq!(run(50, 1), 2);
    }

    /// Two stops of one node that are not detached are never both in a chain.
    #[test]
    fn a_node_is_never_visited_twice_but_detached() {
        let ms = Duration::from_millis;
        let peer = PeerId::random();
        let other = PeerId::random();
        let stop = |p, layers: Range<u32>| Stop::new(p, tramo(layers, true, 0..0), ms(1), ms(1));
        let stops = [stop(peer, 0..10), stop(other, 10..20), stop(peer, 20..30)];
        assert!(fastest(&stops, 30).is_none());
        let mut stops = stops;
        stops[2].tramo.trunk = false;
        let chain = fastest(&stops, 30).unwrap();
        let visits: Vec<PeerId> = chain.iter().map(|(p, _)| *p).collect();
        assert_eq!(visits, [peer, other, peer]);
    }

    #[test]
    fn an_unmeasured_disk_layer_costs_two_seconds() {
        assert_eq!(UNKNOWN_DISK_LAYER, Duration::from_secs(2));
        // A runs 0..10 in memory and 10..20 from disk, unmeasured; B runs 10..20
        // from disk too, measured: B is worth the trip only if it is faster than 2 s.
        let chain = |micros| {
            let p = peers(vec![
                on_disk(entry("m.gguf", 0..10, 1), 10..20, 0),
                disk_only(10..20, 1, micros),
            ]);
            stops(&p, 20, 0)
        };
        assert_eq!(chain(1_900_000), vec![(0, 0..10), (1, 10..20)]);
        assert_eq!(chain(2_100_000), vec![(0, 0..20)]);
    }

    /// Nodes that failed are left out only as far as the model can do without
    /// them, the last to fail first.
    #[tokio::test(start_paused = true)]
    async fn cooled_nodes_are_spared_while_others_cover_the_model() {
        let [a, b, c] = [(); 3].map(|_| PeerId::random());
        let nodes = |finder: &ChainFinder, cooling: &Cooling| {
            let chain = finder.find(&finder.sparing(&HashSet::new(), cooling));
            (chain.unwrap().into_iter())
                .map(|(peer, _)| peer)
                .collect::<Vec<_>>()
        };
        let cooling = Cooling::default();
        cooling.cool(a);
        let two = ChainFinder::over(36, &[(a, 0..36, 1), (b, 0..36, 9)]);
        assert_eq!(nodes(&two, &cooling), [b]);
        let alone = ChainFinder::over(36, &[(a, 0..36, 1)]);
        assert_eq!(nodes(&alone, &cooling), [a]);
        // B fails after A: B is left out, and A, the only one below, stays.
        tokio::time::advance(Duration::from_secs(1)).await;
        cooling.cool(b);
        let split = ChainFinder::over(36, &[(a, 0..18, 1), (b, 18..36, 1), (c, 18..36, 9)]);
        assert_eq!(nodes(&split, &cooling), [a, c]);
    }

    #[tokio::test(start_paused = true)]
    async fn wait_without_skips_those_nodes() {
        let (near, far) = (PeerId::random(), PeerId::random());
        let finder = ChainFinder::over(36, &[(near, 0..36, 1), (far, 0..36, 9)]);
        let nodes = |chain: Chain| chain.into_iter().map(|(peer, _)| peer).collect::<Vec<_>>();
        assert_eq!(finder.find(&HashSet::new()).map(nodes), Ok(vec![near]));
        let chain = finder
            .wait_without(
                COVERAGE_WAIT,
                Duration::ZERO,
                || HashSet::from([LeftOut::Node(near)]),
                |_, _| {},
            )
            .await;
        assert_eq!(chain.map(nodes), Ok(vec![far]));
        // Without both nothing covers the model, but they are there: waiting
        // would bring no other node, so it says so at once.
        let started = tokio::time::Instant::now();
        let without_both = finder
            .wait_without(
                COVERAGE_WAIT,
                Duration::ZERO,
                || HashSet::from([LeftOut::Node(near), LeftOut::Node(far)]),
                |_, _| {},
            )
            .await;
        assert_eq!(without_both, Err(NoChain::OnlyThroughThem));
        assert_eq!(started.elapsed(), Duration::ZERO);
    }

    #[tokio::test(start_paused = true)]
    async fn waiting_leaves_out_a_node_that_fails_while_it_waits() {
        let (failed, fails_soon, survivor) = (PeerId::random(), PeerId::random(), PeerId::random());
        let finder = ChainFinder::over(
            36,
            &[
                (failed, 0..36, 1),
                (fails_soon, 0..36, 5),
                (survivor, 0..36, 9),
            ],
        );
        let nodes = |chain: Chain| chain.into_iter().map(|(peer, _)| peer).collect::<Vec<_>>();
        let cooling = Cooling::default();
        cooling.cool(failed);
        let soon = cooling.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            soon.cool(fails_soon);
        });
        let chain = finder
            .wait_without(
                COVERAGE_WAIT,
                Duration::from_secs(2),
                || cooling.without(),
                |_, _| {},
            )
            .await;
        assert_eq!(chain.map(nodes), Ok(vec![survivor]));
    }

    #[tokio::test(start_paused = true)]
    async fn a_node_left_out_still_serves_its_experts() {
        use crate::node::tests::announce;
        // The full node is a trunk and the only one with experts 0..64; the
        // other trunk holds 64..128.
        let (full, other) = (PeerId::random(), PeerId::random());
        let mut table = PeerTable::new();
        announce(&mut table, full, "m.gguf", vec![tramo(0..4, true, 0..64)]);
        announce(
            &mut table,
            other,
            "m.gguf",
            vec![tramo(0..4, true, 64..128)],
        );
        let finder = ChainFinder {
            peers: Arc::new(Mutex::new(table)),
            model: "m.gguf".into(),
            layers: 4,
            experts: 128,
            dense_layers: 0,
            coordinator: 0,
            tail: None,
            scope: Scope::Everyone,
        };
        let without = HashSet::from([LeftOut::Node(full)]);
        let nodes = |chain: Chain| chain.into_iter().map(|(peer, _)| peer).collect::<Vec<_>>();
        assert_eq!(finder.find(&without).map(nodes), Ok(vec![other]));
        let chain = finder
            .wait_without(COVERAGE_WAIT, Duration::ZERO, || without.clone(), |_, _| {})
            .await;
        assert_eq!(chain.map(nodes), Ok(vec![other]));
    }

    #[tokio::test(start_paused = true)]
    async fn waiting_gives_up_after_its_patience_and_says_what_is_missing() {
        let finder = ChainFinder {
            peers: Arc::new(Mutex::new(PeerTable::new())),
            model: "m.gguf".into(),
            layers: 2,
            experts: 0,
            dense_layers: 0,
            coordinator: 0,
            tail: None,
            scope: Scope::Everyone,
        };
        let mut heard = Vec::new();
        let started = tokio::time::Instant::now();
        let missing = finder
            .wait(COVERAGE_WAIT, Duration::ZERO, |m, _| heard.push(m.clone()))
            .await
            .unwrap_err();
        assert_eq!(missing.layers, vec![0, 1]);
        assert!(heard.iter().all(|m| *m == missing));
        assert!(started.elapsed() >= COVERAGE_WAIT);
        assert!(started.elapsed() < COVERAGE_WAIT + Duration::from_secs(1));
    }

    /// The wait says what it waits for again every [`NOTICE_EVERY`], and whether
    /// some node is taking what is missing.
    #[tokio::test(start_paused = true)]
    async fn notice_repeats_while_the_model_is_not_covered() {
        let heard_in = |taking: Vec<Tramo>| async {
            let finder = finder_of(&[], 10);
            let holdings = Holdings {
                model: "m.gguf".into(),
                tramos: vec![tramo(0..5, true, 0..0)],
                taking,
                ..Default::default()
            };
            hear(&mut lock(&finder.peers), PeerId::random(), Some(holdings));
            let started = Instant::now();
            let mut heard = Vec::new();
            let wait = finder.wait(COVERAGE_WAIT, Duration::ZERO, |_, assembling| {
                heard.push((started.elapsed(), assembling))
            });
            let _ = tokio::time::timeout(Duration::from_secs(3600), wait).await;
            heard
        };
        // Nobody takes the rest: first after NOTICE_AFTER, then every NOTICE_EVERY.
        let alone = heard_in(vec![]).await;
        assert!(alone.len() > 2, "{alone:?}");
        assert!(alone.iter().all(|(_, assembling)| !assembling));
        let gap = alone[1].0 - alone[0].0;
        assert!(gap >= NOTICE_EVERY && gap < NOTICE_EVERY + Duration::from_secs(1));
        // A node taking what is missing: the network is assembling it.
        let taken = heard_in(vec![tramo(5..7, true, 0..0)]).await;
        assert!(taken.len() > 1);
        assert!(taken.iter().all(|(_, assembling)| *assembling));
    }

    /// A node that announces one layer more of `m.gguf` every minute, up to `until`.
    fn growing(peers: Arc<Mutex<PeerTable>>, until: u32) -> tokio::task::JoinHandle<()> {
        use crate::node::tests::announce;
        let node = PeerId::random();
        tokio::spawn(async move {
            for n in 1..=until {
                tokio::time::sleep(Duration::from_secs(60)).await;
                announce(
                    &mut lock(&peers),
                    node,
                    "m.gguf",
                    vec![tramo(0..n, true, 0..0)],
                );
            }
        })
    }

    #[tokio::test(start_paused = true)]
    async fn the_client_waits_while_the_network_is_switching() {
        let minutes = |d: Duration| d.as_secs() / 60;
        let wait = |layers, until| async move {
            let finder = finder_of(&[], layers);
            let growing = growing(finder.peers.clone(), until);
            let started = Instant::now();
            let found = finder.wait(COVERAGE_WAIT, Duration::ZERO, |_, _| {}).await;
            growing.abort();
            (found.map(|chain| chain.len()), minutes(started.elapsed()))
        };
        let guard = Duration::from_secs(3600);
        // The network assembles the model in 10 minutes: past COVERAGE_WAIT, it waits.
        let assembled = tokio::time::timeout(guard, wait(10, 10)).await.unwrap();
        assert_eq!(assembled, (Ok(1), 10));
        // It stops halfway: COVERAGE_WAIT after the last change, it gives up.
        let (found, after) = tokio::time::timeout(guard, wait(10, 4)).await.unwrap();
        assert!(found.is_err());
        assert_eq!(after, 4 + minutes(COVERAGE_WAIT));
        // Never done: it gives up at SWITCH_WAIT.
        let (found, after) = tokio::time::timeout(guard, wait(100, 100)).await.unwrap();
        assert!(found.is_err());
        assert_eq!(after, minutes(SWITCH_WAIT));
    }

    /// A node taking what the network lacks keeps a client waiting up to
    /// [`SWITCH_WAIT`]; one taking only what the network has does not.
    #[tokio::test(start_paused = true)]
    async fn only_taking_what_is_missing_keeps_a_client_waiting() {
        for (taking, disk_taking, waits) in [
            (vec![tramo(0..5, true, 0..0)], vec![0..2], COVERAGE_WAIT),
            (vec![tramo(5..7, true, 0..0)], vec![], SWITCH_WAIT),
            (vec![], vec![8..10], SWITCH_WAIT),
        ] {
            let holdings = Holdings {
                model: "m.gguf".into(),
                tramos: vec![tramo(0..5, true, 0..0)],
                taking,
                disk_taking,
                ..Default::default()
            };
            let finder = finder_of(&[], 10);
            hear(&mut lock(&finder.peers), PeerId::random(), Some(holdings));
            let started = Instant::now();
            let wait = finder.wait(COVERAGE_WAIT, Duration::ZERO, |_, _| {});
            let found = tokio::time::timeout(Duration::from_secs(3600), wait)
                .await
                .unwrap();
            assert_eq!(found.unwrap_err().layers, (5..10).collect::<Vec<_>>());
            let waited = started.elapsed();
            assert!(
                waited >= waits && waited < waits + Duration::from_secs(1),
                "{waited:?}"
            );
        }
    }

    /// A node that announces again and again what it holds of `m.gguf`, every 30 s,
    /// with a new speed each time: nothing that brings the model closer.
    fn restless(peers: Arc<Mutex<PeerTable>>) -> tokio::task::JoinHandle<()> {
        let node = PeerId::random();
        tokio::spawn(async move {
            for micros in 1..u32::MAX {
                let holdings = Holdings {
                    model: "m.gguf".into(),
                    tramos: vec![tramo(0..5, true, 0..0)],
                    layer_micros: micros,
                    ..Default::default()
                };
                hear(&mut lock(&peers), node, Some(holdings));
                tokio::time::sleep(Duration::from_secs(30)).await;
            }
        })
    }

    #[tokio::test(start_paused = true)]
    async fn a_gap_that_stays_is_given_up_whatever_else_nodes_announce() {
        let finder = finder_of(&[], 10);
        let restless = restless(finder.peers.clone());
        let started = Instant::now();
        let wait = finder.wait(COVERAGE_WAIT, Duration::ZERO, |_, _| {});
        let found = tokio::time::timeout(Duration::from_secs(3600), wait)
            .await
            .unwrap();
        restless.abort();
        assert_eq!(found.unwrap_err().layers, (5..10).collect::<Vec<_>>());
        assert!(started.elapsed() < COVERAGE_WAIT + Duration::from_secs(1));
    }

    /// `peer` serves `tramos` of `m.gguf`, `micros` per layer, offering `offer`,
    /// at `ms` of latency.
    fn serving(
        finder: &ChainFinder,
        peer: PeerId,
        tramos: Vec<Tramo>,
        micros: u32,
        offer: u32,
        ms: u64,
    ) {
        let holdings = Holdings {
            model: "m.gguf".into(),
            tramos,
            layer_micros: micros,
            offer,
            ..Default::default()
        };
        let mut table = lock(&finder.peers);
        hear(&mut table, peer, Some(holdings));
        crate::node::tests::rtt(&mut table, peer, ms);
    }

    #[test]
    fn a_node_holding_the_whole_model_coordinates_first_then_the_fastest_of_the_chain() {
        let finder = ChainFinder::over(10, &[]);
        let [gpu, cpu, far, slow_half, fast_half, idle] = [(); 6].map(|_| PeerId::random());
        // Two hold it whole: the GPU is faster per layer, though farther.
        serving(&finder, cpu, vec![tramo(0..10, true, 0..0)], 3000, 0, 2);
        serving(&finder, gpu, vec![tramo(0..10, true, 0..0)], 500, 0, 10);
        // Far enough that the CPU next door is faster for a token.
        serving(&finder, far, vec![tramo(0..10, true, 0..0)], 500, 0, 100);
        // Two halves of a chain, and a node holding layers the chain does not use.
        serving(
            &finder,
            slow_half,
            vec![tramo(0..5, true, 0..0)],
            4000,
            0,
            1,
        );
        serving(
            &finder,
            fast_half,
            vec![tramo(5..10, true, 0..0)],
            1000,
            0,
            1,
        );
        serving(&finder, idle, vec![tramo(2..4, true, 0..0)], 100, 9, 1);
        // Another model's node is no coordinator of this one.
        let other = PeerId::random();
        crate::node::tests::announce(
            &mut lock(&finder.peers),
            other,
            "x.gguf",
            vec![tramo(0..10, true, 0..0)],
        );
        assert_eq!(finder.coordinators()[..3], [gpu, cpu, far]);
        assert!(!finder.coordinators().contains(&other));

        // Without the whole ones: the chain's, fastest per layer first; then the rest.
        for whole in [gpu, cpu, far] {
            hear(&mut lock(&finder.peers), whole, None);
        }
        assert_eq!(finder.coordinators(), [fast_half, slow_half, idle]);
    }

    /// `peer` announces `tramos` of `m.gguf` with `ram` units of RAM, `offer` units
    /// on offer, `micros` per layer and `ms` away.
    fn with_ram(
        finder: &ChainFinder,
        peer: PeerId,
        tramos: Vec<Tramo>,
        (ram, offer): (u32, u32),
        (micros, ms): (u32, u64),
    ) {
        let holdings = Holdings {
            model: "m.gguf".into(),
            tramos,
            layer_micros: micros,
            offer,
            ram,
            ..Default::default()
        };
        let mut table = lock(&finder.peers);
        hear(&mut table, peer, Some(holdings));
        crate::node::tests::rtt(&mut table, peer, ms);
    }

    #[test]
    fn those_who_can_coordinate_are_asked_first() {
        // A coordinator needs four units of RAM.
        let finder = ChainFinder {
            coordinator: offer_bytes(4),
            ..ChainFinder::over(10, &[])
        };

        // Rank 1, the chain: the same time per layer, the weak one nearer.
        let [weak, able] = [(); 2].map(|_| PeerId::random());
        with_ram(
            &finder,
            weak,
            vec![tramo(0..5, true, 0..0)],
            (1, 0),
            (1000, 1),
        );
        with_ram(
            &finder,
            able,
            vec![tramo(5..10, true, 0..0)],
            (5, 0),
            (1000, 9),
        );
        assert_eq!(finder.coordinators(), [able, weak]);

        // Rank 2, the others: the host of the coordinator first, then the rest
        // that can coordinate, then those that cannot, however much they offer.
        let finder = ChainFinder {
            coordinator: offer_bytes(4),
            ..ChainFinder::over(10, &[])
        };
        let [weak, able, host] = [(); 3].map(|_| PeerId::random());
        with_ram(
            &finder,
            weak,
            vec![tramo(0..3, true, 0..0)],
            (1, 99),
            (0, 1),
        );
        with_ram(&finder, able, vec![tramo(0..3, true, 0..0)], (5, 2), (0, 1));
        with_ram(&finder, host, vec![tramo(0..3, true, 0..0)], (9, 1), (0, 1));
        assert_eq!(finder.coordinators(), [host, able, weak]);
    }

    /// A node that only takes pieces cannot coordinate (`Held::holds_any`), however
    /// much RAM it has: it is no host, and the largest of those that serve is.
    #[test]
    fn only_a_node_that_serves_can_be_the_host_of_the_coordinator() {
        let finder = ChainFinder {
            coordinator: offer_bytes(4),
            ..ChainFinder::over(10, &[])
        };
        let [weak, able, host, taker] = [(); 4].map(|_| PeerId::random());
        with_ram(
            &finder,
            weak,
            vec![tramo(0..3, true, 0..0)],
            (1, 99),
            (0, 1),
        );
        with_ram(&finder, able, vec![tramo(0..3, true, 0..0)], (5, 2), (0, 1));
        with_ram(&finder, host, vec![tramo(0..3, true, 0..0)], (9, 1), (0, 1));
        // The biggest PC is still downloading its pieces: it announces them as taken.
        let holdings = Holdings {
            model: "m.gguf".into(),
            taking: vec![tramo(3..6, true, 0..0)],
            ram: 20,
            ..Default::default()
        };
        hear(&mut lock(&finder.peers), taker, Some(holdings));
        assert_eq!(finder.coordinators(), [host, able, weak]);
    }

    /// The host of the coordinator is the one that left room for it: asked first
    /// among the nodes of the chain too, before the faster ones.
    #[test]
    fn the_host_is_asked_first_even_in_the_fastest_chain() {
        let finder = ChainFinder {
            coordinator: offer_bytes(4),
            ..ChainFinder::over(10, &[])
        };
        let [fast, host] = [(); 2].map(|_| PeerId::random());
        with_ram(
            &finder,
            fast,
            vec![tramo(0..5, true, 0..0)],
            (5, 0),
            (1000, 1),
        );
        with_ram(
            &finder,
            host,
            vec![tramo(5..10, true, 0..0)],
            (9, 0),
            (3000, 1),
        );
        assert_eq!(finder.coordinators(), [host, fast]);
    }

    #[test]
    fn the_shape_of_a_model_comes_from_its_manifest() {
        use crate::models::ModelId;
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let qwen = ChainFinder::of_manifest(peers.clone(), ModelId::Qwen3_4b);
        assert_eq!((qwen.layers, qwen.experts), (36, 0));
        assert_eq!(qwen.model, Manifest::builtin(ModelId::Qwen3_4b).model);
        assert!(qwen.coordinator > 0);
        let glm = ChainFinder::of_manifest(peers, ModelId::Glm47Flash);
        assert_eq!((glm.layers, glm.experts, glm.dense_layers), (47, 64, 1));
    }

    fn chain_nodes(finder: &ChainFinder) -> Vec<PeerId> {
        let chain = finder.find(&HashSet::new()).unwrap();
        chain.iter().map(|(peer, _)| *peer).collect()
    }

    #[test]
    fn a_closed_chain_takes_only_listed_nodes() {
        let [a, b, outsider] = [(); 3].map(|_| PeerId::random());
        let nodes = [(a, 0..2, 50), (b, 2..4, 50), (outsider, 0..4, 1)];
        let finder = ChainFinder::over(4, &nodes);
        assert_eq!(chain_nodes(&finder), [outsider]);
        let closed = finder.within(&Scope::only([a, b]));
        assert_eq!(chain_nodes(&closed), [a, b]);
        // Nothing opens it again, and the finder it came from stays as it was.
        assert_eq!(chain_nodes(&closed.within(&Scope::Everyone)), [a, b]);
        assert_eq!(
            chain_nodes(&finder.within(&Scope::except([outsider]))),
            [a, b]
        );
        assert_eq!(chain_nodes(&finder), [outsider]);
    }

    #[test]
    fn coverage_counts_only_listed_nodes() {
        let [a, outsider] = [(); 2].map(|_| PeerId::random());
        let finder = ChainFinder::over(4, &[(a, 0..2, 1), (outsider, 2..4, 1)]);
        assert!(finder.covered() && finder.covered_in_memory());
        let closed = finder.within(&Scope::only([a]));
        assert!(!closed.covered() && !closed.covered_in_memory());
        let missing = closed.find(&HashSet::new()).unwrap_err();
        assert_eq!(missing.layers, [2, 3]);
        assert_eq!(closed.coordinators(), [a]);
    }

    /// The host of the coordinator is picked among the listed, not left without
    /// one because a bigger PC outside the list would be it.
    #[test]
    fn the_host_is_picked_among_listed_nodes() {
        let finder = ChainFinder {
            coordinator: offer_bytes(4),
            ..ChainFinder::over(10, &[])
        };
        let [able, host, outsider] = [(); 3].map(|_| PeerId::random());
        with_ram(&finder, able, vec![tramo(0..3, true, 0..0)], (5, 2), (0, 1));
        with_ram(&finder, host, vec![tramo(0..3, true, 0..0)], (9, 1), (0, 1));
        let big = vec![tramo(0..3, true, 0..0)];
        with_ram(&finder, outsider, big, (20, 1), (0, 1));
        let closed = finder.within(&Scope::only([able, host]));
        assert_eq!(closed.coordinators(), [host, able]);
    }

    #[tokio::test]
    async fn a_replacement_stays_in_the_list() {
        let [first, listed, outsider] = [(); 3].map(|_| PeerId::random());
        let nodes = [(first, 0..4, 1), (listed, 0..4, 50), (outsider, 0..4, 2)];
        let closed = ChainFinder::over(4, &nodes).within(&Scope::only([first, listed]));
        assert_eq!(chain_nodes(&closed), [first]);
        let cooling = Cooling::default();
        cooling.cool(first);
        let mut turn = crate::remote::TurnState::avoiding(cooling);
        let chain = turn
            .rechoose(&closed, 1, crate::remote::Recomputed::ChainBroke)
            .await
            .unwrap();
        let replaced: Vec<PeerId> = chain.iter().map(|hop| hop.peer).collect();
        assert_eq!(replaced, [listed]);
    }
}
