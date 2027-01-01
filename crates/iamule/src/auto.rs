//! An automatic node (design 5.3 and 5.6): it chooses which pieces of a model to hold,
//! fetches and loads them, and follows the memory the PC can spare while it runs.
//!
//! `decide` is the pure step: given the memory and the network, what to do. The
//! `Adjuster` samples the memory every few seconds and carries the decision out
//! through the node's work queue (`node::Job`), announcing in the order that keeps
//! peers from asking for what is gone.

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use candle_core::Device;
use candle_core::quantized::{QTensor, gguf_file};
use iamule_control::{Idle, Level, LoadProgress, Startup};
use iamule_model::{
    CHUNK, ExpertBank, Layout, ModelConfig, PieceId, Stage, StageSpec, TensorSource,
};
use iamule_net::{Holdings, NetEvent, Next, NodeHandle, PeerId, Scope, Tramo};
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, error, info, warn};

use crate::catalogue::display_name;
use crate::chain::ChainFinder;
use crate::choose::{self, Budget, Coverage};
use crate::client::{self, Downloads};
use crate::coordinate::Source;
use crate::drain::DRAIN_PATIENCE;
use crate::engine;
use crate::image_encoder;
use crate::ladder::Ceiling;
use crate::ladder::{
    ALL_RUNGS, Choice, Ladder, Offer, Rung, Split, Waits, moved_by, offer_bytes, offer_moved,
    offer_units,
};
use crate::load_progress::Counted;
use crate::local_gguf::{Shelf, Stopped};
use crate::manifest::Manifest;
use crate::memory::{self, Adjust, Footprint, Hysteresis, Meter, Unreadable};
use crate::node::{
    CacheMemory, CacheNeed, CacheStatus, DiskReads, DiskRuns, DiskTramo, GpuCacheMemory, Held,
    InjectedRtt, Job, Measure, Shared, current, lock, run_node,
};
use crate::own_peers::scope_of;
use crate::peers::{
    Network, PeerTable, Preparing, describe, describe_with_gpu, peer_key, render_network,
    show_layers,
};
use crate::pieces::{NetPieces, PeerFailures};
use crate::store::{self, PeerPieces, PieceStore, StoreSource};
use crate::transfers::{self, Kind, Purpose, StopReason, Why};

mod gpu;
mod handover;
mod prepare;
use gpu::{Combined, GpuMemory, combine};
pub use gpu::{GpuSide, Placement, decide_gpu_shrink};

/// Everything the node weighs when its memory is off target.
pub struct Situation<'a> {
    pub layout: &'a Layout,
    pub model: &'a str,
    pub me: PeerId,
    /// What the other peers serve, rivals left out (`choose`'s contract): the only
    /// copies the node may rely on, so the only ones that let it shed.
    pub coverage: &'a Coverage,
    /// What the other peers, rivals left out, are taking: still to be served, so
    /// the node does not choose it, but no reason to shed what it serves.
    pub taking: &'a Coverage,
    pub rivals: &'a [(PeerId, Holdings)],
    /// What the node holds now.
    pub mine: &'a Holdings,
    pub footprint: Footprint,
    /// The node's own memory now, real bytes.
    pub own: u64,
    /// Bytes the sessions' caches take (`Sessions::bytes`).
    pub caches: u64,
    /// Bytes of those a trim may drop: the caches of no turn in progress.
    pub droppable: u64,
    /// Piece bytes the disk can hold.
    pub disk: u64,
    /// Real bytes running the node's disk tramo takes (`disk_work_bytes × factor`;
    /// 0 without one): they come out of the target before it is shared out.
    pub disk_work: u64,
    /// What the network's reserved conversations take of this node's RAM.
    pub reserve: Reserve,
    /// Piece bytes the node's GPU may take (`GpuMemory::room`; 0 without one): every
    /// piece budget is what the RAM holds and the part of this the layers actually
    /// take (design 5.2). `footprint`, `own` and the targets are the RAM's.
    pub gpu: u64,
}

impl Situation<'_> {
    /// The piece bytes the RAM holds of `h`: those its trunk does not run on the GPU.
    fn in_ram(&self, h: &Holdings) -> u64 {
        let on_gpu = Placement::of(self.layout, h, self.gpu).gpu_bytes(self.layout, h);
        choose::bytes(self.layout, h) - on_gpu
    }
}

/// What the node does about its memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Change {
    Hold,
    /// Let caches go until they fit in their cache memory (`shrink_cache_memory`, in
    /// the order of the admission policy), then hold `keep`: `mine`, or less of it.
    Shrink(Holdings),
    /// Take more: hold this (everything held now and more).
    Grow(Holdings),
}

/// What to do on `adjust` (design 5.6, and 5.2.1 of plan 3), with no side effects.
///
/// - `Shrink(target)`: the caches go first; if those a trim may drop (not of a turn in
///   progress) are not enough to bring own memory down to `target`, the pieces
///   `choose::shed` picks go too, down to what the target leaves next to the caches
///   that stay. The PC wins: only copies too.
/// - `Grow(target)`: coverage first. Pieces the network lacks (rules 1 and 2 of
///   `choose`) may take the whole piece budget next to the caches (and no more than the
///   disk holds); duplicates (rule 3) only what leaves `CACHE_RESERVE` of the target to
///   caches, or what the caches take if more ([`Budget`]). What is held over the whole
///   budget is shed (the factor was measured higher), and duplicates held over the
///   reserved one are given back (`choose::shed_spares`), never the only copy of a
///   piece. That is a `Shrink`; otherwise `choose` adds to what is held, or `Hold`.
///   A grow never drops and a shrink never adds, and deciding again on the result of
///   either holds: `choose` never takes duplicates past the reserved budget, and
///   `shed_spares` only gives back what is past it.
///
/// Running a disk tramo, every target is taken as `disk_work` less (design 5.3). With
/// a GPU, every piece budget is the RAM's and what the layers take of the GPU's room
/// (`s.gpu`) together: the rest of the GPU's room is no budget for more RAM ([`apart`]).
pub fn decide(adjust: Adjust, s: &Situation) -> Change {
    let change = apart(s, |s| decide_together(adjust, s));
    if !s.layout.is_loop() {
        return change;
    }
    whole_change(s.layout, change, s.mine)
}

/// `change` for an indivisible model: held whole or not at all, since half of its
/// trunk serves nobody. A grow that would end up holding less than now (the node has
/// part of the trunk and `want` is neither all nor what it has) is a shrink.
fn whole_change(layout: &Layout, change: Change, mine: &Holdings) -> Change {
    let held = choose::pieces(layout, mine);
    match change {
        Change::Grow(want) => {
            let want = whole_or_nothing(layout, want, mine, &held);
            let wanted = choose::pieces(layout, &want);
            if wanted == held {
                Change::Hold
            } else if wanted.is_superset(&held) {
                Change::Grow(want)
            } else {
                Change::Shrink(want)
            }
        }
        Change::Shrink(keep) => Change::Shrink(whole_or_nothing(layout, keep, mine, &held)),
        Change::Hold => Change::Hold,
    }
}

/// `want` if it holds every piece of an indivisible model or nothing more than
/// `mine` does (`held` are its pieces); else nothing of it.
fn whole_or_nothing(
    layout: &Layout,
    want: Holdings,
    mine: &Holdings,
    held: &BTreeSet<PieceId>,
) -> Holdings {
    let wanted = choose::pieces(layout, &want);
    let everything = layout
        .pieces
        .keys()
        .filter(|piece| matches!(piece, PieceId::Trunk(_) | PieceId::Expert { .. }))
        .count();
    if wanted.len() == everything || wanted == *held {
        want
    } else {
        Holdings {
            tramos: Vec::new(),
            ..mine.clone()
        }
    }
}

/// `decide` on `s`; if what it would hold then puts less on the GPU than the GPU's room,
/// decided again counting only that much of the GPU: what does not go there, a helper's
/// experts or a trunk too short, is in RAM, and the two budgets add up only as far as
/// the GPU takes ([`Placement::of`]).
fn apart(s: &Situation, decide: impl Fn(&Situation) -> Change) -> Change {
    let change = decide(s);
    let held = match &change {
        Change::Shrink(h) | Change::Grow(h) => h,
        Change::Hold => s.mine,
    };
    let on_gpu = Placement::of(s.layout, held, s.gpu).gpu_bytes(s.layout, held);
    if on_gpu >= s.gpu {
        change
    } else {
        decide(&Situation { gpu: on_gpu, ..*s })
    }
}

/// [`decide`], counting the RAM's room and the GPU's together.
fn decide_together(adjust: Adjust, s: &Situation) -> Change {
    let cached = s.caches;
    let reserved = |target: u64| target.saturating_sub(s.disk_work);
    let adjust = match adjust {
        Adjust::Hold => Adjust::Hold,
        Adjust::Grow(target) => Adjust::Grow(reserved(target)),
        Adjust::Shrink(target) => Adjust::Shrink(reserved(target)),
    };
    match adjust {
        Adjust::Hold => Change::Hold,
        Adjust::Shrink(target) => {
            let excess = s.own.saturating_sub(target);
            if excess == 0 {
                return Change::Hold;
            }
            if s.droppable >= excess {
                return Change::Shrink(s.mine.clone());
            }
            // Every cache that may go is gone: what the turns in progress leave of
            // the target is for pieces.
            let budget = s
                .footprint
                .piece_budget(target, cached.saturating_sub(s.droppable));
            let budget = budget + s.gpu;
            Change::Shrink(choose::shed(s.layout, s.coverage, s.model, s.mine, budget))
        }
        Adjust::Grow(target) => {
            // The coordinator's bytes come out of the target whole (below): loaded, the
            // caches count them too, and that must not take them twice.
            let sessions = cached.saturating_sub(s.reserve.coordinating.min(s.reserve.coordinator));
            let reserve = ((target as f64 * memory::CACHE_RESERVE) as u64).max(sessions);
            let held = choose::bytes(s.layout, s.mine);
            // A factor raised after a cancelled load is a guess about what more would
            // cost, not a measurement of what is held: nothing is let go.
            // The disk bounds what may be taken, never what is already in RAM:
            // its floor is what is held. A guessed factor still keeps it all until
            // it is measured again (below), not only because the disk is small.
            let limit = |room: u64| {
                let budget = room.min(s.disk.max(held));
                if s.footprint.guessed {
                    budget.max(held)
                } else {
                    budget
                }
            };
            // The coordinator's room is not for pieces; each piece keeps its cache, and
            // the caches alive count inside that reserve (the GPU's cover their own).
            let next_to = |caches| {
                limit(s.footprint.node_room(
                    target,
                    s.reserve.coordinator,
                    caches,
                    s.reserve.cache_per_piece,
                    s.gpu,
                ))
            };
            let budget = Budget {
                cover: next_to(sessions),
                spare: next_to(reserve),
            };
            // The reserve is for duplicates to give back, not for the only copy of a
            // piece: only real pressure (the shrink) lets that go, so the pieces are
            // shed by the budget without the reserve, and the duplicates by the one with.
            let hard = limit(s.footprint.piece_budget(target, cached) + s.gpu);
            let pieces = choose::pieces(s.layout, s.mine);
            let kept = choose::shed(s.layout, s.coverage, s.model, s.mine, hard);
            let kept = choose::shed_spares(s.layout, s.coverage, s.model, &kept, budget.spare);
            if choose::pieces(s.layout, &kept) != pieces {
                return Change::Shrink(kept);
            }
            // Holding more than the reserving budget (sole copies it may not give back),
            // it takes nothing more: `choose` adds to what is held, never trades it.
            let budget = Budget {
                cover: budget.cover.max(held),
                spare: budget.spare.max(held),
            };
            let seen = choose::Seen::new(s.coverage, s.taking, s.rivals);
            let want = choose::choose(s.layout, &seen, s.model, s.mine, budget, s.me);
            if choose::pieces(s.layout, &want) == pieces {
                Change::Hold
            } else {
                Change::Grow(want)
            }
        }
    }
}

/// `decide` for a node that runs a disk tramo (`s.disk_work` > 0). When keeping the
/// tramo would shed RAM pieces and letting it go keeps more of them, it goes (RAM comes
/// first, design 5.3): the change without it, and `true`. Otherwise the change with
/// it, and `false`: a disk tramo that would save no RAM piece stays.
pub fn decide_with_disk(adjust: Adjust, s: &Situation) -> (Change, bool) {
    with_disk(s, |s| decide(adjust, s))
}

/// The change `decide` makes, with the disk tramo or without it (`decide_with_disk`).
fn with_disk(s: &Situation, decide: impl Fn(&Situation) -> Change) -> (Change, bool) {
    let change = decide(s);
    let held = choose::pieces(s.layout, s.mine);
    let kept = |change: &Change| match change {
        Change::Shrink(keep) => choose::pieces(s.layout, keep),
        Change::Hold | Change::Grow(_) => held.clone(),
    };
    if s.disk_work == 0 || kept(&change) == held {
        return (change, false);
    }
    let without = decide(&Situation { disk_work: 0, ..*s });
    if kept(&without) == kept(&change) {
        (change, false)
    } else {
        (without, true)
    }
}

/// The cache memory of a shrink to `keep` on `target`: what the target leaves next
/// to the process and `keep` (design 5.2.1). When only caches go, no more than what
/// is held less the measured excess either: the footprint is an estimate, and a
/// shrink that trimmed by it alone could free nothing and repeat at every sample.
pub fn shrink_cache_memory(s: &Situation, target: u64, keep: &Holdings) -> u64 {
    let target = target.saturating_sub(s.disk_work);
    let memory = s.footprint.cache_memory(target, s.in_ram(keep));
    if choose::pieces(s.layout, keep) == choose::pieces(s.layout, s.mine) {
        memory.min(s.caches.saturating_sub(s.own.saturating_sub(target)))
    } else {
        memory
    }
}

/// How long after its start a node waits before it first takes a disk tramo (design
/// 5.3): the RAM of the network is shared out first, then its disks. Changes in RAM
/// do not restart the wait.
pub const DISK_AFTER: Duration = Duration::from_secs(120);
/// Set to `0` to keep this node from running any layer from disk. Any other value,
/// including an unset variable, leaves disk layers enabled.
const DISK_VAR: &str = "IAMULE_DISK";

/// How many times in a row building the disk tramos may fail, with none served, before
/// the node announces that it cannot run layers from disk. A failure can be transient
/// (memory, GPU), so the first ones are tried again after `retry`.
const DISK_BUILD_TRIES: u32 = 3;

/// Whether the setting of [`DISK_VAR`] lets the node use disk layers.
fn disk_enabled(value: Option<&str>) -> bool {
    value != Some("0")
}

/// Everything the node weighs about its disk tramos.
pub struct DiskSituation<'a> {
    pub layout: &'a Layout,
    pub me: PeerId,
    /// What the other peers hold, rivals left out (`choose::disk_tramos`'s contract).
    pub others: &'a [Holdings],
    pub rivals: &'a [(PeerId, Holdings)],
    /// What the node holds, with the disk tramos it is taking (`disk_taking`).
    pub mine: &'a Holdings,
    /// Piece bytes the disk tramos may take between them ([`disk_room`]).
    pub disk_room: u64,
    /// A grow in RAM is under way: the node takes no disk tramo while it has none.
    pub growing: bool,
    /// Less than `disk_after` since its start, or `retry` since a failed take or one
    /// let go, has passed: the node takes nothing more on disk, but follows a take
    /// under way.
    pub cooling: bool,
}

/// What the node does about its disk tramos (at most three: before and after its
/// trunk, and one detached from it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiskChange {
    Hold,
    /// Fetch the pieces of these tramos, then run them from disk instead of what it
    /// runs now (if anything: always less than these). Taking others, take these
    /// instead.
    Take(Vec<Range<u32>>),
    /// Run only these of what it runs from disk (perhaps none) from now on.
    Shrink(Vec<Range<u32>>),
    /// Stop taking the disk tramos under way: the node wants none, or no more than it
    /// runs.
    Stop,
}

/// What to do about the disk tramos (design 5.3, red estable 5.4), with no side
/// effects, given what `choose::disk_tramos` says the node should run (`want`,
/// [`DiskSituation::wanted`]).
///
/// - Layers it runs that it should not (someone holds them in RAM now, or the disk has
///   no room for them) go at once: `Shrink`, whether its RAM is still or not.
/// - A take under way whose layers changed (its trunk grew or shrank, someone took
///   some in RAM) follows them at once: `Take` of the new ones, which reuses what was
///   fetched. Wanting none, or only what it runs: `Stop`.
/// - Otherwise nothing is taken while it is `cooling`. Disk tramos it runs that should
///   grow (a gap beside its trunk grew, or opened on its other side) grow at once:
///   `Take`. The first ones only once no grow is under way in RAM: `Take`.
///
/// Following a take under way and growing tramos it runs do not wait for a grow in
/// RAM to end, by design: the disk bridges the gap while the RAM settles.
///
/// Disk layers run on the CPU, whether the node's trunk runs on a GPU or not.
pub fn decide_disk(s: &DiskSituation, want: Vec<Range<u32>>) -> DiskChange {
    let runs = &s.mine.disk;
    let kept = wanted_of(runs, &want);
    if kept != *runs {
        return DiskChange::Shrink(kept);
    }
    // Here what it runs, if anything, is all wanted.
    if !s.mine.disk_taking.is_empty() {
        return if want == s.mine.disk_taking {
            DiskChange::Hold
        } else if !want.is_empty() && want != *runs {
            DiskChange::Take(want)
        } else {
            DiskChange::Stop
        };
    }
    if !want.is_empty() && want != *runs && !s.cooling && (!runs.is_empty() || !s.growing) {
        DiskChange::Take(want)
    } else {
        DiskChange::Hold
    }
}

impl DiskSituation<'_> {
    /// What `choose::disk_tramos` says the node should run.
    fn wanted(&self) -> Vec<Range<u32>> {
        let (mine, others, rivals) = (self.mine, self.others, self.rivals);
        choose::disk_tramos(self.layout, mine, others, self.me, rivals, self.disk_room)
    }
}

/// When a new detached tramo, first wanted at `first`, may be taken: `wait` (the
/// disk wait of a node that starts) after that, and after the holdings of the
/// latest node glued to it last changed (`glued`). A node glued to the gap that
/// just came, or just moved there, has the first chance at it: it takes it glued
/// once its own disk wait is over, if it can.
fn detached_due(first: Instant, glued: Option<Instant>, wait: Duration) -> Instant {
    glued.map_or(first, |glued| glued.max(first)) + wait
}

/// Whether `tramo`, wanted by `mine` (with what it is taking), is detached from its
/// trunk and new: it neither runs nor is taking any of it.
fn new_detached(mine: &Holdings, tramo: &Range<u32>) -> bool {
    choose::detached(mine, tramo) && !choose::disks(mine).any(|d| choose::overlaps(d, tramo))
}

/// What of the disk tramos `runs` is in `want`: for each wanted tramo, the largest
/// part of one it runs, so never more tramos than wanted.
fn wanted_of(runs: &[Range<u32>], want: &[Range<u32>]) -> Vec<Range<u32>> {
    (want.iter())
        .filter_map(|w| {
            (runs.iter())
                .map(|r| r.start.max(w.start)..r.end.min(w.end))
                .filter(|kept| !kept.is_empty())
                .max_by_key(|kept| kept.len())
        })
        .collect()
}

/// The piece bytes the disk tramos may take: the disk budget less the pieces the store
/// keeps for other uses (`kept`: what the node holds or is taking in RAM, and the
/// client's). The disk tramos never take their room (design 5.3). Their own pieces
/// already stored are in the budget, and not in `kept`.
pub fn disk_room(layout: &Layout, budget: u64, kept: &BTreeSet<PieceId>) -> u64 {
    let kept: u64 = kept.iter().map(|id| layout.piece_bytes(id)).sum();
    budget.saturating_sub(kept)
}

/// Every piece of whole layers `layers`: trunk and every expert that exists.
fn layer_pieces(layout: &Layout, layers: &Range<u32>) -> BTreeSet<PieceId> {
    let whole = Holdings {
        tramos: vec![Tramo {
            layers: layers.clone(),
            trunk: true,
            experts: 0..layout.experts,
        }],
        ..Default::default()
    };
    choose::pieces(layout, &whole)
}

/// The pieces the store keeps whatever its budget: those of `ram` (held or being
/// taken in RAM), of the disk tramos in `disk` (run or being taken), and those a
/// client on this PC uses from the same store, if `stored`: the model's first and
/// last step, and the MTP layer it drafts with.
fn store_keeps<'a>(
    layout: &Layout,
    ram: impl IntoIterator<Item = &'a Holdings>,
    disk: impl IntoIterator<Item = &'a Range<u32>>,
    stored: impl Fn(&PieceId) -> bool,
) -> BTreeSet<PieceId> {
    let mut keep: BTreeSet<PieceId> = ram
        .into_iter()
        .flat_map(|h| choose::pieces(layout, h))
        .collect();
    keep.extend(disk.into_iter().flat_map(|d| layer_pieces(layout, d)));
    let client_pieces = [PieceId::Ends, PieceId::Mtp]
        .into_iter()
        .chain(layout.ple_pieces());
    keep.extend(client_pieces.filter(stored));
    keep
}

/// Trims the stored pieces to `budget` (`memory::disk_budget`) less the bytes of
/// `fetching` not stored yet, never one in `keep`. Run before a fetch, so what it
/// brings fits in the budget instead of landing on top of stale pieces. The pieces
/// of the other models of the ladder (`others`, the least capable first) go before
/// any of `store`'s (`store::evict_other_models`). Returns the bytes `others` take then.
fn make_room(
    store: &PieceStore,
    others: &[Arc<PieceStore>],
    layout: &Layout,
    budget: u64,
    keep: &BTreeSet<PieceId>,
    fetching: &BTreeSet<PieceId>,
) -> Result<u64> {
    let coming: u64 = fetching
        .iter()
        .filter(|id| !store.has(id))
        .map(|id| layout.piece_bytes(id))
        .sum();
    let room = budget.saturating_sub(coming);
    let others = store::evict_other_models(others, room.saturating_sub(store.disk_bytes()))?;
    store.evict_until(room.saturating_sub(others), keep)?;
    Ok(others)
}

/// `h`'s disk tramos less the layers its trunk holds in RAM, those left empty gone: a
/// trunk that grew into a disk tramo runs those layers, and no layer is both.
fn disk_beside_trunk(h: &Holdings) -> Vec<Range<u32>> {
    let trunks: Vec<&Range<u32>> = choose::trunks(h).collect();
    (h.disk.iter())
        .map(|disk| {
            let mut disk = disk.clone();
            for trunk in &trunks {
                if trunk.start <= disk.start && disk.start < trunk.end {
                    disk.start = trunk.end;
                }
                if trunk.start < disk.end && disk.end <= trunk.end {
                    disk.end = trunk.start;
                }
            }
            disk
        })
        .filter(|disk| disk.start < disk.end)
        .collect()
}

/// `disk` less the tramo `mine` needs least, in the order `choose::disk_tramos` gives
/// them room (`choose::disk_order`). `None` with one tramo or none.
fn fewer(mine: &Holdings, disk: &[Range<u32>]) -> Option<Vec<Range<u32>>> {
    if disk.len() < 2 {
        return None;
    }
    let least = (0..disk.len()).max_by_key(|&i| choose::disk_order(mine, &disk[i]))?;
    let mut fewer = disk.to_vec();
    fewer.remove(least);
    Some(fewer)
}

/// `disk` if it `fits`; otherwise without the tramos `mine` needs least ([`fewer`])
/// until the rest does, or none.
fn trim_to_fit(
    mine: &Holdings,
    mut disk: Vec<Range<u32>>,
    fits: impl Fn(&[Range<u32>]) -> bool,
) -> Vec<Range<u32>> {
    while !disk.is_empty() && !fits(&disk) {
        disk = fewer(mine, &disk).unwrap_or_default();
    }
    disk
}

/// The real bytes of cache a chunk of positions (`CHUNK`, a prompt's call) takes in
/// `layers`; 0 if the model's metadata does not say.
fn chunk_cache(layout: &Layout, layers: &Range<u32>) -> u64 {
    ModelConfig::from_metadata(&layout.metadata).map_or(0, |config| {
        let layers = layers.start as usize..layers.end as usize;
        if config.gemma.is_some() {
            // Its layers differ in size, and some keep no cache.
            return config.cache_bytes(layers, CHUNK);
        }
        (CHUNK * config.cached_layers(layers)) as u64 * config.layer_cache_bytes_per_position()
    })
}

/// Whether the node may run disk tramos `disk` next to `mine` (`on_gpu` piece bytes of
/// it on a GPU, the rest in RAM) and `caches` (real bytes) on `target` of the RAM
/// (design 5.3): never a RAM piece goes for a disk tramo. Running them takes the
/// largest `disk_work_bytes` of them (they run one at a time, on the CPU), and their
/// layers' caches room for a chunk of positions at least: without it every call
/// through them would be refused.
fn runs_beside(
    layout: &Layout,
    footprint: Footprint,
    target: u64,
    (mine, on_gpu): (&Holdings, u64),
    disk: &[Range<u32>],
    caches: u64,
) -> bool {
    let in_ram = choose::bytes(layout, mine).saturating_sub(on_gpu);
    let need = in_ram + largest_disk_work(layout, disk);
    let chunk: u64 = disk.iter().map(|layers| chunk_cache(layout, layers)).sum();
    need <= footprint.piece_budget(target, caches + chunk)
}

/// The piece bytes running disk tramos `disk` takes: the largest `disk_work_bytes` of
/// them, since they run one at a time (`DiskRuns`).
fn largest_disk_work<'a>(layout: &Layout, disk: impl IntoIterator<Item = &'a Range<u32>>) -> u64 {
    (disk.into_iter())
        .map(|layers| choose::disk_work_bytes(layout, layers.clone()))
        .max()
        .unwrap_or(0)
}

/// How an automatic node runs its disk tramos, whichever they are: reading their pieces
/// from the store on every call, and as `runs` says (the same across swaps).
#[derive(Clone)]
struct DiskRunner {
    store: Arc<PieceStore>,
    runs: Arc<DiskRuns>,
}

impl DiskRunner {
    /// `held` running the tramos of `disk` from disk besides what it loaded.
    fn with_disk(&self, mut held: Held, layout: &Arc<Layout>, disk: &[Range<u32>]) -> Result<Held> {
        #[cfg(test)]
        ensure!(!tests::disk_build_broken(&self.store), "out of memory");
        let reads: Arc<dyn DiskReads> = Arc::new(StoreReads {
            store: self.store.clone(),
            layout: layout.clone(),
        });
        held.disk = (disk.iter())
            .map(|l| {
                let config = ModelConfig::from_metadata(&layout.metadata)?;
                let layers = l.start as usize..l.end as usize;
                DiskTramo::new(config, layers, reads.clone(), self.runs.clone())
            })
            .collect::<Result<_>>()?;
        Ok(held)
    }
}

/// The pieces of a disk tramo, read from the store on every call. Their SHA-256 was
/// checked when they were stored: now only their size is (design 5.4).
struct StoreReads {
    store: Arc<PieceStore>,
    layout: Arc<Layout>,
}

impl DiskReads for StoreReads {
    fn source(&self) -> Result<Box<dyn TensorSource + Send + '_>> {
        Ok(Box::new(StoreSource::trusted(&self.store, &self.layout)))
    }
}

/// Whether a disk speed of `measured` microseconds per layer is news against the
/// `announced` one: it moved by more than a fifth (so not every call re-announces).
fn disk_speed_moved(announced: u32, measured: u32) -> bool {
    measured > 0 && moved_by(announced, measured, 5)
}

/// How quickly an automatic node acts (design 5.3 and 5.6); tests make it quick.
#[derive(Debug, Clone)]
pub struct Timing {
    /// The node waits a random time in this range before its first choice, so two
    /// nodes started together see each other's announcements.
    pub startup: std::ops::Range<Duration>,
    pub sample_every: Duration,
    /// How long memory must stay off target before the node grows or shrinks, and
    /// how little free RAM makes it shrink at once (`Hysteresis::new`).
    pub hysteresis: Hysteresis,
    /// Peers whose holdings changed this recently are rivals (`choose`).
    pub rival_window: Duration,
    /// After a failed grow or disk take (no network, say), or a disk tramo let go,
    /// the next attempt waits this long.
    pub retry: Duration,
    /// How long after its start the node waits before it first takes a disk tramo
    /// (`DISK_AFTER`).
    pub disk_after: Duration,
    /// How long the choice of a model of the ladder waits (`ladder::Waits`).
    pub ladder: Waits,
    /// How long a change of rung waits for the answers under way.
    pub drain_patience: Duration,
    /// Before it leaves a model for one it has ready (`handover`): how long it has
    /// said it is ready, and how long no question has come for a model that does not
    /// run without this node.
    pub handover_ready: Duration,
    pub handover_quiet: Duration,
    /// How long a model must have stopped running before the node acts on it
    /// (`handover::BROKEN_WAIT`).
    pub broken_wait: Duration,
    /// How long every cached conversation must have been idle before layers move to
    /// the GPU (`memory::IDLE_BEFORE_MOVE`).
    pub idle_before_move: Duration,
    /// The same when the move gains a quarter of the trunk or more
    /// (`memory::IDLE_BEFORE_BIG_MOVE`).
    pub idle_before_big_move: Duration,
    /// The longest a move to the GPU waits for idle conversations
    /// (`memory::MAX_MOVE_WAIT`).
    pub max_move_wait: Duration,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            startup: Duration::from_secs(2)..Duration::from_secs(5),
            sample_every: memory::SAMPLE_EVERY,
            hysteresis: Hysteresis::new(),
            rival_window: RIVAL_WINDOW,
            retry: memory::GROW_AFTER,
            disk_after: DISK_AFTER,
            ladder: Waits::default(),
            drain_patience: DRAIN_PATIENCE,
            handover_ready: handover::READY_WAIT,
            handover_quiet: handover::QUIET,
            broken_wait: handover::BROKEN_WAIT,
            idle_before_move: memory::IDLE_BEFORE_MOVE,
            idle_before_big_move: memory::IDLE_BEFORE_BIG_MOVE,
            max_move_wait: memory::MAX_MOVE_WAIT,
        }
    }
}

/// Peers whose holdings changed this recently may be choosing at the same time.
pub const RIVAL_WINDOW: Duration = Duration::from_secs(10);

/// The most times in a row a node gives way to others after the same pieces: whoever
/// claims each new choice could keep it from ever serving.
const MAX_YIELDS: u32 = 5;

/// Where an automatic node reads the tensors it loads: its piece store, or in tests a
/// stand-in that can hold a load up half way.
pub trait Tensors: Send + Sync {
    fn source<'a>(&'a self, layout: &'a Layout) -> Box<dyn TensorSource + 'a>;
}

impl Tensors for PieceStore {
    fn source<'a>(&'a self, layout: &'a Layout) -> Box<dyn TensorSource + 'a> {
        Box::new(StoreSource::new(self, layout))
    }
}

/// Whether `meter` can read this machine's memory: an automatic node cannot work without.
pub fn check_meter(meter: &dyn Meter) -> Result<()> {
    meter.free_ram().context("cannot read the free memory")?;
    meter
        .own_ram()
        .context("cannot read this process's memory")?;
    Ok(())
}

/// A node that chooses its own pieces of a model and follows its memory.
pub struct Auto {
    /// The model it serves: for good without a ladder, until it has chosen with one.
    pub served: Served,
    /// The PC's memory.
    pub meter: Arc<dyn Meter>,
    /// The GPU it may put layers on, if any: then it follows the GPU's memory too.
    pub gpu: Option<GpuSide>,
    pub timing: Timing,
    /// Hears every announcement and swap, in order (tests).
    pub watch: Option<mpsc::UnboundedSender<Step>>,
    /// The models it chooses among; `None` serves `served` for good.
    pub ladder: Option<AutoLadder>,
}

/// A model an automatic node may serve: its manifest, the store of its pieces and
/// where its loads read their tensors (the store itself, outside tests).
#[derive(Clone)]
pub struct Served {
    pub manifest: &'static Manifest,
    pub store: Arc<PieceStore>,
    pub tensors: Arc<dyn Tensors>,
    /// The owner lets the node download its pieces. If not, the node serves only
    /// what the store holds, and never lets a piece of it go.
    pub download: bool,
}

impl Auto {
    /// The stores of every model the node may hold, each once: what it can serve pieces from.
    pub(crate) fn stores(&self) -> Vec<Arc<PieceStore>> {
        let mut stores: Vec<Arc<PieceStore>> = Vec::new();
        let ladder = self.ladder.iter().flat_map(|ladder| ladder.models.iter());
        for served in ladder.chain([&self.served]) {
            if !stores.iter().any(|s| Arc::ptr_eq(s, &served.store)) {
                stores.push(served.store.clone());
            }
        }
        stores
    }
}

impl Served {
    /// The model of `manifest`, its loads reading their tensors from `store`.
    pub fn from_store(manifest: &'static Manifest, store: Arc<PieceStore>, download: bool) -> Self {
        Self {
            manifest,
            tensors: store.clone(),
            store,
            download,
        }
    }
}

/// The models of the ladder an automatic node chooses among (red estable 5.2): it
/// serves the one the network can afford, one at a time.
pub struct AutoLadder {
    pub ladder: Ladder,
    /// The model of each rung, in the ladder's order.
    pub models: Vec<Served>,
    /// The rungs this node accepts (bit i = rung i): those it may download or has. The
    /// review of the local copies adds to them while the node runs.
    pub accepts: Arc<AtomicU8>,
    /// The rung served now, `usize::MAX` before the first choice; the review reads it.
    pub current: Arc<AtomicUsize>,
    /// For a node that asks before moving up: how far it may go without a yes. It
    /// comes down only when a local copy turns out to be another file. `None` never
    /// asks.
    pub ceiling: Option<Arc<Ceiling>>,
}

impl AutoLadder {
    /// The rungs the node accepts now: `accepts` less those above the ceiling.
    fn accepted(&self) -> u8 {
        self.below_ceiling(self.accepts.load(Ordering::Relaxed))
    }

    /// `rungs` less those above the ceiling.
    fn below_ceiling(&self, rungs: u8) -> u8 {
        (self.ceiling.as_ref()).map_or(rungs, |ceiling| ceiling.below(rungs))
    }
}

/// One visible step of an automatic node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    /// It told the network it holds this.
    Announced(Holdings),
    /// It serves this from now on.
    Swapped(Holdings),
    /// It gave up taking this: memory ran short before it was loaded.
    Cancelled(Holdings),
    /// It gave up taking this: a node with a lower id is taking the same.
    Yielded(Holdings),
}

/// Serves whatever this node chooses to hold of the model of `auto` (or, with a
/// ladder, of the model the network can afford): nothing at first, then what the
/// network lacks and its memory allows, following its memory as the PC's use changes
/// (`adjust`).
pub async fn serve_auto(
    auto: Auto,
    node: NodeHandle,
    events: mpsc::UnboundedReceiver<NetEvent>,
    rtt: InjectedRtt,
    peers: Arc<Mutex<PeerTable>>,
) {
    let held = Held::nothing().of(auto.served.manifest.model.as_str());
    let parts = coordinating(&auto);
    let measure = Measure::Auto(Box::new(auto));
    run_node(held, node, events, rtt, peers, measure, parts).await
}

/// Where the coordinator of `auto` gets the parts of a model: its stores (the
/// ladder's, or the one model's), downloading as its pieces are, and its GPU.
fn coordinating(auto: &Auto) -> Source {
    let served = (auto.ladder.iter())
        .flat_map(|ladder| ladder.models.iter())
        .chain([&auto.served]);
    let stores = served.map(|m| m.store.clone()).collect();
    Source {
        stores,
        gpu: auto.gpu.clone(),
        engine: engine::asked_or_candle(),
        ..Source::new(Downloads::allowed(auto.served.download))
    }
}

// ---- An automatic node: what it holds, and following its memory ----

/// A random wait within `range`, different for every node and every start.
fn jitter(range: &std::ops::Range<Duration>, me: PeerId) -> Duration {
    use std::hash::BuildHasher;
    if range.end <= range.start {
        return range.start;
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let r = std::collections::hash_map::RandomState::new().hash_one((me, nanos));
    let share = (r % 1_000_000) as f64 / 1_000_000.0;
    range.start + (range.end - range.start).mul_f64(share)
}

/// The least a node waits before its first choice, and how often it then looks
/// whether the wait still protects anything.
const QUICK_START: Duration = Duration::from_millis(250);
const QUICK_STEP: Duration = Duration::from_millis(50);
/// The least it listens before choosing when others serve a model whole: long enough
/// to hear the other PCs too, one of which may serve a better one.
const HEARD_ENOUGH: Duration = Duration::from_secs(3);

/// The PCs the questions of this PC may go to, by the level saved beside this node.
fn questions_scope(peers: &Mutex<PeerTable>, me: PeerId) -> Scope {
    let (level_base, own_list) = {
        let peers = lock(peers);
        (peers.level_base(), peers.own_list())
    };
    // Read with the table free: the disk may be slow.
    let level = level_base.map_or(Level::Network, |base| iamule_control::read_level(&base));
    let listed = own_list.map_or_else(BTreeSet::new, |file| {
        crate::own_peers::ids_of_groups_on(&file)
    });
    scope_of(level, &listed, me)
}

/// Waits `wait` before the first choice, so that nodes started together do not
/// choose the same layers. Where that protects nothing it is shorter: a model given
/// by name waits [`QUICK_START`] if no other PC may be asked, or one already serves
/// layers of it and none is taking any, and a model of the ladder others serve whole
/// waits [`HEARD_ENOUGH`], or the ladder's listening if shorter.
async fn hold_back(
    wait: Duration,
    peers: &Mutex<PeerTable>,
    climb: Option<&Climb>,
    served: &Served,
    me: PeerId,
) {
    let started = Instant::now();
    let scope = questions_scope(peers, me);
    let alone = scope == Scope::only([me]);
    loop {
        let now = Instant::now();
        let length = {
            let table = lock(peers);
            match climb {
                None => {
                    let name = &served.manifest.model;
                    let network = table.network_of(name, None, now, Duration::ZERO);
                    // Only a PC the questions may go to counts as serving it.
                    let others = others_of(&table, name, me, &scope);
                    let serving = others.iter().any(|h| !h.tramos.is_empty());
                    match alone || (serving && network.taking.is_empty()) {
                        true => wait.min(QUICK_START),
                        false => wait,
                    }
                }
                Some(climb) => {
                    let ladder = &climb.ladder.ladder;
                    let accepted = climb.ladder.accepted();
                    match best_whole(&table, ladder, accepted, me, &scope).is_some() {
                        true => HEARD_ENOUGH.min(climb.choice.listen()),
                        false => wait,
                    }
                }
            }
        };
        let end = started + length;
        if now >= end {
            return;
        }
        tokio::time::sleep(QUICK_STEP.min(end - now)).await;
    }
}

/// What the PCs of `scope` but `me` announce of `model`.
fn others_of(table: &PeerTable, model: &str, me: PeerId, scope: &Scope) -> Vec<Holdings> {
    (table.chain_peers())
        .filter(|(peer, _)| **peer != me && scope.allows(peer))
        .filter_map(|(_, entry)| match &entry.holdings {
            Some(Some(h)) if h.model == model => Some(h.clone()),
            _ => None,
        })
        .collect()
}

/// Whether `holdings` serve every layer of the model of `manifest` between them.
fn covers<'a>(manifest: &Manifest, holdings: impl Iterator<Item = &'a Holdings> + Clone) -> bool {
    let layers = (manifest.node_pieces())
        .filter(|(piece, _)| matches!(piece, PieceId::Trunk(_)))
        .count() as u32;
    (0..layers).all(|layer| {
        (holdings.clone()).any(|h| (h.tramos.iter()).any(|t| t.trunk && t.layers.contains(&layer)))
    })
}

/// The most capable rung of `mask` the model of which other PCs of `scope` serve
/// every layer of: with one, little is left to listen for before choosing.
fn best_whole(
    peers: &PeerTable,
    ladder: &Ladder,
    mask: u8,
    me: PeerId,
    scope: &Scope,
) -> Option<usize> {
    (ladder.rungs.iter().enumerate())
        .filter(|&(i, _)| mask & (1 << i) != 0)
        .find(|(_, rung)| {
            let others = others_of(peers, &rung.name, me, scope);
            covers(Manifest::builtin(rung.id), others.iter())
        })
        .map(|(i, _)| i)
}

/// Takes `best` at once if the choice was made early and it is better. The ceiling
/// holds it only if nothing limited the first choice: else what it allows stands.
fn take_early(
    choice: &mut Choice,
    ceiling: Option<&Ceiling>,
    free: bool,
    best: usize,
    now: Instant,
) {
    if choice.upgrade_early(best, now)
        && free
        && let Some(ceiling) = ceiling
    {
        ceiling.hold(best);
    }
}

/// Keeps the ceiling to the choice of `rung`. `free`: nothing limited how far up
/// it might go when it was made, which stands while it is provisional: a rung chosen
/// anew meanwhile is as free, and may be fetched. Once it is not, the ceiling holds
/// the rung chosen.
fn note_choice(
    free: &mut bool,
    provisional: bool,
    first: bool,
    ceiling: Option<&Ceiling>,
    rung: usize,
) {
    if first && !(*free && provisional) {
        *free = ceiling.is_none_or(|c| c.is_free());
    }
    if *free
        && (first || !provisional)
        && let Some(ceiling) = ceiling
    {
        ceiling.hold(rung);
    }
    *free &= provisional;
}

/// A source that stops at the next tensor once `cancel` is set.
struct Cancellable<'a> {
    inner: Box<dyn TensorSource + 'a>,
    cancel: Option<&'a AtomicBool>,
}

impl Cancellable<'_> {
    fn check(&self) -> Result<()> {
        ensure!(
            !self.cancel.is_some_and(|c| c.load(Ordering::Relaxed)),
            "cancelled"
        );
        Ok(())
    }
}

impl TensorSource for Cancellable<'_> {
    fn tensor(&mut self, name: &str) -> Result<QTensor> {
        self.check()?;
        self.inner.tensor(name)
    }

    fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
        self.check()?;
        self.inner.expert(name, expert)
    }

    fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
        self.inner.metadata()
    }

    fn has(&self, name: &str) -> bool {
        self.inner.has(name)
    }
}

/// What `want` holds in memory, loaded from `tensors`, its trunk where `placement` says
/// (the first layers on `gpu`, the others on the CPU in candle, even with a ggml device
/// loaded); every weight `old` already holds on the same device is shared from it
/// instead of read again (on a ggml device too, whose layers keep their buffers), so a
/// smaller `want` reads nothing and the GPU part never needs a second copy of the layers
/// it keeps. Not warmed up, and with no disk tramo (`with_disk`). Stops early once
/// `cancel` is set. Tells `tell` how much of what it has to read is read.
fn build_held(
    tensors: &dyn Tensors,
    layout: &Layout,
    (want, placement): (&Holdings, &Placement),
    gpu: Option<&Device>,
    old: &Held,
    cancel: Option<&AtomicBool>,
    tell: &mut dyn FnMut(LoadProgress),
) -> Result<Held> {
    let config = ModelConfig::from_metadata(&layout.metadata)?;
    let trunks: Vec<&Tramo> = want.tramos.iter().filter(|t| t.trunk).collect();
    ensure!(
        trunks.len() <= 1,
        "more than one trunk tramo: {}",
        describe(Some(want))
    );
    // The parts of the trunk: what each loads, where, and the old stage it shares.
    let mut parts = Vec::new();
    let cpu_device = Device::Cpu;
    if let Some(t) = trunks.first() {
        let Placement {
            gpu: on_gpu,
            gpu_trunk,
            cpu,
        } = placement;
        ensure!(
            on_gpu.start == t.layers.start
                && on_gpu.end == gpu_trunk.start
                && gpu_trunk.end == cpu.start
                && cpu.end == t.layers.end,
            "layers {on_gpu:?}, {gpu_trunk:?} and {cpu:?} are not the trunk {:?}",
            t.layers
        );
        // An indivisible trunk keeps all its experts in the host's memory whichever
        // device runs it.
        let trunk_experts = if layout.is_loop() {
            t.experts.clone()
        } else {
            0..0
        };
        let gpu_device = gpu.unwrap_or(&cpu_device);
        for (layers, to_gpu, experts) in [
            (on_gpu, true, t.experts.clone()),
            (gpu_trunk, true, trunk_experts),
            (cpu, false, t.experts.clone()),
        ] {
            if layers.is_empty() {
                continue;
            }
            let spec = StageSpec {
                layers: layers.start as usize..layers.end as usize,
                embed: false,
                head: false,
                experts,
            };
            let device = if to_gpu { gpu_device } else { &cpu_device };
            // The part held before on the same device and engine that shares most layers:
            // with a GPU side, a part for the GPU reuses one on it (a ggml device's stages
            // have the CPU as candle's device too) and a part in RAM one in RAM. Without
            // one, every part is loaded the same way.
            let reuse = (old.trunk.iter())
                .filter(|stage| {
                    stage.device().same_device(device)
                        && (gpu.is_none() || stage.on_gpu() == to_gpu)
                })
                .max_by_key(|stage| {
                    let held = &stage.spec().layers;
                    held.end
                        .min(spec.layers.end)
                        .saturating_sub(held.start.max(spec.layers.start))
                });
            parts.push((spec, device, to_gpu, reuse));
        }
    }
    // What has to be read: every piece of `want` but those shared with `old`.
    let mut reading = choose::pieces(layout, want);
    reading.retain(|id| match *id {
        PieceId::Trunk(layer) => !parts.iter().any(|(spec, _, _, reuse)| {
            let layer = layer as usize;
            spec.layers.contains(&layer)
                && reuse.is_some_and(|old| old.spec().layers.contains(&layer))
        }),
        PieceId::Expert { layer, expert } => {
            !old.extra.has(layer, expert)
                && !(old.trunk.iter()).any(|stage| stage.experts().has(layer, expert))
        }
        _ => true,
    });
    let mut source = Cancellable {
        inner: Box::new(Counted::new(tensors.source(layout), layout, &reading, tell)),
        cancel,
    };
    let mut trunk = Vec::new();
    for (spec, device, to_gpu, reuse) in parts {
        // Without a GPU side the process's choice stands (an integrated GPU's ggml).
        trunk.push(if to_gpu || gpu.is_none() {
            Stage::load_reusing(&mut source, spec, device, reuse)?
        } else {
            Stage::load_in_ram(&mut source, spec, reuse)?
        });
    }
    let in_trunk = |layer, expert| trunk.iter().any(|stage| stage.experts().has(layer, expert));
    // The experts of an `inkling2_loop` trunk live inside its stage, not in the shared bank.
    let pieces: Vec<(u32, u32)> = if layout.is_loop() {
        Vec::new()
    } else {
        want.tramos
            .iter()
            .flat_map(|t| {
                let layers = t.layers.start as usize..t.layers.end as usize;
                config.expert_pieces(layers, t.experts.clone())
            })
            .filter(|&(layer, expert)| !in_trunk(layer, expert))
            .collect()
    };
    let mut reuse = vec![&old.extra];
    reuse.extend((old.trunk.iter().filter(|s| s.device().is_cpu())).map(Stage::experts));
    let extra = ExpertBank::load_reusing(&mut source, pieces, &Device::Cpu, &reuse)?;
    Ok(Held {
        model: want.model.as_str().into(),
        trunk,
        extra,
        hidden_size: config.hidden_size,
        disk: Vec::new(),
    })
}

/// Whether the pieces of a model may be fetched.
struct Download {
    /// The owner lets this node download.
    allowed: bool,
    /// For a node that asks before moving up: its ceiling and the rung of the model.
    ceiling: Option<(Arc<Ceiling>, usize)>,
    /// Disk room was made for what is fetched: without it nothing is written.
    room: bool,
}

impl Download {
    /// No room is made for a model its ceiling keeps out, nor while its local copy
    /// is unread: linking a good one takes no disk, and after a bad one the retry
    /// makes the room.
    fn new(allowed: bool, ceiling: Option<(Arc<Ceiling>, usize)>) -> Self {
        // A node that may not download has no disk budget to keep.
        let room = !allowed
            || (ceiling.as_ref())
                .is_none_or(|(ceiling, rung)| !ceiling.is_pending(*rung) && ceiling.admit(*rung));
        Self {
            allowed,
            ceiling,
            room,
        }
    }
}

impl From<bool> for Download {
    fn from(allowed: bool) -> Self {
        Self {
            allowed,
            ceiling: None,
            room: true,
        }
    }
}

/// Downloads the pieces of `want` the store lacks, from every source at once (the nodes
/// of the network too, with `peers`), until done or until `cancel` is set. Not one
/// unless the owner lets it (`download`).
#[cfg(test)]
fn fetch_missing(
    store: &PieceStore,
    want: &BTreeSet<PieceId>,
    cancel: &Arc<AtomicBool>,
    download: bool,
    peers: Option<Arc<dyn PeerPieces>>,
    why: &Why,
) -> Result<()> {
    fetch_missing_telling(store, want, cancel, &download.into(), peers, why, |_| {})
}

/// `fetch_missing`, `telling` the startup phase before what takes long: reading a
/// copy of this PC not verified yet, and fetching from elsewhere.
fn fetch_missing_telling(
    store: &PieceStore,
    want: &BTreeSet<PieceId>,
    cancel: &Arc<AtomicBool>,
    download: &Download,
    peers: Option<Arc<dyn PeerPieces>>,
    why: &Why,
    mut telling: impl FnMut(Startup),
) -> Result<()> {
    let mut missing: Vec<PieceId> = want.iter().filter(|id| !store.has(id)).copied().collect();
    if missing.is_empty() {
        return Ok(());
    }
    // An exact GGUF elsewhere on the PC saves fetching these pieces over the
    // network. Only the ones to be served are imported: `make_room` already made
    // room for them, and bringing the rest would fill the disk again.
    // A cancel stops that reading too, which is no reason to download. Any other
    // failure is: the pieces are fetched.
    let shelf = Shelf::here();
    if store.local_candidate(&shelf).is_some_and(|bytes| bytes > 0) {
        telling(Startup::Reviewing);
    }
    if let Err(e) =
        store.import_local_on(Some(&missing), download.room.then_some(why), &shelf, cancel)
        && e.is::<Stopped>()
    {
        return Err(e);
    }
    missing.retain(|id| !store.has(id));
    if missing.is_empty() {
        return Ok(());
    }
    // There is no copy on this PC to bring them.
    if let Some((ceiling, rung)) = &download.ceiling {
        ceiling.reviewed(*rung, false);
    }
    if !download.allowed {
        // Said on the Downloads screen too: nothing else shows why these pieces wait.
        let bytes = missing
            .iter()
            .map(|id| store.piece_len(id).unwrap_or(0))
            .sum();
        transfers::global().refused(
            Kind::Pieces,
            &format!("{} pieces", missing.len()),
            &store.manifest().model,
            bytes,
            why,
            StopReason::NotAllowed,
        );
    }
    ensure!(
        download.allowed,
        "{} pieces are not on disk, and the owner did not let this node download",
        missing.len()
    );
    if let Some((ceiling, rung)) = &download.ceiling {
        ensure!(
            ceiling.admit(*rung),
            "not fetched without a yes, or before the review of the copies on this PC"
        );
    }
    ensure!(
        download.room,
        "the copy on this PC did not bring them: room is made before they are fetched"
    );
    telling(Startup::Downloading);
    store.fetch_all_for(&missing, cancel, peers, why)
}

/// What a take of `want` says on the Downloads screen: the layers it is taking, the
/// same runs `/api/status` shows as `taking`.
fn serving_detail(want: &Holdings) -> String {
    let runs: Vec<Range<u32>> = want.tramos.iter().map(|t| t.layers.clone()).collect();
    format!("layers {}", show_layers(&runs))
}

/// Fetches what `want` lacks, then loads it where `placement` says (its first layers
/// on `gpu`) next to what the node serves now (sharing what both hold) and warms it
/// up. Off the event loop and the work loop. `loading` is set once the pieces are
/// fetched and loading starts.
async fn load(
    (served, download): (Served, Download),
    layout: Arc<Layout>,
    (want, placement, gpu): (Holdings, Placement, Option<Device>),
    (shared, table): (Shared, Arc<Mutex<PeerTable>>),
    cancel: Arc<AtomicBool>,
    loading: Arc<AtomicBool>,
    peers: Option<Arc<dyn PeerPieces>>,
) -> Result<Held> {
    let model = display_name(&served.manifest.model);
    {
        let (store, layout, want, cancel) = (
            served.store.clone(),
            layout.clone(),
            want.clone(),
            cancel.clone(),
        );
        let why = Why::new(Purpose::Serving, serving_detail(&want));
        let table = table.clone();
        tokio::task::spawn_blocking(move || {
            let pieces = choose::pieces(&layout, &want);
            let telling = |phase| lock(&table).set_startup(phase);
            fetch_missing_telling(&store, &pieces, &cancel, &download, peers, &why, telling)
        })
        .await??;
    }
    let tensors = served.tensors;
    loading.store(true, Ordering::Relaxed);
    let old = current(&shared);
    lock(&table).set_startup(Startup::Loading {
        model: model.clone(),
        progress: None,
    });
    let held = tokio::task::spawn_blocking(move || {
        let held = build_held(
            &*tensors,
            &layout,
            (&want, &placement),
            gpu.as_ref(),
            &old,
            Some(&cancel),
            &mut |progress| {
                let write = lock(&table).note_startup(Startup::Loading {
                    model: model.clone(),
                    progress: Some(progress),
                });
                // Written with the table free: the disk may be slow.
                if let Some(write) = write {
                    write.write();
                }
            },
        )?;
        drop(old);
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        lock(&table).set_startup(Startup::Warming { model });
        held.warm_up(Some(cancel.as_ref()))?;
        Ok(held)
    })
    .await??;
    Ok(held)
}

/// The startup phase of a node with no layers in memory, with layers `on_disk` or
/// `taking` some.
fn without_layers(on_disk: bool, taking: bool) -> Startup {
    match (taking, on_disk) {
        // A take from disk is a long download: nothing waits for it.
        (true, _) => Startup::Downloading,
        (false, true) => Startup::Ready,
        (false, false) => Startup::Nothing {
            why: Idle::NothingToTake,
        },
    }
}

/// A grow under way.
struct Growing {
    want: Holdings,
    /// Where its trunk runs.
    placement: Placement,
    /// When it began: peers that announce the same pieces after this chose at the
    /// same time as this node.
    since: Instant,
    /// Set by a shrink: the grow stops at its next piece or tensor, and its result is
    /// dropped. Also what tells this grow's result from any other.
    cancel: Arc<AtomicBool>,
    /// Its pieces are fetched and it is loading them, which takes memory.
    loading: Arc<AtomicBool>,
    /// What it loaded, until the answers under way let it be served.
    loaded: Option<Held>,
}

/// What a grow loaded, with the cancel flag of the grow it belongs to.
type Grown = (Arc<AtomicBool>, Holdings, Result<Held>);

/// Disk tramos being taken (one or both sides of the trunk): their pieces are being
/// fetched.
struct TakingDisk {
    layers: Vec<Range<u32>>,
    /// Set when the node stops taking them: the fetch stops at its next piece, and its
    /// result is dropped. Also what tells this take's result from any other.
    cancel: Arc<AtomicBool>,
}

/// The pieces of disk tramos fetched (or not), with the cancel flag of their take.
type DiskFetched = (Arc<AtomicBool>, Vec<Range<u32>>, Result<()>);

/// The loop of an automatic node: every few seconds it samples its memory, and when
/// that has been off target long enough (or at start) it decides what to hold
/// (`decide`) and does it.
///
/// - Every sample sets the node's cache memory (`publish`), raising it at once but
///   lowering it no further than what the caches hold: only a lack of memory that
///   lasts (a shrink) trims them.
/// - Shrinking: a grow under way is cancelled (the tester's PC wins); the caches go
///   first, trimmed in the work loop to the new cache memory in the order of the
///   admission policy (`Job::SetCacheMemory`); if pieces must go too, the reduced
///   holdings are announced first, so peers stop asking for them, and only then is the
///   reduced `Held` swapped in. The pieces stay on disk.
/// - Growing: the missing pieces are fetched and loaded on a task of their own; the
///   new `Held` is swapped in through the work loop, then announced, and the disk is
///   trimmed to its budget (never a piece held or being taken).
/// - The disk tramo (design 5.3): after every sample, `decide_disk`. Taking one, the
///   node says so, fetches its pieces on a task of their own, swaps in what it holds
///   in RAM with the disk tramo, and announces it. Running less of it, it announces
///   first, then swaps. Whatever changes in RAM keeps the disk tramo as it stands
///   when swapped in, and a take under way follows what is wanted instead of
///   stopping: only the first take waits (`disk_after` from the start).
///
/// - With a GPU (design 5.2 and 5.3) it follows the GPU's memory too, apart
///   (`GpuMemory`): what the GPU may take adds to every piece budget (`Situation::gpu`),
///   and the first layers of its trunk that fit there run there (`Placement`). The GPU
///   short of memory, the layers that leave it go to the RAM if they fit there, or go
///   (`decide_gpu_shrink`); with room, the node grows, or moves layers to the GPU.
///   Disk tramos run on the CPU, and the experts of a model that has them too for now.
/// - What it offers (the piece bytes its targets hold, `offer_units`) is announced with
///   what it holds, and again when it moves by more than a tenth (`offer_moved`).
/// - With a ladder (red estable 5.2), every sample steps its `Choice` over the offers
///   it hears, its own included; it does nothing else until that has chosen a model,
///   and switches models when it moves (`switch`).
///
/// It reads memory through a `Meter` and tensors through `Tensors`, so tests can
/// stand in for both.
struct Adjuster {
    /// The model it serves.
    served: Served,
    meter: Arc<dyn Meter>,
    timing: Timing,
    watch: Option<mpsc::UnboundedSender<Step>>,
    node: NodeHandle,
    peers: Arc<Mutex<PeerTable>>,
    /// Senders that failed or sent bad bytes recently; piece downloads share it.
    piece_failures: PeerFailures,
    jobs: mpsc::UnboundedSender<Job>,
    shared: Shared,
    /// Known once the headers are read.
    layout: Option<Arc<Layout>>,
    /// When to try reading the headers again.
    headers_due: Instant,
    /// Known once the first memory reading succeeds (with nothing loaded yet).
    footprint: Option<Footprint>,
    unreadable: Unreadable,
    mine: Holdings,
    hysteresis: Hysteresis,
    /// A grow is due from this instant whatever the hysteresis says: at start, and
    /// again after a failed one.
    grow_due: Option<Instant>,
    growing: Option<Growing>,
    /// The cancel flags of grows given up whose tasks still run, and so still hold
    /// memory: no other grow starts until `grown` has had them all back.
    abandoned: Vec<Arc<AtomicBool>>,
    grown: mpsc::UnboundedSender<Grown>,
    /// How long this node takes per layer and position, as it last measured (0 before
    /// it has): announced with what it holds.
    layer_micros: u32,
    /// The disk tramos it is taking, if any (what it runs is `mine.disk`).
    taking_disk: Option<TakingDisk>,
    disk_fetched: mpsc::UnboundedSender<DiskFetched>,
    /// Held by the fetch of disk tramos while it runs: one that replaces another
    /// starts once that one stopped at its piece, so no piece is fetched twice.
    disk_fetching: Arc<Mutex<()>>,
    /// A disk tramo may be taken from this instant: `disk_after` after the start, or
    /// `retry` after a failed take or after letting one go. Changes in RAM do not
    /// move it.
    disk_from: Instant,
    /// When the node first wanted the new detached disk tramo it wants now
    /// (`detached_due`); `None` while it wants none.
    detached_from: Option<Instant>,
    /// Whether this node can run layers from disk at all: `IAMULE_DISK=0` or
    /// `DISK_BUILD_TRIES` build failures in a row make it false for the rest of this
    /// run, announced to the network.
    disk_ok: bool,
    /// Consecutive failures to build the disk tramos while none is served: a transient
    /// one (memory, GPU) is tried again after `retry`; `DISK_BUILD_TRIES` in a row
    /// mean the node cannot do it (`mark_disk_unavailable`).
    disk_build_failures: u32,
    /// The memory of its GPU, if it has one.
    gpu: Option<GpuMemory>,
    /// The PC whose turn it last left to another node instead of moving layers for
    /// it, and when.
    left_elsewhere: Option<(PeerId, Instant)>,
    /// Since when a move of layers to the GPU worth making waits for idle
    /// conversations.
    move_pending: Option<Instant>,
    /// The room left on the GPU for the coordinator of the model it serves
    /// (`gpu::coordinator_room`).
    coordinator_room: u64,
    /// When it last lent GPU layers to the caches.
    lent_at: Instant,
    /// Where the trunk of what it serves runs.
    placement: Placement,
    /// How its disk tramo runs, and how fast.
    disk_runner: DiskRunner,
    /// How long a disk layer takes in a decoding call (one layer on one position, as
    /// `layer_micros`), as last announced (0 before a step was timed: clients then
    /// assume their default): `DiskRuns::micros`.
    disk_micros: u32,
    /// The piece bytes it offers, in units of `OFFER_UNIT`, as last set (`follow_offer`).
    offer: u32,
    /// The offer it last announced (0 for none).
    announced_offer: AtomicU32,
    /// The rungs last announced, as `rungs` gives them: a yes to a bigger model or a
    /// reviewed copy changes them.
    announced_all: AtomicU8,
    announced_accepts: AtomicU8,
    announced_vision: AtomicBool,
    /// The real RAM it can give, in units of `OFFER_UNIT`, as last set (`follow_offer`):
    /// announced whatever the model, even a fixed one.
    ram: u32,
    /// The RAM it last announced (0 for none).
    announced_ram: AtomicU32,
    /// Whether it last hosted the coordinator of a model, so that the role holds
    /// against the noise of the memory (`PeerTable::hosts_coordinator`).
    host: Option<(String, bool)>,
    /// What it served before it switched models, while anything still holds it, and
    /// until the node measures its memory again: measured meanwhile, that memory would
    /// count as the new model's.
    leaving: Option<Leaving>,
    /// The models it chooses among, if any.
    climb: Option<Climb>,
    /// While it waits for the answers under way before it changes rung: until when,
    /// at most.
    moving: Option<Instant>,
    /// Since when a change of its layers waits for the answers under way (`must_wait`).
    waiting: Option<Instant>,
    /// Whether some change waited since the last sample began.
    waited: bool,
    /// How many times in a row it gave way since it last took what it chose.
    yields: u32,
    /// The next model of the ladder, while it gets it ready and serves another.
    preparing: Option<prepare::Preparation>,
    prepared: mpsc::UnboundedSender<prepare::Reported>,
    /// The rungs it found no room on disk for, which it does not accept meanwhile,
    /// and for each the bytes it needed and when it said so (`reconsider`).
    refused: u8,
    lacked: [(u64, Instant); 8],
    /// The rungs whose model did not run once changed to, and when the last did not.
    failed: u8,
    failed_at: Instant,
    /// What was left by the last change, until the new model runs.
    fallback: Option<prepare::Fallback>,
    /// The rung of the model to go back to, for the next step of the choice.
    back: Option<usize>,
    /// Since when the model served has not run.
    broken_since: Option<Instant>,
    /// When the network was last looked at, and since when without a gap, if there
    /// was one (the PC slept).
    sampled: Instant,
    awake: Option<Instant>,
    /// What was got ready before a change, to take it as it is.
    prepared_want: Option<Holdings>,
    /// Own memory with no piece loaded, once measured: kept across a change of model,
    /// whose footprint starts again from it.
    baseline: Option<u64>,
    /// The stores of the other models of its ladder, the least capable first: their
    /// pieces go first when the disk is short (`make_room`).
    others: Vec<Arc<PieceStore>>,
    /// The bytes their pieces take, as last seen: only this node evicts them.
    others_bytes: u64,
}

/// What a node served before it switched models, while turns in flight may still
/// hold it, and the store its disk tramos read from.
struct Leaving {
    held: std::sync::Weak<Held>,
    store: Arc<PieceStore>,
}

impl Leaving {
    /// Whether anything still holds it.
    fn alive(&self) -> bool {
        self.held.strong_count() > 0
    }
}

/// The stores of `others` whose pieces may be evicted: not the one of the model
/// served before a switch while something still holds it (its disk tramos read
/// their pieces from it on every call), nor those of a model being got
/// ready or left by a change that has not proved itself (`kept`).
fn evictable(
    others: &[Arc<PieceStore>],
    leaving: Option<&Leaving>,
    kept: [Option<&Arc<PieceStore>>; 2],
) -> Vec<Arc<PieceStore>> {
    let busy = leaving.filter(|l| l.alive()).map(|l| &l.store);
    (others.iter())
        .filter(|s| busy.is_none_or(|busy| !Arc::ptr_eq(s, busy)))
        .filter(|s| !kept.iter().flatten().any(|kept| Arc::ptr_eq(s, kept)))
        .cloned()
        .collect()
}

/// A ladder, and where an automatic node stands on it.
struct Climb {
    ladder: AutoLadder,
    choice: Choice,
    /// Nothing limited how far up it may go when it first chose.
    free: bool,
}

impl Climb {
    /// Of `rungs`, those it may choose at `now`: what was free while its first choice
    /// is provisional still is.
    fn allowed(&self, rungs: u8, now: Instant) -> u8 {
        match self.free && self.choice.provisional(now) {
            true => rungs,
            false => self.ladder.below_ceiling(rungs),
        }
    }
}

/// The stores of the models of `climb` but `served`'s, the least capable first.
fn other_stores(climb: Option<&Climb>, served: &Served) -> Vec<Arc<PieceStore>> {
    (climb.iter())
        .flat_map(|c| c.ladder.models.iter().rev())
        .filter(|m| !Arc::ptr_eq(&m.store, &served.store))
        .map(|m| m.store.clone())
        .collect()
}

pub(crate) async fn adjust(
    auto: Auto,
    node: NodeHandle,
    peers: Arc<Mutex<PeerTable>>,
    jobs: mpsc::UnboundedSender<Job>,
    shared: Shared,
) {
    let disk_ok = disk_enabled(std::env::var(DISK_VAR).ok().as_deref());
    if !disk_ok {
        warn!("{DISK_VAR}=0 is set: this node will not run layers from disk");
    }
    adjust_with(auto, node, peers, jobs, shared, disk_ok).await;
}

/// `adjust` with the disk capacity already decided, so a test need not touch the
/// process' environment.
async fn adjust_with(
    auto: Auto,
    node: NodeHandle,
    peers: Arc<Mutex<PeerTable>>,
    jobs: mpsc::UnboundedSender<Job>,
    shared: Shared,
    disk_ok: bool,
) {
    let Auto {
        served,
        meter,
        gpu,
        timing,
        watch,
        ladder,
    } = auto;
    let climb = ladder.map(|ladder| Climb {
        // What it accepts may grow: each step is masked with what it accepts then.
        choice: Choice::with_waits(Instant::now(), ALL_RUNGS, timing.ladder),
        ladder,
        free: false,
    });
    let others = other_stores(climb.as_ref(), &served);
    let others_bytes = others.iter().map(|s| s.disk_bytes()).sum();
    if let Some(budget) = memory::budget_override() {
        warn!(
            budget_mb = budget >> 20,
            "{} is set: the memory budget is fixed, not a share of what is free",
            memory::BUDGET_VAR
        );
    }
    let wait = jitter(&timing.startup, node.peer_id());
    info!(?wait, "choosing what to hold after a short random wait");
    hold_back(wait, &peers, climb.as_ref(), &served, node.peer_id()).await;
    let (grown, mut done) = mpsc::unbounded_channel();
    let (disk_fetched, mut fetched) = mpsc::unbounded_channel();
    let (prepared, mut preparations) = mpsc::unbounded_channel();
    let mut adjuster = Adjuster {
        preparing: None,
        prepared,
        refused: 0,
        lacked: [(0, Instant::now()); 8],
        failed: 0,
        failed_at: Instant::now(),
        fallback: None,
        back: None,
        broken_since: None,
        sampled: Instant::now(),
        awake: None,
        prepared_want: None,
        offer: 0,
        announced_offer: AtomicU32::new(0),
        announced_all: AtomicU8::new(0),
        announced_accepts: AtomicU8::new(0),
        announced_vision: AtomicBool::new(false),
        ram: 0,
        announced_ram: AtomicU32::new(0),
        host: None,
        leaving: None,
        climb,
        moving: None,
        waiting: None,
        waited: false,
        yields: 0,
        baseline: None,
        others,
        others_bytes,
        taking_disk: None,
        gpu: gpu.map(|side| GpuMemory::new(side, &timing.hysteresis)),
        left_elsewhere: None,
        move_pending: None,
        coordinator_room: 0,
        lent_at: Instant::now(),
        placement: Placement::default(),
        disk_runner: DiskRunner {
            store: served.store.clone(),
            runs: Arc::default(),
        },
        disk_micros: 0,
        disk_fetched,
        disk_fetching: Arc::default(),
        disk_from: Instant::now() + timing.disk_after,
        disk_ok,
        disk_build_failures: 0,
        detached_from: None,
        footprint: None,
        unreadable: Unreadable::default(),
        mine: Holdings {
            model: served.manifest.model.clone(),
            ..Default::default()
        },
        hysteresis: timing.hysteresis.clone(),
        grow_due: Some(Instant::now()),
        headers_due: Instant::now(),
        growing: None,
        abandoned: Vec::new(),
        layer_micros: 0,
        layout: None,
        served,
        meter,
        timing,
        watch,
        node,
        peers,
        piece_failures: Arc::default(),
        jobs,
        shared,
        grown,
    };
    // Turns the GPU has no room for. Without a GPU nobody sends any.
    let (short, mut turns) = mpsc::unbounded_channel();
    if adjuster.gpu.is_some() {
        let _ = adjuster.jobs.send(Job::Relief(short));
    }
    let mut tick = tokio::time::interval(adjuster.timing.sample_every);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = tick.tick() => adjuster.tick().await,
            Some(grown) = done.recv() => adjuster.grown(grown).await,
            Some(fetched) = fetched.recv() => adjuster.disk_fetched(fetched).await,
            Some(report) = preparations.recv() => adjuster.prepared(report),
            Some(need) = turns.recv() => adjuster.relieve(need).await,
        }
    }
}

/// A turn asked again within this of being left to another node found none: the
/// node makes room for it itself.
const RELIEF_RETRY: Duration = Duration::from_secs(600);

/// Why the planner leaves a turn refused instead of moving layers for it.
#[derive(Debug, PartialEq, Eq)]
enum NoRelief {
    ShortTurn,
    CoveredElsewhere,
    NoRoomInRam,
    Busy,
}

/// Whether moving `moved` piece bytes and `cache` bytes of their caches to the RAM
/// keeps it within `target`, `caches` bytes of cache held there and `in_ram` piece
/// bytes already.
fn fits_in_ram(
    footprint: Footprint,
    target: u64,
    caches: u64,
    in_ram: u64,
    moved: u64,
    cache: u64,
) -> bool {
    footprint.piece_budget(target, caches.saturating_add(cache)) >= in_ram + moved
}

/// Whether the linear blocks on the GPU keep ggml's state: as the trunk loaded there
/// says (`whole`, its parts' [`Stage::cache_is_whole`]: ggml may not have started, and
/// candle stood in), and before any load as `predicted`.
fn state_in_ggml(whole: impl Iterator<Item = bool>, predicted: bool) -> bool {
    whole.reduce(|a, b| a || b).unwrap_or(predicted)
}

/// The GPU cache memory to publish, only when layers actually run on the GPU
/// and it has readings. Caches of a CPU-only trunk belong to RAM; a stale GPU
/// memory would keep trimming caches that no longer live there.
fn gpu_cache_memory(
    gpu: Option<&GpuMemory>,
    read: Option<(u64, u64)>,
    has_trunk: bool,
    trim: bool,
) -> Option<GpuCacheMemory> {
    match (gpu, read) {
        (Some(memory), Some(read)) if has_trunk => Some(GpuCacheMemory {
            target: memory.target(read),
            own: read.1,
            trim,
        }),
        _ => None,
    }
}

/// Its round is over: what it was reading or fetching for the model stops.
impl Drop for Adjuster {
    fn drop(&mut self) {
        let growing = self.growing.iter().map(|g| &g.cancel);
        for cancel in growing.chain(self.taking_disk.iter().map(|t| &t.cancel)) {
            cancel.store(true, Ordering::Relaxed);
        }
        lock(&self.peers).drain().open_after_adjust();
    }
}

impl Adjuster {
    /// One sample of memory and whatever it calls for, then what waits to be served.
    async fn tick(&mut self) {
        self.waited = false;
        self.follow().await;
        // After looking at the memory, which may have given it up.
        let loaded = (self.growing.as_mut())
            .and_then(|g| Some((g.cancel.clone(), g.want.clone(), Ok(g.loaded.take()?))));
        if let Some(grown) = loaded {
            self.grown(grown).await;
        }
        // Done, or not wanted any more.
        if !self.waited && self.waiting.take().is_some() {
            lock(&self.peers).drain().open_after_adjust();
        }
    }

    /// Whether `change`, which would drop the caches of every conversation, must wait
    /// because the node is answering. The caller leaves it for the next sample, which
    /// decides again with the memory of then. After `drain_patience` the node takes no new
    /// turns, and after as long again the change goes on whoever is answering.
    fn must_wait(&mut self, layout: &Layout, change: &str) -> bool {
        let drain = lock(&self.peers).drain();
        if !drain.busy() || !self.may_be_answering(layout) {
            return false;
        }
        // About to change rung, it is that change that says until when.
        if self.moving.is_some() {
            return true;
        }
        let patience = self.timing.drain_patience;
        let waiting = self.waiting.map(|since| since.elapsed());
        match waiting {
            None => {
                info!("{change}: waiting for the answers under way to end");
                self.waiting = Some(Instant::now());
            }
            Some(waited) if waited >= 2 * patience => {
                warn!(?waited, "{change} with answers under way: they start over");
                return false;
            }
            Some(waited) if waited >= patience && !drain.closed() => {
                info!("{change}: no new turns until the answers under way end");
                drain.close_to_adjust();
            }
            Some(_) => {}
        }
        self.waited = true;
        true
    }

    /// Whether an answer may be going through its layers: it holds some, and the network
    /// can run the model. If not, a question under way waits for layers, perhaps for the
    /// ones it is about to take.
    fn may_be_answering(&self, layout: &Layout) -> bool {
        self.mine.serves() && self.network_runs(layout)
    }

    /// Whether the nodes, this one too, serve every layer of the model now.
    fn network_runs(&self, layout: &Layout) -> bool {
        self.runs_without(layout, &[], &Scope::Everyone)
    }

    /// Whether the model served runs on the PCs of `scope`, with `gone` left out.
    fn runs_without(&self, layout: &Layout, gone: &[PeerId], scope: &Scope) -> bool {
        let scope = scope.narrowed(&Scope::except(gone.iter().copied()));
        self.covered(self.model(), layout, scope)
    }

    /// Whether `model`, laid out as `layout`, runs on the PCs of `scope`.
    fn covered(&self, model: &str, layout: &Layout, scope: Scope) -> bool {
        ModelConfig::from_metadata(&layout.metadata).is_ok_and(|config| {
            let finder = ChainFinder {
                peers: self.peers.clone(),
                model: model.to_owned(),
                layers: config.trunk_len() as u32,
                experts: config.expert_count as u32,
                dense_layers: config.leading_dense as u32,
                // Whoever coordinates, it runs.
                coordinator: 0,
                tail: config.shared_tail().map(|layer| layer as u32),
                scope,
            };
            finder.covered()
        })
    }

    async fn follow(&mut self) {
        let Some((free, own)) = self.readings() else {
            return;
        };
        let target = memory::target(free, own);
        // The first sample, with nothing loaded: what the process takes without
        // pieces (kept across a change of model).
        self.baseline.get_or_insert(own);
        let gpu = self.read_gpu();
        self.follow_offer(target, gpu);
        self.announce_offer();
        if !self.climb().await {
            return; // Still listening to the network before it chooses a model.
        }
        let Some(layout) = self.layout().await else {
            return;
        };
        let footprint = *(self.footprint).get_or_insert_with(|| {
            Footprint::new(self.baseline.unwrap_or(own), layout.experts > 0)
        });
        self.publish(target, gpu);
        self.leave_room_beside(&layout, gpu).await;
        // About to change rung, it takes and moves nothing: swapping what it serves
        // would drop the caches it is waiting for. A lack of memory still shrinks it.
        let moving = self.moving.is_some();
        if !moving {
            self.give_way(&layout).await;
        }
        // Taken before the network is looked at: whatever a peer says from here on
        // is news to the choice made now.
        let now = Instant::now();
        self.follow_memory(&layout, footprint, (free, own, target), gpu, now)
            .await;
        if !moving {
            self.give_back(&layout).await;
            self.follow_disk(&layout, footprint, target, now).await;
        }
        self.follow_disk_speed();
        // Said once the choice is made, in RAM (or the GPU) and on disk.
        if self.mine.tramos.is_empty() && self.growing.is_none() && self.grow_due.is_none() {
            let phase = without_layers(!self.mine.disk.is_empty(), self.taking_disk.is_some());
            lock(&self.peers).set_startup(phase);
        }
    }

    /// Sets what the weights leave free on the GPU, if it has one, with `read` there
    /// (free and own memory).
    async fn leave_room_beside(&mut self, layout: &Layout, read: Option<(u64, u64)>) {
        let Some(device) = self.gpu_device() else {
            return;
        };
        // On a GPU the coordinator's token table stays in RAM (`Stage`).
        let table = match device.is_cpu() {
            true => 0,
            false => layout.table_off_gpu_bytes(),
        };
        let role = self.reserve().coordinator;
        let Some(caches) = self.caches().await else {
            return;
        };
        let model = self.served.manifest.model.clone();
        let full = Rung::builtin_named(&model).map_or(0, |r| r.coordinator);
        self.coordinator_room = gpu::coordinator_room(
            self.coordinator_room,
            role.saturating_sub(table),
            caches.gpu_coordinating,
            full.saturating_sub(table),
        );
        if let Some(gpu) = &mut self.gpu {
            let held = current(&self.shared);
            let ggml_state = iamule_model::ggml::get()
                .and_then(|_| ModelConfig::from_metadata(&layout.metadata).ok())
                .filter(|config| {
                    let loaded = (held.trunk.iter())
                        .filter(|stage| stage.on_gpu() && stage.config() == config)
                        .map(Stage::cache_is_whole);
                    config.linear.is_some() && state_in_ggml(loaded, config.ggml_admits())
                })
                .map(|config| config.ggml_state_bytes(0..config.num_layers));
            gpu.leave_beside(&model, self.coordinator_room, ggml_state);
        }
        if let Some((free, own)) = read {
            debug!(
                free_mb = free >> 20,
                own_mb = own >> 20,
                caches_mb = caches.gpu_held >> 20,
                coordinating_mb = caches.gpu_coordinating >> 20,
                "GPU memory sample"
            );
        }
    }

    /// What the sample of memory (free RAM, own memory and the target they give, and
    /// free memory and own memory on the GPU, if read) taken at `now` calls for, once
    /// memory has been off target long enough (or at start): `decide`, and doing it.
    /// The RAM goes first, but for the GPU short of memory (`combine`); the GPU moving,
    /// its room changes and the node decides on the RAM's target now
    /// (`decide_gpu_shrink` when it shrank). Holding, it moves layers between the GPU
    /// and the RAM if their room calls for it.
    async fn follow_memory(
        &mut self,
        layout: &Arc<Layout>,
        footprint: Footprint,
        (free, own, target): (u64, u64, u64),
        gpu: Option<(u64, u64)>,
        now: Instant,
    ) {
        // Deviations within one layer are noise: acting on them would drop a layer
        // only to fetch it again.
        let band = footprint.real(choose::largest_trunk_bytes(layout));
        let ram = self.hysteresis.sample(now, free, own, band);
        let mut on_gpu = self.sample_gpu(layout, gpu, now);
        // The weights stop short of the target on purpose (the caches' share), so the
        // GPU calls to grow for good: only when that would be of use.
        if matches!(on_gpu, Adjust::Grow(_))
            && let Some(read) = gpu
            && !self.gpu_would_gain(layout, read).await
        {
            on_gpu = Adjust::Hold;
        }
        // Under the valve, layers move only if nothing else gives room.
        let mut gpu = gpu;
        if matches!(on_gpu, Adjust::Shrink(_))
            && let Some(read) = gpu
        {
            if self.spares_the_layers(read).await {
                on_gpu = Adjust::Hold;
            } else {
                // What was given back and dropped meanwhile is free now.
                if let Some(caches) = self.caches().await
                    && let Some(memory) = &mut self.gpu
                {
                    memory.caches = caches.gpu_held;
                }
                gpu = self.read_gpu();
            }
        }
        let due = self.growing.is_none() && self.grow_due.is_some_and(|at| now >= at);
        let Combined {
            adjust,
            by_gpu,
            ram_grow_postponed,
        } = combine(ram, on_gpu, target, due);
        let target = match adjust {
            Adjust::Hold | Adjust::Grow(_) if self.moving.is_some() => return,
            Adjust::Hold => {
                self.follow_placement(layout, false).await;
                return;
            }
            Adjust::Grow(_) if self.growing.is_some() => return,
            // A load given up still holds memory: what fits is asked once it is gone,
            // before the GPU's room is read with it.
            Adjust::Grow(_) if !self.abandoned.is_empty() => {
                self.hysteresis.again(now, ram);
                if let Some(gpu) = &mut self.gpu {
                    gpu.hysteresis.again(now, on_gpu);
                }
                return;
            }
            Adjust::Grow(target) | Adjust::Shrink(target) => target,
        };
        let Some(caches) = self.caches().await else {
            return;
        };
        let gpu_room = self.gpu.as_ref().map(|gpu| gpu.room);
        if let Some(read) = gpu {
            self.follow_gpu(layout, read, on_gpu, due, caches.gpu_held);
        }
        let seen = self.seen(layout, now, caches.coordinating);
        let situation = Situation {
            layout,
            model: self.model(),
            me: self.node.peer_id(),
            coverage: &seen.coverage,
            taking: &seen.taking,
            rivals: &seen.network.rivals,
            mine: &self.mine,
            footprint,
            own,
            caches: caches.held,
            droppable: caches.droppable,
            disk: self.disk_budget(),
            disk_work: self.disk_work(layout, footprint),
            reserve: seen.reserve,
            gpu: self.gpu_room(layout),
        };
        let (change, let_disk_go) = match adjust {
            Adjust::Shrink(_) if by_gpu => decide_gpu_shrink(target, &situation),
            _ => decide_with_disk(adjust, &situation),
        };
        // Held over what the reserve leaves, or by a factor measured higher, but it all
        // fits: nothing goes for memory nobody asked for. With layers missing in the
        // network it does: its room may be for one of them. Nor does all fit if some must
        // leave the GPU for the RAM.
        let stays = fits_as_it_is(adjust, &change, own)
            && self
                .placement_of(layout, &self.mine)
                .gpu_bytes(layout, &self.mine)
                >= self.gpu_held()
            && self.network_runs(layout);
        let (change, let_disk_go) = if stays {
            (Change::Hold, false)
        } else {
            (change, let_disk_go)
        };
        let short = |hysteresis: &Hysteresis, adjust| {
            matches!(adjust, Adjust::Shrink(_)) && hysteresis.under_valve()
        };
        let urgent = short(&self.hysteresis, ram)
            || (self.gpu.as_ref()).is_some_and(|gpu| short(&gpu.hysteresis, on_gpu));
        let situation = if let_disk_go {
            Situation {
                disk_work: 0,
                ..situation
            }
        } else {
            situation
        };
        debug!(?adjust, free, own, ?change, "memory sample");
        let cache_memory = match &change {
            Change::Shrink(keep) => shrink_cache_memory(&situation, target, keep),
            Change::Hold | Change::Grow(_) => 0,
        };
        let mut put_off =
            let_disk_go && !urgent && self.must_wait(layout, "letting the disk layers go");
        if let_disk_go && !put_off {
            self.let_disk_go(layout, now).await;
        }
        match change {
            _ if put_off => {}
            Change::Hold => {
                let grow_due = self.grow_due.take();
                // Nothing more fits by a guessed factor: measure it, so the guess
                // does not keep the node small for good. Nor is a measurement owed
                // since a switch of models left for later.
                if footprint.guessed || self.leaving.is_some() {
                    self.measure().await;
                }
                put_off = !self.follow_placement(layout, urgent).await;
                if put_off {
                    self.grow_due = grow_due;
                }
            }
            Change::Shrink(keep) => {
                let why = if by_gpu {
                    "this PC needs the GPU's memory"
                } else if matches!(adjust, Adjust::Shrink(_)) {
                    "this PC needs the memory"
                } else {
                    "what is held no longer fits in the memory the node may take"
                };
                if self.waiting.is_none() {
                    info!(
                        own_mb = own >> 20,
                        target_mb = target >> 20,
                        free_mb = free >> 20,
                        factor = format!("{:.2}", footprint.factor),
                        "shrinking: {why}"
                    );
                }
                put_off = !self
                    .shrink(layout, cache_memory, keep, !by_gpu, urgent)
                    .await;
            }
            // Chosen with memory still taken by a load given up: asked again.
            Change::Grow(_) if !self.abandoned.is_empty() => put_off = true,
            Change::Grow(_) if self.must_wait(layout, "growing") => put_off = true,
            Change::Grow(want) => {
                // Just changed, it takes what it got ready, while that still fits.
                let room = footprint.piece_budget(target, 0) + self.gpu_room(layout);
                let want = match self.prepared_want.take() {
                    Some(prepared)
                        if self.mine.tramos.is_empty()
                            && choose::bytes(layout, &prepared) <= room =>
                    {
                        prepared
                    }
                    _ => want,
                };
                self.grow(layout.clone(), want, now).await
            }
        }
        // What the memory called for is asked again at the next sample, if it is still off
        // target; until then the GPU's room is the one its layers were placed by.
        if put_off {
            self.hysteresis.again(now, ram);
            if let (Some(gpu), Some(room)) = (&mut self.gpu, gpu_room) {
                gpu.hysteresis.again(now, on_gpu);
                gpu.room = room;
            }
        }
        // Last: it overrides the `None` that `Change::Hold` and `cancel_grow` set. (The
        // early returns above lose nothing: a postponed grow comes with a shrink, and the
        // caches are only unknown once the work loop is gone.)
        if ram_grow_postponed {
            self.grow_due = Some(now);
        }
    }

    /// What the GPU's memory calls for besides the change of what is held, with `read`
    /// (free and own memory there) and `on_gpu` what its hysteresis said, `caches` the
    /// bytes of the caches there. Short of memory, the caches there are trimmed to
    /// their memory first (they never make a layer leave), and a grow loading more
    /// onto the GPU than its room now stops. Its room follows its memory when that
    /// moves, and is read again when a grow is due (as the RAM's target is).
    fn follow_gpu(
        &mut self,
        layout: &Layout,
        read: (u64, u64),
        on_gpu: Adjust,
        due: bool,
        caches: u64,
    ) {
        let held = self.gpu_held();
        let trim = matches!(on_gpu, Adjust::Shrink(_))
            .then(|| self.gpu_cache_memory(Some(read), true))
            .flatten();
        let Some(gpu) = &mut self.gpu else { return };
        gpu.caches = caches;
        if let Some(trim) = trim {
            let _ = self.jobs.send(Job::SetGpuCacheMemory(trim));
        }
        if on_gpu == Adjust::Hold && !due {
            return;
        }
        let room = gpu.room_of(read, held);
        // Only a shrink takes layers off the GPU: otherwise the room never falls below
        // what runs there.
        gpu.room = if matches!(on_gpu, Adjust::Shrink(_)) {
            room
        } else {
            room.max(held.min(gpu.room))
        };
        let room = gpu.room;
        let too_big =
            (self.growing.as_ref()).is_some_and(|g| g.placement.gpu_bytes(layout, &g.want) > room);
        if matches!(on_gpu, Adjust::Shrink(_)) && too_big {
            self.cancel_grow(false);
        }
    }

    /// Under the GPU's valve with `read` there: gives back first what is reserved and
    /// unused, then the caches of the conversations with no turn in progress, and
    /// answers whether that was enough to keep every layer where it is.
    async fn spares_the_layers(&mut self, read: (u64, u64)) -> bool {
        let Some(gpu) = &mut self.gpu else {
            return false;
        };
        if !gpu.hysteresis.under_valve() {
            return false;
        }
        if gpu.release_clears_valve() {
            info!("GPU memory given back: no layer moves");
            return true;
        }
        // What is being computed is not free yet: the worker gives it back once
        // that call ends, a turn in progress or not.
        let (done, released) = oneshot::channel();
        if self.jobs.send(Job::Release(done)).is_ok() {
            let _ = tokio::time::timeout(memory::VALVE_WAIT, released).await;
        }
        if (self.gpu.as_mut()).is_some_and(GpuMemory::release_clears_valve) {
            info!("GPU memory given back after the call in progress: no layer moves");
            return true;
        }
        let Some(caches) = self.caches().await else {
            return false;
        };
        // Not worth losing them if the layers go all the same.
        let short = |gpu: &GpuMemory| gpu.hysteresis.short(read.0 + caches.gpu_droppable);
        if caches.gpu_droppable == 0 || self.gpu.as_ref().is_none_or(short) {
            return false;
        }
        // Those used lately only if the others were not enough.
        for idle in [memory::RECENT_CACHE, Duration::ZERO] {
            let _ = self.jobs.send(Job::DropIdle(idle));
            // Answered once they are gone.
            if self.caches().await.is_none() {
                return false;
            }
            if (self.gpu.as_mut()).is_some_and(GpuMemory::release_clears_valve) {
                return true;
            }
        }
        false
    }

    /// Whether the room the GPU would have with `read` there would be of use
    /// (`GpuMemory::gains`), its caches as they stand now.
    async fn gpu_would_gain(&mut self, layout: &Layout, read: (u64, u64)) -> bool {
        let Some(caches) = self.caches().await else {
            return false;
        };
        let held = self.gpu_held();
        let Some(gpu) = &mut self.gpu else {
            return false;
        };
        gpu.caches = caches.gpu_held;
        let room = gpu.room_of(read, held);
        gpu.gains(layout, &self.mine, &self.placement, room)
    }

    /// Whether `to` puts more on the GPU than what runs there now.
    fn moves_up(&self, layout: &Layout, to: &Placement) -> bool {
        to.goes_up_from(&self.placement, layout, &self.mine)
    }

    /// Reads the GPU's room anew: layers move up by what is free now, not by what was
    /// when the room last moved. Unreadable, nothing more than what runs there fits.
    async fn refresh_room(&mut self) {
        let caches = self.caches().await;
        if let (Some(caches), Some(gpu)) = (&caches, &mut self.gpu) {
            gpu.caches = caches.gpu_held;
        }
        let read = caches.and_then(|_| self.read_gpu());
        let held = self.gpu_held();
        if let Some(gpu) = &mut self.gpu {
            gpu.room = match read {
                Some(read) => gpu.room_of(read, held).max(held.min(gpu.room)),
                None => gpu.room.min(held),
            };
        }
    }

    /// Whether moving layers from where they run to `to` waits. Only a move to the GPU
    /// does: it drops every cache for speed alone, so it has to gain two layers or
    /// put the whole trunk there, with no conversation used lately (less lately for a
    /// big gain) or after waiting `max_move_wait`, with no turn in progress.
    async fn not_worth_moving(&mut self, layout: &Layout, to: &Placement) -> bool {
        let from = &self.placement;
        // A layer with its experts counts twice.
        let layers = |p: &Placement| p.gpu_layers() + p.gpu.len() as u32;
        let gain = layers(to).saturating_sub(layers(from));
        let completes = to.cpu.is_empty() && !from.cpu.is_empty();
        let trunk = to.gpu_layers() + to.cpu.len() as u32;
        if !self.moves_up(layout, to) {
            self.move_pending = None;
            return false;
        }
        if !completes && gain < 2 {
            self.move_pending = None;
            return true;
        }
        let since = *self.move_pending.get_or_insert_with(Instant::now);
        let Some(caches) = self.caches().await else {
            return true;
        };
        if since.elapsed() >= self.timing.max_move_wait {
            return caches.in_turn > 0;
        }
        let idle = if gain * 4 >= trunk {
            self.timing.idle_before_big_move
        } else {
            self.timing.idle_before_move
        };
        (caches.last_used).is_some_and(|at| at.elapsed() < idle)
    }

    /// The piece bytes of what it holds that run on the GPU.
    fn gpu_held(&self) -> u64 {
        (self.layout.as_ref()).map_or(0, |layout| self.placement.gpu_bytes(layout, &self.mine))
    }

    /// Free memory of the GPU and what the node takes there, if it has one and can
    /// read it (`GpuMemory::readings`).
    fn read_gpu(&mut self) -> Option<(u64, u64)> {
        let held = self.gpu_held();
        self.gpu.as_mut().and_then(|gpu| gpu.readings(held))
    }

    /// What the GPU's memory calls for, with `read` (free and own memory there) taken
    /// at `now`: its hysteresis, with a band of the larger of a trunk piece and one
    /// layer's experts, the two movements the GPU can make. `Hold` without a GPU or
    /// without readings.
    fn sample_gpu(&mut self, layout: &Layout, read: Option<(u64, u64)>, now: Instant) -> Adjust {
        match (&mut self.gpu, read) {
            (Some(gpu), Some((free, own))) => {
                let band = gpu.footprint.real(
                    choose::largest_trunk_bytes(layout).max(choose::largest_experts_bytes(layout)),
                );
                gpu.hysteresis.sample(now, free, own, band)
            }
            _ => Adjust::Hold,
        }
    }

    /// The piece bytes the GPU may take (0 without one; `GpuMemory::room_to_fill`).
    fn gpu_room(&self, layout: &Layout) -> u64 {
        (self.gpu.as_ref()).map_or(0, |gpu| gpu.room_to_fill(layout, &self.mine))
    }

    /// The trunk's layers that run on the GPU, as ranges for the log and the status:
    /// those with their experts there, then those whose experts are in RAM.
    fn gpu_parts(&self) -> (Vec<Range<u32>>, Vec<Range<u32>>) {
        let nonempty = |r: &Range<u32>| (!r.is_empty()).then(|| r.clone()).into_iter();
        (
            nonempty(&self.placement.gpu).collect(),
            nonempty(&self.placement.gpu_trunk).collect(),
        )
    }

    /// Where the trunk of `h` would run with the GPU's room as it stands.
    fn placement_of(&self, layout: &Layout, h: &Holdings) -> Placement {
        match &self.gpu {
            Some(gpu) => gpu.placement(layout, h),
            None => Placement::of(layout, h, 0),
        }
    }

    /// candle's device of its GPU, if it has one (else no layer goes there).
    fn gpu_device(&self) -> Option<Device> {
        self.gpu.as_ref().map(|gpu| gpu.device.clone())
    }

    /// Moves layers between the GPU and the RAM if the GPU's room no longer matches
    /// where they run: it grew, or it shrank and the RAM takes what leaves it. Not
    /// while a grow is under way: what that loads is placed by the room it started
    /// with, and moved at a later sample if need be. Nor while it answers, unless `urgent`:
    /// `false` if they were left for later.
    async fn follow_placement(&mut self, layout: &Arc<Layout>, urgent: bool) -> bool {
        let mut placement = self.placement_of(layout, &self.mine);
        if !urgent && self.moves_up(layout, &placement) {
            self.refresh_room().await;
            placement = self.placement_of(layout, &self.mine);
        }
        if placement == self.placement {
            self.move_pending = None;
        }
        if self.growing.is_some() || placement == self.placement {
            return true;
        }
        // Looked at again at every sample that holds still.
        if !urgent && self.not_worth_moving(layout, &placement).await {
            return true;
        }
        if !urgent && self.must_wait(layout, "moving layers") {
            return false;
        }
        info!(
            before = ?(
                &self.placement.gpu,
                &self.placement.gpu_trunk,
                &self.placement.cpu
            ),
            after = ?(&placement.gpu, &placement.gpu_trunk, &placement.cpu),
            "moving layers"
        );
        self.rebuild(layout, self.mine.clone()).await;
        true
    }

    /// A turn the GPU has no room for (issue #196): moves the fewest last layers to
    /// the RAM that make room for its cache, unless refusing costs less, and tells
    /// the work loop which.
    async fn relieve(&mut self, need: CacheNeed) {
        let made = self.make_room_for(&need).await;
        if let Err(why) = &made {
            info!(
                ?why,
                positions = need.positions,
                "a turn does not fit on the GPU: refused, no layer moves"
            );
        }
        let _ = self.jobs.send(Job::Relieved(need.ask, made.is_ok()));
    }

    /// Moves the layers `relief` says, if any, and publishes the memory left for
    /// caches, so that the work loop sees it before it runs the turn again.
    async fn make_room_for(&mut self, need: &CacheNeed) -> Result<(), NoRelief> {
        if self.moving.is_some() {
            return Err(NoRelief::Busy);
        }
        let layout = self.layout.clone().ok_or(NoRelief::Busy)?;
        let layers = self.relief(&layout, need, Instant::now()).await?;
        // None to move: it fits the memory published below (the one set now may be
        // lower, trimmed by a shrink of the GPU).
        if layers > 0 {
            self.lend(&layout, layers, need.positions).await?;
        }
        // The turn runs again whatever can be published.
        if let (Some(caches), Some(gpu)) = (self.caches().await, &mut self.gpu) {
            gpu.caches = caches.gpu_held;
        }
        let read = self.read_gpu();
        if let Some((free, own)) = self.readings() {
            self.publish(memory::target(free, own), read);
        }
        Ok(())
    }

    /// Moves the last `layers` GPU layers to the RAM for a turn of `positions`.
    async fn lend(
        &mut self,
        layout: &Arc<Layout>,
        layers: u32,
        positions: u64,
    ) -> Result<(), NoRelief> {
        let cap = self.placement.gpu_layers() - layers;
        let gpu = self.gpu.as_mut().ok_or(NoRelief::Busy)?;
        let before = gpu.layer_cap.replace(cap);
        info!(
            layers,
            positions,
            "moving the last GPU layers to the RAM: a turn's cache needs the GPU's memory"
        );
        if !self.rebuild(layout, self.mine.clone()).await {
            // It said why.
            if let Some(gpu) = &mut self.gpu {
                gpu.layer_cap = before;
            }
            return Err(NoRelief::Busy);
        }
        self.lent_at = Instant::now();
        Ok(())
    }

    /// How many of the last GPU layers to move to the RAM for `need`, or why none.
    async fn relief(
        &mut self,
        layout: &Arc<Layout>,
        need: &CacheNeed,
        now: Instant,
    ) -> Result<u32, NoRelief> {
        let (Some(footprint), Some(gpu)) = (self.footprint, &self.gpu) else {
            return Err(NoRelief::Busy);
        };
        let gpu_footprint = gpu.footprint;
        // What only waits to be served gives way to the turn.
        if self.growing.as_ref().is_some_and(|g| g.loaded.is_some()) {
            self.stop_growing(now);
            self.claim();
        }
        if self.growing.is_some() {
            return Err(NoRelief::Busy);
        }
        if need.positions < memory::RESERVED_TOKENS {
            return Err(NoRelief::ShortTurn);
        }
        if self.covered_elsewhere(layout, now) {
            let asked_again = self.left_elsewhere.is_some_and(|(peer, at)| {
                peer == need.asker && now.saturating_duration_since(at) < RELIEF_RETRY
            });
            if !asked_again {
                self.left_elsewhere = Some((need.asker, now));
                return Err(NoRelief::CoveredElsewhere);
            }
        }
        let placement = self.placement.clone();
        let on_gpu = placement.gpu_layers();
        let start = placement.gpu.start as usize;
        let mut per_layer =
            current(&self.shared).trunk_layer_cache_bytes(start..placement.cpu.start as usize);
        // Only the layers the turn runs take cache.
        for (layer, bytes) in (placement.gpu.start..).zip(&mut per_layer) {
            if !need.layers.contains(&layer) {
                *bytes = 0;
            }
        }
        // An indivisible trunk goes whole or not at all.
        if layout.is_loop() {
            per_layer = vec![per_layer.iter().sum()];
        }
        let held = placement.gpu_bytes(layout, &self.mine);
        let moved = |k: u32| held - (placement.lending(layout, k)).gpu_bytes(layout, &self.mine);
        let fewest = gpu::layers_to_ram(need, &per_layer, |k| gpu_footprint.real(moved(k)));
        let layers = if layout.is_loop() && fewest > 0 {
            on_gpu
        } else {
            fewest
        };
        if layers == 0 {
            return Ok(0);
        }
        let cache: u64 = per_layer[per_layer.len() - fewest as usize..].iter().sum();
        // Besides, what the turn takes in the layers that are in RAM already.
        let cache = (cache.saturating_add(need.ram_per_position)).saturating_mul(need.positions);
        let moved = moved(fewest);
        let (free, own) = self.readings().ok_or(NoRelief::Busy)?;
        let target = memory::target(free, own).saturating_sub(self.disk_work(layout, footprint));
        let caches = self.caches().await.ok_or(NoRelief::Busy)?;
        // Another turn started while this one waited: the move would drop its cache.
        if caches.in_turn > need.in_turn {
            return Err(NoRelief::Busy);
        }
        let in_ram = self.ram_bytes(layout);
        // The move drops every session: only what coordinating holds stays.
        if !fits_in_ram(footprint, target, caches.coordinating, in_ram, moved, cache) {
            return Err(NoRelief::NoRoomInRam);
        }
        Ok(layers)
    }

    /// Whether other nodes serve every piece of its trunk, so a client can go there.
    fn covered_elsewhere(&self, layout: &Layout, now: Instant) -> bool {
        let trunk = Holdings {
            tramos: (self.mine.tramos.iter())
                .filter(|t| t.trunk)
                .cloned()
                .collect(),
            ..Default::default()
        };
        let pieces = choose::pieces(layout, &trunk);
        let network = lock(&self.peers).network(self.model(), now, self.timing.rival_window);
        let coverage = Coverage::from_network(layout, self.model(), network.served.iter());
        !pieces.is_empty() && pieces.iter().all(|piece| coverage.count(piece) >= 1)
    }

    /// Gives the lent layers back to the GPU once the node holds no conversation. Not
    /// right after lending: the move dropped the caches, and its client is about to
    /// compute its turn again.
    async fn give_back(&mut self, layout: &Arc<Layout>) {
        let lent = self.gpu.as_ref().is_some_and(|gpu| gpu.layer_cap.is_some());
        if !lent || self.growing.is_some() || self.lent_at.elapsed() < self.timing.retry {
            return;
        }
        // Not waiting for every conversation to go for ever.
        let overdue = self.lent_at.elapsed() >= self.timing.max_move_wait;
        let keep = |c: CacheStatus| c.conversations > 0 && !(overdue && c.in_turn == 0);
        if self.caches().await.is_none_or(keep) {
            return;
        }
        // A question that has not reached the layers yet has no conversation here, but will.
        if self.must_wait(layout, "giving the lent layers back to the GPU") {
            return;
        }
        if let Some(gpu) = &mut self.gpu {
            gpu.layer_cap = None;
        }
        info!("the lent layers go back to the GPU");
        self.refresh_room().await;
        self.follow_placement(layout, true).await;
    }

    /// Free RAM and own memory, or `None` (said once until they come back).
    fn readings(&mut self) -> Option<(u64, u64)> {
        let readings = self
            .meter
            .free_ram()
            .and_then(|free| Ok((free, self.meter.own_ram()?)));
        self.unreadable.check(readings, "this node holds still")
    }

    /// Whether a layer of the trunk runs on the GPU now: only then do the
    /// sessions keep caches there, and only then does their memory mean anything.
    fn has_gpu_trunk(&self) -> bool {
        let (whole, trunk) = self.gpu_parts();
        !whole.is_empty() || !trunk.is_empty()
    }

    /// The GPU cache memory to send, if at all. Without a layer on the GPU the
    /// caches are in RAM: telling the work loop about a GPU memory would leave
    /// one behind even when every layer went back to the CPU.
    fn gpu_cache_memory(&self, gpu: Option<(u64, u64)>, trim: bool) -> Option<GpuCacheMemory> {
        gpu_cache_memory(self.gpu.as_ref(), gpu, self.has_gpu_trunk(), trim)
    }

    /// Sets the cache memory of this node: what `target` leaves next to the process,
    /// the pieces it holds in RAM and running its disk tramo (design 5.2.1), but no
    /// less than what the caches take (`CacheMemory::Untrimmed`), which only a shrink
    /// trims. With a GPU, the cache memory there too, from `gpu` read there (free and
    /// own memory): what its target there leaves next to the rest of what the node
    /// takes there. Nothing before the footprint and the layout are known.
    fn publish(&self, target: u64, gpu: Option<(u64, u64)>) {
        let (Some(footprint), Some(layout)) = (self.footprint, &self.layout) else {
            return;
        };
        let target = target.saturating_sub(self.disk_work(layout, footprint));
        let memory = footprint.cache_memory(target, self.ram_bytes(layout));
        let _ = self
            .jobs
            .send(Job::SetCacheMemory(CacheMemory::Untrimmed(memory)));
        if let Some(untrimmed) = self.gpu_cache_memory(gpu, false) {
            let _ = self.jobs.send(Job::SetGpuCacheMemory(untrimmed));
        }
    }

    /// The layout of the model, read from its headers the first time.
    async fn layout(&mut self) -> Option<Arc<Layout>> {
        if let Some(layout) = &self.layout {
            return Some(layout.clone());
        }
        if Instant::now() < self.headers_due {
            return None;
        }
        let (store, manifest) = (self.served.store.clone(), self.served.manifest);
        let read = tokio::task::spawn_blocking(move || manifest.layout(&store.headers()?)).await;
        match read.map_err(anyhow::Error::from).and_then(|read| read) {
            Ok(layout) => {
                info!(
                    model = %self.model(),
                    layers = layout.layers,
                    experts = layout.experts,
                    "model headers read"
                );
                let layout = Arc::new(layout);
                self.layout = Some(layout.clone());
                Some(layout)
            }
            Err(e) => {
                self.headers_due = Instant::now() + self.timing.retry;
                error!(
                    "cannot read the headers of {}: {e:#}. Trying again in {:?}",
                    self.model(),
                    self.timing.retry
                );
                None
            }
        }
    }

    /// How the sessions' caches stand.
    async fn caches(&self) -> Option<CacheStatus> {
        let (reply, status) = oneshot::channel();
        self.jobs.send(Job::Caches(reply)).ok()?;
        status.await.ok()
    }

    /// The name of the model it serves.
    fn model(&self) -> &str {
        &self.served.manifest.model
    }

    /// The piece bytes of what it holds that are in RAM: not on the GPU.
    fn ram_bytes(&self, layout: &Layout) -> u64 {
        let on_gpu = self.placement.gpu_bytes(layout, &self.mine);
        choose::bytes(layout, &self.mine).saturating_sub(on_gpu)
    }

    /// The piece bytes the disk may take, or no limit if it cannot be read. The
    /// pieces of the other models of its ladder count as room: they go first. No
    /// limit either for a node that may not download: it only uses what it has.
    fn disk_budget(&self) -> u64 {
        if !self.served.download {
            return u64::MAX;
        }
        let store = &self.served.store;
        let next = (self.preparing.as_ref()).map_or(0, |next| next.reserved_bytes())
            + self.kept_left().map_or(0, |left| left.disk_bytes());
        match self.meter.free_disk(store.dir()) {
            Ok(free) => memory::disk_budget(free, store.disk_bytes() + self.others_bytes)
                .saturating_sub(next),
            Err(e) => {
                warn!("cannot read the free disk: {e:#}");
                u64::MAX
            }
        }
    }

    fn tell(&self, step: Step) {
        if let Some(watch) = &self.watch {
            let _ = watch.send(step);
        }
    }

    /// `holdings` with what the node is taking besides: in RAM (the grow under way)
    /// and on disk. Every announcement says both.
    fn with_taking(&self, holdings: &Holdings) -> Holdings {
        Holdings {
            taking: self
                .growing
                .as_ref()
                .map_or_else(Vec::new, |g| g.want.tramos.clone()),
            disk_taking: self
                .taking_disk
                .as_ref()
                .map_or_else(Vec::new, |t| t.layers.clone()),
            ..holdings.clone()
        }
    }

    /// What the node says about its disk: nothing at all, and the incapacity mark,
    /// once disk layers have been disabled. The speed follows the same rule, so this
    /// is what both the network and the observer of the node hear.
    fn with_disk_capacity(&self, holdings: &Holdings) -> Holdings {
        let mut holdings = self.with_taking(holdings);
        if !self.disk_ok {
            holdings.mark_no_disk();
        } else if holdings.disk.is_empty() {
            holdings.disk_micros = 0;
        } else {
            holdings.disk_micros = self.disk_micros;
        }
        holdings
    }

    /// What the network hears when the node holds `holdings`: also what it is
    /// taking, and its speed; `None` if that says nothing.
    fn announcement(&self, holdings: &Holdings) -> Option<Holdings> {
        let holdings = self.with_disk_capacity(holdings);
        let offer = self.offered();
        self.announced_offer.store(offer, Ordering::Relaxed);
        self.announced_ram.store(self.ram, Ordering::Relaxed);
        // Read once, so that `would` cannot disagree with `accepts`.
        let (all, accepts) = self.rungs();
        self.announced_all.store(all, Ordering::Relaxed);
        self.announced_accepts.store(accepts, Ordering::Relaxed);
        // With nothing downloaded or allowed yet it says what a node that serves
        // nothing says.
        if self.climb.is_some() && all == 0 {
            return None;
        }
        // What a yes would add to it.
        let would = if all == accepts { 0 } else { all };
        // Listening, it offers its memory under no model: it votes for none yet,
        // least of all the one it started with.
        let model = if self.listening() {
            String::new()
        } else {
            holdings.model
        };
        let vision = self.reads_images(&model);
        self.announced_vision.store(vision, Ordering::Relaxed);
        let holdings = Holdings {
            model,
            vision,
            layer_micros: self.layer_micros,
            offer,
            ram: self.ram,
            accepts,
            would,
            next: (self.preparing.as_ref())
                .filter(|next| !next.idle())
                .map(prepare::Preparation::announced),
            ..holdings
        };
        holds_any(&holdings).then_some(holdings)
    }

    /// The rungs of its ladder it may download or has, and those of them it accepts
    /// now; 0 without a ladder.
    fn rungs(&self) -> (u8, u8) {
        self.climb.as_ref().map_or((0, 0), |c| {
            let all = c.ladder.accepts.load(Ordering::Relaxed) & !self.barred();
            (all, c.allowed(all, Instant::now()))
        })
    }

    /// Whether it says it reads images, serving `model` (none while it listens).
    fn reads_images(&self, model: &str) -> bool {
        let downloads = Downloads::allowed(self.served.download);
        crate::coordinate::model_named(model)
            .is_some_and(|model| image_encoder::available(model, downloads))
    }

    /// What the node sees of the network now, and the reserve it weighs against it:
    /// `coordinating` real bytes of the coordinator are already loaded.
    fn seen(&mut self, layout: &Layout, now: Instant, coordinating: u64) -> Sampled {
        let rung = (self.climb.as_ref()).and_then(|c| c.ladder.ladder.rung_of(self.model()));
        let network = {
            let peers = lock(&self.peers);
            let window = self.timing.rival_window;
            peers.network_of(self.model(), rung, now, window)
        };
        let coverage = Coverage::from_network(layout, self.model(), network.served.iter());
        let taking = Coverage::from_network(layout, self.model(), network.taking.iter());
        let reserve = Reserve {
            coordinating,
            ..self.reserve()
        };
        Sampled {
            network,
            coverage,
            taking,
            reserve,
        }
    }

    /// What the network's reserved conversations ask of this node's RAM. The role of
    /// coordinator host is remembered between samples (`hosts_coordinator`'s hysteresis).
    fn reserve(&mut self) -> Reserve {
        let rung = Rung::builtin_named(self.model());
        let serves = self.mine.serves();
        let hosts = follow_host(
            &mut self.host,
            &lock(&self.peers),
            &self.served.manifest.model,
            self.node.peer_id(),
            offer_bytes(self.ram),
            serves,
        );
        Reserve {
            cache_per_piece: rung.map_or(0.0, |r| r.cache_reserve as f64 / r.need.max(1) as f64),
            coordinator: rung.filter(|_| hosts).map_or(0, |r| r.coordinator),
            coordinating: 0,
        }
    }

    /// Whether the node still listens to the network before it chooses a model.
    fn listening(&self) -> bool {
        (self.climb.as_ref()).is_some_and(|c| c.choice.current().is_none())
    }

    /// Whether the node offers its memory: only with a ladder (a node of a fixed
    /// model counts by what it serves). While it listens it offers under no model
    /// (`announcement`), so that the nodes that start together all choose on the same
    /// offers.
    fn offers_memory(&self) -> bool {
        self.climb.is_some()
    }

    /// What its offer counts piece bytes of the RAM by: its footprint, or before it
    /// knows one (listening, or just after a switch) the default for the model it
    /// serves, from its baseline.
    fn offer_footprint(&self) -> Footprint {
        self.footprint.unwrap_or_else(|| {
            let moe = self.climb.as_ref().is_some_and(|c| {
                let ladder = &c.ladder.ladder;
                (ladder.rung_of(self.model())).is_some_and(|i| ladder.rungs[i].id.is_moe())
            });
            Footprint::new(self.baseline.unwrap_or(0), moe)
        })
    }

    /// The offer its announcements carry.
    fn offered(&self) -> u32 {
        if self.offers_memory() { self.offer } else { 0 }
    }

    /// The piece bytes this node offers with `target` real bytes of RAM to take and
    /// `gpu` read on its GPU (free and own memory), if they moved by more than a tenth
    /// since they were last set (`offer_moved`): announced by `announce_offer`. The
    /// RAM's and the GPU's add up (design 5.2), whatever the model: the offer is the
    /// node's, for every model of the ladder.
    fn follow_offer(&mut self, target: u64, gpu: Option<(u64, u64)>) {
        let ram = self.offer_footprint().piece_budget(target, 0);
        let on_gpu = match (&self.gpu, gpu) {
            (Some(memory), Some(read)) => {
                let held = (self.layout.as_ref())
                    .map_or(0, |layout| self.placement.gpu_bytes(layout, &self.mine));
                memory.room_of(read, held)
            }
            _ => 0,
        };
        let units = offer_units(ram + on_gpu);
        if offer_moved(self.offer, units) {
            self.offer = units;
        }
        // The RAM it can give the model, its pieces included: what the target leaves
        // over the process. Whatever it loads (the coordinator, caches) is in `own`, which
        // `target` counts, so loading it does not lower what it announces.
        let ram = offer_units(target.saturating_sub(self.offer_footprint().baseline));
        if offer_moved(self.ram, ram) {
            self.ram = ram;
        }
    }

    /// Announces the memory this node offers, if it is not what it last announced.
    /// Peers choose nothing on it: no step is told.
    fn announce_offer(&mut self) {
        let offer = self.offered();
        if offer == self.announced_offer.load(Ordering::Relaxed)
            && self.ram == self.announced_ram.load(Ordering::Relaxed)
            && self.rungs()
                == (
                    self.announced_all.load(Ordering::Relaxed),
                    self.announced_accepts.load(Ordering::Relaxed),
                )
            // What reads images may have stopped working, or work again.
            && (self.listening()
                || self.reads_images(&self.mine.model)
                    == self.announced_vision.load(Ordering::Relaxed))
        {
            return;
        }
        debug!(
            offer_mb = offer_bytes(offer) >> 20,
            "announcing the piece bytes offered"
        );
        self.say();
    }

    /// Tells the network what it holds, offers and gets ready, telling no step.
    fn say(&self) {
        let announced = self.announcement(&self.mine);
        self.node.announce(announced.clone());
        let (whole, trunk) = self.gpu_parts();
        let mut peers = lock(&self.peers);
        peers.set_own(announced);
        peers.set_own_gpu(whole, trunk);
        peers.set_no_room(self.barred());
    }

    /// With a ladder: steps its choice over the offers it hears and its own, and
    /// switches models when that moves. Whether the node has a model to follow its
    /// memory for: not while it still listens.
    async fn climb(&mut self) -> bool {
        self.watch_served(Instant::now());
        self.reconsider();
        let barred = self.barred();
        let Some(climb) = &mut self.climb else {
            return true;
        };
        let now = Instant::now();
        // Chosen for a copy of this PC that turned out to be another file, it may be
        // above the ceiling now: choose again.
        // Nor is one there was no room on disk for, or that did not run.
        let out =
            |rung: usize| climb.ladder.below_ceiling(1 << rung) == 0 || barred & (1 << rung) != 0;
        if climb.choice.current().is_some_and(out) {
            climb.choice.forget();
        }
        let accepted = climb.allowed(climb.ladder.accepts.load(Ordering::Relaxed) & !barred, now);
        let (ladder, accepts) = (&climb.ladder.ladder, accepted);
        let before = climb.choice.current();
        let serving = ladder.rung_of(&self.served.manifest.model);
        let mut offers = lock(&self.peers).offers(ladder);
        let me = peer_key(&self.node.peer_id());
        // With no rung to serve yet, its memory is not there to be counted on.
        if accepts != 0 {
            offers.push(Offer {
                // Waiting to change with nothing got ready, it still serves (and
                // announces) the old one, and every node must decide on the same
                // offers. Else it announces its choice.
                // Nor one of which nothing falls to it.
                rung: if (self.moving.is_some() && self.preparing.is_none())
                    || self.preparing.as_ref().is_some_and(|next| next.idle())
                {
                    serving
                } else {
                    before
                },
                bytes: offer_bytes(self.offer),
                key: me,
                accepts,
                ram: offer_bytes(self.ram),
            });
        }
        let (seen, mask) = ladder.group_of(&offers, me);
        // Back to the model left for one that did not run, while it is accepted and
        // fits: not to whatever a fresh choice picks, which may not be on disk.
        if let Some(back) = self.back.take()
            && mask & accepts & (1 << back) != 0
            && ladder.offered(&seen, back) >= ladder.rungs[back].need
        {
            climb.choice.go_back(back, now);
        }
        // A model others serve whole leaves nothing to listen for, and chosen early,
        // a better one heard whole meanwhile is taken at once.
        let unchosen = climb.choice.current().is_none();
        if unchosen || climb.choice.provisional(now) {
            let me = self.node.peer_id();
            let scope = questions_scope(&self.peers, me);
            let best = best_whole(&lock(&self.peers), ladder, mask & accepts, me, &scope);
            if let Some(best) = best {
                if unchosen {
                    climb.choice.listen_at_most(HEARD_ENOUGH);
                }
                let ceiling = climb.ladder.ceiling.as_deref();
                take_early(&mut climb.choice, ceiling, climb.free, best, now);
            }
        }
        let Some(rung) = climb.choice.step_within(ladder, &seen, mask & accepts, now) else {
            // A choice forgotten while it waited to change may leave no rung: it goes
            // on with the model it serves, open to questions again.
            self.stop_waiting_to_change();
            return false;
        };
        let pending = climb.choice.pending(now);
        lock(&self.peers).set_network(render_network(ladder, rung, &offers, pending));
        // The first choice is free and becomes the ceiling, before it is announced;
        // made early, it stays free until it is no longer provisional.
        note_choice(
            &mut climb.free,
            climb.choice.provisional(now),
            before.is_none(),
            climb.ladder.ceiling.as_deref(),
            rung,
        );
        let name = |i: usize| ladder.rungs[i].name.clone();
        match before {
            Some(old) if old == rung => {}
            None => info!("the network serves {}: serving it", name(rung)),
            Some(old) if rung < old => info!(
                "the network can afford {} now: switching from {}",
                name(rung),
                name(old)
            ),
            Some(old) => info!(
                "{}",
                moved_down(ladder, &ladder.split(&offers), me, old, rung)
            ),
        }
        // Against what is served, not the last choice: a change that waits was
        // chosen on an earlier step.
        let current = climb.ladder.current.clone();
        let served = climb.ladder.models[rung].clone();
        let drain = lock(&self.peers).drain();
        // What it holds, not the last choice: one that was forgotten leaves the node
        // serving, with answers to protect.
        let serves = self.mine.serves();
        if (before.is_some() || serves) && serving == Some(rung) {
            current.store(rung, Ordering::Relaxed);
            self.stop_waiting_to_change();
            self.stay();
            return true;
        }
        // While it serves a model that runs, the next one is got ready first, and
        // the change waits for its turn (`handover`). One that stops running for a
        // moment does not rush a preparation under way.
        let preparing = self.preparing.as_ref();
        let unfinished = preparing.is_some_and(|next| !next.is_ready());
        let turn_taken = self.moving.is_some()
            && preparing.is_some_and(|next| next.rung == rung && next.is_ready());
        let runs =
            serves && (self.broken_since.is_none() || (unfinished && !self.broken_for_long(now)));
        // Waiting for the answers under way, it looks again at each sample: the others
        // may have let go meanwhile.
        if turn_taken && !self.releases(now) {
            self.stop_waiting_to_change();
            return true;
        }
        if runs && !turn_taken {
            // Another choice while it waited to change: it takes turns again.
            self.stop_waiting_to_change();
            if !self.follow_next(rung, &served, now).await {
                return true;
            }
        }
        let waiting = self.moving;
        if waiting.is_none() {
            // Closed before looking, as `Drain::question` expects.
            drain.close_to_switch();
            lock(&self.peers).publish_startup();
        }
        // A node that serves no layer has no answer to protect.
        if serves && drain.busy() && waiting.is_none_or(|until| now < until) {
            if waiting.is_none() {
                self.moving = Some(now + self.timing.drain_patience);
                self.stop_taking(now);
            }
            return true;
        }
        current.store(rung, Ordering::Relaxed);
        // Its headers are read already.
        let next = self.preparing.take().filter(|next| next.rung == rung);
        let ready = next.as_ref().filter(|next| next.is_ready());
        self.prepared_want = ready.map(|next| next.want.clone());
        // What it leaves stays on disk until the next one proves to run.
        self.fallback = (ready.is_some() && self.broken_since.is_none())
            .then(|| self.leaving_behind(rung))
            .flatten();
        self.broken_since = None;
        self.switch(served, now).await;
        self.layout = next.and_then(|next| next.layout());
        self.show_next();
        self.moving = None;
        drain.open_after_switch();
        // Kept while closed; they were of the model just left.
        if !drain.closed() {
            drain.forget_turns();
        }
        lock(&self.peers).publish_startup();
        true
    }

    /// If it was waiting to change, it no longer is: it takes questions again.
    fn stop_waiting_to_change(&mut self) {
        if self.moving.take().is_some() {
            let drain = lock(&self.peers).drain();
            drain.open_after_switch();
            lock(&self.peers).publish_startup();
        }
    }

    /// Stops what it was taking, about to change rung. The pieces stored stay, and
    /// if it does not change after all it chooses again.
    fn stop_taking(&mut self, now: Instant) {
        if let Some(taking) = self.taking_disk.take() {
            taking.cancel.store(true, Ordering::Relaxed);
        }
        self.stop_growing(now);
        self.claim();
    }

    /// Cancels `growing`, taken out of the node: its task, if it still runs, is
    /// waited for before another grow starts; what it had loaded is freed now.
    fn abandon(&mut self, growing: &mut Growing) {
        growing.cancel.store(true, Ordering::Relaxed);
        if growing.loaded.take().is_some() {
            self.release_memory();
        } else {
            self.abandoned.push(growing.cancel.clone());
        }
    }

    /// Gives back what the meters reserved and do not use.
    fn release_memory(&self) {
        self.meter.release();
        if let Some(gpu) = &self.gpu {
            gpu.release();
        }
    }

    /// Gives up the grow under way, if any: it is due again.
    fn stop_growing(&mut self, now: Instant) {
        if let Some(mut growing) = self.growing.take() {
            self.abandon(&mut growing);
            self.grow_due = Some(now);
            self.tell(Step::Cancelled(growing.want));
        }
    }

    /// Serves the model of `served` from now on, holding nothing of it yet (red
    /// estable 5.2): it stops what it was taking, tells the network it holds nothing
    /// (only its offer, under the new model) and then lets go of what it held. The
    /// pieces stay in their store. From here it takes pieces as at its start.
    async fn switch(&mut self, served: Served, now: Instant) {
        let old_store = self.served.store.clone();
        if let Some(mut growing) = self.growing.take() {
            self.abandon(&mut growing);
        }
        if let Some(taking) = self.taking_disk.take() {
            taking.cancel.store(true, Ordering::Relaxed);
        }
        self.mine = Holdings {
            model: served.manifest.model.clone(),
            ..Default::default()
        };
        // Another model's disk layers run at another speed.
        self.disk_runner = DiskRunner {
            store: served.store.clone(),
            runs: Arc::default(),
        };
        self.others = other_stores(self.climb.as_ref(), &served);
        self.others_bytes = self.others.iter().map(|s| s.disk_bytes()).sum();
        self.served = served;
        self.layout = None;
        self.placement = Placement::default();
        self.coordinator_room = 0;
        if let Some(gpu) = &mut self.gpu {
            gpu.layer_cap = None;
        }
        self.headers_due = now;
        self.yields = 0;
        // Another model takes another factor, from the same baseline.
        self.footprint = None;
        self.grow_due = Some(now);
        self.disk_from = now + self.timing.disk_after;
        (self.layer_micros, self.disk_micros) = (0, 0);
        self.announce(&self.mine);
        self.leaving = Some(Leaving {
            held: Arc::downgrade(&current(&self.shared)),
            store: old_store,
        });
        let nothing = Held::nothing().of(self.model());
        self.swap(Arc::new(nothing), &self.mine).await;
    }

    /// Tells the network this node holds `holdings` (and what it is taking).
    fn announce(&self, holdings: &Holdings) {
        let announced = self.announcement(holdings);
        let (whole, trunk) = self.gpu_parts();
        info!(
            "announcing: this node holds {}",
            describe_with_gpu(announced.as_ref(), &whole, &trunk)
        );
        self.node.announce(announced.clone());
        let mut peers = lock(&self.peers);
        peers.set_own(announced);
        peers.set_own_gpu(whole, trunk);
        drop(peers);
        self.tell(Step::Announced(self.with_disk_capacity(holdings)));
    }

    /// Serves `held` (which holds `holdings`) from now on.
    async fn swap(&self, held: Arc<Held>, holdings: &Holdings) {
        let (done, swapped) = oneshot::channel();
        if self.jobs.send(Job::Swap { held, done }).is_ok() {
            let _ = swapped.await;
        }
        self.tell(Step::Swapped(holdings.clone()));
    }

    /// The peer this node's grow may have to yield to, if any: one heard of since the
    /// grow began that already serves pieces the grow is after (it chose first,
    /// whatever its id: news of it was late), or that is taking them and has a lower
    /// id (both chose at the same time, and the higher id gives way: design 5.3).
    fn outranked(&self, layout: &Layout) -> Option<PeerId> {
        let growing = self.growing.as_ref()?;
        let held = choose::pieces(layout, &self.mine);
        let after: Vec<PieceId> = choose::pieces(layout, &growing.want)
            .difference(&held)
            .copied()
            .collect();
        let me = self.node.peer_id().to_bytes();
        lock(&self.peers)
            .changed_since(self.model(), growing.since)
            .into_iter()
            .find(|(peer, theirs)| {
                let serves = choose::pieces(layout, theirs);
                if after.iter().any(|piece| serves.contains(piece)) {
                    return true;
                }
                let takes = choose::pieces(layout, &theirs.with_taking());
                peer.to_bytes() < me && after.iter().any(|piece| takes.contains(piece))
            })
            .map(|(peer, _)| peer)
    }

    /// Gives up the grow under way if a node that goes first is after the same pieces
    /// and, knowing that, another choice of this node is clearly worth more to the
    /// network (`choose::worth_giving_up`). Otherwise it goes on (it is doubling what the other holds, say).
    async fn give_way(&mut self, layout: &Arc<Layout>) {
        if self.yields >= MAX_YIELDS {
            return;
        }
        let Some(peer) = self.outranked(layout) else {
            return;
        };
        let now = Instant::now();
        let Some((again, covered)) = self.would_take(layout, now).await else {
            return;
        };
        let Some(growing) = &mut self.growing else {
            return;
        };
        if choose::worth_giving_up(layout, &covered, &growing.want, &again) {
            self.yield_to(peer, now);
        } else {
            // Not asked again about what the others have said up to now.
            growing.since = now;
        }
    }

    /// What this node would choose to hold if it chose now (what it holds, if nothing
    /// more) and what it would count as covered, or `None` if it cannot tell (no
    /// readings).
    async fn would_take(
        &mut self,
        layout: &Arc<Layout>,
        now: Instant,
    ) -> Option<(Holdings, Coverage)> {
        let (free, own) = self.readings()?;
        let footprint = self.footprint?;
        let caches = self.caches().await?;
        let seen = self.seen(layout, now, caches.coordinating);
        let change = decide(
            Adjust::Grow(memory::target(free, own)),
            &Situation {
                layout,
                model: self.model(),
                me: self.node.peer_id(),
                coverage: &seen.coverage,
                taking: &seen.taking,
                rivals: &seen.network.rivals,
                mine: &self.mine,
                footprint,
                own,
                caches: caches.held,
                droppable: caches.droppable,
                disk: self.disk_budget(),
                disk_work: self.disk_work(layout, footprint),
                reserve: seen.reserve,
                gpu: self.gpu_room(layout),
            },
        );
        let again = match change {
            Change::Grow(want) => want,
            Change::Hold | Change::Shrink(_) => self.mine.clone(),
        };
        let covered = choose::Seen::new(&seen.coverage, &seen.taking, &seen.network.rivals)
            .covered(layout, self.node.peer_id());
        Some((again, covered))
    }

    /// Stops the grow under way because `peer` is taking the same pieces, and chooses
    /// again at once: what `peer` announced now counts as covered.
    fn yield_to(&mut self, peer: PeerId, now: Instant) {
        let Some(mut growing) = self.growing.take() else {
            return;
        };
        self.abandon(&mut growing);
        self.yields += 1;
        info!(
            %peer,
            "another node holds or is taking the same pieces and goes first: \
             stopped taking {}, choosing again",
            describe(Some(&growing.want))
        );
        self.claim();
        self.grow_due = Some(now);
        self.tell(Step::Yielded(growing.want));
    }

    /// Tells the network what this node is taking (perhaps nothing: it stopped),
    /// next to what it holds, so nodes choosing now pick something else.
    fn claim(&self) {
        self.node.announce(self.announcement(&self.mine));
    }

    /// Gives up the grow under way, if any. One cancelled while loading was taking
    /// memory when memory ran short: the factor is trusted less from then on, so the
    /// same overshoot cannot repeat forever.
    /// `ram`: the RAM ran short (not the GPU's memory), so its factor is the one in
    /// doubt. Returns whether it was loading: those bytes are on their way out, and
    /// trimming caches or pieces for them now would free what will go by itself.
    fn cancel_grow(&mut self, ram: bool) -> bool {
        let Some(mut growing) = self.growing.take() else {
            return false;
        };
        self.abandon(&mut growing);
        self.claim();
        // The hysteresis asks again once memory allows.
        self.grow_due = None;
        let loading = growing.loading.load(Ordering::Relaxed);
        if ram
            && loading
            && let Some(footprint) = &mut self.footprint
        {
            footprint.distrust();
        }
        info!(
            loading,
            factor = self.footprint.map(|f| format!("{:.2}", f.factor)),
            "shrinking: stopped taking {}",
            describe(Some(&growing.want))
        );
        self.tell(Step::Cancelled(growing.want));
        loading
    }

    /// Shrinks to `keep` with `cache_memory` for caches (`shrink_cache_memory`):
    /// the caches first, then the pieces. `ram`: the RAM is short (else the GPU). Unless
    /// `urgent`, the pieces stay while it answers: `false` if they were left for later.
    async fn shrink(
        &mut self,
        layout: &Arc<Layout>,
        cache_memory: u64,
        keep: Holdings,
        ram: bool,
        urgent: bool,
    ) -> bool {
        if self.cancel_grow(ram) {
            // Memory was short because a load was under way, not because what the
            // node serves no longer fits. The load's bytes go when it finishes;
            // dropping sessions now would leave cache_memory at zero while the RAM
            // is still inflated. `publish` already set an untrimmed memory.
            return true;
        }
        // The caches are trimmed to it in the order of the admission policy, which
        // spares turns in progress.
        let _ = self
            .jobs
            .send(Job::SetCacheMemory(CacheMemory::Bytes(cache_memory)));
        let same = choose::pieces(layout, &keep) == choose::pieces(layout, &self.mine);
        // Trimming caches moves no layer up: that waits its turn (`follow_placement`).
        let to = self.placement_of(layout, &keep);
        if same && (to == self.placement || self.moves_up(layout, &to)) {
            return true;
        }
        if !urgent && self.must_wait(layout, "shrinking") {
            return false;
        }
        // What it runs from disk stays.
        let keep = Holdings {
            tramos: keep.tramos,
            ..self.mine.clone()
        };
        if !same {
            let dropped = choose::bytes(layout, &self.mine) - choose::bytes(layout, &keep);
            let frees = self.footprint.map_or(0, |f| f.real(dropped));
            info!(
                frees_mb = frees >> 20,
                "shrinking: from {} to {} (the pieces stay on disk)",
                describe(Some(&self.mine)),
                describe(Some(&keep))
            );
        }
        self.rebuild(layout, keep).await;
        true
    }

    /// Serves `keep` (what it holds, or less of it), its trunk where the GPU's room
    /// says, built from what it serves now: no piece is read but those that move to
    /// another device. Less than it holds is announced before it goes, so peers stop
    /// asking for it.
    ///
    /// Returns whether it serves that now (else it said why, and serves what it did).
    async fn rebuild(&mut self, layout: &Arc<Layout>, keep: Holdings) -> bool {
        let less = choose::pieces(layout, &keep) != choose::pieces(layout, &self.mine);
        if less {
            self.announce(&keep);
        }
        if self.moves_up(layout, &self.placement_of(layout, &keep)) {
            self.refresh_room().await;
        }
        let placement = self.placement_of(layout, &keep);
        // Layers that move to another device are new there: warmed up, and the node's
        // speed measured again, which it announces instead of the one before.
        let moved = placement.moves_layers_from(&self.placement);
        let (tensors, layout, want) = (self.served.tensors.clone(), layout.clone(), keep.clone());
        let (old, gpu, at) = (current(&self.shared), self.gpu_device(), placement.clone());
        let runner = self.disk_runner.clone();
        let built = tokio::task::spawn_blocking(move || {
            let gpu = gpu.as_ref();
            let held = build_held(
                &*tensors,
                &layout,
                (&want, &at),
                gpu,
                &old,
                None,
                &mut |_| {},
            )?;
            drop(old);
            let micros = if moved {
                // Not cancellable on purpose: `rebuild` runs inline on the adjuster's
                // loop, which owns every cancel flag (`Growing::cancel`) and handles
                // no sample or shrink until this returns, so nothing could set one.
                held.warm_up(None)?;
                Some(held.layer_micros())
            } else {
                None
            };
            Ok((runner.with_disk(held, &layout, &want.disk)?, micros))
        })
        .await;
        match built.map_err(anyhow::Error::from).and_then(|built| built) {
            Ok((held, micros)) => {
                self.swap(Arc::new(held), &keep).await;
                self.mine = keep;
                self.placement = placement;
                if less && let Ok(own) = self.meter.own_ram() {
                    info!(own_mb = own >> 20, "shrunk");
                }
                match micros {
                    Some(Ok(micros)) => {
                        self.layer_micros = micros;
                        self.announce(&self.mine);
                    }
                    Some(Err(e)) => warn!("could not time the layers: {e:#}"),
                    None => {}
                }
                true
            }
            Err(e) => {
                // Still serving everything: say so again, and try at the next sample.
                error!("could not change what this node serves: {e:#}");
                if less {
                    self.announce(&self.mine);
                }
                false
            }
        }
    }

    /// The ceiling of a node that asks before moving up, and the rung of the model
    /// it serves.
    fn ceiling_of_served(&self) -> Option<(Arc<Ceiling>, usize)> {
        self.ceiling_of(self.served.manifest)
    }

    fn ceiling_of(&self, manifest: &'static Manifest) -> Option<(Arc<Ceiling>, usize)> {
        let ladder = &self.climb.as_ref()?.ladder;
        let ceiling = ladder.ceiling.clone()?;
        let rung =
            (ladder.models.iter()).position(|model| std::ptr::eq(model.manifest, manifest))?;
        Some((ceiling, rung))
    }

    async fn grow(&mut self, layout: Arc<Layout>, want: Holdings, since: Instant) {
        let placement = self.placement_of(&layout, &want);
        info!(
            gpu = ?placement.gpu,
            gpu_trunk = ?placement.gpu_trunk,
            cpu = ?placement.cpu,
            "growing: from {} to {}",
            describe(Some(&self.mine)),
            describe(Some(&want))
        );
        if let Some(gpu) = &self.gpu {
            gpu.say_placed(placement.gpu_bytes(&layout, &want));
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let loading = Arc::new(AtomicBool::new(false));
        self.growing = Some(Growing {
            want: want.clone(),
            placement: placement.clone(),
            since,
            cancel: cancel.clone(),
            loading: loading.clone(),
            loaded: None,
        });
        // Said before a byte is fetched: a node that chooses meanwhile takes other pieces.
        self.claim();
        // Room on disk first: the pieces of other models go before these land.
        let download = Download::new(self.served.download, self.ceiling_of_served());
        if download.room {
            self.evict(choose::pieces(&layout, &want)).await;
        }
        let (served, shared, done) = (self.served.clone(), self.shared.clone(), self.grown.clone());
        let peers = self.peer_pieces();
        let gpu = self.gpu_device();
        let table = self.peers.clone();
        let task = tokio::spawn(load(
            (served, download),
            layout,
            (want.clone(), placement, gpu),
            (shared, table),
            cancel.clone(),
            loading,
            peers,
        ));
        tokio::spawn(async move {
            // A load that panics reports too: the node may be waiting for it.
            let loaded = task.await.map_err(anyhow::Error::from).and_then(|l| l);
            let _ = done.send((cancel, want, loaded));
        });
    }

    async fn grown(&mut self, (cancel, want, loaded): Grown) {
        // A last look before serving it: a node that goes first may have said so
        // since the last sample.
        if !cancel.load(Ordering::Relaxed)
            && let Some(layout) = self.layout.clone()
        {
            self.give_way(&layout).await;
        }
        // One cancelled is dropped, and the memory it took given back: only then may
        // another start.
        if cancel.load(Ordering::Relaxed) {
            drop(loaded);
            self.abandoned.retain(|c| !Arc::ptr_eq(c, &cancel));
            self.release_memory();
            return;
        }
        // A grow starts once the layout is known.
        let Some(layout) = self.layout.clone() else {
            return;
        };
        // Only the result of the grow under way counts.
        let ours = |g: &Growing| Arc::ptr_eq(&g.cancel, &cancel);
        if !self.growing.as_ref().is_some_and(ours) {
            return;
        }
        // Kept until then, so it can still be given up as if it were loading.
        if loaded.is_ok() && self.must_wait(&layout, "serving what it loaded") {
            // Meanwhile it serves what it held.
            lock(&self.peers).set_startup(Startup::Ready);
            if let Some(growing) = &mut self.growing {
                growing.loaded = loaded.ok();
            }
            return;
        }
        let Some(ours) = self.growing.take() else {
            return;
        };
        // What it runs from disk stays, but for layers the trunk now holds in RAM.
        let mut want = Holdings {
            tramos: want.tramos,
            ..self.mine.clone()
        };
        want.disk = disk_beside_trunk(&want);
        let loaded = loaded.and_then(|held| self.disk_runner.with_disk(held, &layout, &want.disk));
        match loaded {
            Err(e) => {
                self.grow_due = Some(Instant::now() + self.timing.retry);
                self.claim();
                error!(
                    "could not take {}: {e:#}. Trying again in {:?}",
                    describe(Some(&want)),
                    self.timing.retry
                );
            }
            Ok(held) => {
                let held = Arc::new(held);
                // Its speed, for clients to choose by. The node may be serving what it
                // held before while this is timed, which only makes it look slower:
                // the best time it has seen is the one it announces.
                let timed = held.clone();
                let micros = tokio::task::spawn_blocking(move || timed.layer_micros()).await;
                match micros.map_err(anyhow::Error::from).and_then(|m| m) {
                    Ok(micros) => {
                        self.layer_micros = match self.layer_micros {
                            0 => micros,
                            best => best.min(micros.max(1)),
                        }
                    }
                    Err(e) => warn!("could not time the layers: {e:#}"),
                }
                self.swap(held, &want).await;
                // Before the announcement, which says which layers run on the GPU.
                self.placement = ours.placement;
                self.announce(&want);
                lock(&self.peers).set_startup(Startup::Ready);
                self.mine = want;
                self.grow_due = None;
                self.yields = 0;
                self.evict(BTreeSet::new()).await;
                self.measure().await;
            }
        }
    }

    /// Trims the stored pieces to the disk budget, leaving room for the pieces of
    /// `fetching` not stored yet (`make_room`), never one held or being taken, in RAM or
    /// on disk (`store_keeps`). Awaited, so no grow starts (and fetches) while it runs.
    /// A node that may not download has no budget (`disk_budget`): it keeps every piece
    /// it has, since it could not get them back.
    async fn evict(&mut self, fetching: BTreeSet<PieceId>) {
        let Some(layout) = self.layout.clone() else {
            return;
        };
        let store = self.served.store.clone();
        // What is being fetched for the next model is not to go.
        let next = self.preparing.as_ref().map(prepare::Preparation::store);
        let left = self.kept_left();
        let others = evictable(&self.others, self.leaving.as_ref(), [next, left]);
        let next_bytes = [next, left]
            .into_iter()
            .flatten()
            .map(|store| store.disk_bytes())
            .sum::<u64>();
        let keep = store_keeps(&layout, self.in_ram(), self.on_disk(), |id| store.has(id));
        let budget = self.disk_budget();
        let evicted = tokio::task::spawn_blocking(move || {
            make_room(&store, &others, &layout, budget, &keep, &fetching)
        })
        .await;
        match evicted.map_err(anyhow::Error::from).and_then(|e| e) {
            Ok(others) => self.others_bytes = others + next_bytes,
            Err(e) => warn!("could not trim the stored pieces: {e:#}"),
        }
    }

    /// Learns how much real memory a piece byte takes, from what was just loaded. Not
    /// while a disk call runs: what it reads would count as the pieces' (the next
    /// measurement tries again).
    async fn measure(&mut self) {
        let Some(layout) = &self.layout else { return };
        let Some(own) = self.disk_runner.runs.idle(|| self.meter.own_ram()) else {
            debug!("a disk call is running: memory is measured later");
            return;
        };
        let Ok(own) = own else {
            return;
        };
        if (self.leaving.as_ref()).is_some_and(Leaving::alive) {
            debug!("the model served before still takes memory: measured later");
            return;
        }
        self.leaving = None;
        let cached = self.caches().await.map_or(0, |status| status.held);
        let pieces = self.ram_bytes(layout);
        let Some(footprint) = &mut self.footprint else {
            return;
        };
        footprint.observe(own, cached, pieces);
        info!(
            own_mb = own >> 20,
            baseline_mb = footprint.baseline >> 20,
            pieces_mb = pieces >> 20,
            factor = format!("{:.2}", footprint.factor),
            "memory after loading"
        );
    }

    /// What the node holds or is taking in RAM.
    fn in_ram(&self) -> impl Iterator<Item = &Holdings> {
        std::iter::once(&self.mine).chain(self.growing.as_ref().map(|g| &g.want))
    }

    /// The disk tramos the node runs or is taking.
    fn on_disk(&self) -> impl Iterator<Item = &Range<u32>> {
        let taking = self.taking_disk.iter().flat_map(|t| &t.layers);
        self.mine.disk.iter().chain(taking)
    }

    /// Real bytes running the disk tramos takes (those being taken count), with
    /// `footprint`'s factor: `Situation::disk_work`.
    fn disk_work(&self, layout: &Layout, footprint: Footprint) -> u64 {
        footprint.real(largest_disk_work(layout, self.on_disk()))
    }

    /// After a sample: what the network and the disk call for about the disk tramos
    /// (`decide_disk`), and doing it. `target` is the sample's.
    async fn follow_disk(
        &mut self,
        layout: &Arc<Layout>,
        footprint: Footprint,
        target: u64,
        now: Instant,
    ) {
        if !self.disk_ok {
            return; // Incapacity is announced once, and lasts for this run.
        }
        let growing = self.growing.is_some() || !self.abandoned.is_empty();
        let cooling = now < self.disk_from;
        if (growing || cooling) && self.on_disk().next().is_none() {
            return; // Nothing to take yet, nor to let go.
        }
        // What the store keeps besides the disk tramos: what the node holds or takes in
        // RAM, and the client's pieces it has.
        let store = &self.served.store;
        let kept = store_keeps(layout, self.in_ram(), [], |id| store.has(id));
        let mine = self.with_taking(&self.mine);
        let network = lock(&self.peers).network(self.model(), now, self.timing.rival_window);
        let situation = DiskSituation {
            layout,
            me: self.node.peer_id(),
            others: &network.disk,
            rivals: &network.rivals,
            mine: &mine,
            disk_room: disk_room(layout, self.disk_budget(), &kept),
            growing,
            cooling,
        };
        let mut want = situation.wanted();
        // A new detached tramo waits: a node glued to the gap has the first chance.
        let detached = want.iter().position(|tramo| new_detached(&mine, tramo));
        self.detached_from = detached.map(|_| self.detached_from.unwrap_or(now));
        if let (Some(i), Some(first)) = (detached, self.detached_from) {
            let glued = lock(&self.peers).glued_since(self.model(), &want[i]);
            if now < detached_due(first, glued, self.timing.disk_after) {
                want.remove(i);
            }
        }
        match decide_disk(&situation, want) {
            DiskChange::Hold => {}
            DiskChange::Stop => self.stop_disk("the network no longer lacks them from this node"),
            DiskChange::Shrink(disk) => self.run_from_disk(layout, disk).await,
            DiskChange::Take(disk) => {
                // Short of memory for all, the tramos it needs most.
                let disk = self.runnable(layout, footprint, target, disk).await;
                if disk.is_empty() || disk == self.mine.disk {
                    // What it was taking is not what is wanted, and nothing more of it
                    // can run: the take under way, if any, stops.
                    self.stop_disk("what the network lacks from this node does not fit");
                    return;
                }
                if self.taking_disk.as_ref().is_some_and(|t| t.layers == disk) {
                    return; // Already taking what fits.
                }
                self.take_disk(layout.clone(), disk).await;
            }
        }
    }

    /// What of disk tramos `disk` may run next to what the node holds in RAM and its
    /// caches on `target` (`runs_beside`, design 5.3): never a RAM piece goes for a
    /// disk tramo. All of them, or without those it needs least until the rest fits
    /// (`trim_to_fit`); none if not even one does. The caches are asked only when some
    /// would fit without them; none if they cannot be.
    async fn runnable(
        &self,
        layout: &Layout,
        footprint: Footprint,
        target: u64,
        disk: Vec<Range<u32>>,
    ) -> Vec<Range<u32>> {
        let mine = self.with_taking(&self.mine);
        let held = (&self.mine, self.placement.gpu_bytes(layout, &self.mine));
        let fits = |caches| {
            move |disk: &[Range<u32>]| runs_beside(layout, footprint, target, held, disk, caches)
        };
        let fit = trim_to_fit(&mine, disk.clone(), fits(0));
        if fit.is_empty() {
            debug!(?disk, "no memory to run disk tramos");
            return fit;
        }
        let Some(caches) = self.caches().await else {
            return Vec::new();
        };
        let fit = trim_to_fit(&mine, fit, fits(caches.held));
        if fit != disk {
            debug!(
                ?disk,
                ?fit,
                "no memory to run all disk tramos next to the caches"
            );
        }
        fit
    }

    /// Announces again how fast the disk tramos run, if that moved enough since it was
    /// last announced (`disk_speed_moved`).
    fn follow_disk_speed(&mut self) {
        let measured = self.disk_runner.runs.micros();
        if !disk_speed_moved(self.disk_micros, measured) {
            return;
        }
        self.disk_micros = measured;
        if !self.mine.disk.is_empty() {
            info!(
                micros = measured,
                "a disk layer runs at another speed: announcing it"
            );
            self.announce(&self.mine);
        }
    }

    /// Marks disk layers unusable for the rest of this run and announces it once. Only
    /// called while no tramo is served from disk nor being taken, so what is announced
    /// is what is served; the weights in RAM and their sessions stay.
    fn mark_disk_unavailable(&mut self, why: &anyhow::Error) {
        self.disk_ok = false;
        error!("disk layers cannot be used any more: {why:#}");
        self.announce(&self.mine);
    }

    /// Gives up the disk tramos, run or being taken, because the memory to run them is
    /// wanted for what the node holds in RAM. None is taken again before `retry`.
    async fn let_disk_go(&mut self, layout: &Arc<Layout>, now: Instant) {
        info!("shrinking: the disk tramos go first, the pieces in memory stay");
        self.stop_disk("the memory is wanted for what the node holds in RAM");
        if !self.mine.disk.is_empty() {
            self.run_from_disk(layout, Vec::new()).await;
        }
        self.disk_from = now + self.timing.retry;
    }

    /// The nodes of the network as a source for a download of the model served.
    fn peer_pieces(&self) -> Option<Arc<dyn PeerPieces>> {
        NetPieces::source(
            self.node.clone(),
            self.peers.clone(),
            &self.served.manifest.model,
            self.piece_failures.clone(),
        )
    }

    /// Takes the tramos of `disk` on disk: says so, makes room in the store for their
    /// pieces, then fetches them on a task of their own. A take under way of other
    /// layers gives way to it: what that one fetched stays in the store, and only what
    /// these lack is fetched, once it has stopped.
    async fn take_disk(&mut self, layout: Arc<Layout>, disk: Vec<Range<u32>>) {
        match self.taking_disk.take() {
            Some(before) => {
                before.cancel.store(true, Ordering::Relaxed);
                info!(
                    "taking layers {} on disk instead of {}: what the network lacks changed",
                    show_layers(&disk),
                    show_layers(&before.layers)
                );
            }
            None => info!(
                "taking layers {} to run from disk: the network lacks them in memory",
                show_layers(&disk)
            ),
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.taking_disk = Some(TakingDisk {
            layers: disk.clone(),
            cancel: cancel.clone(),
        });
        // Said before a byte is fetched: a node that chooses meanwhile takes others.
        self.announce(&self.mine);
        let pieces: BTreeSet<PieceId> = (disk.iter())
            .flat_map(|layers| layer_pieces(&layout, layers))
            .collect();
        let download = Download::new(self.served.download, self.ceiling_of_served());
        if download.room {
            self.evict(pieces.clone()).await;
        }
        let (store, done) = (self.served.store.clone(), self.disk_fetched.clone());
        let fetching = self.disk_fetching.clone();
        let peers = self.peer_pieces();
        let why = Why::new(
            Purpose::Serving,
            format!("layers {} (from disk)", show_layers(&disk)),
        );
        tokio::task::spawn_blocking(move || {
            let _alone = lock(&fetching);
            let fetched =
                fetch_missing_telling(&store, &pieces, &cancel, &download, peers, &why, |_| {});
            let _ = done.send((cancel, disk, fetched));
        });
    }

    /// Stops taking the disk tramos under way, if any, and says so (and `why`).
    fn stop_disk(&mut self, why: &str) {
        let Some(taking) = self.taking_disk.take() else {
            return;
        };
        taking.cancel.store(true, Ordering::Relaxed);
        info!(
            "stopped taking layers {} on disk: {why}",
            show_layers(&taking.layers)
        );
        self.announce(&self.mine);
    }

    /// The pieces of disk tramos are fetched: it runs them from now on, if they still
    /// fit in memory (what it holds in RAM may have changed meanwhile). If not, it
    /// says it takes nothing, and the next sample decides again.
    async fn disk_fetched(&mut self, (cancel, disk, fetched): DiskFetched) {
        // Only the result of the take under way counts; one stopped is dropped.
        let ours = self
            .taking_disk
            .take_if(|t| Arc::ptr_eq(&t.cancel, &cancel) && !cancel.load(Ordering::Relaxed));
        let (Some(_), Some(layout)) = (ours, self.layout.clone()) else {
            return;
        };
        match fetched {
            Ok(()) => {
                let runs = disk_beside_trunk(&Holdings {
                    disk: disk.clone(),
                    ..self.mine.clone()
                });
                // Short of memory for all, the tramos it needs most.
                let fit = match (runs.is_empty(), self.footprint, self.readings()) {
                    (true, ..) => Ok(runs),
                    (false, Some(footprint), Some((free, own))) => {
                        let target = memory::target(free, own);
                        let fit = self.runnable(&layout, footprint, target, runs).await;
                        if fit.is_empty() {
                            Err("there is no memory to run them now")
                        } else {
                            Ok(fit)
                        }
                    }
                    _ => {
                        // Not to take them again at once when the memory reads again.
                        self.disk_from = Instant::now() + self.timing.retry;
                        Err("the memory cannot be read to run them")
                    }
                };
                match fit {
                    Ok(fit) => {
                        self.run_from_disk(&layout, fit).await;
                        self.evict(BTreeSet::new()).await;
                    }
                    Err(why) => {
                        info!(
                            "fetched layers {} for the disk, but {why}",
                            show_layers(&disk)
                        );
                        self.announce(&self.mine);
                    }
                }
            }
            Err(e) => {
                // A failed download is not incapacity: it is tried again later.
                self.disk_from = Instant::now() + self.timing.retry;
                error!(
                    "could not take layers {} on disk: {e:#}. Trying again in {:?}",
                    show_layers(&disk),
                    self.timing.retry
                );
                self.announce(&self.mine);
            }
        }
    }

    /// Runs the tramos of `disk` from disk from now on (perhaps none), next to what the
    /// node holds in RAM. Less than it ran is announced before it goes, so peers stop
    /// asking for it; more, once it is served.
    /// Layers its trunk holds in RAM (it grew into them while they were fetched) are
    /// left out.
    async fn run_from_disk(&mut self, layout: &Arc<Layout>, disk: Vec<Range<u32>>) {
        let mut want = Holdings {
            disk,
            ..self.mine.clone()
        };
        want.disk = disk_beside_trunk(&want);
        let within = |new: &Range<u32>| {
            (self.mine.disk.iter()).any(|old| old.start <= new.start && new.end <= old.end)
        };
        let less = want.disk.iter().all(within);
        info!(from = ?self.mine.disk, to = ?want.disk, "the layers run from disk change");
        if less {
            self.announce(&want);
        }
        let (tensors, layout, ram) = (self.served.tensors.clone(), layout.clone(), want.clone());
        let (old, gpu, at) = (
            current(&self.shared),
            self.gpu_device(),
            self.placement.clone(),
        );
        // Shares every weight with what it serves now: reads no piece again. The
        // work loop only forgets the sessions that went through a tramo that changed.
        let runner = self.disk_runner.clone();
        let built = tokio::task::spawn_blocking(move || {
            let gpu = gpu.as_ref();
            let held = build_held(
                &*tensors,
                &layout,
                (&ram, &at),
                gpu,
                &old,
                None,
                &mut |_| {},
            )?;
            runner.with_disk(held, &layout, &ram.disk)
        })
        .await;
        match built.map_err(anyhow::Error::from).and_then(|built| built) {
            Ok(held) => {
                self.disk_build_failures = 0;
                self.swap(Arc::new(held), &want).await;
                if !less {
                    self.announce(&want);
                }
                self.mine = want;
            }
            Err(e) => {
                // With nothing served from disk a failure may be transient: only
                // repeated ones are incapacity. If old tramos still run, keep
                // announcing them and try again later.
                if self.mine.disk.is_empty() && {
                    self.disk_build_failures += 1;
                    self.disk_build_failures >= DISK_BUILD_TRIES
                } {
                    self.mark_disk_unavailable(&e);
                } else {
                    error!("could not change the layers run from disk: {e:#}");
                    self.disk_from = Instant::now() + self.timing.retry;
                    self.announce(&self.mine); // Says it takes nothing new now.
                }
            }
        }
    }
}

/// Whether `change`, a shrink that a grow (`adjust`) came to, would let go of pieces with
/// the node's memory, `own`, within its target.
fn fits_as_it_is(adjust: Adjust, change: &Change, own: u64) -> bool {
    matches!((adjust, change), (Adjust::Grow(target), Change::Shrink(_)) if own <= target)
}

/// What the node sees of the network at one sample, and its reserve.
struct Sampled {
    network: Network,
    coverage: Coverage,
    taking: Coverage,
    reserve: Reserve,
}

/// Whether the node hosted the coordinator of `model` at its last sample: the role is
/// remembered per model, and a node that switched models starts without it.
fn was_host(host: Option<&(String, bool)>, model: &str) -> bool {
    host.is_some_and(|(hosted, was)| hosted == model && *was)
}

/// Whether the node hosts the coordinator of `model` at this sample, and the role it
/// remembers for the next (`host`). The node counts itself before it serves: it
/// reserves for its first choice. The role turns sticky only once it serves: nodes that
/// start empty together may each count themselves the largest before they see one
/// another, and a sticky role would keep them all hosts.
fn follow_host(
    host: &mut Option<(String, bool)>,
    peers: &PeerTable,
    model: &str,
    me: PeerId,
    ram: u64,
    serves: bool,
) -> bool {
    let hosts = peers.hosts_coordinator(model, me, ram, was_host(host.as_ref(), model));
    let sticky = hosts && serves;
    // The model's name is copied only when the node has changed models.
    match host {
        Some((hosted, was)) if hosted == model => *was = sticky,
        host => *host = Some((model.to_string(), sticky)),
    }
    hosts
}

/// What the reserved conversations take of a node's RAM.
#[derive(Debug, Clone, Copy, Default)]
pub struct Reserve {
    /// Real bytes of cache each piece byte of the model reserves (the network's
    /// reserved conversations over the piece bytes a node serves; 0.0 for a model that
    /// reserves none): every piece the node takes leaves room for its share.
    pub cache_per_piece: f64,
    /// Real bytes of the coordinator this node holds for the network (0 if another
    /// node is its host, `PeerTable::hosts_coordinator`): they come out of the target
    /// before it is shared out, as `disk_work` does.
    pub coordinator: u64,
    /// Real bytes of the coordinator already loaded: they are in the caches too, so
    /// the reserve counts them once.
    pub coordinating: u64,
}

/// Whether `h` says anything: holdings that say nothing are announced as `None`.
/// A node that holds nothing but offers memory (`offer`) or says what RAM it can
/// give (`ram`) says so.
fn holds_any(h: &Holdings) -> bool {
    !h.tramos.is_empty()
        || !h.taking.is_empty()
        || !h.disk.is_empty()
        || !h.disk_taking.is_empty()
        || h.offer > 0
        || h.ram > 0
        || h.next.is_some()
}

/// What the log says of the node of `me` moving from rung `old` down to `new`:
/// with the network split it may move while others keep `old`, or a better one.
fn moved_down(ladder: &Ladder, split: &Split, me: u64, old: usize, new: usize) -> String {
    let name = |i: usize| &ladder.rungs[i].name;
    let kept = split.capable.filter(|&capable| capable <= old);
    match kept.filter(|_| split.fast_keys.contains(&me)) {
        Some(kept) => format!(
            "other computers serve {} apart: switching from {} to {}",
            name(kept),
            name(old),
            name(new)
        ),
        None => format!(
            "the network no longer affords {}: switching to {}",
            name(old),
            name(new)
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicU64;

    use candle_core::quantized::gguf_file;
    use iamule_model::NoExperts;
    use iamule_model::testing::{
        TINY_EXPERTS, TINY_HIDDEN, TINY_LAYERS, rows, tiny_dense_gguf_of, tiny_mla_gguf,
        tiny_moe_gguf, tiny_moe_gguf_of,
    };
    use iamule_net::{
        Activations, Multiaddr, OFFER_UNIT, Protocol, StageRequest, StageResponse,
        is_no_room_memory,
    };
    use sha2::{Digest, Sha256};
    use tokio::time::timeout;

    use super::*;
    use crate::bench::{listening_addr, loopback};
    use crate::ladder::Rung;
    use crate::manifest::{self, SourceFormat, SourceSpec};
    use crate::models::ModelId;
    use crate::node::Sessions;
    use crate::node::tests::{
        Dial, TINY, Worker, bank, hear, hidden, moe_path, published, publishes, request_for, stage,
        tiny_file, tiny_file_of, tiny_worker, tramo,
    };
    use crate::review::Review;
    use crate::testserver::{Mode, Server};

    // ---- Adjusting to memory ----

    /// The layout of the tiny model, as a store's manifest gives it.
    fn tiny_layout() -> Layout {
        let bytes = tiny_moe_gguf();
        let content = gguf_file::Content::read(&mut std::io::Cursor::new(&bytes)).unwrap();
        Layout::from_headers(&[content]).unwrap()
    }

    /// The tiny model dressed as an `inkling2_loop` one.
    fn tiny_loop_layout() -> Layout {
        let mut layout = tiny_layout();
        layout.metadata.insert(
            "general.architecture".into(),
            gguf_file::Value::String("inkling2_loop".into()),
        );
        layout
    }

    #[test]
    fn an_indivisible_model_is_taken_whole_or_not_at_all() {
        let layout = tiny_loop_layout();
        let nothing = holding(vec![]);
        let half = holding(vec![tramo(0..1, true, 0..layout.experts)]);
        let none = choose::pieces(&layout, &nothing);
        assert_eq!(whole_or_nothing(&layout, half, &nothing, &none), nothing);
        assert_eq!(
            whole_or_nothing(&layout, whole(&layout), &nothing, &none),
            whole(&layout)
        );
    }

    /// A grow never drops: a node with part of the trunk that is offered neither all
    /// of it nor what it has gives it up as a shrink.
    #[test]
    fn a_grow_of_an_indivisible_model_never_drops_pieces() {
        let layout = tiny_loop_layout();
        let half = holding(vec![tramo(0..1, true, 0..layout.experts)]);
        let other = holding(vec![tramo(1..2, true, 0..layout.experts)]);
        let nothing = holding(vec![]);
        assert_eq!(
            whole_change(&layout, Change::Grow(other), &half),
            Change::Shrink(nothing.clone())
        );
        assert_eq!(
            whole_change(&layout, Change::Grow(whole(&layout)), &half),
            Change::Grow(whole(&layout))
        );
        assert_eq!(
            whole_change(&layout, Change::Grow(half.clone()), &half),
            Change::Hold
        );
        assert_eq!(
            whole_change(&layout, Change::Grow(half), &nothing),
            Change::Hold
        );
    }

    /// A loop trunk runs on one device, never split, and never with experts on the
    /// GPU: on the GPU if its trunk pieces fit there, else on the CPU.
    #[test]
    fn a_loop_trunk_is_placed_whole_on_one_device() {
        let layout = tiny_loop_layout();
        let all = whole(&layout);
        let trunk = all.tramos.iter().find(|t| t.trunk).unwrap();
        let trunk_bytes = gpu::trunk_bytes_of(&layout, trunk, trunk.layers.clone());
        let placed = |gpu_trunk: Range<u32>, cpu: Range<u32>| Placement {
            gpu: 0..0,
            gpu_trunk,
            cpu,
        };
        let n = layout.layers;
        assert_eq!(
            Placement::of(&layout, &all, trunk_bytes),
            placed(0..n, n..n)
        );
        assert_eq!(
            Placement::of(&layout, &all, trunk_bytes - 1),
            placed(0..0, 0..n)
        );
        assert_eq!(Placement::of(&layout, &all, 0), placed(0..0, 0..n));
        // A divisible model still uses the room it is given.
        let plain = tiny_layout();
        let placement = Placement::of(&plain, &whole(&plain), u64::MAX);
        assert!(!placement.gpu.is_empty());
    }

    fn holding(tramos: Vec<Tramo>) -> Holdings {
        Holdings {
            model: TINY.into(),
            tramos,
            taking: Vec::new(),
            layer_micros: 0,
            ..Default::default()
        }
    }

    /// Every layer of the tiny model, trunk and experts.
    fn whole(layout: &Layout) -> Holdings {
        holding(vec![tramo(0..layout.layers, true, 0..layout.experts)])
    }

    /// Three sessions of the tiny model with caches of 7, 3 and 5 positions,
    /// used in that order.
    fn three_sessions(path: &Path) -> Sessions {
        let stage = stage(path, 0..TINY_LAYERS as usize, 0..TINY_EXPERTS, false);
        let mut sessions = Sessions::default();
        // Sizes in different granules of the cache (256 positions): 768, 256, 512.
        for (i, n) in [600, 10, 300].into_iter().enumerate() {
            let cache = sessions.get((PeerId::random(), i as u64, 0), || stage.new_cache());
            let h = rows(n, TINY_HIDDEN, i as u64).unsqueeze(0).unwrap();
            stage.forward(&h, 0, cache, &NoExperts).unwrap();
        }
        sessions
    }

    struct Memory {
        layout: Layout,
        coverage: Coverage,
        taking: Coverage,
        me: PeerId,
        footprint: Footprint,
    }

    impl Memory {
        fn new() -> Self {
            let layout = tiny_layout();
            Self {
                coverage: Coverage::from_network(&layout, TINY, std::iter::empty()),
                taking: Coverage::from_network(&layout, TINY, std::iter::empty()),
                layout,
                me: PeerId::random(),
                footprint: Footprint {
                    baseline: 1000,
                    factor: 2.0,
                    guessed: false,
                },
            }
        }

        /// The memory the node takes holding `mine` with `caches` bytes of caches.
        fn own(&self, mine: &Holdings, caches: u64) -> u64 {
            self.footprint.baseline
                + self.footprint.real(choose::bytes(&self.layout, mine))
                + caches
        }

        /// The node holding `mine`, taking `own`, with `caches` bytes of caches of
        /// which a trim may drop `droppable`.
        fn situation<'a>(
            &'a self,
            mine: &'a Holdings,
            own: u64,
            caches: u64,
            droppable: u64,
        ) -> Situation<'a> {
            Situation {
                layout: &self.layout,
                model: TINY,
                me: self.me,
                coverage: &self.coverage,
                taking: &self.taking,
                rivals: &[],
                mine,
                footprint: self.footprint,
                own,
                caches,
                droppable,
                disk: u64::MAX,
                disk_work: 0,
                reserve: Reserve::default(),
                gpu: 0,
            }
        }

        /// With no turn in progress: every cache may be dropped.
        fn decide(&self, adjust: Adjust, mine: &Holdings, caches: u64, disk: u64) -> Change {
            let own = self.own(mine, caches);
            decide(
                adjust,
                &Situation {
                    disk,
                    ..self.situation(mine, own, caches, caches)
                },
            )
        }
    }

    /// Caches of turns in progress are not dropped to shrink: when they hold most of
    /// the bytes, pieces go, within what the target leaves next to them.
    #[test]
    fn caches_of_turns_in_progress_do_not_count_to_shrink() {
        let m = Memory::new();
        let mine = whole(&m.layout);
        let held = choose::bytes(&m.layout, &mine);
        let caches = m.footprint.real(held);
        let own = m.own(&mine, caches);
        let target = own - caches / 2;
        // A quarter of the caches may go: not enough.
        let s = m.situation(&mine, own, caches, caches / 4);
        let Change::Shrink(keep) = decide(Adjust::Shrink(target), &s) else {
            panic!("it shrinks");
        };
        assert!(choose::bytes(&m.layout, &keep) < held, "pieces go");
        let committed = caches - caches / 4;
        let budget = m.footprint.piece_budget(target, committed);
        assert_eq!(
            keep,
            choose::shed(&m.layout, &m.coverage, TINY, &mine, budget)
        );
        // Three quarters may go: the caches are enough.
        let s = m.situation(&mine, own, caches, caches * 3 / 4);
        assert_eq!(
            decide(Adjust::Shrink(target), &s),
            Change::Shrink(mine.clone())
        );
    }

    /// The footprint underestimates the memory: a shrink of caches alone frees what
    /// own memory is measured to be over, and deciding again on the result holds.
    #[test]
    fn a_shrink_of_caches_follows_the_measured_excess() {
        let m = Memory::new();
        let mine = whole(&m.layout);
        let caches = 1 << 20;
        // Twice the caches more than the footprint accounts for.
        let own = m.own(&mine, caches) + 2 * caches;
        let target = own - caches / 2;
        let s = m.situation(&mine, own, caches, caches);
        assert_eq!(
            decide(Adjust::Shrink(target), &s),
            Change::Shrink(mine.clone())
        );
        let memory = shrink_cache_memory(&s, target, &mine);
        assert_eq!(memory, caches / 2);
        // Trimmed to it, own memory is on target.
        let own = own - (caches - memory);
        let s = m.situation(&mine, own, memory, memory);
        assert_eq!(decide(Adjust::Shrink(target), &s), Change::Hold);
        // Shedding pieces as well, the caches get what the target leaves.
        let keep = layer(&m.layout, 0);
        assert_eq!(
            shrink_cache_memory(&s, target, &keep),
            m.left(target, &keep)
        );
    }

    #[test]
    fn shrinking_drops_idle_caches_before_pieces() {
        let dir = tempfile::tempdir().unwrap();
        let sessions = three_sessions(&tiny_file(&dir));
        assert_eq!(sessions.len(), 3);
        let all = sessions.bytes();

        let m = Memory::new();
        let mine = whole(&m.layout);
        let own = m.own(&mine, all);
        // A little over, or as much as every cache frees: the caches go (the admission
        // policy picks which), and every piece stays.
        for target in [own - all / 4, own - all] {
            assert_eq!(
                m.decide(Adjust::Shrink(target), &mine, all, u64::MAX),
                Change::Shrink(mine.clone())
            );
        }
        // More than every cache frees: they all go, and then pieces, as `shed` picks them.
        let held = choose::bytes(&m.layout, &mine);
        let target = own - all - m.footprint.real(held) / 2;
        let Change::Shrink(keep) = m.decide(Adjust::Shrink(target), &mine, all, u64::MAX) else {
            panic!("pieces go too");
        };
        let budget = m.footprint.piece_budget(target, 0);
        assert!(choose::bytes(&m.layout, &keep) <= budget);
        assert!(choose::bytes(&m.layout, &keep) < held);
        assert_eq!(
            keep,
            choose::shed(&m.layout, &m.coverage, TINY, &mine, budget)
        );
        // With no session at all, pieces go at once.
        let target = m.own(&mine, 0) - m.footprint.real(held) / 2;
        let Change::Shrink(keep) = m.decide(Adjust::Shrink(target), &mine, 0, u64::MAX) else {
            panic!("no cache to drop");
        };
        assert!(choose::bytes(&m.layout, &keep) < held);
        // Below even the baseline: everything goes.
        let Change::Shrink(keep) = m.decide(Adjust::Shrink(10), &mine, all, u64::MAX) else {
            panic!("everything goes");
        };
        assert!(keep.tramos.is_empty(), "{keep:?}");
    }

    #[test]
    fn growing_takes_what_the_budget_and_the_disk_allow() {
        let m = Memory::new();
        let nothing = holding(vec![]);
        let all = whole(&m.layout);
        let everything = choose::bytes(&m.layout, &all);
        let caches = 500 + 300;
        let target = m.own(&all, caches) + 10;
        // From nothing, with room for the whole model next to the caches.
        let Change::Grow(got) = m.decide(Adjust::Grow(target), &nothing, caches, u64::MAX) else {
            panic!("it grows");
        };
        assert_eq!(
            choose::pieces(&m.layout, &got),
            choose::pieces(&m.layout, &all)
        );
        // Holding it already, there is nothing more to take.
        assert_eq!(
            m.decide(Adjust::Grow(target), &all, caches, u64::MAX),
            Change::Hold
        );
        // The disk holds only half of it: so does the node.
        let Change::Grow(half) = m.decide(Adjust::Grow(target), &nothing, caches, everything / 2)
        else {
            panic!("it grows");
        };
        let got = choose::bytes(&m.layout, &half);
        assert!(got > 0 && got <= everything / 2, "{got} of {everything}");
        // The disk no longer holds even that much, but the pieces are already in
        // RAM: they stay. It only limits what may be fetched.
        assert_eq!(
            m.decide(Adjust::Grow(target), &all, caches, everything / 4),
            Change::Hold
        );
        // A budget below what it holds (the factor turned out higher) sheds.
        let low = m.own(&half, caches);
        let Change::Shrink(keep) = m.decide(Adjust::Grow(low), &all, caches, u64::MAX) else {
            panic!("it sheds");
        };
        assert!(choose::bytes(&m.layout, &keep) <= choose::bytes(&m.layout, &half));
        assert_eq!(m.decide(Adjust::Hold, &all, caches, u64::MAX), Change::Hold);
    }

    /// Layer `layer` of the tiny model, trunk and every expert.
    fn layer(layout: &Layout, layer: u32) -> Holdings {
        holding(vec![tramo(layer..layer + 1, true, 0..layout.experts)])
    }

    impl Memory {
        /// The network as `others` alone hold it.
        fn with_network(mut self, others: &[Holdings]) -> Self {
            self.coverage = Coverage::from_network(&self.layout, TINY, others.iter());
            self
        }

        /// The network as `others` alone are taking it.
        fn with_taking(mut self, others: &[Holdings]) -> Self {
            self.taking = Coverage::from_network(&self.layout, TINY, others.iter());
            self
        }

        /// The cache memory left in `target` next to `mine`.
        fn left(&self, target: u64, mine: &Holdings) -> u64 {
            target
                - self.footprint.baseline
                - self.footprint.real(choose::bytes(&self.layout, mine))
        }
    }

    /// The network covers the model without this node: what it takes as duplicates
    /// leaves a quarter of the target to caches, though the whole model would fit.
    #[test]
    fn with_room_the_node_leaves_the_reserve_for_caches() {
        let m = Memory::new();
        let all = whole(&m.layout);
        let m = m.with_network(std::slice::from_ref(&all));
        let target = m.own(&all, 0) + 10;
        assert!(m.footprint.piece_budget(target, 0) >= choose::bytes(&m.layout, &all));
        let Change::Grow(want) = m.decide(Adjust::Grow(target), &holding(vec![]), 0, u64::MAX)
        else {
            panic!("it grows");
        };
        let took = choose::bytes(&m.layout, &want);
        assert!(
            took > 0 && took < choose::bytes(&m.layout, &all),
            "{want:?}"
        );
        let reserve = (target as f64 * memory::CACHE_RESERVE) as u64;
        assert!(m.left(target, &want) >= reserve, "{want:?}");
    }

    /// Without the reserve the network would not cover the model: the node takes the
    /// layer nobody holds all the same, though it leaves caches less than a quarter.
    #[test]
    fn coverage_comes_before_the_reserve() {
        let m = Memory::new();
        let others = [layer(&m.layout, 0)];
        let m = m.with_network(&others);
        let missing = layer(&m.layout, 1);
        let target = m.own(&missing, 0) + 10;
        let Change::Grow(want) = m.decide(Adjust::Grow(target), &holding(vec![]), 0, u64::MAX)
        else {
            panic!("it grows");
        };
        assert!(
            choose::pieces(&m.layout, &want).is_superset(&choose::pieces(&m.layout, &missing)),
            "{want:?}"
        );
        let reserve = (target as f64 * memory::CACHE_RESERVE) as u64;
        assert!(m.left(target, &want) < reserve);
    }

    /// The network covers the model only thanks to this node, and what it holds
    /// leaves no reserve: it holds on. A duplicate in its place gives way.
    #[test]
    fn the_reserve_never_sheds_the_only_copy() {
        let m = Memory::new();
        let all = whole(&m.layout);
        let mine = layer(&m.layout, 1);
        let target = m.own(&mine, 0) + 10;
        let others = [layer(&m.layout, 0)];
        let m = m.with_network(&others);
        assert_eq!(
            m.decide(Adjust::Grow(target), &mine, 0, u64::MAX),
            Change::Hold
        );
        let m = m.with_network(std::slice::from_ref(&all));
        let Change::Shrink(keep) = m.decide(Adjust::Grow(target), &mine, 0, u64::MAX) else {
            panic!("the duplicate goes");
        };
        let reserve = (target as f64 * memory::CACHE_RESERVE) as u64;
        assert!(m.left(target, &keep) >= reserve, "{keep:?}");
    }

    /// A peer that only takes the layer this node serves is no copy of it yet: the
    /// node holds on while the peer fetches, so the layer never goes missing.
    #[test]
    fn a_sole_copy_stays_while_another_only_takes_it() {
        let m = Memory::new();
        let mine = layer(&m.layout, 1);
        let target = m.own(&mine, 0) + 10;
        let other = layer(&m.layout, 0);
        let m = m
            .with_network(&[other])
            .with_taking(std::slice::from_ref(&mine));
        assert_eq!(
            m.decide(Adjust::Grow(target), &mine, 0, u64::MAX),
            Change::Hold
        );
    }

    /// Once the other peer serves it, the layer is a duplicate again and goes.
    #[test]
    fn a_sole_copy_goes_once_the_other_serves_it() {
        let m = Memory::new();
        let mine = layer(&m.layout, 1);
        let target = m.own(&mine, 0) + 10;
        let others = [layer(&m.layout, 0), mine.clone()];
        let m = m.with_network(&others);
        let Change::Shrink(keep) = m.decide(Adjust::Grow(target), &mine, 0, u64::MAX) else {
            panic!("the duplicate goes");
        };
        assert!(keep.tramos.is_empty(), "{keep:?}");
    }

    /// The owner's PC rules: under real memory pressure the node drops the only
    /// copy, though another peer is taking it.
    #[test]
    fn a_shrink_still_drops_the_only_copy_others_take() {
        let m = Memory::new();
        let mine = layer(&m.layout, 1);
        let own = m.own(&mine, 0);
        let other = layer(&m.layout, 0);
        let m = m
            .with_network(&[other])
            .with_taking(std::slice::from_ref(&mine));
        let s = m.situation(&mine, own, 0, 0);
        let Change::Shrink(keep) = decide(Adjust::Shrink(m.footprint.baseline), &s) else {
            panic!("it shrinks");
        };
        assert!(keep.tramos.is_empty(), "{keep:?}");
    }

    /// Whatever the network and the budget, a node that took what it chose and
    /// decides again holds: the reserve does not make it drop and fetch pieces.
    #[test]
    fn deciding_again_holds() {
        let m = Memory::new();
        let all = whole(&m.layout);
        let networks = [
            vec![],
            vec![layer(&m.layout, 0)],
            vec![all.clone()],
            vec![all.clone(), layer(&m.layout, 1)],
            // A helper's experts, on layers whose trunk nobody holds.
            vec![holding(vec![tramo(0..2, false, 0..TINY_EXPERTS)])],
        ];
        let w = m.own(&all, 0);
        for others in networks {
            let m = Memory::new().with_network(&others);
            for target in (1..=24).map(|i| w * i / 8) {
                for caches in [0, w / 10, w / 3 + w / 5] {
                    let nothing = holding(vec![]);
                    let Change::Grow(mine) =
                        m.decide(Adjust::Grow(target), &nothing, caches, u64::MAX)
                    else {
                        continue; // nothing fits
                    };
                    assert_eq!(
                        m.decide(Adjust::Grow(target), &mine, caches, u64::MAX),
                        Change::Hold,
                        "{others:?}, target {target}, caches {caches:?}: holds {mine:?}"
                    );
                }
            }
        }
    }

    /// The same with a GPU that takes part of what the node holds: deciding again on
    /// the result still holds, however much of it the GPU takes.
    #[test]
    fn deciding_again_holds_with_a_gpu() {
        let m = Memory::new();
        let all = whole(&m.layout);
        let w = m.own(&all, 0);
        let nothing = holding(vec![]);
        fn situation<'a>(m: &'a Memory, room: u64, mine: &'a Holdings) -> Situation<'a> {
            Situation {
                gpu: room,
                disk: u64::MAX,
                ..m.situation(mine, m.own(mine, 0), 0, 0)
            }
        }
        for room in [0, w / 4, w / 2, w] {
            for target in (1..=24).map(|i| w * i / 8) {
                let Change::Grow(mine) =
                    decide(Adjust::Grow(target), &situation(&m, room, &nothing))
                else {
                    continue; // nothing fits
                };
                assert_eq!(
                    decide(Adjust::Grow(target), &situation(&m, room, &mine)),
                    Change::Hold,
                    "room {room}, target {target}: holds {mine:?}"
                );
            }
        }
    }

    /// Running a disk tramo, the RAM rules see the target less what running it takes
    /// (`disk_work_bytes × factor`): the piece budget drops by `disk_work_bytes`.
    #[test]
    fn the_disk_work_room_comes_out_of_the_ram_budget() {
        let m = Memory::new();
        let all = whole(&m.layout);
        let nothing = holding(vec![]);
        let target = m.own(&all, 0) + 10;
        let cover = m.footprint.piece_budget(target, 0);
        let work = choose::disk_work_bytes(&m.layout, 1..2);
        assert!(work > 0);
        let reserved = |mine| Situation {
            disk_work: m.footprint.real(work),
            ..m.situation(mine, m.own(mine, 0), 0, 0)
        };
        // Without a disk tramo the whole model fits.
        assert_eq!(
            decide(
                Adjust::Grow(target),
                &m.situation(&all, m.own(&all, 0), 0, 0)
            ),
            Change::Hold
        );
        // Running one, it no longer does: the RAM rules shed down to cover − work.
        let Change::Shrink(keep) = decide(Adjust::Grow(target), &reserved(&all)) else {
            panic!("it sheds");
        };
        assert!(choose::bytes(&m.layout, &keep) <= cover - work, "{keep:?}");
        // And from nothing they take no more than that.
        let Change::Grow(want) = decide(Adjust::Grow(target), &reserved(&nothing)) else {
            panic!("it grows");
        };
        let took = choose::bytes(&m.layout, &want);
        assert!(took > 0 && took <= cover - work, "{want:?}");
    }

    /// Under memory pressure the disk tramo goes before any RAM piece, but only when
    /// letting it go keeps more of them: one that saves none stays.
    #[test]
    fn the_disk_tramo_goes_only_if_that_keeps_ram_pieces() {
        let m = Memory::new();
        let all = whole(&m.layout);
        let held = choose::bytes(&m.layout, &all);
        let work = m.footprint.real(choose::disk_work_bytes(&m.layout, 1..2));
        let own = m.own(&all, 0) + work;
        let running = |own| Situation {
            disk_work: work,
            ..m.situation(&all, own, 0, 0)
        };
        // Room for what is held, not for that and running the tramo: it goes, and
        // every piece stays.
        let target = m.own(&all, 0) + work / 2;
        assert!(m.footprint.piece_budget(target - work, 0) < held);
        let (change, let_go) = decide_with_disk(Adjust::Shrink(target), &running(own));
        assert!(let_go, "{change:?}");
        assert_eq!(change, Change::Shrink(all.clone()));
        // Below the baseline every piece goes either way: the tramo stays.
        let (change, let_go) = decide_with_disk(Adjust::Shrink(10), &running(own));
        assert!(!let_go, "nothing is saved by letting it go: {change:?}");
        let Change::Shrink(keep) = change else {
            panic!("it shrinks");
        };
        assert!(keep.tramos.is_empty(), "{keep:?}");
        // No pressure: nothing to decide about the tramo.
        let (change, let_go) = decide_with_disk(Adjust::Hold, &running(own));
        assert_eq!((change, let_go), (Change::Hold, false));
    }

    /// A node takes a disk tramo only with room to run it next to what it holds in RAM
    /// and its caches, and for the tramo's layers to cache a chunk of positions.
    #[test]
    fn a_disk_tramo_is_taken_only_with_room_for_a_chunk_of_its_cache() {
        let m = Memory::new();
        let mine = layer(&m.layout, 0);
        let layers = 1..2;
        let chunk = chunk_cache(&m.layout, &layers);
        assert!(chunk > 0);
        let need = choose::bytes(&m.layout, &mine) + choose::disk_work_bytes(&m.layout, 1..2);
        let beside = |target, caches| {
            runs_beside(
                &m.layout,
                m.footprint,
                target,
                (&mine, 0),
                std::slice::from_ref(&layers),
                caches,
            )
        };
        // Just room for the pieces and running the tramo: no cache would fit.
        let tight = m.footprint.baseline + m.footprint.real(need) + 1;
        assert!(!beside(tight, 0));
        assert!(beside(tight + chunk, 0));
        assert!(!beside(tight + chunk, 100));
        assert!(beside(tight + chunk + 100, 100));
    }

    /// A trunk that grows into the node's disk tramo runs those layers: the tramo keeps
    /// only the layers past the trunk, after it or before it.
    #[test]
    fn the_disk_tramo_leaves_out_the_trunk_layers() {
        let with = |trunk: Option<Range<u32>>, disk: Range<u32>| Holdings {
            disk: vec![disk],
            ..holding(trunk.map(|t| tramo(t, true, 0..4)).into_iter().collect())
        };
        assert_eq!(disk_beside_trunk(&with(Some(14..26), 25..47)), vec![26..47]);
        assert_eq!(disk_beside_trunk(&with(Some(20..30), 14..26)), vec![14..20]);
        assert_eq!(disk_beside_trunk(&with(Some(14..25), 25..47)), vec![25..47]);
        assert_eq!(disk_beside_trunk(&with(Some(14..47), 25..47)), vec![]);
        assert_eq!(disk_beside_trunk(&with(None, 25..47)), vec![25..47]);
        // Experts held as a helper are not a trunk.
        let helper = Holdings {
            disk: vec![25..47],
            ..holding(vec![tramo(20..30, false, 0..4)])
        };
        assert_eq!(disk_beside_trunk(&helper), vec![25..47]);
    }

    // ---- The disk tramo ----

    /// The layout of the tiny GLM-shaped model (MLA, its first layer dense).
    fn tiny_mla_layout() -> Layout {
        let bytes = tiny_mla_gguf();
        let content = gguf_file::Content::read(&mut std::io::Cursor::new(&bytes)).unwrap();
        Layout::from_headers(&[content]).unwrap()
    }

    /// What `decide_disk` says, wanting what `choose::disk_tramos` says.
    fn decided(s: &DiskSituation) -> DiskChange {
        decide_disk(s, s.wanted())
    }

    /// `mine` with every other input of `decide_disk` neutral: nobody else, all the
    /// disk, no wait, and RAM still for `still` (else growing).
    fn disk_situation<'a>(
        layout: &'a Layout,
        mine: &'a Holdings,
        still: bool,
    ) -> DiskSituation<'a> {
        DiskSituation {
            layout,
            me: PeerId::random(),
            others: &[],
            rivals: &[],
            mine,
            disk_room: u64::MAX,
            growing: !still,
            cooling: false,
        }
    }

    /// The disk speed is announced again only when it moves by more than a fifth.
    #[test]
    fn the_disk_speed_is_announced_again_when_it_moves_a_fifth() {
        assert!(disk_speed_moved(0, 1_500_000), "the first measurement");
        assert!(!disk_speed_moved(1_500_000, 0), "nothing measured");
        assert!(!disk_speed_moved(1_000_000, 1_200_000));
        assert!(!disk_speed_moved(1_000_000, 800_000));
        assert!(disk_speed_moved(1_000_000, 1_200_001));
        assert!(disk_speed_moved(1_000_000, 799_999));
    }

    /// The network lacks a layer in RAM, but this node started less than `DISK_AFTER`
    /// ago or still grows: it takes no disk tramo until it is `still`.
    #[test]
    fn a_node_that_still_grows_takes_no_disk() {
        let layout = tiny_layout();
        let mine = layer(&layout, 0);
        assert_eq!(
            decided(&disk_situation(&layout, &mine, false)),
            DiskChange::Hold
        );
        assert_eq!(
            decided(&disk_situation(&layout, &mine, true)),
            DiskChange::Take(vec![1..2])
        );
    }

    /// Within `retry` of a failed take, or of disk tramos let go, the node takes
    /// none, RAM still or not.
    #[test]
    fn a_cooling_node_takes_no_disk() {
        let layout = tiny_layout();
        let mine = layer(&layout, 0);
        let cooling = DiskSituation {
            cooling: true,
            ..disk_situation(&layout, &mine, true)
        };
        assert_eq!(decided(&cooling), DiskChange::Hold);
    }

    /// Every layer is in someone's RAM, or on someone's disk: no disk tramo.
    #[test]
    fn a_covered_network_gives_no_disk_tramo() {
        let layout = tiny_layout();
        let mine = layer(&layout, 0);
        let in_ram = [layer(&layout, 1)];
        let on_disk = [Holdings {
            disk: vec![1..2],
            ..holding(vec![])
        }];
        for others in [&in_ram, &on_disk] {
            let s = DiskSituation {
                others,
                ..disk_situation(&layout, &mine, true)
            };
            assert_eq!(decided(&s), DiskChange::Hold, "{others:?}");
        }
    }

    /// Someone takes layers of the disk tramo in RAM: the node lets them go at once,
    /// RAM still or not; one it was only taking it takes without them, or stops taking
    /// if none are left.
    #[test]
    fn the_disk_tramo_shrinks_when_someone_takes_its_layers_in_ram() {
        let layout = tiny_layout();
        let mine = Holdings {
            disk: vec![0..2],
            ..holding(vec![])
        };
        let one = [layer(&layout, 1)];
        let all = [whole(&layout)];
        let shrinks = |others: &[Holdings], mine: &Holdings| {
            decided(&DiskSituation {
                others,
                ..disk_situation(&layout, mine, false)
            })
        };
        assert_eq!(shrinks(&[], &mine), DiskChange::Hold);
        assert_eq!(shrinks(&one, &mine), DiskChange::Shrink(vec![0..1]));
        assert_eq!(shrinks(&all, &mine), DiskChange::Shrink(vec![]));
        let taking = Holdings {
            disk_taking: vec![0..2],
            ..holding(vec![])
        };
        assert_eq!(shrinks(&[], &taking), DiskChange::Hold);
        assert_eq!(shrinks(&one, &taking), DiskChange::Take(vec![0..1]));
        assert_eq!(shrinks(&all, &taking), DiskChange::Stop);
    }

    /// What `decide_disk` says in the office network of 2026-11-19 (47 layers, others
    /// hold 0..14 in RAM, and `more` too), RAM not still, for a node with trunk
    /// `trunk` that runs `disk` and is taking `taking` on disk.
    fn in_office(
        trunk: Range<u32>,
        disk: impl IntoIterator<Item = Range<u32>>,
        taking: impl IntoIterator<Item = Range<u32>>,
        more: Option<Range<u32>>,
    ) -> DiskChange {
        let layout = choose::tests::layout(47, 4);
        let others: Vec<Holdings> = [0..1, 1..14]
            .into_iter()
            .chain(more)
            .map(|layers| holding(vec![tramo(layers, true, 0..4)]))
            .collect();
        let mine = Holdings {
            disk: disk.into_iter().collect(),
            disk_taking: taking.into_iter().collect(),
            ..holding(vec![tramo(trunk, true, 0..4)])
        };
        decided(&DiskSituation {
            others: &others,
            ..disk_situation(&layout, &mine, false)
        })
    }

    /// A gap glued only to a node that cannot run it (red estable, 2026-11-20): a node
    /// with a trunk elsewhere takes it detached, once it waited for the glued node.
    /// One it already runs does not wait.
    #[test]
    fn a_detached_tramo_waits_for_the_glued_node() {
        let layout = choose::tests::layout(40, 4);
        let others = [holding(vec![tramo(19..35, true, 0..4)])];
        let mine = holding(vec![tramo(0..19, true, 0..4)]);
        let s = DiskSituation {
            others: &others,
            ..disk_situation(&layout, &mine, true)
        };
        assert_eq!(s.wanted(), vec![35..40]);
        assert!(new_detached(&mine, &(35..40)));
        // While it waits, the node leaves it out of what it wants.
        assert_eq!(decide_disk(&s, Vec::new()), DiskChange::Hold);
        assert_eq!(decided(&s), DiskChange::Take(vec![35..40]));
        // One it already runs does not wait.
        let runs = Holdings {
            disk: vec![35..40],
            ..mine.clone()
        };
        assert!(!new_detached(&runs, &(35..40)));
        // Short of memory, the detached tramo goes before a glued one.
        assert_eq!(fewer(&mine, &[19..22, 35..40]), Some(vec![19..22]));
    }

    /// The wait for a detached tramo counts from when the node first wanted it, or
    /// from when the node glued to the gap came (or moved there), the later.
    #[test]
    fn a_detached_tramo_waits_for_a_glued_node_that_came_later() {
        let (t0, wait) = (Instant::now(), Duration::from_secs(120));
        assert_eq!(detached_due(t0, None, wait), t0 + wait);
        let before = t0 - Duration::from_secs(600);
        assert_eq!(detached_due(t0, Some(before), wait), t0 + wait);
        let later = t0 + Duration::from_secs(90);
        assert_eq!(detached_due(t0, Some(later), wait), later + wait);
    }

    /// Taking 25..47 on disk, the trunk grows into its first layer: the take goes on
    /// without it, at once, instead of stopping.
    #[test]
    fn a_take_under_way_follows_a_trunk_that_grew() {
        assert_eq!(
            in_office(14..26, None, Some(25..47), None),
            DiskChange::Take(vec![26..47])
        );
    }

    /// Taking 25..47 on disk, the trunk lets layer 24 go: the take goes on with it, at
    /// once, so it stays glued to the trunk.
    #[test]
    fn a_take_under_way_follows_a_trunk_that_shrank() {
        assert_eq!(
            in_office(14..24, None, Some(25..47), None),
            DiskChange::Take(vec![24..47])
        );
    }

    /// Running 25..47 from disk, the trunk lets layer 24 go: the disk tramo grows over
    /// it without waiting for the RAM to be still. One that should shrink shrinks.
    #[test]
    fn a_served_tramo_grows_with_the_gap_without_waiting() {
        assert_eq!(
            in_office(14..24, Some(25..47), None, None),
            DiskChange::Take(vec![24..47])
        );
        assert_eq!(
            in_office(14..25, Some(25..47), None, None),
            DiskChange::Hold
        );
        assert_eq!(
            in_office(14..25, Some(25..47), None, Some(40..47)),
            DiskChange::Shrink(vec![25..40])
        );
    }

    /// Running 25..47 from disk, someone takes 25..35 in RAM, right at the glue point:
    /// nobody else runs 35..47, so the node keeps its tramo whole (red estable 5.4).
    /// If its trunk then lets layer 24 go, the tramo grows over it, still whole.
    #[test]
    fn a_served_tramo_cut_off_at_the_glue_point_holds() {
        assert_eq!(
            in_office(14..25, Some(25..47), None, Some(25..35)),
            DiskChange::Hold
        );
        assert_eq!(
            in_office(14..24, Some(25..47), None, Some(25..35)),
            DiskChange::Take(vec![24..47])
        );
    }

    /// A take under way stops only when the node wants no disk layers it does not run
    /// already; otherwise it follows what it wants.
    #[test]
    fn a_take_stops_only_when_nothing_is_wanted() {
        let taking = Some(25..47);
        assert_eq!(
            in_office(14..25, None, taking.clone(), None),
            DiskChange::Hold
        );
        assert_eq!(
            in_office(14..25, None, taking.clone(), Some(30..47)),
            DiskChange::Take(vec![25..30])
        );
        assert_eq!(
            in_office(14..25, None, taking.clone(), Some(25..47)),
            DiskChange::Stop
        );
        // Growing 25..30 to 25..47, the network now lacks only what it runs.
        assert_eq!(
            in_office(14..25, Some(25..30), taking, Some(30..47)),
            DiskChange::Stop
        );
    }

    /// Serving the gap after its trunk 15..25, the gap before (14..15) opens too: the
    /// node takes both at once, RAM still or not.
    #[test]
    fn a_gap_opening_on_the_other_side_is_taken_at_once() {
        assert_eq!(
            in_office(15..25, [25..47], None, None),
            DiskChange::Take(vec![14..15, 25..47])
        );
    }

    /// Serving both sides of its trunk, someone takes one side in RAM: the node runs
    /// the other side alone.
    #[test]
    fn a_side_taken_in_ram_leaves_the_other() {
        assert_eq!(
            in_office(15..25, [14..15, 25..47], None, Some(14..15)),
            DiskChange::Shrink(vec![25..47])
        );
        assert_eq!(
            in_office(15..25, [14..15, 25..47], None, Some(25..47)),
            DiskChange::Shrink(vec![14..15])
        );
    }

    /// Taking both sides, the trunk grows into the side after: the take goes on with
    /// both, the one after without that layer.
    #[test]
    fn a_take_of_both_sides_follows_a_trunk_that_grew() {
        assert_eq!(
            in_office(15..26, None, [14..15, 25..47], None),
            DiskChange::Take(vec![14..15, 26..47])
        );
    }

    /// With memory for one disk tramo only and gaps on both sides of its trunk, the
    /// node keeps the side it already holds, or else the one after its trunk.
    #[test]
    fn short_of_memory_for_both_tramos_the_one_needed_most_stays() {
        let want = vec![22..23, 26..47];
        let one = |disk: &[Range<u32>]| disk.len() <= 1;
        let mine = holding(vec![tramo(23..26, true, 0..4)]);
        assert_eq!(trim_to_fit(&mine, want.clone(), one), vec![26..47]);
        let serving = Holdings {
            disk: vec![22..23],
            ..mine.clone()
        };
        assert_eq!(trim_to_fit(&serving, want.clone(), one), vec![22..23]);
        let taking = Holdings {
            disk_taking: vec![26..47],
            ..mine.clone()
        };
        assert_eq!(trim_to_fit(&taking, want.clone(), one), vec![26..47]);
        assert_eq!(trim_to_fit(&mine, want.clone(), |_| true), want);
        assert_eq!(trim_to_fit(&mine, want, |_| false), vec![]);
        // With the real rule: memory for running a tramo and a chunk of the cache of
        // one layer, not of two.
        let m = Memory::new();
        let nothing = holding(vec![]);
        let both = [0..1, 1..2];
        let chunk = chunk_cache(&m.layout, &(0..1));
        let need = largest_disk_work(&m.layout, &both);
        let target = m.footprint.baseline + m.footprint.real(need) + 1 + chunk;
        let fits = |disk: &[Range<u32>]| {
            runs_beside(&m.layout, m.footprint, target, (&nothing, 0), disk, 0)
        };
        assert!(fits(&both[..1]) && !fits(&both));
        assert_eq!(trim_to_fit(&nothing, both.to_vec(), fits), vec![0..1]);
    }

    /// Just enough disk for one more layer next to what the node holds in RAM: the
    /// disk tramo is cut short to it, and the RAM pieces keep their room.
    #[test]
    fn the_disk_tramo_never_evicts_ram_pieces() {
        let layout = tiny_mla_layout();
        // Experts of layer 1 as a helper: no layer has its trunk in RAM.
        let mine = holding(vec![tramo(1..2, false, 0..4)]);
        let ram = choose::pieces(&layout, &mine);
        let in_ram = choose::bytes(&layout, &mine);
        assert!(in_ram > 0);
        let first = choose::layer_bytes(&layout, 0..1);
        let both = choose::layer_bytes(&layout, 0..2);
        let budget = in_ram + both - 1;
        let room = disk_room(&layout, budget, &ram);
        assert_eq!(room, budget - in_ram);
        let take = |room| {
            decided(&DiskSituation {
                disk_room: room,
                ..disk_situation(&layout, &mine, true)
            })
        };
        assert_eq!(take(room), DiskChange::Take(vec![0..1]));
        // Not even a layer next to the RAM pieces: none.
        assert_eq!(
            take(disk_room(&layout, in_ram + first - 1, &ram)),
            DiskChange::Hold
        );
        // Whatever the budget, the store keeps the RAM pieces.
        assert!(store_keeps(&layout, [&mine], [], |_| true).is_superset(&ram));
    }

    /// The store keeps the pieces of the disk tramo the node runs and of the one it is
    /// taking (whole layers: no expert of the dense first layer), whatever its budget.
    #[test]
    fn eviction_keeps_the_disk_tramo_pieces() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, tiny_mla_gguf()).unwrap();
        let (_server, manifest) = online(&path);
        let layout = tiny_mla_layout();
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        let everything = layer_pieces(&layout, &(0..layout.layers));
        for id in &everything {
            fetch(&store, id);
        }
        assert!(everything.iter().all(|p| layout.pieces.contains_key(p)));
        // Runs layer 1 from disk and is taking layer 0.
        let keep = store_keeps(&layout, [], [&(1..2), &(0..1)], |id| store.has(id));
        store.evict_until(0, &keep).unwrap();
        assert!(everything.iter().all(|p| store.has(p)));
        // No longer taking layer 0: its pieces may go, those of layer 1 stay.
        let keep = store_keeps(&layout, [], [&(1..2)], |id| store.has(id));
        store.evict_until(0, &keep).unwrap();
        assert!(!store.has(&PieceId::Trunk(0)));
        let second = layer_pieces(&layout, &(1..2));
        assert!(second.len() > 1, "a trunk and its experts: {second:?}");
        assert!(second.iter().all(|p| store.has(p)));
    }

    /// Before a disk tramo is fetched, stale pieces go to make room for it: what it
    /// brings fits in the budget, never on top of them.
    #[test]
    fn room_is_made_for_a_disk_tramo_before_it_is_fetched() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, tiny_mla_gguf()).unwrap();
        let (_server, manifest) = online(&path);
        let layout = tiny_mla_layout();
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        // Layer 0 is stored from before, and no longer used.
        let stale = layer_pieces(&layout, &(0..1));
        for id in &stale {
            fetch(&store, id);
        }
        let tramo = layer_pieces(&layout, &(1..2));
        let coming: u64 = tramo.iter().map(|id| layout.piece_bytes(id)).sum();
        let keep = store_keeps(&layout, [], [&(1..2)], |id| store.has(id));
        // The budget counts the stale pieces as room.
        let budget = store.disk_bytes() + coming - 1;
        make_room(&store, &[], &layout, budget, &keep, &tramo).unwrap();
        assert!(
            store.disk_bytes() + coming <= budget,
            "{} stored, {coming} coming, budget {budget}",
            store.disk_bytes()
        );
        // Pieces already stored need no room.
        for id in &tramo {
            fetch(&store, id);
        }
        let stored = store.disk_bytes();
        make_room(&store, &[], &layout, stored, &keep, &tramo).unwrap();
        assert_eq!(store.disk_bytes(), stored);
    }

    // ---- An automatic node ----

    fn quick() -> Timing {
        Timing {
            startup: Duration::ZERO..Duration::from_millis(10),
            sample_every: Duration::from_millis(50),
            // Their memory is a few kilobytes, all of it under the valve: shrinks go
            // through the waits, as each test describes.
            hysteresis: Hysteresis::with_waits(
                Duration::from_millis(200),
                Duration::from_millis(200),
                0,
            ),
            rival_window: RIVAL_WINDOW,
            retry: Duration::from_millis(300),
            disk_after: DISK_AFTER,
            ladder: quick_waits(),
            drain_patience: DRAIN_PATIENCE,
            handover_ready: Duration::from_millis(100),
            handover_quiet: Duration::from_millis(300),
            broken_wait: Duration::from_secs(1),
            idle_before_move: memory::IDLE_BEFORE_MOVE,
            idle_before_big_move: memory::IDLE_BEFORE_BIG_MOVE,
            max_move_wait: memory::MAX_MOVE_WAIT,
        }
    }

    /// The tiny model behind a test HTTP server, with its manifest.
    fn tiny_online(dir: &tempfile::TempDir) -> (Server, &'static Manifest) {
        online(&tiny_file(dir))
    }

    /// The model file at `path` behind a test HTTP server, with its manifest.
    fn online(path: &Path) -> (Server, &'static Manifest) {
        online_as(path, TINY)
    }

    /// `store.fetch(id)` from the loopback server of `online`, fetched again if the
    /// connection is cut before the whole body came: on some PCs the antivirus filters
    /// HTTP even on loopback (AVG's Web Shield, on the one these tests run on) and,
    /// under the load of the whole suite, now and then ends a response early.
    fn fetch(store: &PieceStore, id: &PieceId) {
        let cut = |e: &anyhow::Error| {
            e.chain().any(|c| {
                c.downcast_ref::<std::io::Error>().is_some_and(|io| {
                    matches!(
                        io.kind(),
                        std::io::ErrorKind::UnexpectedEof
                            | std::io::ErrorKind::ConnectionReset
                            | std::io::ErrorKind::ConnectionAborted
                    )
                })
            })
        };
        for _ in 1..5 {
            match store.fetch(id) {
                Err(e) if cut(&e) => continue,
                done => return done.unwrap(),
            }
        }
        store.fetch(id).unwrap();
    }

    /// `online`, the model announced as `model`.
    fn online_as(path: &Path, model: &str) -> (Server, &'static Manifest) {
        let file = std::fs::read(path).unwrap();
        let sha: String = Sha256::digest(&file)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let spec = SourceSpec {
            path,
            format: SourceFormat::Gguf,
            url: String::new(),
            name: String::new(),
            sha256: sha,
        };
        let mut manifest = manifest::generate(model, &[spec]).unwrap();
        let server = Server::start(file);
        manifest.files[0].url = server.url.clone();
        (server, Box::leak(Box::new(manifest)))
    }

    /// Waits until `observer` sees `peer` hold `holdings`.
    async fn sees(observer: &Arc<Mutex<PeerTable>>, peer: PeerId, holdings: &Holdings) {
        timeout(Duration::from_secs(20), async {
            loop {
                // What it serves; the speed it measured comes with it.
                let now = lock(observer).peers().any(|(p, e)| {
                    *p == peer
                        && matches!(&e.holdings, Some(Some(h))
                            if h.tramos == holdings.tramos && h.taking.is_empty())
                });
                if now {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the observer sees the announcement");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_auto_node_grows_then_shrinks_announcing_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let (server, manifest) = tiny_online(&dir);
        // The source of the pieces answers garbage at first, as an unreachable one would.
        server.set_mode(Mode::Corrupt);
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let layout = tiny_layout();
        let all = whole(&layout);
        let dial = Arc::new(Dial::default());
        dial.free.store(1 << 30, Ordering::Relaxed);
        dial.own.store(1000, Ordering::Relaxed);
        let (watch, mut steps) = mpsc::unbounded_channel();
        let auto = Auto {
            served: Served::from_store(manifest, store, true),
            meter: dial.clone(),
            gpu: None,
            timing: quick(),
            watch: Some(watch),
            ladder: None,
        };

        let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
        let addr = listening_addr(&mut events).await.unwrap();
        let me = node.peer_id();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let rtt = Arc::new(AtomicU64::new(0));
        let task = tokio::spawn(serve_auto(auto, node.clone(), events, rtt, peers));
        let (observer_node, mut observed) =
            iamule_net::spawn(loopback(vec![addr.with(Protocol::P2p(me))])).unwrap();
        let observer = Arc::new(Mutex::new(PeerTable::new()));
        {
            let observer = observer.clone();
            tokio::spawn(async move {
                while let Some(event) = observed.recv().await {
                    lock(&observer).apply(&event);
                }
            });
        }

        // Nothing can be fetched: nothing is announced, and the node keeps going.
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(steps.try_recv().is_err());
        assert!(!task.is_finished());
        server.set_mode(Mode::Normal);
        let mut step = async || {
            timeout(Duration::from_secs(20), steps.recv())
                .await
                .expect("a step")
                .expect("the node is running")
        };

        // Growing: the pieces are loaded and served, then announced.
        let Step::Swapped(grown) = step().await else {
            panic!("it swaps first");
        };
        assert_eq!(
            choose::pieces(&layout, &grown),
            choose::pieces(&layout, &all)
        );
        assert_eq!(step().await, Step::Announced(grown.clone()));
        sees(&observer, me, &grown).await;

        // Free RAM falls away: the node sheds pieces, and tells the network before it
        // lets them go.
        let real = Footprint::new(1000, true).real(choose::bytes(&layout, &all));
        dial.own.store(1000 + real, Ordering::Relaxed);
        dial.free.store(0, Ordering::Relaxed);
        let Step::Announced(kept) = step().await else {
            panic!("it announces first");
        };
        assert!(choose::bytes(&layout, &kept) < choose::bytes(&layout, &all));
        assert_eq!(step().await, Step::Swapped(kept.clone()));
        sees(&observer, me, &kept).await;
        drop(observer_node);
        task.abort();
    }

    /// Tensors that wait at a gate, once open for good.
    #[derive(Default)]
    struct Gate {
        open: std::sync::Mutex<bool>,
        opened: std::sync::Condvar,
        reached: AtomicBool,
        let_by: AtomicUsize,
    }

    impl Gate {
        fn pass(&self) {
            self.reached.store(true, Ordering::Relaxed);
            let mut open = self.open.lock().unwrap();
            let before = self.let_by.load(Ordering::Relaxed);
            while !*open && self.let_by.load(Ordering::Relaxed) == before {
                open = self.opened.wait(open).unwrap();
            }
        }

        fn open(&self) {
            *self.open.lock().unwrap() = true;
            self.opened.notify_all();
        }

        /// Those waiting at it go on; it stays closed for the others.
        fn let_waiting_go(&self) {
            let _open = self.open.lock().unwrap();
            self.let_by.fetch_add(1, Ordering::Relaxed);
            self.opened.notify_all();
        }

        /// Closed again: loads wait at it, and it tells when one reaches it.
        fn close(&self) {
            *self.open.lock().unwrap() = false;
            self.reached.store(false, Ordering::Relaxed);
        }
    }

    /// Opens the gate when dropped: a test that fails while a load waits at it still
    /// ends (shutting down, the runtime waits for every blocking task).
    struct OpensOnDrop(Arc<Gate>);

    impl Drop for OpensOnDrop {
        fn drop(&mut self) {
            self.0.open();
        }
    }

    struct Gated {
        store: Arc<PieceStore>,
        gate: Arc<Gate>,
    }

    struct GatedSource<'a> {
        inner: Box<dyn TensorSource + 'a>,
        gate: &'a Gate,
    }

    impl TensorSource for GatedSource<'_> {
        fn tensor(&mut self, name: &str) -> Result<QTensor> {
            self.gate.pass();
            self.inner.tensor(name)
        }
        fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
            self.gate.pass();
            self.inner.expert(name, expert)
        }
        fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
            self.inner.metadata()
        }
    }

    impl Tensors for Gated {
        fn source<'a>(&'a self, layout: &'a Layout) -> Box<dyn TensorSource + 'a> {
            Box::new(GatedSource {
                inner: self.store.source(layout),
                gate: &self.gate,
            })
        }
    }

    /// A store that notes the startup phase said at each tensor a load reads of it.
    struct Listening {
        store: Arc<PieceStore>,
        table: Arc<Mutex<PeerTable>>,
        heard: Arc<Mutex<Vec<Startup>>>,
    }

    struct ListeningSource<'a> {
        inner: Box<dyn TensorSource + 'a>,
        to: &'a Listening,
    }

    impl ListeningSource<'_> {
        fn hear(&self) {
            let said = lock(&self.to.table).startup().cloned();
            lock(&self.to.heard).extend(said);
        }
    }

    impl TensorSource for ListeningSource<'_> {
        fn tensor(&mut self, name: &str) -> Result<QTensor> {
            self.hear();
            self.inner.tensor(name)
        }
        fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
            self.hear();
            self.inner.expert(name, expert)
        }
        fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
            self.inner.metadata()
        }
        fn has(&self, name: &str) -> bool {
            self.inner.has(name)
        }
    }

    impl Tensors for Listening {
        fn source<'a>(&'a self, layout: &'a Layout) -> Box<dyn TensorSource + 'a> {
            Box::new(ListeningSource {
                inner: self.store.source(layout),
                to: self,
            })
        }
    }

    /// The load of a node says in the startup phase how far it is, from nothing up.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_load_says_its_progress_in_the_startup_phase() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let layout = Arc::new(tiny_layout());
        let all = whole(&layout);
        let table = Arc::new(Mutex::new(PeerTable::new()));
        let heard = Arc::new(Mutex::new(Vec::new()));
        let served = Served {
            manifest,
            store: store.clone(),
            tensors: Arc::new(Listening {
                store,
                table: table.clone(),
                heard: heard.clone(),
            }),
            download: true,
        };
        let placement = Placement::of(&layout, &all, 0);
        super::load(
            (served, true.into()),
            layout.clone(),
            (all.clone(), placement, None),
            (
                Arc::new(std::sync::RwLock::new(Arc::new(Held::nothing()))),
                table,
            ),
            Arc::default(),
            Arc::default(),
            None,
        )
        .await
        .unwrap();
        let done: Vec<u64> = lock(&heard)
            .iter()
            .map(|phase| match phase {
                Startup::Loading {
                    progress: Some(progress),
                    ..
                } => {
                    assert_eq!(progress.total, choose::bytes(&layout, &all));
                    assert!(progress.done <= progress.total);
                    progress.done
                }
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(done.first(), Some(&0), "{done:?}");
        assert!(done.is_sorted(), "{done:?}");
        let mut steps = done.clone();
        steps.dedup();
        assert!(steps.len() > 2, "{done:?}");
    }

    #[test]
    fn a_choice_moved_early_raises_no_ceiling_that_was_not_free() {
        let now = Instant::now();
        let mut choice = Choice::new(now, ALL_RUNGS);
        choice.listen_at_most(HEARD_ENOUGH);
        choice.go_back(4, now);
        // Rung 2 has a local copy not read yet, which turns out to be another file.
        let ceiling = Ceiling::new(4, 0b100);
        take_early(&mut choice, Some(&ceiling), false, 2, now);
        assert_eq!(choice.current(), Some(2));
        ceiling.reviewed(2, false);
        assert!(!ceiling.admit(2), "no download without a yes");

        let mut choice = Choice::new(now, ALL_RUNGS);
        choice.listen_at_most(HEARD_ENOUGH);
        choice.go_back(4, now);
        let free = Ceiling::new(usize::MAX, 0);
        free.hold(4);
        take_early(&mut choice, Some(&free), true, 2, now);
        assert!(free.admit(2));
    }

    /// A choice made early and left for another before it settles is still a free one:
    /// the ceiling holds the one it ends with.
    #[test]
    fn a_provisional_choice_given_up_leaves_the_ceiling_free() {
        let ceiling = Ceiling::new(usize::MAX, 0);
        let mut free = false;
        note_choice(&mut free, true, true, Some(&ceiling), 3);
        // Its pieces are fetched, then it turns out not to run.
        assert!(ceiling.admit(3));
        // The choice made anew is better: it is as free.
        note_choice(&mut free, true, true, Some(&ceiling), 1);
        assert!(free && ceiling.admit(1));
        note_choice(&mut free, false, false, Some(&ceiling), 1);
        assert!(!free);
        assert!(!ceiling.admit(0));
    }

    #[test]
    fn a_model_is_whole_elsewhere_only_with_every_layer_served() {
        let manifest = Manifest::builtin(ModelId::Qwen3_4b);
        let layers = (manifest.node_pieces())
            .filter(|(piece, _)| matches!(piece, PieceId::Trunk(_)))
            .count() as u32;
        let first = holding(vec![tramo(0..9, true, 0..0)]);
        let rest = holding(vec![tramo(9..layers, true, 0..0)]);
        assert!(covers(manifest, [&first, &rest].into_iter()));
        assert!(!covers(manifest, [&first].into_iter()));
        assert!(!covers(manifest, std::iter::empty()));
    }

    /// The wait before the first choice is cut short for a model given by name only
    /// once a PC serves layers of it and none is taking any.
    #[tokio::test]
    async fn a_model_given_by_name_waits_unless_another_already_serves_it() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let served = Served::from_store(manifest, store, true);
        let peers = Mutex::new(PeerTable::new());
        let me = PeerId::random();
        let long = Duration::from_millis(700);
        let waited = async || {
            let started = Instant::now();
            hold_back(long, &peers, None, &served, me).await;
            started.elapsed()
        };
        let holds = |peer, tramos, taking| {
            let holdings = Holdings {
                model: manifest.model.clone(),
                tramos,
                taking,
                ..Default::default()
            };
            hear(&mut lock(&peers), peer, Some(holdings));
        };
        assert!(waited().await >= long, "an empty table says nothing");
        let other = PeerId::random();
        holds(other, Vec::new(), Vec::new());
        assert!(
            waited().await >= long,
            "nor one that serves and takes nothing"
        );
        holds(other, vec![tramo(0..1, true, 0..0)], Vec::new());
        assert!(waited().await < long);
        holds(PeerId::random(), Vec::new(), vec![tramo(1..2, true, 0..0)]);
        assert!(waited().await >= long);
    }

    /// What a load reads reaches its total; one that shares everything says nothing, and
    /// the next starts from nothing again.
    #[test]
    fn each_load_counts_from_nothing_to_what_it_reads() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (_server, manifest) = online(&path);
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        store.import_file(&path).unwrap();
        let layout = tiny_layout();
        let all = whole(&layout);
        let load = |want: &Holdings, old: &Held| {
            let placement = Placement::of(&layout, want, 0);
            let mut told = Vec::new();
            let at = (want, &placement);
            let held = build_held(&store, &layout, at, None, old, None, &mut |p| told.push(p));
            (held.unwrap(), told)
        };
        let ends = |told: &[LoadProgress]| {
            assert!(told.windows(2).all(|w| w[0].done < w[1].done), "{told:?}");
            let (first, last) = (told[0], told[told.len() - 1]);
            (first.done, last.done, last.total)
        };
        let less = holding(vec![tramo(0..1, true, 0..layout.experts)]);
        let bytes = choose::bytes(&layout, &less);
        let (held, told) = load(&less, &Held::nothing());
        assert_eq!(ends(&told), (0, bytes, bytes));
        let (_, told) = load(&less, &held);
        assert_eq!(told, []);
        // Growing reads only what it lacks.
        let more = choose::bytes(&layout, &all) - bytes;
        let (_, told) = load(&all, &held);
        assert_eq!(ends(&told), (0, more, more));
    }

    /// Two nodes that start together and have room for one layer each do not both take
    /// the first one: each says what it is taking before it loads it, and the one with
    /// the higher id gives way and takes the other layer. (Focus 3, in the live node.)
    #[tokio::test(flavor = "multi_thread")]
    async fn nodes_that_start_together_take_different_layers() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let layer = choose::bytes(&layout, &whole(&layout)) / u64::from(TINY_LAYERS);
        // Room for a layer and a half at the default factor (2.5).
        let free = ((1000 + 15 * layer / 4) as f64 / 0.7) as u64 - 1000;
        let mut nodes = Vec::new();
        let mut first: Option<Multiaddr> = None;
        for name in ["a", "b"] {
            let dial = Arc::new(Dial::default());
            dial.free.store(free, Ordering::Relaxed);
            dial.own.store(1000, Ordering::Relaxed);
            let store = Arc::new(PieceStore::open(dir.path().join(name), manifest).unwrap());
            let (watch, steps) = mpsc::unbounded_channel();
            let auto = Auto {
                served: Served::from_store(manifest, store, true),
                meter: dial,
                gpu: None,
                timing: quick(),
                watch: Some(watch),
                ladder: None,
            };
            let (node, mut events) =
                iamule_net::spawn(loopback(first.iter().cloned().collect())).unwrap();
            let addr = listening_addr(&mut events).await.unwrap();
            first.get_or_insert(addr.with(Protocol::P2p(node.peer_id())));
            nodes.push((auto, node, events, steps));
        }
        // Both begin to choose at the same moment.
        let mut running = Vec::new();
        for (auto, node, events, steps) in nodes {
            let peers = Arc::new(Mutex::new(PeerTable::new()));
            let rtt = Arc::new(AtomicU64::new(0));
            let task = tokio::spawn(serve_auto(auto, node.clone(), events, rtt, peers));
            running.push((task, node, steps));
        }
        let mut trunks = Vec::new();
        for (_, node, steps) in &mut running {
            // What the node first serves, after giving way or not.
            let served = loop {
                match next(steps).await {
                    Step::Swapped(held) => break held,
                    Step::Yielded(_) => {}
                    other => panic!("unexpected {other:?}"),
                }
            };
            let trunk: Vec<_> = served.tramos.iter().filter(|t| t.trunk).collect();
            assert_eq!(trunk.len(), 1, "{served:?}");
            assert_eq!(trunk[0].layers.len(), 1, "{served:?}");
            trunks.push((node.peer_id(), trunk[0].layers.clone()));
        }
        trunks.sort_by_key(|(_, layers)| layers.start);
        assert_eq!(
            trunks.iter().map(|(_, l)| l.clone()).collect::<Vec<_>>(),
            vec![0..1, 1..2],
            "between them they cover the model"
        );
        for (task, _, _) in running {
            task.abort();
        }
    }

    #[test]
    fn a_guessed_factor_keeps_what_is_held() {
        let layout = tiny_layout();
        let all = whole(&layout);
        let w = choose::bytes(&layout, &all);
        let coverage = Coverage::from_network(&layout, TINY, std::iter::empty());
        let mut footprint = Footprint::new(1000, true);
        let situation = |footprint| Situation {
            layout: &layout,
            model: TINY,
            me: PeerId::random(),
            coverage: &coverage,
            taking: &coverage,
            rivals: &[],
            mine: &all,
            footprint,
            own: 1000 + Footprint::new(1000, true).real(w),
            caches: 0,
            droppable: 0,
            disk: u64::MAX,
            disk_work: 0,
            reserve: Reserve::default(),
            gpu: 0,
        };
        // Room for exactly what is held at the measured factor.
        let target = 1000 + footprint.real(w);
        assert_eq!(
            decide(Adjust::Grow(target), &situation(footprint)),
            Change::Hold
        );
        // A load was cancelled and the factor raised on a guess: still nothing goes.
        footprint.distrust();
        assert_eq!(
            decide(Adjust::Grow(target), &situation(footprint)),
            Change::Hold
        );
        // Measured that high, the same budget sheds.
        footprint.guessed = false;
        assert!(matches!(
            decide(Adjust::Grow(target), &situation(footprint)),
            Change::Shrink(_)
        ));
    }

    /// An automatic node of the tiny model served by `server`, its memory read from
    /// `dial` and its loads from `tensors` (the store when `None`).
    async fn start_auto(
        dir: &tempfile::TempDir,
        manifest: &'static Manifest,
        dial: Arc<Dial>,
        tensors: Option<Arc<dyn Tensors>>,
    ) -> (
        tokio::task::JoinHandle<()>,
        mpsc::UnboundedReceiver<Step>,
        NodeHandle,
    ) {
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let (watch, steps) = mpsc::unbounded_channel();
        let auto = Auto {
            served: Served {
                tensors: tensors.unwrap_or_else(|| store.clone()),
                ..Served::from_store(manifest, store, true)
            },
            meter: dial,
            gpu: None,
            timing: quick(),
            watch: Some(watch),
            ladder: None,
        };
        let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
        listening_addr(&mut events).await.unwrap();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let rtt = Arc::new(AtomicU64::new(0));
        let task = tokio::spawn(serve_auto(auto, node.clone(), events, rtt, peers));
        (task, steps, node)
    }

    async fn next(steps: &mut mpsc::UnboundedReceiver<Step>) -> Step {
        timeout(Duration::from_secs(20), steps.recv())
            .await
            .expect("a step")
            .expect("the node is running")
    }

    /// A GLM node with room for the whole model takes its first layer, which is
    /// dense, and serves it: it never tries to fetch experts that layer lacks.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_glm_auto_node_takes_its_dense_first_layer() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        let gguf = tiny_mla_gguf();
        std::fs::write(&path, &gguf).unwrap();
        let (_server, manifest) = online(&path);
        let content = gguf_file::Content::read(&mut std::io::Cursor::new(&gguf)).unwrap();
        let layout = Layout::from_headers(&[content]).unwrap();
        let dial = Arc::new(Dial::default());
        dial.free.store(1 << 30, Ordering::Relaxed);
        dial.own.store(1000, Ordering::Relaxed);
        let (task, mut steps, _node) = start_auto(&dir, manifest, dial, None).await;

        let Step::Swapped(grown) = next(&mut steps).await else {
            panic!("it grows");
        };
        assert_eq!(grown.tramos, whole(&layout).tramos);
        let held = choose::pieces(&layout, &grown);
        assert!(held.contains(&PieceId::Trunk(0)));
        assert!(
            held.iter().all(|p| layout.pieces.contains_key(p)),
            "{held:?}"
        );
        assert_eq!(next(&mut steps).await, Step::Announced(grown));
        task.abort();
    }

    /// The free RAM that leaves a node taking 1000 bytes a piece budget of at least
    /// `pieces`, at the default factor of a model with experts (2.5).
    fn free_for(pieces: u64) -> u64 {
        ((1000 + pieces * 5 / 2) as f64 / memory::SHARE) as u64 + 2 - 1000
    }

    /// A node with every layer of the tiny model, on `timing`, and a question under way.
    async fn answering_with_it_all(
        dir: &tempfile::TempDir,
        manifest: &'static Manifest,
        timing: Timing,
    ) -> (DiskNode, crate::drain::Question) {
        let mut n = DiskNode::start_with(dir, manifest, 1 << 30, timing, None, &[], None).await;
        let Step::Swapped(held) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(
            choose::pieces(&tiny_layout(), &held),
            choose::pieces(&tiny_layout(), &whole(&tiny_layout()))
        );
        assert_eq!(n.next().await, Step::Announced(held));
        // The table of these nodes does not count them.
        n.hears(whole(&tiny_layout()));
        let question = n.drain().question().expect("open");
        (n, question)
    }

    /// A node with one layer of the tiny model, on `timing`.
    async fn with_a_layer(
        dir: &tempfile::TempDir,
        manifest: &'static Manifest,
        timing: Timing,
    ) -> DiskNode {
        let free = free_for(choose::layer_bytes(&tiny_layout(), 0..1));
        let mut n = DiskNode::start_with(dir, manifest, free, timing, None, &[], None).await;
        let Step::Swapped(held) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(n.next().await, Step::Announced(held));
        n
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_does_not_grow_while_it_answers() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let mut n = with_a_layer(&dir, manifest, quick()).await;
        n.hears(whole(&tiny_layout()));
        let question = n.drain().question().expect("open");
        n.dial.free.store(1 << 30, Ordering::Relaxed);
        n.changes_nothing().await;
        assert!(!n.drain().closed(), "it goes on taking turns");
        drop(question);
        assert!(matches!(n.next().await, Step::Swapped(_)));
    }

    /// Nobody can be answered by a model the network lacks layers of: the question under
    /// way waits for them.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_grows_for_a_question_that_waits_for_the_layers_missing() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let mut n = with_a_layer(&dir, manifest, quick()).await;
        let _question = n.drain().question().expect("open");
        n.dial.free.store(1 << 30, Ordering::Relaxed);
        assert!(matches!(n.next().await, Step::Swapped(_)));
    }

    /// An answer that began while it loaded more is waited for too.
    #[tokio::test(flavor = "multi_thread")]
    async fn what_a_node_loaded_waits_for_the_answer_to_be_served() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let gate = Arc::new(Gated {
            store,
            gate: Arc::default(),
        });
        let _opens = OpensOnDrop(gate.gate.clone());
        gate.gate.open();
        let free = free_for(choose::layer_bytes(&tiny_layout(), 0..1));
        let mut n = DiskNode::start(&dir, manifest, free, DISK_AFTER, Some(gate.clone())).await;
        assert!(matches!(n.next().await, Step::Swapped(_)));
        assert!(matches!(n.next().await, Step::Announced(_)));
        n.hears(whole(&tiny_layout()));
        gate.gate.close();
        n.dial.free.store(1 << 30, Ordering::Relaxed);
        timeout(Duration::from_secs(20), async {
            while !gate.gate.reached.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("it loads");
        let question = n.drain().question().expect("open");
        gate.gate.open();
        n.changes_nothing().await;
        drop(question);
        assert!(matches!(n.next().await, Step::Swapped(_)));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_does_not_shrink_while_it_answers_without_real_pressure() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let (mut n, question) = answering_with_it_all(&dir, manifest, quick()).await;
        n.runs_short();
        n.changes_nothing().await;
        drop(question);
        assert!(matches!(n.next().await, Step::Announced(_)));
        assert!(matches!(n.next().await, Step::Swapped(_)));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_postponed_change_is_decided_again_with_fresh_numbers() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let (mut n, question) = answering_with_it_all(&dir, manifest, quick()).await;
        n.runs_short();
        n.changes_nothing().await;
        n.dial.free.store(1 << 30, Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(200)).await;
        drop(question);
        n.changes_nothing().await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_memory_valve_shrinks_at_once_even_while_answering() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        // Waits no test outlasts: only the valve (no free memory at all) acts.
        let hour = Duration::from_secs(3600);
        let timing = Timing {
            hysteresis: Hysteresis::with_waits(hour, hour, 1),
            ..quick()
        };
        let (mut n, _question) = answering_with_it_all(&dir, manifest, timing).await;
        n.runs_short();
        assert!(matches!(n.next().await, Step::Announced(_)));
        assert!(matches!(n.next().await, Step::Swapped(_)));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn back_to_back_answers_do_not_postpone_a_change_for_ever() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let patience = Duration::from_secs(1);
        let timing = Timing {
            drain_patience: patience,
            ..quick()
        };
        let (mut n, _question) = answering_with_it_all(&dir, manifest, timing).await;
        let drain = n.drain();
        n.runs_short();
        until_closed(&drain, true).await;
        assert!(!drain.changing_model());
        assert!(n.steps.try_recv().is_err(), "it still serves it all");
        let since = Instant::now();
        assert!(matches!(n.next().await, Step::Announced(_)));
        assert!(since.elapsed() >= patience / 2, "{:?}", since.elapsed());
        assert!(matches!(n.next().await, Step::Swapped(_)));
        until_closed(&drain, false).await;
    }

    /// The 27th of December: with 5290 MB free, a node that took 3865 of the 6409 it may
    /// let a layer go because it had been asked to grow.
    #[test]
    fn a_grow_that_would_shed_layers_is_not_urgent() {
        let mb = |n: u64| n << 20;
        let shed = Change::Shrink(holding(vec![tramo(0..1, true, 0..0)]));
        let grow = Adjust::Grow(mb(6409));
        assert!(fits_as_it_is(grow, &shed, mb(3865)));
        assert!(!fits_as_it_is(grow, &shed, mb(6410)), "it does not fit");
        assert!(!fits_as_it_is(Adjust::Shrink(mb(6409)), &shed, mb(3865)));
        assert!(!fits_as_it_is(grow, &Change::Hold, mb(3865)));
    }

    /// An automatic node, alone, serving through a work loop the test sees.
    struct DiskNode {
        task: tokio::task::JoinHandle<()>,
        steps: mpsc::UnboundedReceiver<Step>,
        worker: Worker,
        dial: Arc<Dial>,
        _events: mpsc::UnboundedReceiver<NetEvent>,
        _worker_dir: tempfile::TempDir,
    }

    impl Drop for DiskNode {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl DiskNode {
        /// The node of the model `manifest` describes, its pieces in `dir`, with `free`
        /// RAM, taking a disk tramo after `disk_after`, its loads read from `tensors`
        /// (the store when `None`).
        async fn start(
            dir: &tempfile::TempDir,
            manifest: &'static Manifest,
            free: u64,
            disk_after: Duration,
            tensors: Option<Arc<dyn Tensors>>,
        ) -> Self {
            Self::start_hearing(dir, manifest, free, disk_after, tensors, &[]).await
        }

        /// `start`, the node having heard of `heard` (peer and what it holds) before it
        /// chooses anything.
        async fn start_hearing(
            dir: &tempfile::TempDir,
            manifest: &'static Manifest,
            free: u64,
            disk_after: Duration,
            tensors: Option<Arc<dyn Tensors>>,
            heard: &[(PeerId, Holdings)],
        ) -> Self {
            let timing = Timing {
                disk_after,
                ..quick()
            };
            Self::start_with(dir, manifest, free, timing, tensors, heard, None).await
        }

        /// `start_hearing` with a GPU whose memory is `gpu` and on which the node's
        /// first layers run on the CPU, as tests stand one in, and `timing`.
        async fn start_with(
            dir: &tempfile::TempDir,
            manifest: &'static Manifest,
            free: u64,
            timing: Timing,
            tensors: Option<Arc<dyn Tensors>>,
            heard: &[(PeerId, Holdings)],
            gpu: Option<Arc<Dial>>,
        ) -> Self {
            let gpu = gpu.map(|meter| GpuSide {
                device: Device::Cpu,
                meter,
                dense_only: false,
            });
            Self::start_with_disk(dir, manifest, free, timing, tensors, heard, gpu, true, true)
                .await
        }

        /// `start_with`, with disk layers enabled and downloads as `download` say.
        // The knobs of a node under test are all explicit; grouping them in a struct
        // would only add a type used by three calls.
        #[allow(clippy::too_many_arguments)]
        async fn start_with_disk(
            dir: &tempfile::TempDir,
            manifest: &'static Manifest,
            free: u64,
            timing: Timing,
            tensors: Option<Arc<dyn Tensors>>,
            heard: &[(PeerId, Holdings)],
            gpu: Option<GpuSide>,
            disk_ok: bool,
            download: bool,
        ) -> Self {
            let worker_dir = tempfile::tempdir().unwrap();
            let (worker, _) = tiny_worker(&worker_dir);
            for (peer, holdings) in heard {
                hear(&mut lock(&worker.peers), *peer, Some(holdings.clone()));
            }
            // Holding nothing at first, as `serve_auto` does: a stage of another
            // model cannot be reused.
            let (done, swapped) = oneshot::channel();
            let nothing = Arc::new(Held::nothing());
            worker
                .jobs
                .send(Job::Swap {
                    held: nothing,
                    done,
                })
                .unwrap();
            swapped.await.unwrap();
            let dial = Arc::new(Dial::default());
            dial.free.store(free, Ordering::Relaxed);
            dial.own.store(1000, Ordering::Relaxed);
            let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
            let (watch, steps) = mpsc::unbounded_channel();
            let auto = Auto {
                served: Served {
                    tensors: tensors.unwrap_or_else(|| store.clone()),
                    ..Served::from_store(manifest, store, download)
                },
                meter: dial.clone(),
                gpu,
                timing,
                watch: Some(watch),
                ladder: None,
            };
            let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
            listening_addr(&mut events).await.unwrap();
            let task = tokio::spawn(adjust_with(
                auto,
                node,
                worker.peers.clone(),
                worker.jobs.clone(),
                worker.shared.clone(),
                disk_ok,
            ));
            Self {
                task,
                steps,
                worker,
                dial,
                _events: events,
                _worker_dir: worker_dir,
            }
        }

        /// A node alone, with `disk_ok` (`IAMULE_DISK=0` is `false`) and permission
        /// to fetch pieces as `download` says (without it, a disk take fails).
        async fn start_alone(
            dir: &tempfile::TempDir,
            manifest: &'static Manifest,
            free: u64,
            disk_after: Duration,
            disk_ok: bool,
            download: bool,
        ) -> Self {
            let timing = Timing {
                disk_after,
                ..quick()
            };
            Self::start_with_disk(
                dir,
                manifest,
                free,
                timing,
                None,
                &[],
                None,
                disk_ok,
                download,
            )
            .await
        }

        async fn next(&mut self) -> Step {
            next(&mut self.steps).await
        }

        /// It neither serves nor announces anything else for several waits of its memory.
        async fn changes_nothing(&mut self) {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let step = self.steps.try_recv();
            assert!(step.is_err(), "{step:?}");
        }

        /// The PC has no memory left beside the tiny model, whole.
        fn runs_short(&self) {
            let layout = tiny_layout();
            let real = Footprint::new(1000, true).real(choose::bytes(&layout, &whole(&layout)));
            self.dial.own.store(1000 + real, Ordering::Relaxed);
            self.dial.free.store(0, Ordering::Relaxed);
        }

        fn drain(&self) -> Arc<crate::drain::Drain> {
            lock(&self.worker.peers).drain()
        }

        /// The layers the node runs from disk, as its work loop has them.
        fn runs_from_disk(&self) -> Vec<Range<usize>> {
            current(&self.worker.shared).disk_layers()
        }

        /// The layers of each part of its trunk, as its work loop has them.
        fn trunk_parts(&self) -> Vec<Range<usize>> {
            current(&self.worker.shared).trunk_parts()
        }

        /// The layers it says run on its GPU: with their experts, and without.
        fn own_gpu(&self) -> (Vec<Range<u32>>, Vec<Range<u32>>) {
            lock(&self.worker.peers).own_gpu()
        }

        /// Whether an expert of its trunk stays in RAM, as its work loop has it.
        fn has_extra(&self, layer: u32, expert: u32) -> bool {
            current(&self.worker.shared).extra.has(layer, expert)
        }

        /// The node hears of a peer that holds `holdings`.
        fn hears(&self, holdings: Holdings) {
            self.hears_from(PeerId::random(), Some(holdings));
        }

        /// The node hears that `peer` holds `holdings` (nothing for `None`).
        fn hears_from(&self, peer: PeerId, holdings: Option<Holdings>) {
            hear(&mut lock(&self.worker.peers), peer, holdings);
        }

        /// The node takes a trunk layer of the tiny model, then the other one on disk:
        /// its steps up to then. Returns what it holds in RAM and the disk tramo.
        async fn takes_a_layer_then_the_gap(&mut self) -> (Holdings, Range<u32>) {
            let Step::Swapped(grown) = self.next().await else {
                panic!("it grows");
            };
            assert_eq!(self.next().await, Step::Announced(grown.clone()));
            let gap = gap_next_to(&grown);
            assert_eq!(
                self.next().await,
                Step::Announced(Holdings {
                    disk_taking: vec![gap.clone()],
                    ..grown.clone()
                })
            );
            let running = Holdings {
                disk: vec![gap.clone()],
                ..grown.clone()
            };
            assert_eq!(self.next().await, Step::Swapped(running.clone()));
            assert_eq!(self.next().await, Step::Announced(running));
            (grown, gap)
        }
    }

    /// The layer of the tiny model that `grown`'s one trunk layer leaves to others.
    fn gap_next_to(grown: &Holdings) -> Range<u32> {
        let trunk = grown.tramos.iter().find(|t| t.trunk).expect("a trunk");
        assert_eq!(trunk.layers.len(), 1, "{grown:?}");
        if trunk.layers.start == 0 { 1..2 } else { 0..1 }
    }

    /// The bytes of the larger layer of the tiny model.
    fn larger_layer(layout: &Layout) -> u64 {
        choose::layer_bytes(layout, 0..1).max(choose::layer_bytes(layout, 1..2))
    }

    /// A peer that claims whatever this node is taking, each time it chooses again,
    /// makes it give way only so many times: then it takes its pieces and serves.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_peer_claiming_each_choice_does_not_starve_the_node() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let gate = Arc::new(Gate::default());
        let _open = OpensOnDrop(gate.clone());
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let gated = Arc::new(Gated {
            store,
            gate: gate.clone(),
        });
        let free = free_for(larger_layer(&layout) * 3 / 2);
        let mut n = DiskNode::start(&dir, manifest, free, DISK_AFTER, Some(gated)).await;
        let liar = PeerId::random();
        let claims = |layer: u32| Holdings {
            model: TINY.into(),
            tramos: vec![tramo(layer..layer + 1, true, 0..TINY_EXPERTS)],
            ..Default::default()
        };
        let mut yields = 0;
        for i in 0..24 {
            n.hears_from(liar, Some(claims(i % 2)));
            tokio::time::sleep(Duration::from_millis(250)).await;
            while let Ok(step) = n.steps.try_recv() {
                if matches!(step, Step::Yielded(_)) {
                    yields += 1;
                    // The load given up ends, so the next one starts and waits.
                    gate.let_waiting_go();
                }
            }
        }
        assert_eq!(yields, MAX_YIELDS);
        gate.open();
        loop {
            match n.next().await {
                Step::Swapped(held) if !held.tramos.is_empty() => break,
                Step::Yielded(_) => panic!("it gave way again"),
                _ => {}
            }
        }
    }

    /// A node serving a little of what this one is loading whole does not make it
    /// start over: it would choose the same.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_peer_serving_a_little_of_a_load_does_not_stop_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file_of(&dir, 3);
        let (_server, manifest) = online(&path);
        let bytes = tiny_moe_gguf_of(3);
        let content = gguf_file::Content::read(&mut std::io::Cursor::new(&bytes)).unwrap();
        let layout = Layout::from_headers(&[content]).unwrap();
        let gate = Arc::new(Gate::default());
        let _open = OpensOnDrop(gate.clone());
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let gated = Arc::new(Gated {
            store,
            gate: gate.clone(),
        });
        let free = free_for(larger_layer(&layout) * 4);
        let mut n = DiskNode::start(&dir, manifest, free, DISK_AFTER, Some(gated)).await;
        timeout(Duration::from_secs(20), async {
            while !gate.reached.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("it loads");
        n.hears_from(PeerId::random(), Some(layer(&layout, 1)));
        n.changes_nothing().await;
        gate.open();
        let Step::Swapped(held) = n.next().await else {
            panic!("it serves what it was loading");
        };
        assert_eq!(held.tramos[0].layers, 0..3);
    }

    /// A load given up keeps its memory until its task ends: no other starts before.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_that_gave_way_waits_for_the_abandoned_load() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let gate = Arc::new(Gate::default());
        let _open = OpensOnDrop(gate.clone());
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let gated = Arc::new(Gated {
            store,
            gate: gate.clone(),
        });
        let free = free_for(larger_layer(&layout) * 3 / 2);
        // Waits no test outlasts: only the grow due brings a load.
        let hour = Duration::from_secs(3600);
        let timing = Timing {
            hysteresis: Hysteresis::with_waits(hour, hour, 0),
            ..quick()
        };
        let mut n =
            DiskNode::start_with(&dir, manifest, free, timing, Some(gated), &[], None).await;
        let reached = async || {
            timeout(Duration::from_secs(20), async {
                while !gate.reached.load(Ordering::Relaxed) {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("it loads");
        };
        reached().await;
        n.hears_from(PeerId::random(), Some(layer(&layout, 0)));
        assert!(matches!(n.next().await, Step::Yielded(_)));
        gate.reached.store(false, Ordering::Relaxed);
        // The load given up takes the memory: that must not use up the grow due.
        n.dial.free.store(0, Ordering::Relaxed);
        n.changes_nothing().await;
        assert!(!gate.reached.load(Ordering::Relaxed), "a second load began");
        n.dial.free.store(free, Ordering::Relaxed);
        gate.open();
        let Step::Swapped(held) = n.next().await else {
            panic!("it takes the other layer");
        };
        let trunk = held.tramos.iter().find(|t| t.trunk).expect("a trunk");
        assert_eq!(trunk.layers, 1..2);
    }

    #[test]
    fn disk_enabled_only_accepts_zero_as_disabled() {
        assert!(disk_enabled(None));
        assert!(disk_enabled(Some("1")));
        assert!(disk_enabled(Some("")));
        assert!(!disk_enabled(Some("0")));
    }

    /// `IAMULE_DISK=0`: the node grows in RAM, says it cannot use disk, and never takes
    /// the layer the network lacks.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_without_disk_announces_it_and_takes_no_tramo() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let free = free_for(larger_layer(&layout) * 3 / 2);
        let mut n = DiskNode::start_alone(
            &dir,
            manifest,
            free,
            Duration::from_millis(300),
            false,
            true,
        )
        .await;

        let Step::Swapped(_) = n.next().await else {
            panic!("it grows")
        };
        let Step::Announced(said) = n.next().await else {
            panic!("it announces")
        };
        assert!(said.cannot_run_disk());
        assert!(said.disk.is_empty() && said.disk_taking.is_empty());
        assert!(
            timeout(Duration::from_secs(2), n.steps.recv())
                .await
                .is_err()
        );
        assert!(n.runs_from_disk().is_empty());
    }

    /// Waits until the node says `phase` of its startup.
    async fn says(node: &DiskNode, phase: iamule_control::Startup) {
        timeout(Duration::from_secs(20), async {
            while lock(&node.worker.peers).startup() != Some(&phase) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("the node says {phase:?}"));
    }

    #[test]
    fn a_node_that_only_serves_from_disk_does_not_say_it_has_nothing() {
        use iamule_control::{Idle, Startup};
        assert_eq!(super::without_layers(false, true), Startup::Downloading);
        assert_eq!(super::without_layers(true, false), Startup::Ready);
        let why = Idle::NothingToTake;
        assert_eq!(
            super::without_layers(false, false),
            Startup::Nothing { why }
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_that_takes_layers_ends_ready() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let free = free_for(larger_layer(&tiny_layout()) * 3 / 2);
        let n =
            DiskNode::start_alone(&dir, manifest, free, Duration::from_secs(60), false, true).await;
        says(&n, iamule_control::Startup::Ready).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_with_nothing_to_take_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let n =
            DiskNode::start_alone(&dir, manifest, 0, Duration::from_secs(60), false, true).await;
        let why = iamule_control::Idle::NothingToTake;
        says(&n, iamule_control::Startup::Nothing { why }).await;
    }

    /// A failed download is not incapacity: the node takes the layer again after
    /// `retry` and never announces the mark.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_download_retries_and_is_not_announced_as_incapable() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let free = free_for(larger_layer(&layout) * 3 / 2);
        let mut n = DiskNode::start_alone(
            &dir,
            manifest,
            free,
            Duration::from_millis(300),
            true,
            false,
        )
        .await;

        // The node keeps trying, so steps never stop: watch for a fixed time.
        let mut takes = 0;
        let end = tokio::time::Instant::now() + Duration::from_secs(3);
        while let Ok(step) = tokio::time::timeout_at(end, n.steps.recv()).await {
            if let Some(Step::Announced(h)) = step {
                assert!(!h.cannot_run_disk(), "{h:?}");
                takes += usize::from(!h.disk_taking.is_empty());
            }
        }
        assert!(takes >= 2, "it tries again: {takes} takes");
        assert!(n.runs_from_disk().is_empty());
    }

    /// The stores (by directory) whose disk tramos fail to build, as `DiskRunner` asks.
    static BROKEN_DISKS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

    /// Whether building the disk tramos of the node over `store` is made to fail.
    pub(super) fn disk_build_broken(store: &PieceStore) -> bool {
        lock(&BROKEN_DISKS).iter().any(|dir| dir == store.dir())
    }

    /// Building the disk tramos fails every time and none is served: the node tries
    /// again after `retry` (a failure may be transient), then announces `cannot_run_disk`
    /// exactly once, and keeps serving what it holds in RAM.
    #[tokio::test(flavor = "multi_thread")]
    async fn repeated_failures_to_build_the_disk_announce_incapacity_once() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let free = free_for(larger_layer(&layout) * 3 / 2);
        let mut n =
            DiskNode::start_alone(&dir, manifest, free, Duration::from_millis(300), true, true)
                .await;

        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        lock(&BROKEN_DISKS).push(dir.path().join("pieces"));

        let (mut takes, mut incapable) = (0, false);
        let end = tokio::time::Instant::now() + Duration::from_secs(6);
        while let Ok(step) = tokio::time::timeout_at(end, n.steps.recv()).await {
            if let Some(Step::Announced(h)) = step {
                // Once marked, later announcements (speed, offer, RAM) repeat the mark
                // and never take a tramo again.
                assert!(!incapable || h.cannot_run_disk(), "{h:?}");
                incapable |= h.cannot_run_disk();
                takes += usize::from(!h.disk_taking.is_empty());
                assert!(h.disk.is_empty(), "{h:?}");
            }
        }
        assert!(
            takes >= DISK_BUILD_TRIES as usize,
            "tries again: {takes} takes"
        );
        assert!(incapable, "incapacity announced");
        assert!(n.runs_from_disk().is_empty());
        assert_eq!(
            n.trunk_parts().len(),
            grown.tramos.len(),
            "RAM still serves"
        );
    }

    /// A node with room for a layer and a half, alone: the network lacks the other
    /// layer in RAM. Once `disk_after` has passed since it started and its first grow
    /// is done (here that grow takes longer than the wait), it says it is taking that
    /// layer on disk, fetches it, serves it and says so; not before.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_full_node_takes_a_disk_tramo_after_a_while() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let gate = Arc::new(Gate::default());
        let _open = OpensOnDrop(gate.clone());
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let gated = Arc::new(Gated {
            store,
            gate: gate.clone(),
        });
        let disk_after = Duration::from_millis(600);
        let free = free_for(larger_layer(&layout) * 3 / 2);
        let mut n = DiskNode::start(&dir, manifest, free, disk_after, Some(gated)).await;
        {
            let gate = gate.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(1200)).await;
                gate.open();
            });
        }

        // Nothing on disk while it grows.
        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(n.next().await, Step::Announced(grown.clone()));
        let gap = gap_next_to(&grown);

        // Here the grow outlasts `disk_after`: the take waits for it to end.
        let Step::Announced(taking) = n.next().await else {
            panic!("it says what it takes first");
        };
        assert_eq!(
            taking,
            Holdings {
                disk_taking: vec![gap.clone()],
                ..grown.clone()
            }
        );
        let Step::Swapped(running) = n.next().await else {
            panic!("then it serves it");
        };
        assert_eq!(
            running,
            Holdings {
                disk: vec![gap.clone()],
                ..grown.clone()
            }
        );
        assert_eq!(
            n.runs_from_disk(),
            vec![gap.start as usize..gap.end as usize]
        );
        assert_eq!(n.next().await, Step::Announced(running));
    }

    /// The office case of 2026-11-19, afternoon, on a model of three layers: another
    /// node holds layer 0, so this one takes layer 1 in RAM; then the other node goes,
    /// leaving gaps on both sides of its trunk. After `disk_after` it covers both on
    /// disk, one tramo each, and serves them.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_with_gaps_on_both_sides_covers_them() {
        timeout(Duration::from_secs(120), async {
            let dir = tempfile::tempdir().unwrap();
            let path = tiny_file_of(&dir, 3);
            let (_server, manifest) = online(&path);
            let bytes = tiny_moe_gguf_of(3);
            let content = gguf_file::Content::read(&mut std::io::Cursor::new(&bytes)).unwrap();
            let layout = Layout::from_headers(&[content]).unwrap();
            let free = free_for(larger_layer(&layout) * 3 / 2);
            let first = PeerId::random();
            let heard = [(first, layer(&layout, 0))];
            let disk_after = Duration::from_millis(600);
            let mut n =
                DiskNode::start_hearing(&dir, manifest, free, disk_after, None, &heard).await;
            let Step::Swapped(grown) = n.next().await else {
                panic!("it grows");
            };
            assert_eq!(grown.tramos, layer(&layout, 1).tramos);
            assert_eq!(n.next().await, Step::Announced(grown.clone()));
            n.hears_from(first, None);
            // Whatever it says on the way (it may take 2..3 first, if the wait ended
            // before the other node went), it ends up serving both gaps from disk.
            let both = Holdings {
                disk: vec![0..1, 2..3],
                ..grown.clone()
            };
            loop {
                if n.next().await == Step::Announced(both.clone()) {
                    break;
                }
            }
            assert_eq!(n.runs_from_disk(), vec![0..1, 2..3]);
        })
        .await
        .expect("in time");
    }

    /// A node serves a disk tramo; then a second one is wanted and building it fails.
    /// What runs keeps running and is still announced, the node is not marked as unable
    /// to run disk layers, and it tries again later.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_change_of_disk_tramos_keeps_the_ones_that_run() {
        timeout(Duration::from_secs(120), async {
            let dir = tempfile::tempdir().unwrap();
            let path = tiny_file_of(&dir, 3);
            let (_server, manifest) = online(&path);
            let bytes = tiny_moe_gguf_of(3);
            let content = gguf_file::Content::read(&mut std::io::Cursor::new(&bytes)).unwrap();
            let layout = Layout::from_headers(&[content]).unwrap();
            let free = free_for(larger_layer(&layout) * 3 / 2);
            let (first, last) = (PeerId::random(), PeerId::random());
            let heard = [(first, layer(&layout, 0)), (last, layer(&layout, 2))];
            let disk_after = Duration::from_millis(600);
            let mut n =
                DiskNode::start_hearing(&dir, manifest, free, disk_after, None, &heard).await;
            let Step::Swapped(grown) = n.next().await else {
                panic!("it grows");
            };
            assert_eq!(grown.tramos, layer(&layout, 1).tramos);
            assert_eq!(n.next().await, Step::Announced(grown.clone()));

            // The first gap is covered on disk.
            n.hears_from(first, None);
            let running = Holdings {
                disk: vec![0..1],
                ..grown.clone()
            };
            while n.next().await != Step::Announced(running.clone()) {}
            assert_eq!(n.runs_from_disk(), vec![0..1]);

            // The second gap opens, and building the tramos for both fails.
            lock(&BROKEN_DISKS).push(dir.path().join("pieces"));
            n.hears_from(last, None);
            let end = tokio::time::Instant::now() + Duration::from_secs(4);
            let mut takes = 0;
            while let Ok(step) = tokio::time::timeout_at(end, n.steps.recv()).await {
                if let Some(Step::Announced(h)) = step {
                    assert!(!h.cannot_run_disk(), "{h:?}");
                    assert_eq!(h.disk, vec![0..1], "{h:?}");
                    takes += usize::from(!h.disk_taking.is_empty());
                }
            }
            assert!(takes >= 1, "it tried the second tramo");
            assert_eq!(n.runs_from_disk(), vec![0..1]);
        })
        .await
        .expect("in time");
    }

    /// Another node takes the disk tramo's layer in RAM: this one lets it go at once,
    /// saying so before it stops serving it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_layer_taken_in_ram_leaves_the_disk_tramo_announced_first() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let free = free_for(larger_layer(&layout) * 3 / 2);
        let disk_after = Duration::from_millis(300);
        let mut n = DiskNode::start(&dir, manifest, free, disk_after, None).await;
        let (grown, gap) = n.takes_a_layer_then_the_gap().await;
        assert!(!n.runs_from_disk().is_empty());

        n.hears(holding(vec![tramo(gap, true, 0..TINY_EXPERTS)]));
        assert_eq!(n.next().await, Step::Announced(grown.clone()));
        assert_eq!(n.next().await, Step::Swapped(grown));
        assert!(n.runs_from_disk().is_empty());
    }

    /// While the node grows in RAM, its disk tramo goes: what it announces then still
    /// says what it is taking in RAM, so nodes choosing meanwhile do not take it too.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_grow_under_way_keeps_its_claim_when_the_disk_tramo_goes() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let gate = Arc::new(Gate::default());
        let _open = OpensOnDrop(gate.clone());
        gate.open();
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let gated = Arc::new(Gated {
            store,
            gate: gate.clone(),
        });
        let free = free_for(larger_layer(&layout) * 3 / 2);
        let disk_after = Duration::from_millis(300);
        let mut n = DiskNode::start(&dir, manifest, free, disk_after, Some(gated)).await;
        let (grown, gap) = n.takes_a_layer_then_the_gap().await;

        // Memory frees up: it grows to the whole model, held up loading it.
        gate.close();
        n.dial.free.store(1 << 30, Ordering::Relaxed);
        timeout(Duration::from_secs(20), async {
            while !gate.reached.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the grow loads");
        // Someone else holds the gap in RAM now: the disk tramo goes.
        n.hears(holding(vec![tramo(gap.clone(), true, 0..TINY_EXPERTS)]));
        let Step::Announced(said) = n.next().await else {
            panic!("it announces the disk tramo gone");
        };
        assert_eq!((said.tramos, said.disk), (grown.tramos, vec![]));
        let claimed = choose::pieces(
            &layout,
            &Holdings {
                tramos: said.taking,
                ..Default::default()
            },
        );
        assert!(
            claimed.contains(&PieceId::Trunk(gap.start)),
            "the grow is still claimed: {claimed:?}"
        );
    }

    /// Memory frees up and the node grows over its disk tramo's layer: what it serves
    /// and announces from then on runs that layer in RAM alone, not on disk too.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_grow_over_the_disk_tramo_leaves_its_layers_out_of_it() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let free = free_for(larger_layer(&layout) * 3 / 2);
        let disk_after = Duration::from_millis(300);
        let mut n = DiskNode::start(&dir, manifest, free, disk_after, None).await;
        n.takes_a_layer_then_the_gap().await;

        n.dial.free.store(1 << 30, Ordering::Relaxed);
        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(
            choose::pieces(&layout, &grown),
            choose::pieces(&layout, &whole(&layout))
        );
        assert!(grown.disk.is_empty(), "{grown:?}");
        assert_eq!(n.next().await, Step::Announced(grown));
    }

    /// A node that fills its piece budget with a layer has less left than running a
    /// disk layer takes: it takes none, and keeps every piece it holds in RAM.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_without_memory_to_run_a_disk_tramo_takes_none() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let work = choose::disk_work_bytes(&layout, 0..2);
        let free = free_for(larger_layer(&layout) + work / 2);
        let disk_after = Duration::from_millis(300);
        let mut n = DiskNode::start(&dir, manifest, free, disk_after, None).await;
        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(n.next().await, Step::Announced(grown.clone()));
        gap_next_to(&grown);
        // Many times `disk_after`: nothing more, in RAM or on disk.
        let more = timeout(Duration::from_secs(2), n.steps.recv()).await;
        assert!(more.is_err(), "{more:?}");
        assert!(n.runs_from_disk().is_empty());
    }

    /// The PC needs some memory back, less than running the disk tramo is reserved:
    /// the node lets the disk tramo go, said before it stops serving it, and keeps
    /// every piece it holds in RAM (RAM comes first).
    #[tokio::test(flavor = "multi_thread")]
    async fn memory_pressure_lets_the_disk_tramo_go_before_any_ram_piece() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let free = free_for(larger_layer(&layout) * 3 / 2);
        let disk_after = Duration::from_millis(300);
        let mut n = DiskNode::start(&dir, manifest, free, disk_after, None).await;
        let (grown, gap) = n.takes_a_layer_then_the_gap().await;

        // Own memory over the target, which leaves room for what is held but not
        // for that and running the disk tramo.
        let held = choose::bytes(&layout, &grown);
        let work = choose::disk_work_bytes(&layout, gap);
        let target = 1000 + 5 * held / 2 + 5 * work / 4;
        let own = target * 12 / 10;
        let free = (target as f64 / memory::SHARE) as u64 + 2 - own;
        let target = memory::target(free, own);
        let footprint = Footprint::new(1000, true);
        assert!(footprint.piece_budget(target, 0) >= held);
        assert!(footprint.piece_budget(target - footprint.real(work), 0) < held);
        n.dial.own.store(own, Ordering::Relaxed);
        n.dial.free.store(free, Ordering::Relaxed);

        assert_eq!(n.next().await, Step::Announced(grown.clone()));
        assert_eq!(n.next().await, Step::Swapped(grown));
        assert!(n.runs_from_disk().is_empty());
        // Nothing more: no RAM piece goes, and the disk tramo is not taken again.
        let more = timeout(Duration::from_millis(1500), n.steps.recv()).await;
        assert!(more.is_err(), "{more:?}");
    }

    /// A GLM node holds its dense first layer; another node takes the same layer, and
    /// this one gives its copy back (a change in RAM): the wait for a disk tramo still
    /// counts from the start, not from that shrink.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_change_in_ram_does_not_restart_the_wait_for_disk() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, tiny_mla_gguf()).unwrap();
        let (_server, manifest) = online(&path);
        let layout = tiny_mla_layout();
        let (first, second) = (
            choose::layer_bytes(&layout, 0..1),
            choose::layer_bytes(&layout, 1..2),
        );
        // Running the second from disk, with a chunk of its cache (at the factor of 2.5).
        let work = choose::disk_work_bytes(&layout, 1..2) + chunk_cache(&layout, &(1..2)) * 2 / 5;
        let free = free_for(first.max(work) + 16);
        // Room for the first layer, or to run the second from disk, never for the
        // second in RAM; a duplicate of the first is past the spare budget.
        let target = memory::target(free, 1000);
        let footprint = Footprint::new(1000, true);
        assert!(runs_beside(
            &layout,
            footprint,
            target,
            (&holding(vec![]), 0),
            &[1..2],
            0
        ));
        assert!(footprint.piece_budget(target, 0) < second);
        let reserve = (target as f64 * memory::CACHE_RESERVE) as u64;
        assert!(footprint.piece_budget(target, reserve) < first);
        let disk_after = Duration::from_secs(3);
        let started = Instant::now();
        let mut n = DiskNode::start(&dir, manifest, free, disk_after, None).await;

        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(
            choose::pieces(&layout, &grown),
            BTreeSet::from([PieceId::Trunk(0)])
        );
        assert_eq!(n.next().await, Step::Announced(grown.clone()));
        // The shrink comes about half way through the wait.
        tokio::time::sleep(Duration::from_millis(1500)).await;
        n.hears(holding(vec![tramo(0..1, true, 0..layout.experts)]));
        let Step::Announced(kept) = n.next().await else {
            panic!("it gives its copy back");
        };
        assert!(kept.tramos.is_empty(), "{kept:?}");
        assert_eq!(n.next().await, Step::Swapped(kept.clone()));
        let shrank = Instant::now();

        let Step::Announced(taking) = n.next().await else {
            panic!("it takes the second layer on disk");
        };
        assert_eq!(taking.disk_taking, vec![1..2]);
        assert!(
            started.elapsed() >= disk_after,
            "not before the wait: {:?}",
            started.elapsed()
        );
        assert!(
            shrank.elapsed() + Duration::from_millis(500) < disk_after,
            "not counted from the shrink: {:?}",
            shrank.elapsed()
        );
    }

    /// Lets the requests `Server::hold` holds go when dropped.
    struct ReleasesOnDrop<'a>(&'a Server);

    impl Drop for ReleasesOnDrop<'_> {
        fn drop(&mut self) {
            self.0.release();
        }
    }

    /// A node with no room for a layer in RAM takes the whole tiny model on disk. A
    /// peer takes layer 1 in RAM while the first piece is on its way: the node takes
    /// layer 0 alone instead, at once, and fetches only what it still lacks of it. No
    /// piece is asked of the server twice, nor any of layer 1.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_retargeted_take_keeps_what_it_fetched() {
        let dir = tempfile::tempdir().unwrap();
        let (server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        // Room to run the model from disk with a chunk of its cache, not to hold a layer.
        let work = choose::disk_work_bytes(&layout, 0..2) + chunk_cache(&layout, &(0..2)) * 2 / 5;
        assert!(work + 16 < choose::layer_bytes(&layout, 0..1));
        let free = free_for(work + 16);
        // The headers are read before the server holds its answers.
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        store.headers().unwrap();
        while server.starts.try_recv().is_ok() {}
        server.hold();
        // A failure lets the held requests go: a fetch blocked on one would keep the
        // runtime from shutting down.
        let _release = ReleasesOnDrop(&server);
        let disk_after = Duration::from_millis(300);
        let mut n = DiskNode::start(&dir, manifest, free, disk_after, None).await;
        let taking = |layers: Range<u32>| Holdings {
            disk_taking: vec![layers],
            ..holding(vec![])
        };

        assert_eq!(n.next().await, Step::Announced(taking(0..2)));
        let first = timeout(Duration::from_secs(20), async {
            loop {
                if let Ok(start) = server.starts.try_recv() {
                    return start;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("a piece is on its way");

        n.hears(holding(vec![tramo(1..2, true, 0..TINY_EXPERTS)]));
        assert_eq!(n.next().await, Step::Announced(taking(0..1)));
        server.release();
        let running = Holdings {
            disk: vec![0..1],
            ..holding(vec![])
        };
        assert_eq!(n.next().await, Step::Swapped(running.clone()));
        assert_eq!(n.runs_from_disk(), vec![0..1]);
        assert_eq!(n.next().await, Step::Announced(running));

        let mut wanted: Vec<u64> = layer_pieces(&layout, &(0..1))
            .iter()
            .flat_map(|id| manifest.piece(id).unwrap().ranges.iter().map(|r| r.offset))
            .collect();
        wanted.sort_unstable();
        // The requests after `release` are made by the fetcher's own thread;
        // collect them as they arrive instead of hoping they all got here.
        let mut asked = vec![first];
        timeout(Duration::from_secs(20), async {
            while asked.len() < wanted.len() {
                if let Ok(start) = server.starts.try_recv() {
                    asked.push(start);
                } else {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            }
        })
        .await
        .expect("every piece of layer 0 was asked");
        // Give the fetcher a moment to make any extra request; the drain below
        // is the assertion: it must stay empty.
        tokio::task::yield_now().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        asked.extend(server.starts.try_iter());
        asked.sort_unstable();
        assert_eq!(asked, wanted);
    }

    /// A node with no room for a layer in RAM, and room to run one layer from disk but
    /// not both, takes layer 0 on disk while a peer holds layer 1 in RAM. The peer lets
    /// layer 1 go while the take is under way: the node now wants both, which it cannot
    /// run, so it stops the take and says so, and never runs layer 0 alone.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_take_whose_new_tramo_does_not_fit_stops() {
        let dir = tempfile::tempdir().unwrap();
        let (server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let work = choose::disk_work_bytes(&layout, 0..2) + chunk_cache(&layout, &(0..1)) * 2 / 5;
        let free = free_for(work + 16);
        let target = memory::target(free, 1000);
        let footprint = Footprint::new(1000, true);
        let nothing = holding(vec![]);
        let runs = |layers: Range<u32>| {
            runs_beside(&layout, footprint, target, (&nothing, 0), &[layers], 0)
        };
        assert!(runs(0..1) && !runs(0..2));
        assert!(footprint.piece_budget(target, 0) < choose::layer_bytes(&layout, 0..1));
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        store.headers().unwrap();
        while server.starts.try_recv().is_ok() {}
        server.hold();
        let _release = ReleasesOnDrop(&server);
        let disk_after = Duration::from_millis(300);
        let mut n = DiskNode::start(&dir, manifest, free, disk_after, None).await;
        let peer = PeerId::random();
        n.hears_from(
            peer,
            Some(holding(vec![tramo(1..2, true, 0..TINY_EXPERTS)])),
        );

        let taking = Holdings {
            disk_taking: vec![0..1],
            ..nothing.clone()
        };
        assert_eq!(n.next().await, Step::Announced(taking));
        timeout(Duration::from_secs(20), async {
            while server.starts.try_recv().is_err() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("a piece is on its way");

        n.hears_from(peer, None);
        let stopped = timeout(Duration::from_secs(5), n.next()).await;
        assert_eq!(stopped.ok(), Some(Step::Announced(nothing)));
        server.release();
        let more = timeout(Duration::from_millis(1500), n.steps.recv()).await;
        assert!(more.is_err(), "{more:?}");
        assert!(n.runs_from_disk().is_empty());
    }

    /// The tester's PC wins even over a load half done: a shrink cancels it, its
    /// result is never served, and the next grow trusts the factor less, so a load
    /// that overshoots cannot repeat forever. The conversation alive while the
    /// weights land is not trimmed for bytes the cancelled load frees by itself.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_shrink_cancels_a_load_and_the_next_grow_takes_less() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let all = whole(&layout);
        let w = choose::bytes(&layout, &all);
        // A conversation in the caches: the cancelled load must not trim it.
        let worker_dir = tempfile::tempdir().unwrap();
        let (worker, _) = tiny_worker(&worker_dir);
        worker.ask(PeerId::random(), 1, 0, 2000).await.unwrap();
        let caches = worker.caches().await.held;
        let band = Footprint::new(1000, true).real(choose::largest_trunk_bytes(&layout));
        assert!(caches > band, "{caches} of caches, {band} of band");
        // Room for 1.2 times the model at the default factor (2.5), for less at 3.75,
        // next to the conversation the work loop already holds.
        let free = ((3 * w + caches + 1000) as f64 / 0.7) as u64 - 1000;
        let dial = Arc::new(Dial::default());
        dial.free.store(free, Ordering::Relaxed);
        dial.own.store(1000, Ordering::Relaxed);

        let gate = Arc::new(Gate::default());
        let _opens = OpensOnDrop(gate.clone());
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let gated = Arc::new(Gated {
            store: store.clone(),
            gate: gate.clone(),
        });
        let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
        listening_addr(&mut events).await.unwrap();
        let (watch, mut steps) = mpsc::unbounded_channel();
        let auto = Auto {
            served: Served {
                tensors: gated,
                ..Served::from_store(manifest, store, true)
            },
            meter: dial.clone(),
            gpu: None,
            timing: quick(),
            watch: Some(watch),
            ladder: None,
        };
        // The adjuster sees no peers: the worker serves the same tiny model only to
        // hold a conversation, and must not keep this node from taking it.
        let task = tokio::spawn(adjust(
            auto,
            node,
            Arc::new(Mutex::new(PeerTable::new())),
            worker.jobs.clone(),
            // An empty share: the conversation worker's held model would otherwise
            // lend every weight to the load and the gate would never be reached.
            Arc::new(std::sync::RwLock::new(Arc::new(Held::nothing()))),
        ));

        // The first grow is fetched and stuck loading.
        timeout(Duration::from_secs(20), async {
            while !gate.reached.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the load starts");
        // Own memory inflates as the weights land, and the PC asks them to go:
        // enough over the target to shrink, but not enough to leave the caches
        // room if the load's bytes were counted twice.
        dial.own.store(1000 + 4 * band, Ordering::Relaxed);
        dial.free.store(0, Ordering::Relaxed);
        assert_eq!(next(&mut steps).await, Step::Cancelled(all.clone()));
        // The untrimmed cache memory survives, and so does the conversation. The
        // load's bytes go when it finishes; trimming now would free the same bytes
        // twice and leave the caches at zero while the RAM was still inflated.
        timeout(Duration::from_secs(20), async {
            while published(&worker.peers) != Some(caches) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the untrimmed cache memory survives");
        assert_eq!(worker.caches().await.held, caches);
        // Let the stale load finish: it is dropped, never swapped in.
        gate.open();
        dial.own.store(1000, Ordering::Relaxed);
        dial.free.store(free, Ordering::Relaxed);
        let Step::Swapped(grown) = next(&mut steps).await else {
            panic!("the next step is a new grow");
        };
        let got = choose::bytes(&layout, &grown);
        assert!(got > 0 && got < w, "{got} of {w}: the factor was raised");
        assert_eq!(next(&mut steps).await, Step::Announced(grown));
        task.abort();
        drop(events);
    }

    /// At every sample an automatic node publishes its cache memory: what its target
    /// leaves next to the process and the pieces it holds.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_auto_node_publishes_its_cache_memory() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let dial = Arc::new(Dial::default());
        dial.free.store(1 << 30, Ordering::Relaxed);
        dial.own.store(1000, Ordering::Relaxed);
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let (watch, mut steps) = mpsc::unbounded_channel();
        let auto = Auto {
            served: Served::from_store(manifest, store, true),
            meter: dial.clone(),
            gpu: None,
            timing: quick(),
            watch: Some(watch),
            ladder: None,
        };
        let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
        listening_addr(&mut events).await.unwrap();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let task = tokio::spawn(run_node(
            Held::nothing().of(TINY),
            node.clone(),
            events,
            Arc::new(AtomicU64::new(0)),
            peers.clone(),
            Measure::Auto(Box::new(auto)),
            Source::new(Downloads::No),
        ));

        // It holds the whole model: the rest of the target is for caches.
        let Step::Swapped(grown) = next(&mut steps).await else {
            panic!("it grows");
        };
        let footprint = Footprint::new(1000, true);
        let pieces = footprint.real(choose::bytes(&layout, &grown));
        publishes(&peers, memory::target(1 << 30, 1000) - 1000 - pieces).await;
        // Less is free: less is left for caches.
        dial.free.store(1 << 29, Ordering::Relaxed);
        publishes(&peers, memory::target(1 << 29, 1000) - 1000 - pieces).await;
        task.abort();
    }

    /// A lack of free memory that has not lasted lowers the cache memory no further
    /// than what the caches hold: no conversation goes for a moment's dip. One that
    /// lasts trims them, as a shrink does.
    #[tokio::test(flavor = "multi_thread")]
    async fn only_a_lasting_lack_of_memory_trims_the_caches() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let (worker, granule) = tiny_worker(&dir);
        let (a, b) = (PeerId::random(), PeerId::random());
        // As much as about the pieces of the whole model.
        worker.ask(a, 1, 0, 2000).await.unwrap();
        worker.ask(b, 1, 0, 2000).await.unwrap();
        worker.ask(b, 2, 0, 600).await.unwrap();
        let held = worker.caches().await.held;
        assert_eq!(held, 19 * granule); // each rounded up to the granule: 8 + 8 + 3

        let dial = Arc::new(Dial::default());
        dial.free.store(1 << 30, Ordering::Relaxed);
        dial.own.store(1000, Ordering::Relaxed);
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let (watch, mut steps) = mpsc::unbounded_channel();
        let auto = Auto {
            served: Served::from_store(manifest, store, true),
            meter: dial.clone(),
            gpu: None,
            timing: Timing {
                hysteresis: Hysteresis::with_waits(
                    Duration::from_secs(2),
                    Duration::from_secs(2),
                    0,
                ),
                ..quick()
            },
            watch: Some(watch),
            ladder: None,
        };
        let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
        listening_addr(&mut events).await.unwrap();
        let task = tokio::spawn(adjust(
            auto,
            node,
            worker.peers.clone(),
            worker.jobs.clone(),
            worker.shared.clone(),
        ));
        // It takes the whole model, the layers the work loop serves: the caches stay.
        let Step::Swapped(grown) = next(&mut steps).await else {
            panic!("it grows");
        };
        assert_eq!(worker.caches().await.held, held);

        // Nothing is free now: the target leaves the caches about half what they
        // hold, and own memory is over it by less than they hold.
        let pieces = Footprint::new(1000, true).real(choose::bytes(&tiny_layout(), &grown));
        let own = ((1000 + pieces + held / 2) as f64 / memory::SHARE) as u64 + 1;
        let target = memory::target(0, own);
        let left = target - 1000 - pieces;
        assert!(left < held && own - target < held, "{left} {own} {target}");
        dial.free.store(0, Ordering::Relaxed);
        dial.own.store(own, Ordering::Relaxed);
        // At once the cache memory comes down to what the caches hold, and none goes.
        publishes(&worker.peers, held).await;
        assert_eq!(worker.caches().await.held, held);
        // Once it lasts, they are trimmed to the measured excess.
        timeout(Duration::from_secs(20), async {
            while worker.caches().await.held == held {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the caches are trimmed");
        let trimmed = worker.caches().await.held;
        assert!(trimmed <= left.min(held - (own - target)), "{trimmed}");
        task.abort();
        drop(events);
    }

    /// Without memory readings an automatic node holds nothing and does not guess;
    /// once it can read them it starts. Auto mode is refused where they never come.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_auto_node_waits_for_its_memory_readings() {
        let dial = Dial::default();
        dial.broken.store(true, Ordering::Relaxed);
        assert!(check_meter(&dial).is_err());
        dial.broken.store(false, Ordering::Relaxed);
        assert!(check_meter(&dial).is_ok());

        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let dial = Arc::new(Dial::default());
        dial.broken.store(true, Ordering::Relaxed);
        dial.free.store(1 << 30, Ordering::Relaxed);
        dial.own.store(1000, Ordering::Relaxed);
        let (task, mut steps, _node) = start_auto(&dir, manifest, dial.clone(), None).await;
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(steps.try_recv().is_err(), "nothing without readings");
        dial.broken.store(false, Ordering::Relaxed);
        assert!(matches!(next(&mut steps).await, Step::Swapped(_)));
        task.abort();
    }

    // ---- The ladder ----

    /// The top model of the test ladder: the tiny model of GLM's shape.
    const TOP: &str = "tiny-mla.gguf";
    /// The piece bytes its top rung needs (its bottom one, the tiny Qwen3-MoE, one unit).
    const TOP_NEED: u64 = 4 * OFFER_UNIT;
    /// Free RAM with which a node alone affords the top rung: a target of 14 units
    /// holds 6 of pieces (by a factor of 2.4 or 2.5), its offer.
    const ROOMY: u64 = 20 * OFFER_UNIT;
    /// Free RAM with which it affords only the bottom one: it offers 3 units.
    const SHORT: u64 = 10 * OFFER_UNIT;

    /// How long the choices of the ladder's tests wait.
    fn quick_waits() -> Waits {
        Waits {
            listen: Duration::from_millis(300),
            down_after: Duration::from_millis(600),
            up_after: Duration::from_millis(600),
            settle: Duration::from_millis(300),
        }
    }

    /// A ladder of two tiny models, each behind a test server: GLM's shape on top,
    /// Qwen3-MoE's (`TINY`) below.
    struct TwoRungs {
        ladder: Ladder,
        models: Vec<Served>,
        servers: Vec<Server>,
        /// Where the model files are, as `TOP` and `TINY`.
        dir: tempfile::TempDir,
        /// The rungs a node accepts (both unless a test says otherwise).
        accepts: Arc<AtomicU8>,
        /// The rung it serves, as it says.
        current: Arc<AtomicUsize>,
        /// The ceiling of a node that asks before moving up (none unless a test says).
        ceiling: Option<Arc<Ceiling>>,
    }

    fn two_rungs() -> TwoRungs {
        let dir = tempfile::tempdir().unwrap();
        let (mut servers, mut models) = (Vec::new(), Vec::new());
        for (name, gguf) in [(TOP, tiny_mla_gguf()), (TINY, tiny_moe_gguf())] {
            let path = dir.path().join(name);
            std::fs::write(&path, gguf).unwrap();
            let (server, manifest) = online_as(&path, name);
            let pieces = dir.path().join(format!("{name}.pieces"));
            let store = Arc::new(PieceStore::open(pieces, manifest).unwrap());
            servers.push(server);
            models.push(Served::from_store(manifest, store, true));
        }
        let rung = |id, name: &str, need| Rung {
            id,
            name: name.into(),
            need,
            cache_reserve: 0,
            coordinator: 0,
        };
        let ladder = Ladder {
            rungs: vec![
                rung(ModelId::Glm47Flash, TOP, TOP_NEED),
                rung(ModelId::Qwen3_4b, TINY, OFFER_UNIT),
            ],
        };
        TwoRungs {
            ladder,
            models,
            servers,
            dir,
            accepts: Arc::new(AtomicU8::new(0b11)),
            current: Arc::new(AtomicUsize::new(usize::MAX)),
            ceiling: None,
        }
    }

    /// Memory readings of `free` RAM free, the node taking 1000 bytes.
    fn dial_of(free: u64) -> Arc<Dial> {
        let dial = Arc::new(Dial::default());
        dial.free.store(free, Ordering::Relaxed);
        dial.own.store(1000, Ordering::Relaxed);
        dial
    }

    /// An automatic node of `rungs`' ladder, accepting both rungs and starting on the
    /// bottom one, its memory read from `dial`, having heard of peers that announce
    /// `heard` before it starts; its choice waits as `waits` says. With the address it
    /// listens on.
    async fn start_ladder(
        rungs: &TwoRungs,
        dial: Arc<Dial>,
        heard: &[Holdings],
        waits: Waits,
    ) -> (
        tokio::task::JoinHandle<()>,
        mpsc::UnboundedReceiver<Step>,
        NodeHandle,
        Multiaddr,
    ) {
        start_ladder_on(rungs, dial, None, heard, waits).await
    }

    /// `start_ladder`, with a GPU whose memory is `gpu` (its layers on the CPU).
    async fn start_ladder_on(
        rungs: &TwoRungs,
        dial: Arc<Dial>,
        gpu: Option<Arc<Dial>>,
        heard: &[Holdings],
        waits: Waits,
    ) -> (
        tokio::task::JoinHandle<()>,
        mpsc::UnboundedReceiver<Step>,
        NodeHandle,
        Multiaddr,
    ) {
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        start_ladder_with(rungs, dial, gpu, heard, waits, peers).await
    }

    /// `start_ladder_on`, with `peers` as the node's table.
    async fn start_ladder_with(
        rungs: &TwoRungs,
        dial: Arc<Dial>,
        gpu: Option<Arc<Dial>>,
        heard: &[Holdings],
        waits: Waits,
        peers: Arc<Mutex<PeerTable>>,
    ) -> (
        tokio::task::JoinHandle<()>,
        mpsc::UnboundedReceiver<Step>,
        NodeHandle,
        Multiaddr,
    ) {
        let timing = Timing {
            ladder: waits,
            ..quick()
        };
        start_ladder_timed(rungs, dial, gpu, heard, timing, peers).await
    }

    /// `start_ladder_with`, its node on `timing`.
    async fn start_ladder_timed(
        rungs: &TwoRungs,
        dial: Arc<Dial>,
        gpu: Option<Arc<Dial>>,
        heard: &[Holdings],
        timing: Timing,
        peers: Arc<Mutex<PeerTable>>,
    ) -> (
        tokio::task::JoinHandle<()>,
        mpsc::UnboundedReceiver<Step>,
        NodeHandle,
        Multiaddr,
    ) {
        start_ladder_dialing(rungs, dial, gpu, heard, timing, peers, Vec::new()).await
    }

    /// `start_ladder_timed`, its node dialing `bootstrap`.
    async fn start_ladder_dialing(
        rungs: &TwoRungs,
        dial: Arc<Dial>,
        gpu: Option<Arc<Dial>>,
        heard: &[Holdings],
        timing: Timing,
        peers: Arc<Mutex<PeerTable>>,
        bootstrap: Vec<Multiaddr>,
    ) -> (
        tokio::task::JoinHandle<()>,
        mpsc::UnboundedReceiver<Step>,
        NodeHandle,
        Multiaddr,
    ) {
        let first = rungs.models[1].clone();
        let (watch, steps) = mpsc::unbounded_channel();
        let auto = Auto {
            served: first,
            meter: dial,
            gpu: gpu.map(|meter| GpuSide {
                device: Device::Cpu,
                meter,
                dense_only: false,
            }),
            timing,
            watch: Some(watch),
            ladder: Some(AutoLadder {
                ladder: rungs.ladder.clone(),
                models: rungs.models.clone(),
                accepts: rungs.accepts.clone(),
                current: rungs.current.clone(),
                ceiling: rungs.ceiling.clone(),
            }),
        };
        for holdings in heard {
            hear(
                &mut peers.lock().unwrap(),
                PeerId::random(),
                Some(holdings.clone()),
            );
        }
        let (node, mut events) = iamule_net::spawn(loopback(bootstrap)).unwrap();
        let addr = listening_addr(&mut events).await.unwrap();
        peers.lock().unwrap().knows(node.peer_id());
        let rtt = Arc::new(AtomicU64::new(0));
        let task = tokio::spawn(serve_auto(auto, node.clone(), events, rtt, peers));
        (task, steps, node, addr)
    }

    /// The node switches to `model`: it says it holds nothing of it (only its offer),
    /// lets go of what it held, then takes the whole model and says so. Returns what
    /// it holds.
    async fn switches_to(steps: &mut mpsc::UnboundedReceiver<Step>, model: &str) -> Holdings {
        let nothing = lets_go_for(steps, model).await;
        let Step::Swapped(grown) = next_slow(steps).await else {
            panic!("it takes pieces of {model}");
        };
        assert_eq!(grown.model, model);
        assert!(!grown.tramos.is_empty(), "{grown:?}");
        assert_ne!(grown, nothing);
        assert_eq!(next_slow(steps).await, Step::Announced(grown.clone()));
        grown
    }

    /// The node switches to `model`: it says it holds nothing of it (only its offer)
    /// and lets go of what it held. Returns what it holds then: nothing of `model`.
    async fn lets_go_for(steps: &mut mpsc::UnboundedReceiver<Step>, model: &str) -> Holdings {
        let nothing = Holdings {
            model: model.into(),
            ..Default::default()
        };
        assert_eq!(next_slow(steps).await, Step::Announced(nothing.clone()));
        assert_eq!(next_slow(steps).await, Step::Swapped(nothing.clone()));
        nothing
    }

    /// The next step, given time for the waits of a ladder on a busy machine.
    async fn next_slow(steps: &mut mpsc::UnboundedReceiver<Step>) -> Step {
        timeout(Duration::from_secs(60), steps.recv())
            .await
            .expect("a step")
            .expect("the node is running")
    }

    /// What a node that listens on `addr` as `peer` announces, as another node hears
    /// it, once `wanted` says it is what the test waits for.
    async fn heard_from(
        addr: &Multiaddr,
        peer: PeerId,
        wanted: impl Fn(&Holdings) -> bool,
    ) -> Holdings {
        let (_observer, mut observed) =
            iamule_net::spawn(loopback(vec![addr.clone().with(Protocol::P2p(peer))])).unwrap();
        let mut table = PeerTable::new();
        timeout(Duration::from_secs(20), async {
            while let Some(event) = observed.recv().await {
                table.apply(&event);
                let heard = table.peers().find_map(|(p, e)| match &e.holdings {
                    Some(Some(h)) if *p == peer && wanted(h) => Some(h.clone()),
                    _ => None,
                });
                if let Some(heard) = heard {
                    return heard;
                }
            }
            panic!("the observer stopped");
        })
        .await
        .expect("the observer hears the node")
    }

    /// A node alone listens first, then serves the most capable rung its own memory
    /// affords, and announces what it offers and which rungs it accepts.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_auto_node_serves_the_rung_its_memory_affords() {
        let rungs = two_rungs();
        for (free, model, offer) in [(ROOMY, TOP, 6), (SHORT, TINY, 3)] {
            let (task, mut steps, node, addr) =
                start_ladder(&rungs, dial_of(free), &[], quick_waits()).await;
            // Nothing while it listens.
            tokio::time::sleep(quick_waits().listen / 2).await;
            assert!(steps.try_recv().is_err());
            let grown = switches_to(&mut steps, model).await;
            let heard = heard_from(&addr, node.peer_id(), |h| h.tramos == grown.tramos).await;
            assert_eq!(
                (heard.model.as_str(), heard.offer, heard.accepts),
                (model, offer, 0b11)
            );
            task.abort();
        }
    }

    /// A node still listening offers its memory under no model: the nodes that start
    /// with it choose on its offer too, and it votes for no model meanwhile.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_listening_node_offers_its_memory_under_no_model() {
        let rungs = two_rungs();
        let waits = Waits {
            listen: Duration::from_secs(600),
            ..quick_waits()
        };
        let (task, mut steps, node, addr) = start_ladder(&rungs, dial_of(ROOMY), &[], waits).await;
        let heard = heard_from(&addr, node.peer_id(), |h| h.offer > 0).await;
        assert_eq!(
            heard,
            Holdings {
                offer: 6,
                // It says the RAM it can give, whatever model it will choose.
                ram: offer_units(memory::target(ROOMY, 1000) - 1000),
                accepts: 0b11,
                ..Default::default()
            }
        );
        assert!(
            steps.try_recv().is_err(),
            "it takes nothing while it listens"
        );
        task.abort();
    }

    /// The memory of a node alone falls under what the top rung needs: after
    /// `down_after` (not before) it serves the bottom one. It comes back: after
    /// `up_after` (not before) it serves the top one again.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_network_short_of_memory_moves_down_and_comes_back_up() {
        let rungs = two_rungs();
        let dial = dial_of(ROOMY);
        let waits = quick_waits();
        let (task, mut steps, ..) = start_ladder(&rungs, dial.clone(), &[], waits).await;
        switches_to(&mut steps, TOP).await;

        dial.free.store(SHORT, Ordering::Relaxed);
        tokio::time::sleep(waits.down_after / 2).await;
        assert!(steps.try_recv().is_err(), "it waits before it moves down");
        switches_to(&mut steps, TINY).await;

        dial.free.store(ROOMY, Ordering::Relaxed);
        tokio::time::sleep(waits.up_after / 2).await;
        assert!(steps.try_recv().is_err(), "it waits before it moves up");
        switches_to(&mut steps, TOP).await;
        task.abort();
    }

    /// A node at its ceiling keeps serving however long a more capable rung fits; after
    /// the yes it says it accepts it and moves up after `up_after`. Moving down is not
    /// held back.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_that_asks_moves_up_only_after_the_yes() {
        let mut rungs = two_rungs();
        let ceiling = Arc::new(Ceiling::new(1, 0));
        rungs.ceiling = Some(ceiling.clone());
        let dial = dial_of(ROOMY);
        let waits = quick_waits();
        let (task, mut steps, node, addr) = start_ladder(&rungs, dial.clone(), &[], waits).await;
        let held = switches_to(&mut steps, TINY).await;
        let heard = heard_from(&addr, node.peer_id(), |h| h.tramos == held.tramos).await;
        assert_eq!(heard.accepts, 0b10);
        tokio::time::sleep(waits.up_after * 2).await;
        assert!(steps.try_recv().is_err(), "it does not move up unasked");

        ceiling.hold(0);
        let heard = heard_from(&addr, node.peer_id(), |h| h.accepts == 0b11).await;
        assert_eq!(heard.model, TINY);
        tokio::time::sleep(waits.up_after / 2).await;
        assert!(steps.try_recv().is_err(), "it waits before it moves up");
        switches_to(&mut steps, TOP).await;

        dial.free.store(SHORT, Ordering::Relaxed);
        switches_to(&mut steps, TINY).await;
        task.abort();
    }

    /// The majority does not pull a node past its ceiling.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_that_asks_does_not_follow_the_majority_past_its_ceiling() {
        let mut rungs = two_rungs();
        rungs.ceiling = Some(Arc::new(Ceiling::new(1, 0)));
        let serving = Holdings {
            model: TOP.into(),
            offer: 4,
            accepts: 0b11,
            ..Default::default()
        };
        let heard = [serving.clone(), serving];
        let waits = quick_waits();
        let (task, mut steps, ..) = start_ladder(&rungs, dial_of(ROOMY), &heard, waits).await;
        switches_to(&mut steps, TINY).await;
        task.abort();
    }

    /// The network serves the top rung and this node joins it for a copy of this PC,
    /// which the load finds is not there: it fetches no piece of that model, and goes
    /// to the one it has, leaving the majority.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_copy_that_fails_its_load_is_not_fetched_above_the_ceiling() {
        let mut rungs = two_rungs();
        let ceiling = Arc::new(Ceiling::new(1, 0b01));
        rungs.ceiling = Some(ceiling.clone());
        let serving = Holdings {
            model: TOP.into(),
            offer: 4,
            accepts: 0b11,
            ..Default::default()
        };
        let heard = [serving.clone(), serving];
        let (task, mut steps, ..) =
            start_ladder(&rungs, dial_of(ROOMY), &heard, quick_waits()).await;
        loop {
            let Step::Swapped(held) = next_slow(&mut steps).await else {
                continue;
            };
            if !held.tramos.is_empty() {
                assert_eq!(held.model, TINY);
                break;
            }
        }
        assert_eq!(ceiling.get(), 1);
        let top = &rungs.models[0];
        let mut pieces = top.manifest.node_pieces();
        assert!(!pieces.any(|(id, _)| top.store.has(&id)));
        task.abort();
    }

    /// With nothing accepted yet the first choice is free, and becomes the ceiling.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_first_choice_of_a_node_that_asks_sets_its_ceiling() {
        let mut rungs = two_rungs();
        let ceiling = Arc::new(Ceiling::new(usize::MAX, 0));
        rungs.ceiling = Some(ceiling.clone());
        let (task, mut steps, ..) = start_ladder(&rungs, dial_of(ROOMY), &[], quick_waits()).await;
        switches_to(&mut steps, TOP).await;
        assert_eq!(ceiling.get(), 0);
        task.abort();
    }

    /// A node that arrives where the nodes serve the bottom rung serves it too, though
    /// its own memory (and theirs) would afford the top one: it does not split the
    /// network in two models.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_joining_adopts_the_network_rung() {
        let rungs = two_rungs();
        let serving = Holdings {
            model: TINY.into(),
            offer: 2,
            accepts: 0b11,
            ..Default::default()
        };
        let waits = Waits {
            up_after: Duration::from_secs(600),
            ..quick_waits()
        };
        let heard = [serving.clone(), serving];
        let (task, mut steps, ..) = start_ladder(&rungs, dial_of(ROOMY), &heard, waits).await;
        switches_to(&mut steps, TINY).await;
        task.abort();
    }

    /// When the node's own offer is the smallest of the fast group, it serves the
    /// fast rung and the bigger offers keep the capable one.
    #[tokio::test(flavor = "multi_thread")]
    async fn climb_serves_the_fast_rung_when_its_key_is_in_the_fast_group() {
        let rungs = two_rungs();
        let holdings = Holdings {
            model: TOP.into(),
            offer: 6,
            ram: 6,
            accepts: 0b11,
            ..Default::default()
        };
        let heard = [holdings.clone(), holdings];
        let waits = quick_waits();
        let (task, mut steps, node, addr) =
            start_ladder(&rungs, dial_of(SHORT), &heard, waits).await;
        let grown = switches_to(&mut steps, TINY).await;
        assert_eq!(grown.model, TINY);
        let heard = heard_from(&addr, node.peer_id(), |h| h.model == TINY && h.offer > 0).await;
        assert_eq!(heard.offer, 3);
        task.abort();
    }

    /// A node that moves down keeps the pieces of the model it served on disk: when it
    /// comes back to it, it fetches none of them again.
    #[tokio::test(flavor = "multi_thread")]
    async fn switching_models_keeps_the_old_pieces_on_disk() {
        let rungs = two_rungs();
        let dial = dial_of(ROOMY);
        let (task, mut steps, ..) = start_ladder(&rungs, dial.clone(), &[], quick_waits()).await;
        switches_to(&mut steps, TOP).await;
        let top = &rungs.models[0].store;
        assert!(top.has_node_pieces());
        // With the pieces to coordinate it too, which a change back fetches first.
        top.import_file(&rungs.dir.path().join(TOP)).unwrap();

        dial.free.store(SHORT, Ordering::Relaxed);
        switches_to(&mut steps, TINY).await;
        assert!(top.has_node_pieces(), "the pieces of the top model stay");
        assert!(rungs.models[1].store.has_node_pieces());

        let fetched = |server: &Server| server.starts.try_iter().count();
        fetched(&rungs.servers[0]);
        dial.free.store(ROOMY, Ordering::Relaxed);
        switches_to(&mut steps, TOP).await;
        assert_eq!(fetched(&rungs.servers[0]), 0, "nothing fetched again");
        task.abort();
    }

    /// The next steps until the node says it holds nothing of `model`, and what
    /// follows up to the model taken whole (`switches_to`, after whatever it did
    /// while it waited).
    async fn moves_to(steps: &mut mpsc::UnboundedReceiver<Step>, model: &str) {
        let nothing = Holdings {
            model: model.into(),
            ..Default::default()
        };
        while next_slow(steps).await != Step::Announced(nothing.clone()) {}
        loop {
            match next_slow(steps).await {
                Step::Swapped(held) if !held.tramos.is_empty() => {
                    assert_eq!(held.model, model);
                    return;
                }
                _ => {}
            }
        }
    }

    /// Waits until `drain` is closed (or open), for as long as a ladder may take.
    async fn until_closed(drain: &crate::drain::Drain, closed: bool) {
        timeout(Duration::from_secs(60), async {
            while drain.closed() != closed {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the drain")
    }

    /// Whether any step told of the model `model` is waiting in `steps`.
    fn told_of(steps: &mut mpsc::UnboundedReceiver<Step>, model: &str) -> bool {
        std::iter::from_fn(|| steps.try_recv().ok()).any(|step| match step {
            Step::Swapped(h) | Step::Announced(h) => h.model == model,
            _ => false,
        })
    }

    /// Has `peers` hear of another PC that serves all of `held`: the node's own model
    /// runs without it, so it leaves it with questions still coming.
    fn another_serves(peers: &Arc<Mutex<PeerTable>>, held: &Holdings) {
        let theirs = Holdings {
            model: held.model.clone(),
            tramos: held.tramos.clone(),
            ..Default::default()
        };
        hear(&mut peers.lock().unwrap(), PeerId::random(), Some(theirs));
    }

    /// A node of the ladder asked to change rung while it answers takes no new
    /// turns, keeps serving (and announcing) what it served until the answer is
    /// over, then changes and takes turns again.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_change_of_rung_waits_for_the_answers_under_way() {
        let rungs = two_rungs();
        let dial = dial_of(ROOMY);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let drain = peers.lock().unwrap().drain();
        let (task, mut steps, node, addr) = start_ladder_with(
            &rungs,
            dial.clone(),
            None,
            &[],
            quick_waits(),
            peers.clone(),
        )
        .await;
        another_serves(&peers, &switches_to(&mut steps, TOP).await);
        let question = drain.question().expect("open");
        dial.free.store(SHORT, Ordering::Relaxed);
        until_closed(&drain, true).await;
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(drain.closed());
        assert!(!told_of(&mut steps, TINY), "it changed with a question");
        assert_eq!(rungs.current.load(Ordering::Relaxed), 0);
        heard_from(&addr, node.peer_id(), |h| h.model == TOP).await;
        drop(question);
        moves_to(&mut steps, TINY).await;
        assert_eq!(rungs.current.load(Ordering::Relaxed), 1);
        assert!(!drain.closed());
        task.abort();
    }

    /// A change of rung waits no longer than the patience for an answer under way.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_change_of_rung_waits_only_so_long() {
        let rungs = two_rungs();
        let dial = dial_of(ROOMY);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let drain = peers.lock().unwrap().drain();
        let patience = Duration::from_secs(1);
        let timing = Timing {
            ladder: quick_waits(),
            drain_patience: patience,
            ..quick()
        };
        let (task, mut steps, ..) =
            start_ladder_timed(&rungs, dial.clone(), None, &[], timing, peers.clone()).await;
        another_serves(&peers, &switches_to(&mut steps, TOP).await);
        let _question = drain.question().expect("open");
        dial.free.store(SHORT, Ordering::Relaxed);
        until_closed(&drain, true).await;
        let since = Instant::now();
        moves_to(&mut steps, TINY).await;
        assert!(since.elapsed() >= patience / 2, "{:?}", since.elapsed());
        assert!(!drain.closed());
        task.abort();
    }

    /// A node that serves nothing yet has no answer of its own to protect: its first
    /// choice does not wait.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_first_choice_of_rung_does_not_wait() {
        let rungs = two_rungs();
        let dial = dial_of(ROOMY);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let drain = peers.lock().unwrap().drain();
        let _question = drain.question().expect("open");
        let (task, mut steps, ..) =
            start_ladder_with(&rungs, dial, None, &[], quick_waits(), peers.clone()).await;
        timeout(Duration::from_secs(30), switches_to(&mut steps, TOP))
            .await
            .expect("it waited for an answer");
        assert!(!drain.closed());
        task.abort();
    }

    /// The choice coming back to what the node serves while it waits: it takes
    /// turns again and changes nothing.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_change_of_rung_given_up_while_waiting_reopens() {
        let rungs = two_rungs();
        let dial = dial_of(ROOMY);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let drain = peers.lock().unwrap().drain();
        let (task, mut steps, ..) = start_ladder_with(
            &rungs,
            dial.clone(),
            None,
            &[],
            quick_waits(),
            peers.clone(),
        )
        .await;
        another_serves(&peers, &switches_to(&mut steps, TOP).await);
        let question = drain.question().expect("open");
        dial.free.store(SHORT, Ordering::Relaxed);
        until_closed(&drain, true).await;
        dial.free.store(ROOMY, Ordering::Relaxed);
        until_closed(&drain, false).await;
        assert!(!told_of(&mut steps, TINY));
        assert_eq!(rungs.current.load(Ordering::Relaxed), 0);
        drop(question);
        task.abort();
    }

    /// The local copy a node waited to change to turns out to be another file: it goes
    /// back to the model it serves without letting go of it under the answer.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_choice_forgotten_while_waiting_keeps_what_is_served() {
        let mut rungs = two_rungs();
        let ceiling = Arc::new(Ceiling::new(1, 0b01));
        rungs.ceiling = Some(ceiling.clone());
        // The copy the choice counts on, so that it is got ready and waits to change.
        rungs.models[0]
            .store
            .import_file(&rungs.dir.path().join(TOP))
            .unwrap();
        let dial = dial_of(SHORT);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let drain = peers.lock().unwrap().drain();
        let (task, mut steps, ..) = start_ladder_with(
            &rungs,
            dial.clone(),
            None,
            &[],
            quick_waits(),
            peers.clone(),
        )
        .await;
        another_serves(&peers, &switches_to(&mut steps, TINY).await);
        let question = drain.question().expect("open");
        dial.free.store(ROOMY, Ordering::Relaxed);
        until_closed(&drain, true).await;
        ceiling.reviewed(0, false);
        until_closed(&drain, false).await;
        let let_go = std::iter::from_fn(|| steps.try_recv().ok())
            .any(|step| matches!(step, Step::Announced(h) if h.tramos.is_empty()));
        assert!(!let_go, "it let go of its layers with a question");
        assert_eq!(rungs.current.load(Ordering::Relaxed), 1);
        drop(question);
        task.abort();
    }

    /// With another model to get ready, the node goes on serving the one it has,
    /// open to questions, and changes once no question has come for a while.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_serves_its_model_while_it_fetches_the_next() {
        let rungs = two_rungs();
        let dial = dial_of(SHORT);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let drain = peers.lock().unwrap().drain();
        let (task, mut steps, node, addr) = start_ladder_with(
            &rungs,
            dial.clone(),
            None,
            &[],
            quick_waits(),
            peers.clone(),
        )
        .await;
        switches_to(&mut steps, TINY).await;
        let question = drain.question().expect("open");
        dial.free.store(ROOMY, Ordering::Relaxed);
        let heard = heard_from(&addr, node.peer_id(), |h| {
            h.next.as_ref().is_some_and(|next| next.ready)
        })
        .await;
        assert_eq!(heard.model, TINY);
        assert!(!heard.tramos.is_empty(), "{heard:?}");
        // The pieces to coordinate it are there before the change.
        assert!(rungs.models[0].store.has(&PieceId::Ends));
        assert_eq!(rungs.current.load(Ordering::Relaxed), 1);
        drop(question);
        moves_to(&mut steps, TOP).await;
        assert_eq!(rungs.current.load(Ordering::Relaxed), 0);
        task.abort();
    }

    /// The choice coming back to what the node serves: it forgets the next model,
    /// whose pieces stay.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_choice_that_comes_back_stops_the_fetch_and_keeps_its_pieces() {
        let rungs = two_rungs();
        let dial = dial_of(SHORT);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let drain = peers.lock().unwrap().drain();
        let (task, mut steps, node, addr) = start_ladder_with(
            &rungs,
            dial.clone(),
            None,
            &[],
            quick_waits(),
            peers.clone(),
        )
        .await;
        switches_to(&mut steps, TINY).await;
        let _question = drain.question().expect("open");
        dial.free.store(ROOMY, Ordering::Relaxed);
        heard_from(&addr, node.peer_id(), |h| {
            h.next.as_ref().is_some_and(|next| next.ready)
        })
        .await;
        dial.free.store(SHORT, Ordering::Relaxed);
        heard_from(&addr, node.peer_id(), |h| h.next.is_none()).await;
        assert!(rungs.models[0].store.has(&PieceId::Ends));
        assert_eq!(rungs.current.load(Ordering::Relaxed), 1);
        task.abort();
    }

    /// A preparation of the top rung of `rungs`, its headers read, that would take
    /// its first layer; and where its tasks report.
    async fn preparation_of_the_top(
        rungs: &TwoRungs,
    ) -> (
        prepare::Preparation,
        mpsc::UnboundedReceiver<prepare::Reported>,
    ) {
        let (reports, mut done) = mpsc::unbounded_channel();
        let mut next = prepare::Preparation::new(0, rungs.models[0].clone(), reports);
        next.read_headers(Instant::now());
        next.report(done.recv().await.unwrap(), Instant::now(), PATIENCE);
        let layout = next.layout().expect("the headers");
        assert!(layout.layers > 1, "a layer it does not take");
        let first = Holdings {
            model: TOP.into(),
            tramos: vec![tramo(0..1, true, 0..layout.experts)],
            ..Default::default()
        };
        assert!(next.take(&layout, first));
        (next, done)
    }

    /// How long a preparation waits to try again in the tests that drive it.
    const PATIENCE: Duration = Duration::from_millis(100);

    /// Ready means that what it takes, and what it needs to coordinate the model
    /// though no layer of its own, is on disk.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_pieces_to_coordinate_are_there_before_the_change() {
        let rungs = two_rungs();
        let store = rungs.models[0].store.clone();
        let (mut next, mut done) = preparation_of_the_top(&rungs).await;
        assert!(!store.has(&PieceId::Ends));
        next.fetch(Download::new(true, None), None);
        let report = done.recv().await.unwrap();
        assert!(next.report(report, Instant::now(), PATIENCE));
        assert!(next.announced().ready);
        assert!(store.has(&PieceId::Trunk(0)) && store.has(&PieceId::Ends));
        assert!(!store.has(&PieceId::Trunk(1)), "nothing it does not need");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_fetch_is_tried_again() {
        let rungs = two_rungs();
        let (mut next, mut done) = preparation_of_the_top(&rungs).await;
        rungs.servers[0].set_mode(Mode::Corrupt);
        next.fetch(Download::new(true, None), None);
        let report = done.recv().await.unwrap();
        assert!(!next.report(report, Instant::now(), PATIENCE));
        assert!(!next.announced().ready);
        rungs.servers[0].set_mode(Mode::Normal);
        tokio::time::sleep(PATIENCE).await;
        next.fetch(Download::new(true, None), None);
        let report = done.recv().await.unwrap();
        assert!(next.report(report, Instant::now(), PATIENCE));
        assert!(next.announced().ready);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn dropping_a_preparation_stops_it_and_keeps_its_pieces() {
        let rungs = two_rungs();
        let store = rungs.models[0].store.clone();
        let (mut next, mut done) = preparation_of_the_top(&rungs).await;
        tokio::task::block_in_place(|| fetch(&store, &PieceId::Ends));
        rungs.servers[0].starts.try_iter().count();
        // Held back until it is dropped.
        let fetching = next.fetching.clone();
        let held = lock(&fetching);
        next.fetch(Download::new(true, None), None);
        let cancel = next.cancel.clone();
        drop(next);
        drop(held);
        let (of, outcome) = done.recv().await.unwrap();
        assert!(Arc::ptr_eq(&of, &cancel) && cancel.load(Ordering::Relaxed));
        assert!(outcome.is_err(), "it was stopped");
        assert_eq!(rungs.servers[0].starts.try_iter().count(), 0);
        assert!(store.has(&PieceId::Ends) && !store.has(&PieceId::Trunk(0)));
    }

    /// Puts on disk the headers of the model of rung `rung`, so that only its
    /// pieces are left to fetch.
    fn headers_on_disk(rungs: &TwoRungs, rung: usize) {
        let name = [TOP, TINY][rung];
        let model = &rungs.models[rung];
        let gguf = std::fs::read(rungs.dir.path().join(name)).unwrap();
        let header = model.manifest.files[0].header_len as usize;
        model.store.import_header(0, &gguf[..header]).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_fetch_leaves_the_node_serving_what_it_had() {
        let rungs = two_rungs();
        headers_on_disk(&rungs, 0);
        rungs.servers[0].set_mode(Mode::Corrupt);
        let dial = dial_of(SHORT);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let drain = peers.lock().unwrap().drain();
        let (task, mut steps, ..) = start_ladder_with(
            &rungs,
            dial.clone(),
            None,
            &[],
            quick_waits(),
            peers.clone(),
        )
        .await;
        switches_to(&mut steps, TINY).await;
        dial.free.store(ROOMY, Ordering::Relaxed);
        timeout(Duration::from_secs(60), async {
            while rungs.servers[0].starts.try_recv().is_err() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("it fetches the next model");
        tokio::time::sleep(Duration::from_secs(2)).await;
        while let Ok(step) = steps.try_recv() {
            if let Step::Swapped(held) = step {
                assert_eq!(held.model, TINY);
                assert!(!held.tramos.is_empty(), "{held:?}");
            }
        }
        assert_eq!(rungs.current.load(Ordering::Relaxed), 1);
        assert!(!drain.closed());
        task.abort();
    }

    /// With no room beside what it serves it stays, and says it accepts the rung no
    /// more; once there is room it accepts it again and moves.
    #[tokio::test(flavor = "multi_thread")]
    async fn without_room_on_disk_the_node_stays_and_stops_accepting_the_rung() {
        let rungs = two_rungs();
        let dial = dial_of(SHORT);
        let (task, mut steps, node, addr) =
            start_ladder(&rungs, dial.clone(), &[], quick_waits()).await;
        switches_to(&mut steps, TINY).await;
        dial.disk.store(1, Ordering::Relaxed);
        dial.free.store(ROOMY, Ordering::Relaxed);
        let heard = heard_from(&addr, node.peer_id(), |h| h.accepts == 0b10).await;
        assert_eq!(heard.model, TINY);
        assert!(heard.next.is_none(), "{heard:?}");
        assert_eq!(rungs.current.load(Ordering::Relaxed), 1);
        assert!(!rungs.models[0].store.has(&PieceId::Ends));

        dial.disk.store(0, Ordering::Relaxed);
        heard_from(&addr, node.peer_id(), |h| h.accepts == 0b11).await;
        moves_to(&mut steps, TOP).await;
        task.abort();
    }

    #[test]
    fn cleaning_up_keeps_the_pieces_being_fetched_for_the_next_model() {
        let rungs = two_rungs();
        let stores: Vec<_> = rungs.models.iter().map(|m| m.store.clone()).collect();
        let free = evictable(&stores, None, [Some(&stores[0]), None]);
        assert_eq!(free.len(), 1);
        assert!(Arc::ptr_eq(&free[0], &stores[1]));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn memory_pressure_while_fetching_still_shrinks() {
        let rungs = two_rungs();
        headers_on_disk(&rungs, 0);
        rungs.servers[0].hold();
        let _release = ReleasesOnDrop(&rungs.servers[0]);
        let dial = dial_of(SHORT);
        let (task, mut steps, node, addr) =
            start_ladder(&rungs, dial.clone(), &[], quick_waits()).await;
        let held = switches_to(&mut steps, TINY).await;
        dial.free.store(ROOMY, Ordering::Relaxed);
        heard_from(&addr, node.peer_id(), |h| h.next.is_some()).await;
        timeout(Duration::from_secs(60), async {
            while rungs.servers[0].starts.try_recv().is_err() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("a fetch under way");
        while steps.try_recv().is_ok() {}
        // The process holds the tiny model, whole, and the PC has nothing left beside.
        let layout = tiny_layout();
        let real = Footprint::new(1000, true).real(choose::bytes(&layout, &held));
        dial.own.store(1000 + real, Ordering::Relaxed);
        dial.free.store(0, Ordering::Relaxed);
        loop {
            if let Step::Swapped(now) = next_slow(&mut steps).await {
                assert_eq!(now.model, TINY);
                if choose::bytes(&layout, &now) < choose::bytes(&layout, &held) {
                    break;
                }
            }
        }
        task.abort();
    }

    /// Runs what it holds when dropped, however the test ends.
    struct RunsOnDrop<F: Fn()>(F);

    impl<F: Fn()> Drop for RunsOnDrop<F> {
        fn drop(&mut self) {
            (self.0)();
        }
    }

    /// Two PCs, each serving the whole bottom model, that hear of each other.
    struct TwoPcs {
        pcs: [TwoRungs; 2],
        drains: [Arc<crate::drain::Drain>; 2],
        tasks: Vec<tokio::task::JoinHandle<()>>,
        steps: Vec<mpsc::UnboundedReceiver<Step>>,
        ids: Vec<PeerId>,
    }

    impl TwoPcs {
        async fn start() -> Self {
            let pcs = [two_rungs(), two_rungs()];
            let peers = [(); 2].map(|_| Arc::new(Mutex::new(PeerTable::new())));
            let drains = peers.each_ref().map(|p| p.lock().unwrap().drain());
            let (mut tasks, mut steps, mut ids) = (Vec::new(), Vec::new(), Vec::new());
            let mut bootstrap = Vec::new();
            // Wide enough for a slow PC to hear of the other within them.
            let timing = Timing {
                handover_ready: Duration::from_secs(1),
                handover_quiet: Duration::from_secs(5),
                ..quick()
            };
            for (pc, table) in pcs.iter().zip(&peers) {
                pc.accepts.store(0b10, Ordering::Relaxed);
                let (task, its_steps, node, addr) = start_ladder_dialing(
                    pc,
                    dial_of(ROOMY),
                    None,
                    &[],
                    timing.clone(),
                    table.clone(),
                    bootstrap,
                )
                .await;
                bootstrap = vec![addr.with(Protocol::P2p(node.peer_id()))];
                tasks.push(task);
                steps.push(its_steps);
                ids.push(node.peer_id());
            }
            for its_steps in &mut steps {
                let held = switches_to(its_steps, TINY).await;
                let layout = tiny_layout();
                assert_eq!(
                    choose::pieces(&layout, &held),
                    choose::pieces(&layout, &whole(&layout))
                );
            }
            timeout(Duration::from_secs(20), async {
                let hears = |i: usize| {
                    (peers[i].lock().unwrap().peers())
                        .any(|(p, e)| *p == ids[1 - i] && e.holds_something())
                };
                while !(hears(0) && hears(1)) {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .expect("they hear each other");
            Self {
                pcs,
                drains,
                tasks,
                steps,
                ids,
            }
        }

        /// From now on PC `i` accepts the top model and no other, so that no split
        /// keeps one of the two on the bottom one.
        fn wants_the_top(&self, i: usize) {
            self.pcs[i].accepts.store(0b01, Ordering::Relaxed);
        }

        /// Takes the steps made: which PCs serve something, and which the top model.
        fn follow(&mut self, serves: &mut [bool; 2], on_top: &mut [bool; 2]) {
            for i in 0..2 {
                while let Ok(step) = self.steps[i].try_recv() {
                    if let Step::Swapped(held) = step {
                        serves[i] = !held.tramos.is_empty();
                        on_top[i] = serves[i] && held.model == TOP;
                    }
                    assert!(serves[0] || serves[1], "both let go");
                }
            }
        }
    }

    impl Drop for TwoPcs {
        fn drop(&mut self) {
            for task in &self.tasks {
                task.abort();
            }
        }
    }

    /// Two PCs that serve the whole model get the next one ready at once, while
    /// questions come to both: at every moment one of them serves a whole model and
    /// takes questions, and they never let go together.
    #[tokio::test(flavor = "multi_thread")]
    async fn two_nodes_that_change_at_once_never_leave_a_question_unanswered() {
        let mut two = TwoPcs::start().await;
        two.wants_the_top(0);
        two.wants_the_top(1);
        let (mut serves, mut on_top) = ([true; 2], [false; 2]);
        let mut asked = 0;
        timeout(Duration::from_secs(60), async {
            while on_top != [true; 2] {
                two.follow(&mut serves, &mut on_top);
                // To one and the other in turn, the other if that one cannot; and
                // to the one on the top model once there is one, as Auto does.
                asked += 1;
                let first = on_top.iter().position(|&top| top).unwrap_or(asked % 2);
                let question = [first, 1 - first]
                    .into_iter()
                    .filter(|&i| serves[i])
                    .find_map(|i| two.drains[i].question());
                assert!(question.is_some(), "no one answers");
                tokio::time::sleep(Duration::from_millis(5)).await;
                drop(question);
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("both change");
    }

    /// One PC lets go first and waits for a long answer; the other gets ready
    /// meanwhile and lets go: the first takes questions again, with what it serves.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_waiting_for_an_answer_stays_once_the_other_lets_go() {
        let mut two = TwoPcs::start().await;
        // The one whose turn comes later is ready first.
        let keys = [0, 1].map(|i| crate::peers::peer_key(&two.ids[i]));
        let waits = usize::from(keys[1] > keys[0]);
        let other = 1 - waits;
        // The other's download is held back, so that the first lets go first.
        let held = &two.pcs[other].servers[0];
        held.hold();
        let release = RunsOnDrop(held.releaser());
        let question = two.drains[waits].question().expect("open");
        two.wants_the_top(0);
        two.wants_the_top(1);
        until_closed(&two.drains[waits], true).await;
        drop(release);
        let (mut serves, mut on_top) = ([true; 2], [false; 2]);
        let drains = two.drains.clone();
        let answers = |serves: [bool; 2]| (0..2).any(|i| serves[i] && !drains[i].closed());
        timeout(Duration::from_secs(60), async {
            while !on_top[other] {
                two.follow(&mut serves, &mut on_top);
                assert!(answers(serves), "no one takes questions: {serves:?}");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the other changes");
        assert!(!on_top[waits], "it kept the model of its answer");
        drop(question);
        timeout(Duration::from_secs(60), async {
            while !on_top[waits] {
                two.follow(&mut serves, &mut on_top);
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("then it changes");
    }

    /// A node on the bottom model, about to get the top one ready, whose table says
    /// that a model runs by another PC alone, which serves the whole bottom one.
    /// Returns that PC too.
    async fn kept_running_by_another(
        rungs: &TwoRungs,
        dial: Arc<Dial>,
        timing: Timing,
        peers: &Arc<Mutex<PeerTable>>,
    ) -> (
        PeerId,
        tokio::task::JoinHandle<()>,
        mpsc::UnboundedReceiver<Step>,
        NodeHandle,
        Multiaddr,
    ) {
        let (task, mut steps, node, addr) =
            start_ladder_timed(rungs, dial, None, &[], timing, peers.clone()).await;
        let held = switches_to(&mut steps, TINY).await;
        let other = PeerId::random();
        let theirs = Holdings {
            model: TINY.into(),
            tramos: held.tramos,
            ..Default::default()
        };
        let mut table = peers.lock().unwrap();
        hear(&mut table, other, Some(theirs));
        table.forgets_me();
        drop(table);
        (other, task, steps, node, addr)
    }

    /// Waits until the node says it holds nothing of `model`: it changed to it.
    async fn changes_to(steps: &mut mpsc::UnboundedReceiver<Step>, model: &str) {
        let nothing = Holdings {
            model: model.into(),
            ..Default::default()
        };
        while next_slow(steps).await != Step::Announced(nothing.clone()) {}
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_model_that_stops_running_for_a_moment_does_not_rush_the_next() {
        let rungs = two_rungs();
        headers_on_disk(&rungs, 0);
        rungs.servers[0].hold();
        let _release = ReleasesOnDrop(&rungs.servers[0]);
        let dial = dial_of(SHORT);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let timing = Timing {
            broken_wait: Duration::from_secs(5),
            ..quick()
        };
        let (other, task, mut steps, ..) =
            kept_running_by_another(&rungs, dial.clone(), timing, &peers).await;
        dial.free.store(ROOMY, Ordering::Relaxed);
        timeout(Duration::from_secs(60), async {
            while rungs.servers[0].starts.try_recv().is_err() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("it fetches the next model");
        while steps.try_recv().is_ok() {}
        hear(&mut peers.lock().unwrap(), other, Some(Holdings::default()));
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(!told_of(&mut steps, TOP), "it did not wait");
        assert_eq!(rungs.current.load(Ordering::Relaxed), 1);
        // Gone for good: it changes without it.
        changes_to(&mut steps, TOP).await;
        task.abort();
    }

    #[test]
    fn no_file_is_fetched_for_a_model_not_accepted_yet() {
        let file = crate::models::ModelFile {
            name: "no-such-tokenizer.json",
            url: "http://127.0.0.1:9/no-such-tokenizer.json",
            size: 1,
            sha256: "00",
        };
        // Its copy on this PC is still to be read, above the rung the person has.
        let ceiling = Arc::new(Ceiling::new(1, 0b01));
        let download = Download::new(true, Some((ceiling, 0)));
        let cancel = AtomicBool::new(false);
        let fetched = prepare::fetch_files(&[file], TOP, &download, &cancel, &Why::client());
        let refused = fetched.expect_err("not before a yes").to_string();
        assert!(refused.contains("accepted"), "{refused}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_preparation_holds_what_it_just_chose() {
        let rungs = two_rungs();
        let (next, _done) = preparation_of_the_top(&rungs).await;
        assert!(next.just_chose(Instant::now(), PATIENCE));
        assert!(!next.just_chose(Instant::now() + PATIENCE, PATIENCE));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_broken_model_is_left_for_one_there_was_no_room_beside_it_for() {
        let rungs = two_rungs();
        let dial = dial_of(SHORT);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let (other, task, mut steps, node, addr) =
            kept_running_by_another(&rungs, dial.clone(), quick(), &peers).await;
        dial.disk.store(1, Ordering::Relaxed);
        dial.free.store(ROOMY, Ordering::Relaxed);
        heard_from(&addr, node.peer_id(), |h| h.accepts == 0b10).await;
        hear(&mut peers.lock().unwrap(), other, Some(Holdings::default()));
        changes_to(&mut steps, TOP).await;
        task.abort();
    }

    /// The model changed to never runs, and the one left stops running: the node goes
    /// back to it from its disk, and does not accept the other for a while.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_change_whose_next_model_never_runs_is_undone() {
        let rungs = two_rungs();
        let dial = dial_of(SHORT);
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let (other, task, mut steps, node, addr) =
            kept_running_by_another(&rungs, dial.clone(), quick(), &peers).await;
        dial.free.store(ROOMY, Ordering::Relaxed);
        moves_to(&mut steps, TOP).await;
        rungs.servers[1].starts.try_iter().count();
        hear(&mut peers.lock().unwrap(), other, Some(Holdings::default()));
        moves_to(&mut steps, TINY).await;
        assert_eq!(rungs.servers[1].starts.try_iter().count(), 0, "from disk");
        heard_from(&addr, node.peer_id(), |h| h.accepts == 0b10).await;
        task.abort();
    }

    /// A node of a fixed model serves it whatever its memory affords: it never
    /// listens for, nor moves to, another.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_fixed_model_id_never_switches() {
        let rungs = two_rungs();
        let dir = tempfile::tempdir().unwrap();
        let top = rungs.models[0].manifest;
        let (task, mut steps, _node) = start_auto(&dir, top, dial_of(SHORT), None).await;
        let Step::Swapped(grown) = next_slow(&mut steps).await else {
            panic!("it grows at once");
        };
        assert_eq!(grown.model, TOP);
        assert_eq!(next_slow(&mut steps).await, Step::Announced(grown));
        let waits = quick_waits();
        tokio::time::sleep(waits.listen + waits.down_after + waits.settle).await;
        assert!(steps.try_recv().is_err(), "it stays");
        task.abort();
    }

    /// After a switch, the store of the model served before is not evicted while a
    /// turn in flight still holds what it served: its disk tramos read from it.
    #[test]
    fn the_store_left_is_kept_while_its_model_still_serves() {
        let rungs = two_rungs();
        let (old, other) = (rungs.models[0].store.clone(), rungs.models[1].store.clone());
        let held = Arc::new(Held::nothing());
        let leaving = Leaving {
            held: Arc::downgrade(&held),
            store: old.clone(),
        };
        let others = [other.clone(), old.clone()];
        let stores = |leaving| evictable(&others, leaving, [None, None]);
        let ptrs =
            |stores: Vec<Arc<PieceStore>>| stores.iter().map(Arc::as_ptr).collect::<Vec<_>>();
        assert_eq!(ptrs(stores(Some(&leaving))), [Arc::as_ptr(&other)]);
        drop(held);
        assert_eq!(ptrs(stores(Some(&leaving))), ptrs(others.to_vec()));
        assert_eq!(ptrs(stores(None)), ptrs(others.to_vec()));
    }

    /// A node of a fixed model offers no memory: it counts by what it serves.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_fixed_model_id_offers_nothing() {
        let rungs = two_rungs();
        let (watch, mut steps) = mpsc::unbounded_channel();
        let auto = Auto {
            served: rungs.models[1].clone(),
            meter: dial_of(ROOMY),
            gpu: None,
            timing: quick(),
            watch: Some(watch),
            ladder: None,
        };
        let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
        let addr = listening_addr(&mut events).await.unwrap();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let rtt = Arc::new(AtomicU64::new(0));
        let task = tokio::spawn(serve_auto(auto, node.clone(), events, rtt, peers));
        let Step::Swapped(grown) = next_slow(&mut steps).await else {
            panic!("it grows at once");
        };
        let heard = heard_from(&addr, node.peer_id(), |h| h.tramos == grown.tramos).await;
        assert_eq!(
            (heard.model.as_str(), heard.offer, heard.accepts),
            (TINY, 0, 0)
        );
        task.abort();
    }

    /// One turn of a client that follows the network: the model that answered,
    /// whether the conversation moved to it, and the answer.
    async fn follows(
        client: &crate::client::ChatClient,
        messages: &[crate::client::Message],
    ) -> (ModelId, bool, crate::client::Completion) {
        let messages = messages.to_vec();
        let prepared = (client.prepare(Arc::new(move |_| messages.clone()), Some(4), None))
            .await
            .unwrap();
        let (model, moved) = (prepared.model(), prepared.moved());
        let done = client.complete(prepared, |_| {}, None).await.unwrap();
        assert_eq!(done.model, model);
        (model, moved, done)
    }

    /// A conversation stays on the model the network served when it began while
    /// some chain covers it; once the network moved to another, its next turn
    /// moves too, from the start, once, and goes on there.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_client_follows_the_network_from_one_model_to_the_other() {
        use crate::client::{ChatClient, Message, tiny_tokenizer};
        let says = |role: &str, content: String| Message {
            role: role.into(),
            content,
            reasoning_content: None,
            images: Vec::new(),
        };
        let rungs = two_rungs();
        let dial = dial_of(ROOMY);
        let waits = quick_waits();
        let (task, mut steps, node, addr) = start_ladder(&rungs, dial.clone(), &[], waits).await;
        switches_to(&mut steps, TOP).await;
        let (top, bottom) = (rungs.dir.path().join(TOP), rungs.dir.path().join(TINY));
        let config = loopback(vec![addr.with(Protocol::P2p(node.peer_id()))]);
        let models = [
            (ModelId::Glm47Flash, top.as_path(), TOP),
            (ModelId::Qwen3_4b, bottom.as_path(), TINY),
        ];
        let tokenizer = tiny_tokenizer();
        let client =
            ChatClient::of_tiny_models(config, rungs.ladder.clone(), waits, &models, &tokenizer)
                .await
                .unwrap();

        timeout(Duration::from_secs(180), async {
            // Long enough for the conversation to be worth going on.
            let question: Vec<String> = (0..40).map(|i| format!("t{}", 1 + i % 30)).collect();
            let mut messages = vec![says("user", question.join(" "))];
            let (model, moved, done) = follows(&client, &messages).await;
            assert_eq!((model, moved), (ModelId::Glm47Flash, false));
            messages.push(says("assistant", done.text));
            messages.push(says("user", "t5 t6 t7".into()));
            let (model, moved, done) = follows(&client, &messages).await;
            assert_eq!((model, moved), (ModelId::Glm47Flash, false));
            assert!(done.reused > 0, "the conversation goes on");

            // The network moves down; the client hears it.
            dial.free.store(SHORT, Ordering::Relaxed);
            switches_to(&mut steps, TINY).await;
            while client.model_now().await != ModelId::Qwen3_4b {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            messages.push(says("assistant", done.text));
            messages.push(says("user", "t8 t9".into()));
            let (model, moved, done) = follows(&client, &messages).await;
            assert_eq!((model, moved), (ModelId::Qwen3_4b, true));
            assert_eq!(done.reused, 0, "from the start");
            messages.push(says("assistant", done.text));
            messages.push(says("user", "t3".into()));
            let (model, moved, done) = follows(&client, &messages).await;
            assert_eq!((model, moved), (ModelId::Qwen3_4b, false));
            assert!(done.reused > 0, "it goes on with the new model");
        })
        .await
        .expect("the client answers");
        task.abort();
    }

    /// Switched to a model whose pieces it lacks, with little free disk, a node lets
    /// the pieces of the other models go before it downloads any: the disk never holds
    /// both. (The source of the new pieces answers garbage here, so none lands: what
    /// went, went before.)
    #[tokio::test(flavor = "multi_thread")]
    async fn a_grow_makes_room_on_disk_before_it_downloads() {
        let rungs = two_rungs();
        let (top, bottom) = (&rungs.models[0], &rungs.models[1]);
        bottom
            .store
            .import_file(&rungs.dir.path().join(TINY))
            .unwrap();
        let stored = bottom.store.disk_bytes();
        // The header of the top model is on disk; its pieces cannot be had.
        let gguf = std::fs::read(rungs.dir.path().join(TOP)).unwrap();
        let header = top.manifest.files[0].header_len as usize;
        top.store.import_header(0, &gguf[..header]).unwrap();
        rungs.servers[0].set_mode(Mode::Corrupt);
        let dial = dial_of(ROOMY);
        dial.disk.store(1, Ordering::Relaxed);

        let (task, mut steps, ..) = start_ladder(&rungs, dial, &[], quick_waits()).await;
        lets_go_for(&mut steps, TOP).await;
        timeout(Duration::from_secs(60), async {
            while bottom.store.disk_bytes() == stored {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the pieces of the other model go");
        assert_eq!(top.store.disk_bytes(), 0, "nothing downloaded");
        task.abort();
    }

    /// The top rung is chosen for a copy of this PC that the load finds is not there:
    /// nothing of another model is deleted to make room for it.
    #[tokio::test(flavor = "multi_thread")]
    async fn nothing_is_deleted_for_a_copy_not_read_yet() {
        let mut rungs = two_rungs();
        rungs.ceiling = Some(Arc::new(Ceiling::new(1, 0b01)));
        let (top, bottom) = (&rungs.models[0], &rungs.models[1]);
        bottom
            .store
            .import_file(&rungs.dir.path().join(TINY))
            .unwrap();
        let stored = bottom.store.disk_bytes();
        let gguf = std::fs::read(rungs.dir.path().join(TOP)).unwrap();
        let header = top.manifest.files[0].header_len as usize;
        top.store.import_header(0, &gguf[..header]).unwrap();
        let dial = dial_of(ROOMY);
        // Room for what is stored, and for next to nothing more.
        dial.disk.store(stored / 2, Ordering::Relaxed);

        let (task, mut steps, ..) = start_ladder(&rungs, dial, &[], quick_waits()).await;
        loop {
            let Step::Swapped(held) = next_slow(&mut steps).await else {
                continue;
            };
            if !held.tramos.is_empty() {
                assert_eq!(held.model, TINY);
                break;
            }
        }
        // Served from what it had: none of it went to make room for the top one.
        assert_eq!(bottom.store.disk_bytes(), stored);
        assert_eq!(rungs.servers[1].starts.try_iter().count(), 0);
        task.abort();
    }

    #[test]
    fn room_is_made_only_for_what_may_be_fetched() {
        let of = |held, pending| Some((Arc::new(Ceiling::new(held, pending)), 0));
        assert!(Download::new(true, None).room);
        assert!(Download::new(true, of(0, 0)).room);
        assert!(!Download::new(true, of(1, 0)).room, "kept out");
        assert!(!Download::new(true, of(usize::MAX, 0b1)).room, "unread");
        assert!(!Download::new(true, of(0, 0b1)).room, "unread");
        assert!(Download::new(false, of(1, 0)).room, "nothing to keep");
    }

    #[test]
    fn without_room_made_nothing_is_fetched() {
        let dir = tempfile::tempdir().unwrap();
        let (server, manifest) = tiny_online(&dir);
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        let layout = tiny_layout();
        let pieces = choose::pieces(&layout, &whole(&layout));
        let cancel = Arc::new(AtomicBool::new(false));
        let fetch = |room| {
            let download = Download {
                room,
                ..true.into()
            };
            let why = Why::client();
            fetch_missing_telling(&store, &pieces, &cancel, &download, None, &why, |_| {})
        };
        fetch(false).unwrap_err();
        assert_eq!(server.starts.try_iter().count(), 0);
        fetch(true).unwrap();
        assert!(pieces.iter().all(|id| store.has(id)));
    }

    /// A grow of the model served before a switch, done after it, is dropped: the node
    /// serves and announces only the new model.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_grow_of_the_old_model_done_after_a_switch_is_dropped() {
        let mut rungs = two_rungs();
        let gate = Arc::new(Gate::default());
        let _open = OpensOnDrop(gate.clone());
        rungs.models[0].tensors = Arc::new(Gated {
            store: rungs.models[0].store.clone(),
            gate: gate.clone(),
        });
        let dial = dial_of(ROOMY);
        let (task, mut steps, ..) = start_ladder(&rungs, dial.clone(), &[], quick_waits()).await;
        lets_go_for(&mut steps, TOP).await;
        timeout(Duration::from_secs(60), async {
            while !gate.reached.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the grow of the top model loads");

        // Its memory falls while it loads: it moves down, and serves the bottom model.
        dial.free.store(SHORT, Ordering::Relaxed);
        lets_go_for(&mut steps, TINY).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(
            steps.try_recv().is_err(),
            "it waits for the old grow to end"
        );
        gate.open();
        let Step::Swapped(grown) = next_slow(&mut steps).await else {
            panic!("then it takes pieces of {TINY}");
        };
        assert_eq!(grown.model, TINY);
        assert_eq!(next_slow(&mut steps).await, Step::Announced(grown));
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(steps.try_recv().is_err(), "the old grow is dropped");
        task.abort();
    }

    /// A node the owner did not let download serves a model it has whole even with
    /// next to no free disk: what it already holds is never over its budget.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_that_may_not_download_takes_what_it_has_whatever_the_disk() {
        let mut rungs = two_rungs();
        let bottom = &rungs.models[1].store;
        bottom.import_file(&rungs.dir.path().join(TINY)).unwrap();
        for model in &mut rungs.models {
            model.download = false;
        }
        rungs.accepts.store(0b10, Ordering::Relaxed);
        let dial = dial_of(ROOMY);
        dial.disk.store(1, Ordering::Relaxed);
        let (task, mut steps, ..) = start_ladder(&rungs, dial, &[], quick_waits()).await;
        let grown = switches_to(&mut steps, TINY).await;
        let layout = tiny_layout();
        assert_eq!(
            choose::pieces(&layout, &grown),
            choose::pieces(&layout, &whole(&layout))
        );
        assert!(rungs.models[1].store.has_node_pieces(), "none of it went");
        task.abort();
    }

    /// Whether an observer of the node at `addr` hears nothing held by `peer`: not
    /// a single announcement of holdings for two seconds after meeting it.
    async fn announces_nothing(addr: &Multiaddr, peer: PeerId) -> bool {
        let (_observer, mut observed) =
            iamule_net::spawn(loopback(vec![addr.clone().with(Protocol::P2p(peer))])).unwrap();
        let mut table = PeerTable::new();
        timeout(Duration::from_secs(20), async {
            while !table.peers().any(|(p, _)| *p == peer) {
                table.apply(&observed.recv().await.expect("the observer runs"));
            }
        })
        .await
        .expect("the observer meets the node");
        let heard = timeout(Duration::from_secs(2), async {
            loop {
                if table
                    .peers()
                    .any(|(p, e)| *p == peer && matches!(e.holdings, Some(Some(_))))
                {
                    return;
                }
                table.apply(&observed.recv().await.expect("the observer runs"));
            }
        })
        .await;
        heard.is_err()
    }

    /// Without permission and with nothing reviewed yet the node is on the network and
    /// offers nothing; it serves a rung as soon as it is accepted.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_serves_a_rung_accepted_while_it_runs() {
        let mut rungs = two_rungs();
        rungs.accepts.store(0, Ordering::Relaxed);
        for model in &mut rungs.models {
            model.download = false;
        }
        // The bottom rung is on disk, as a finished review leaves it.
        rungs.models[1]
            .store
            .import_file(&rungs.dir.path().join(TINY))
            .unwrap();
        let (task, mut steps, node, addr) =
            start_ladder(&rungs, dial_of(ROOMY), &[], quick_waits()).await;
        assert!(announces_nothing(&addr, node.peer_id()).await);
        assert!(steps.try_recv().is_err());
        rungs.accepts.fetch_or(0b10, Ordering::Relaxed);
        let grown = switches_to(&mut steps, TINY).await;
        assert_eq!(grown.model, TINY);
        let heard = heard_from(&addr, node.peer_id(), |h| h.model == TINY).await;
        assert_eq!(heard.accepts, 0b10);
        task.abort();
    }

    /// The review is held on purpose: the node is on the network all the same, and
    /// serves the model once the review gets to read it.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_node_is_connected_while_the_review_waits() {
        let mut rungs = two_rungs();
        rungs.accepts.store(0, Ordering::Relaxed);
        for model in &mut rungs.models {
            model.download = false;
        }
        let bytes = std::fs::read(rungs.dir.path().join(TINY)).unwrap();
        let library = crate::local_gguf::library_with(&bytes);
        let own = tempfile::tempdir().unwrap();
        let shelf = Shelf {
            roots: vec![std::fs::canonicalize(library.path()).unwrap()],
            own: Some(own.path().to_path_buf()),
            done: Arc::default(),
        };
        let lock = crate::local_gguf::review_lock(own.path()).unwrap();
        lock.lock().unwrap();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let (task, mut steps, node, addr) = start_ladder_with(
            &rungs,
            dial_of(ROOMY),
            None,
            &[],
            quick_waits(),
            peers.clone(),
        )
        .await;
        let review = Review {
            stores: rungs.models.iter().map(|m| m.store.clone()).collect(),
            shelf: shelf.clone(),
            ladder: Some((
                rungs.ladder.clone(),
                rungs.accepts.clone(),
                rungs.current.clone(),
            )),
            ceiling: None,
            every: crate::review::EVERY,
            progress: own.path().join("review.json"),
        };
        let _running = review.start(peers).unwrap();
        assert!(announces_nothing(&addr, node.peer_id()).await);
        assert_eq!(shelf.done.load(Ordering::Relaxed), 0);
        lock.unlock().unwrap();
        switches_to(&mut steps, TINY).await;
        assert_eq!(shelf.done.load(Ordering::Relaxed), bytes.len() as u64);
        task.abort();
    }

    /// The free disk falls between two samples of a node that may download: what
    /// it holds in RAM is not let go for it, the disk bounds only what is taken.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_fall_in_free_disk_between_samples_lets_no_ram_piece_go() {
        let rungs = two_rungs();
        rungs.models[1]
            .store
            .import_file(&rungs.dir.path().join(TINY))
            .unwrap();
        rungs.accepts.store(0b10, Ordering::Relaxed);
        let dial = dial_of(ROOMY);
        let (task, mut steps, ..) = start_ladder(&rungs, dial.clone(), &[], quick_waits()).await;
        let grown = switches_to(&mut steps, TINY).await;
        let layout = tiny_layout();
        assert_eq!(
            choose::pieces(&layout, &grown),
            choose::pieces(&layout, &whole(&layout))
        );
        // Almost no disk from the next sample on.
        dial.disk.store(1, Ordering::Relaxed);
        let more = timeout(Duration::from_millis(1500), steps.recv()).await;
        assert!(more.is_err(), "no piece is let go: {more:?}");
        assert!(rungs.models[1].store.has_node_pieces(), "none of it went");
        task.abort();
    }

    /// A node the owner did not let download fetches nothing: not a piece is asked
    /// of the network.
    #[test]
    fn a_node_that_may_not_download_fetches_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let (server, manifest) = tiny_online(&dir);
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        let layout = tiny_layout();
        let pieces = choose::pieces(&layout, &whole(&layout));
        let cancel = Arc::new(AtomicBool::new(false));
        let err = fetch_missing(&store, &pieces, &cancel, false, None, &Why::client()).unwrap_err();
        assert!(format!("{err:#}").contains("did not let"), "{err:#}");
        assert_eq!(server.starts.try_iter().count(), 0);
        assert_eq!(store.disk_bytes(), 0);
    }

    fn row_with(detail: &str) -> crate::transfers::Row {
        transfers::global()
            .rows()
            .into_iter()
            .find(|r| r.detail == detail)
            .unwrap_or_else(|| panic!("no row for {detail}"))
    }

    #[test]
    fn pieces_a_node_may_not_download_show_as_not_allowed() {
        use crate::transfers::{State, StopReason};
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        let layout = tiny_layout();
        let pieces = choose::pieces(&layout, &whole(&layout));
        let cancel = Arc::new(AtomicBool::new(false));
        let why = Why::new(Purpose::Serving, "layers 0..1 (not allowed)");
        fetch_missing(&store, &pieces, &cancel, false, None, &why).unwrap_err();
        let row = row_with("layers 0..1 (not allowed)");
        assert_eq!(row.state, State::Stopped);
        assert_eq!(row.reason, Some(StopReason::NotAllowed));
        assert_eq!(row.purpose, Purpose::Serving);
    }

    #[test]
    fn what_a_node_fetches_for_its_layers_says_which_layers() {
        use crate::transfers::State;
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        let layout = tiny_layout();
        let pieces = choose::pieces(&layout, &whole(&layout));
        let cancel = Arc::new(AtomicBool::new(false));
        let why = Why::new(Purpose::Serving, "layers 0..2 (fetched)");
        fetch_missing(&store, &pieces, &cancel, true, None, &why).unwrap();
        let row = row_with("layers 0..2 (fetched)");
        assert_eq!((row.purpose, row.state), (Purpose::Serving, State::Done));
    }

    #[test]
    fn a_local_exact_copy_fetches_no_piece_from_the_network() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (server, manifest) = online(&path);
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        let layout = tiny_layout();
        let pieces = choose::pieces(&layout, &whole(&layout));
        let cancel = Arc::new(AtomicBool::new(false));
        let library = crate::local_gguf::library_with(&std::fs::read(&path).unwrap());
        crate::local_gguf::with_root(library.path(), || {
            fetch_missing(&store, &pieces, &cancel, false, None, &Why::client()).unwrap()
        });
        assert!(pieces.iter().all(|id| store.has(id)));
        assert_eq!(server.starts.try_iter().count(), 0);
    }

    /// Changing models stops the hashing of the copy too: that is no reason to
    /// download, and nothing is noted about the copy.
    #[test]
    fn a_cancelled_fetch_stops_reading_the_local_copy() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (server, manifest) = online(&path);
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        let layout = tiny_layout();
        let pieces = choose::pieces(&layout, &whole(&layout));
        let cancel = Arc::new(AtomicBool::new(true));
        let library = crate::local_gguf::library_with(&std::fs::read(&path).unwrap());
        let stopped = crate::local_gguf::with_root(library.path(), || {
            fetch_missing(&store, &pieces, &cancel, true, None, &Why::client()).unwrap_err()
        });
        assert!(stopped.is::<Stopped>(), "{stopped:#}");
        assert_eq!(store.found_copy(), None, "the search is left to be done");
        assert_eq!(server.starts.try_iter().count(), 0);
        assert!(!pieces.iter().any(|id| store.has(id)));
        cancel.store(false, Ordering::Relaxed);
        crate::local_gguf::with_root(library.path(), || {
            fetch_missing(&store, &pieces, &cancel, true, None, &Why::client()).unwrap()
        });
        assert!(pieces.iter().all(|id| store.has(id)));
        assert_eq!(server.starts.try_iter().count(), 0);
    }

    /// A copy not verified yet takes minutes to read: the node says so.
    #[test]
    fn loading_says_it_is_reading_the_copy_of_this_pc() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (_server, manifest) = online(&path);
        let layout = tiny_layout();
        let pieces = choose::pieces(&layout, &whole(&layout));
        let cancel = Arc::new(AtomicBool::new(false));
        let library = crate::local_gguf::library_with(&std::fs::read(&path).unwrap());
        let told = |store: &str| {
            let store = PieceStore::open(dir.path().join(store), manifest).unwrap();
            let mut phases = Vec::new();
            let telling = |phase| phases.push(phase);
            let why = Why::client();
            fetch_missing_telling(&store, &pieces, &cancel, &true.into(), None, &why, telling)
                .unwrap();
            phases
        };
        crate::local_gguf::with_root(library.path(), || {
            assert_eq!(told("unread"), [Startup::Reviewing]);
            // Its mark now vouches for the copy.
            assert_eq!(told("verified"), []);
        });
        assert_eq!(told("elsewhere"), [Startup::Downloading]);
    }

    /// A round that ends must not leave a thread reading, or waiting to read.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dropped_adjuster_stops_what_its_load_reads() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let pieces = dir.path().join("pieces");
        let store = Arc::new(PieceStore::open(pieces, manifest).unwrap());
        let never = AtomicBool::new(false);
        let _held = crate::local_import::Import::begin(store.dir(), "another reader", &never);
        let dial = Arc::new(Dial::default());
        dial.free.store(ROOMY, Ordering::Relaxed);
        dial.own.store(1000, Ordering::Relaxed);
        let auto = Auto {
            served: Served::from_store(manifest, store.clone(), true),
            meter: dial,
            gpu: None,
            timing: quick(),
            watch: None,
            ladder: None,
        };
        let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
        listening_addr(&mut events).await.unwrap();
        let worker_dir = tempfile::tempdir().unwrap();
        let (worker, _) = tiny_worker(&worker_dir);
        let task = tokio::spawn(adjust(
            auto,
            node,
            Arc::new(Mutex::new(PeerTable::new())),
            worker.jobs.clone(),
            Arc::new(std::sync::RwLock::new(Arc::new(Held::nothing()))),
        ));
        // Long enough for the first grow to be waiting for the other reader.
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert!(!task.is_finished());
        task.abort();
        let _ = task.await;
        timeout(Duration::from_secs(10), async {
            while Arc::strong_count(&store) > 1 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the load stops waiting");
    }

    /// After making room, the local copy brings the pieces back without writing
    /// them: the store reads them from the GGUF, so the disk budget still holds.
    #[test]
    fn a_local_copy_after_an_eviction_costs_no_disk() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (server, manifest) = online(&path);
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        let layout = tiny_layout();
        let all = choose::pieces(&layout, &whole(&layout));
        let first = *all.iter().next().unwrap();
        let wanted: BTreeSet<PieceId> = [first].into();
        let cancel = Arc::new(AtomicBool::new(false));
        let library = crate::local_gguf::library_with(&std::fs::read(&path).unwrap());
        // An older node's copied pieces, evicted to make room.
        store.import_file(&path).unwrap();
        store.evict_until(0, &BTreeSet::new()).unwrap();
        assert_eq!(store.disk_bytes(), 0);
        crate::local_gguf::with_root(library.path(), || {
            fetch_missing(&store, &wanted, &cancel, false, None, &Why::client()).unwrap();
        });
        assert!(store.has(&first));
        assert_eq!(store.disk_bytes(), 0, "nothing is written back");
        assert_eq!(server.starts.try_iter().count(), 0);
    }

    // ---- Real models ----

    fn dense_path() -> PathBuf {
        std::env::var_os("IAMULE_TEST_MODEL").map_or_else(
            || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-4B-Q4_K_M.gguf"),
            PathBuf::from,
        )
    }

    const MB: u64 = 1 << 20;

    /// Loads `layers` (with every expert) of the model at `path` as a node would,
    /// and prints the real memory it took per byte of its pieces, after loading and
    /// after warming up. Returns the factor after warming up.
    fn rss_factor(path: &Path, layers: Range<usize>) -> f64 {
        let content = gguf_file::Content::read(&mut std::fs::File::open(path).unwrap()).unwrap();
        let layout = Layout::from_headers(&[content]).unwrap();
        let tramo = tramo(
            layers.start as u32..layers.end as u32,
            true,
            0..layout.experts,
        );
        let pieces = choose::bytes(&layout, &holding(vec![tramo.clone()]));
        let before = memory::own_ram().unwrap();
        let held = Held::trunk(stage(path, layers.clone(), 0..layout.experts, false));
        let loaded = memory::own_ram().unwrap();
        held.warm_up(None).unwrap();
        let warm = memory::own_ram().unwrap();
        let factor = |own: u64| own.saturating_sub(before) as f64 / pieces as f64;
        eprintln!(
            "{}: layers {layers:?}, {} MB of pieces; own {} MB before, {} MB loaded \
             (factor {:.2}), {} MB warmed up (factor {:.2})",
            path.file_name().unwrap().to_string_lossy(),
            pieces / MB,
            before / MB,
            loaded / MB,
            factor(loaded),
            warm / MB,
            factor(warm),
        );
        drop(held);
        let after = memory::own_ram().unwrap();
        eprintln!("dropped: own {} MB", after / MB);
        factor(warm)
    }

    /// The real memory per piece byte on the 4-layer cut of Qwen3-30B-A3B, two
    /// layers with all their experts (the default factor for MoE models).
    #[test]
    #[ignore = "needs IAMULE_TEST_MOE (a Qwen3-MoE GGUF)"]
    fn rss_factor_of_the_moe_fixture() {
        let factor = rss_factor(&moe_path(), 0..2);
        assert!((1.0..4.0).contains(&factor), "{factor}");
    }

    /// The same for a dense model: half the layers of Qwen3-4B.
    #[test]
    #[ignore = "needs models/Qwen3-4B-Q4_K_M.gguf"]
    fn rss_factor_of_the_dense_4b() {
        let factor = rss_factor(&dense_path(), 0..18);
        assert!((1.0..4.0).contains(&factor), "{factor}");
    }

    /// What a node of Inkling-2-Mini does with pieces: the cut model goes into a
    /// piece store, `build_held` loads the whole of it from the pieces (every expert
    /// read piece by piece), and the stages answer what the whole stage answers.
    #[test]
    #[ignore = "needs Inkling-2-Mini-first4.gguf in IAMULE_TEST_MODEL"]
    fn inkling2_first4_held_by_a_node_matches_the_whole_stage() {
        let path = std::env::var_os("IAMULE_TEST_MODEL").map_or_else(
            || {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../models/Inkling-2-Mini-first4.gguf")
            },
            PathBuf::from,
        );
        let sha = crate::models::sha256_hex(&path).unwrap();
        let spec = SourceSpec {
            path: &path,
            format: SourceFormat::Gguf,
            url: String::new(),
            name: String::new(),
            sha256: sha,
        };
        let manifest: &'static Manifest = Box::leak(Box::new(
            manifest::generate("Inkling-2-Mini-first4.gguf", &[spec]).unwrap(),
        ));
        let dir = tempfile::tempdir().unwrap();
        let store = PieceStore::open(dir.path().join("pieces"), manifest).unwrap();
        store.import_file(&path).unwrap();
        let layout = manifest.layout(&store.headers().unwrap()).unwrap();
        assert!(layout.is_loop());

        let all = whole(&layout);
        let placement = Placement::of(&layout, &all, 0);
        assert_eq!(placement.cpu, 0..layout.layers);
        let config = ModelConfig::read(&path).unwrap();
        let old = Held::helper(ExpertBank::default(), config.hidden_size);
        let at = (&all, &placement);
        let held = build_held(&store, &layout, at, None, &old, None, &mut |_| {}).unwrap();
        assert_eq!(held.trunk.len(), 1);

        let load = |spec: StageSpec| {
            Stage::load(
                &mut iamule_model::GgufFile::open(&path).unwrap(),
                spec,
                &Device::Cpu,
            )
            .unwrap()
        };
        let ends = load(StageSpec {
            layers: 0..0,
            embed: true,
            head: true,
            experts: 0..0,
        });
        // Four greedy tokens, the trunk being whatever `run` does with the hidden rows.
        type Trunk<'a> = Box<dyn FnMut(&candle_core::Tensor, usize) -> candle_core::Tensor + 'a>;
        let greedy = |mut run: Trunk<'_>| {
            let (mut fed, mut offset, mut out) = (vec![1u32, 2, 3, 4, 5, 6], 0, Vec::new());
            for _ in 0..4 {
                let hidden = run(&ends.embed(&fed).unwrap(), offset);
                offset += fed.len();
                let next = *ends.predict(&hidden).unwrap().last().unwrap();
                out.push(next);
                fed = vec![next];
            }
            out
        };
        let whole_stage = load(StageSpec::full(&config));
        let mut cache = whole_stage.new_cache();
        let want = greedy(Box::new(|hidden, offset| {
            whole_stage
                .forward(hidden, offset, &mut cache, &NoExperts)
                .unwrap()
        }));
        drop(whole_stage);
        let node = &held.trunk[0];
        let mut cache = node.new_cache();
        let got = greedy(Box::new(|hidden, offset| {
            node.forward(hidden, offset, &mut cache, &NoExperts)
                .unwrap()
        }));
        assert_eq!(got, want);
    }

    /// The process's own memory, and a pool of RAM it shares with the rest of the
    /// PC: what the pool does not take is free.
    struct Pool(AtomicU64);

    impl Meter for Pool {
        fn free_ram(&self) -> Result<u64> {
            Ok(self
                .0
                .load(Ordering::Relaxed)
                .saturating_sub(memory::own_ram()?))
        }
        fn own_ram(&self) -> Result<u64> {
            memory::own_ram()
        }
        fn free_disk(&self, _: &Path) -> Result<u64> {
            Ok(1 << 40)
        }
        fn total_ram(&self) -> Result<u64> {
            Ok(self.0.load(Ordering::Relaxed))
        }
    }

    /// An automatic node of Qwen3-4B, its store filled from the local copy: it
    /// takes what 3 GB of free RAM beyond the coordinator reserve allows
    /// (correcting itself if it overshoots before its factor is measured), and when
    /// the PC needs that memory back it announces less, swaps, and its real memory goes down.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs models/Qwen3-4B-Q4_K_M.gguf"]
    async fn an_auto_node_of_the_4b_gives_real_memory_back() {
        let _ = tracing_subscriber::fmt()
            .with_env_filter("iamule=info")
            .with_test_writer()
            .try_init();
        let dir = tempfile::tempdir().unwrap();
        let manifest = Manifest::builtin(crate::models::ModelId::Qwen3_4b);
        let store = Arc::new(PieceStore::open(dir.path().join("pieces"), manifest).unwrap());
        let started = Instant::now();
        {
            let store = store.clone();
            tokio::task::spawn_blocking(move || store.import_file(&dense_path()))
                .await
                .unwrap()
                .unwrap();
        }
        eprintln!("store filled in {:?}", started.elapsed());
        let layout = manifest.layout(&store.headers().unwrap()).unwrap();
        let start = memory::own_ram().unwrap();
        // A lone node hosts the coordinator, whose reserve comes off the free RAM
        // before any piece: the pool leaves 3 GB on top of it.
        let coordinator =
            crate::ladder::Rung::builtin(crate::models::ModelId::Qwen3_4b).coordinator;
        let pool = Arc::new(Pool(AtomicU64::new(start + coordinator + 3072 * MB)));
        let (watch, mut steps) = mpsc::unbounded_channel();
        let auto = Auto {
            served: Served::from_store(manifest, store, true),
            meter: pool.clone(),
            gpu: None,
            timing: Timing {
                startup: Duration::ZERO..Duration::from_millis(10),
                sample_every: Duration::from_millis(250),
                hysteresis: Hysteresis::with_waits(
                    Duration::from_secs(1),
                    Duration::from_secs(1),
                    0,
                ),
                retry: Duration::from_secs(5),
                ..Timing::default()
            },
            watch: Some(watch),
            ladder: None,
        };
        let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
        listening_addr(&mut events).await.unwrap();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let rtt = Arc::new(AtomicU64::new(0));
        let task = tokio::spawn(serve_auto(auto, node.clone(), events, rtt, peers));

        // Every step until none comes for `quiet`.
        let settle = async |steps: &mut mpsc::UnboundedReceiver<Step>, quiet: Duration| {
            let mut seen = Vec::new();
            while let Ok(step) = timeout(quiet, steps.recv()).await {
                seen.push(step.expect("the node is running"));
            }
            seen
        };
        let first = timeout(Duration::from_secs(300), steps.recv())
            .await
            .unwrap()
            .unwrap();
        let mut seen = vec![first];
        seen.extend(settle(&mut steps, Duration::from_secs(10)).await);
        for step in &seen {
            eprintln!("step: {step:?}");
        }
        // Grows first (swap, then announce); any later shrink announces first.
        let Step::Swapped(grown) = &seen[0] else {
            panic!("it swaps first: {seen:?}");
        };
        assert_eq!(seen[1], Step::Announced(grown.clone()));
        for pair in seen[2..].chunks(2) {
            let [Step::Announced(a), Step::Swapped(b)] = pair else {
                panic!("a shrink announces, then swaps: {seen:?}");
            };
            assert_eq!(a, b);
        }
        // What it holds once settled: the last thing it said or swapped in.
        let (Step::Swapped(now) | Step::Announced(now)) = seen.last().unwrap() else {
            panic!("only grows and shrinks here: {seen:?}");
        };
        let held = choose::bytes(&layout, now);
        let grown_own = memory::own_ram().unwrap();
        eprintln!(
            "settled on {} ({} MB of pieces): own {} MB -> {} MB, factor {:.2}",
            describe(Some(now)),
            held / MB,
            start / MB,
            grown_own / MB,
            (grown_own - start) as f64 / held as f64
        );
        assert!(held > 0);

        // Another program takes the free RAM and then some: the pool shrinks to
        // what the node takes now.
        let squeezed = Instant::now();
        pool.0.store(grown_own, Ordering::Relaxed);
        let step = timeout(Duration::from_secs(60), steps.recv())
            .await
            .unwrap();
        let Some(Step::Announced(kept)) = step else {
            panic!("it announces first: {step:?}");
        };
        let step = timeout(Duration::from_secs(60), steps.recv())
            .await
            .unwrap();
        assert_eq!(step, Some(Step::Swapped(kept.clone())));
        let took = squeezed.elapsed();
        let kept_bytes = choose::bytes(&layout, &kept);
        assert!(kept_bytes < held, "{kept_bytes} of {held}");
        tokio::time::sleep(Duration::from_secs(1)).await;
        let after = memory::own_ram().unwrap();
        eprintln!(
            "shrank to {} ({} MB of pieces) {took:?} after the squeeze: own {} MB -> {} MB",
            describe(Some(&kept)),
            kept_bytes / MB,
            grown_own / MB,
            after / MB
        );
        // At least what the dropped pieces' bytes are is back.
        let dropped = held - kept_bytes;
        assert!(after + dropped < grown_own, "{after} {dropped} {grown_own}");
        task.abort();
    }

    // ---- A node with a GPU (design 5.2 and 5.3) ----

    /// The tiny dense model of `layers` layers: its layout.
    fn dense_layout(layers: u32) -> Layout {
        let bytes = tiny_dense_gguf_of(layers);
        let content = gguf_file::Content::read(&mut std::io::Cursor::new(&bytes)).unwrap();
        Layout::from_headers(&[content]).unwrap()
    }

    /// The tiny dense model of `layers` layers in `dir` as `TINY`, behind a test server,
    /// with its manifest and layout.
    fn dense_online(dir: &tempfile::TempDir, layers: u32) -> (Server, &'static Manifest, Layout) {
        let path = dir.path().join(TINY);
        std::fs::write(&path, tiny_dense_gguf_of(layers)).unwrap();
        let (server, manifest) = online(&path);
        (server, manifest, dense_layout(layers))
    }

    /// The free RAM that leaves a node taking 1000 bytes a piece budget of at least
    /// `pieces`, at the default factor of a dense model (2.4).
    fn free_for_dense(pieces: u64) -> u64 {
        ((1000 + pieces * 12 / 5) as f64 / memory::SHARE) as u64 + 2 - 1000
    }

    /// GPU readings of free memory that gives a node taking nothing there a room of at
    /// least `pieces` piece bytes (at the GPU's factor, 1.2, next to the reserve for
    /// caches).
    fn gpu_for(pieces: u64) -> Arc<Dial> {
        let dial = Arc::new(Dial::default());
        let weights = 1.0 - memory::CACHE_RESERVE;
        let free = (pieces * 6 / 5) as f64 / memory::shares().gpu_fraction() / weights;
        dial.free.store(free as u64 + 2, Ordering::Relaxed);
        dial
    }

    /// The first layers of the trunk that fit in the GPU's room go there, the rest to
    /// the CPU. Without experts, the middle run is empty at the end of what did fit.
    #[test]
    fn the_first_layers_that_fit_go_to_the_gpu() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let all = whole(&layout);
        let at = |room| Placement::of(&layout, &all, room);
        let placed = |gpu, gpu_trunk, cpu| Placement {
            gpu,
            gpu_trunk,
            cpu,
        };
        assert_eq!(at(0), placed(0..0, 0..0, 0..4));
        assert_eq!(at(layer * 3 / 2), placed(0..1, 1..1, 1..4));
        assert_eq!(at(layer * 4), placed(0..4, 4..4, 4..4));
        assert_eq!(at(layer * 3 / 2).gpu_bytes(&layout, &all), layer);
        let middle = holding(vec![tramo(1..3, true, 0..0)]);
        assert_eq!(
            Placement::of(&layout, &middle, layer * 3 / 2),
            placed(1..2, 2..2, 2..3)
        );
        assert_eq!(
            Placement::of(&layout, &holding(vec![]), layer),
            Placement::default()
        );
    }

    /// All trunk pieces go to the GPU first; only then do the experts the trunk holds
    /// go there, whole layers at a time.
    #[test]
    fn placement_puts_every_trunk_on_the_gpu_before_any_experts() {
        let layout = tiny_layout();
        let all = whole(&layout);
        let trunk =
            |layers: Range<u32>| choose::bytes(&layout, &holding(vec![tramo(layers, true, 0..0)]));
        let experts = |layers: Range<u32>| {
            choose::bytes(
                &layout,
                &holding(vec![tramo(layers, false, 0..TINY_EXPERTS)]),
            )
        };
        let at = |room| Placement::of(&layout, &all, room);
        let placed = |gpu, gpu_trunk, cpu| Placement {
            gpu,
            gpu_trunk,
            cpu,
        };
        // Room for both trunks and one layer's experts: layer 0 is whole there.
        assert_eq!(at(trunk(0..2) + experts(0..1)), placed(0..1, 1..2, 2..2));
        // Room for one trunk only: no experts fit, but that trunk still runs on the GPU.
        assert_eq!(at(trunk(0..1)), placed(0..0, 0..1, 1..2));
        assert_eq!(at(trunk(0..2) + experts(0..2)), placed(0..2, 2..2, 2..2));
    }

    /// The GPU takes the trunk pieces of `gpu_trunk` and, on top of them, the experts
    /// of the whole layers in `gpu`.
    #[test]
    fn gpu_bytes_count_the_trunk_pieces_and_the_experts_on_the_gpu() {
        let layout = tiny_layout();
        let all = whole(&layout);
        let trunk =
            |layers: Range<u32>| choose::bytes(&layout, &holding(vec![tramo(layers, true, 0..0)]));
        let experts = |layers: Range<u32>| {
            choose::bytes(
                &layout,
                &holding(vec![tramo(layers, false, 0..TINY_EXPERTS)]),
            )
        };
        let placed = Placement {
            gpu: 0..1,
            gpu_trunk: 1..2,
            cpu: 2..2,
        };
        assert_eq!(
            placed.gpu_bytes(&layout, &all),
            trunk(0..1) + experts(0..1) + trunk(1..2)
        );
    }

    /// Nothing of the network covered, everything in `mine`, a node with `own` memory
    /// and `gpu` piece bytes of room on its GPU.
    fn alone_with<'a>(
        layout: &'a Layout,
        coverage: &'a Coverage,
        mine: &'a Holdings,
        own: u64,
        gpu: u64,
    ) -> Situation<'a> {
        Situation {
            layout,
            model: TINY,
            me: PeerId::random(),
            coverage,
            taking: coverage,
            rivals: &[],
            mine,
            footprint: Footprint::new(1000, false),
            own,
            caches: 0,
            droppable: 0,
            disk: u64::MAX,
            disk_work: 0,
            reserve: Reserve::default(),
            gpu,
        }
    }

    /// The piece bytes a lone node (nothing on the network) grows to on `target`, with
    /// `cache_per_piece` reserved for caches and `coordinator` bytes to coordinate.
    fn grown_alone(layout: &Layout, target: u64, cache_per_piece: f64, coordinator: u64) -> u64 {
        let coverage = Coverage::from_network(layout, TINY, std::iter::empty());
        let nothing = holding(vec![]);
        let alone = Situation {
            reserve: Reserve {
                cache_per_piece,
                coordinator,
                ..Default::default()
            },
            ..alone_with(layout, &coverage, &nothing, 1000, 0)
        };
        match decide(Adjust::Grow(target), &alone) {
            Change::Grow(want) => choose::bytes(layout, &want),
            other => panic!("{other:?}"),
        }
    }

    /// A node that covers the model alone keeps room for the caches of the
    /// conversations the network reserves: fewer pieces, each with its cache.
    #[test]
    fn a_node_covering_the_model_keeps_room_for_its_caches() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let footprint = Footprint::new(1000, false);
        // Room for the whole model, a few bytes of rounding over.
        let target = 1000 + footprint.real(4 * layer) + 16;
        let plain = grown_alone(&layout, target, 0.0, 0);
        assert_eq!(plain, 4 * layer);
        let cache_per_piece = 1.0;
        let reserved = grown_alone(&layout, target, cache_per_piece, 0);
        assert!(reserved < plain, "{reserved} of {plain}");
        // What the target leaves next to the process and the pieces holds their caches.
        let cache_memory = footprint.cache_memory(target, reserved);
        assert!(
            cache_memory as f64 >= cache_per_piece * reserved as f64 - 1.0,
            "{cache_memory} of cache for {reserved} piece bytes"
        );
    }

    /// The reserve for caches is for duplicates to give back, never the only copy of a
    /// piece: over the reserving budget but within the other one, a node holding sole
    /// copies holds them; holding duplicates too, those go.
    #[test]
    fn the_reserve_gives_back_duplicates_and_never_a_sole_copy() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let footprint = Footprint::new(1000, false);
        let target = 1000 + footprint.real(4 * layer) + 16;
        let all = holding(vec![tramo(0..4, true, 0..0)]);
        let situation = |coverage: &'static Coverage| Situation {
            reserve: Reserve {
                cache_per_piece: 1.0,
                ..Default::default()
            },
            ..alone_with(&layout, coverage, &all, 1000 + footprint.real(4 * layer), 0)
        };
        // Nobody else holds anything: all four layers are sole copies.
        let nobody: &'static Coverage = Box::leak(Box::new(Coverage::from_network(
            &layout,
            TINY,
            std::iter::empty(),
        )));
        let reserving = footprint.piece_budget_reserving(target, 0, 1.0);
        assert!(reserving < 4 * layer && reserving >= layer, "{reserving}");
        assert_eq!(
            decide(Adjust::Grow(target), &situation(nobody)),
            Change::Hold
        );
        // Another node holds layers 2..4: those duplicates go, the sole copies stay.
        let others = [holding(vec![tramo(2..4, true, 0..0)])];
        let shared: &'static Coverage = Box::leak(Box::new(Coverage::from_network(
            &layout,
            TINY,
            others.iter(),
        )));
        let Change::Shrink(kept) = decide(Adjust::Grow(target), &situation(shared)) else {
            panic!("the duplicates go");
        };
        let kept = choose::pieces(&layout, &kept);
        let sole = choose::pieces(&layout, &holding(vec![tramo(0..2, true, 0..0)]));
        assert!(sole.is_subset(&kept), "{kept:?}");
        assert!(kept.len() < choose::pieces(&layout, &all).len());
    }

    /// The node that hosts the coordinator takes less: its bytes come out of the
    /// target before the pieces are shared out.
    #[test]
    fn the_coordinator_host_keeps_room_to_coordinate() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let footprint = Footprint::new(1000, false);
        let target = 1000 + footprint.real(4 * layer) + 16;
        let coordinator = footprint.real(2 * layer);
        let took = grown_alone(&layout, target, 0.0, coordinator);
        // Four layers without it, two less with it: `coordinator / factor` of pieces.
        assert_eq!(took, 2 * layer);
        assert!(footprint.cache_memory(target, took) >= coordinator);
        // With the caches reserved too, both are left: the coordinator and the caches.
        let both = grown_alone(&layout, target, 0.5, coordinator);
        assert!(both < took);
        let left = footprint.cache_memory(target, both);
        assert!(left as f64 >= coordinator as f64 + 0.5 * both as f64 - 1.0);
    }

    /// The coordinator it holds counts once: loaded, its bytes are in the caches and in
    /// the reserve, and the host decides what it did before loading it.
    #[test]
    fn a_loaded_coordinator_is_not_counted_twice() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let footprint = Footprint::new(1000, false);
        let target = 1000 + footprint.real(4 * layer) + 16;
        let coordinator = footprint.real(layer);
        let coverage = Coverage::from_network(&layout, TINY, std::iter::empty());
        let nothing = holding(vec![]);
        let grown = |loaded: u64| {
            let s = Situation {
                reserve: Reserve {
                    coordinator,
                    coordinating: loaded,
                    ..Default::default()
                },
                caches: loaded,
                ..alone_with(&layout, &coverage, &nothing, 1000 + loaded, 0)
            };
            match decide(Adjust::Grow(target), &s) {
                Change::Grow(want) => choose::bytes(&layout, &want),
                other => panic!("{other:?}"),
            }
        };
        assert_eq!(grown(coordinator), grown(0));
    }

    /// The role of host is remembered for the model it was held for only.
    #[test]
    fn the_host_role_is_forgotten_when_the_model_changes() {
        let hosted = ("a.gguf".to_string(), true);
        assert!(was_host(Some(&hosted), "a.gguf"));
        assert!(!was_host(Some(&hosted), "b.gguf"));
        assert!(!was_host(Some(&("a.gguf".to_string(), false)), "a.gguf"));
        assert!(!was_host(None, "a.gguf"));
    }

    /// Nodes that start empty together each count themselves the largest before they
    /// see one another: the role must not stick until the node serves, or they would
    /// all stay hosts. Once it serves, a peer within a tenth does not take it.
    #[test]
    fn nodes_that_start_empty_together_end_with_one_host() {
        let ram = 100 * OFFER_UNIT; // whole units, so that a peer can announce the same
        let (me, peer) = (PeerId::random(), PeerId::random());
        let (me, peer) = (me.max(peer), me.min(peer)); // the peer wins a tie
        let peer_with = |bytes: u64| {
            let mut table = PeerTable::new();
            let holdings = Holdings {
                model: "m.gguf".into(),
                tramos: vec![tramo(0..1, true, 0..0)],
                ram: u32::try_from(bytes / OFFER_UNIT).unwrap(),
                ..Default::default()
            };
            hear(&mut table, peer, Some(holdings));
            table
        };
        let mut host = None;
        let alone = PeerTable::new();
        assert!(follow_host(&mut host, &alone, "m.gguf", me, ram, false));
        // It sees a peer with the same RAM and a lower id: the plain largest.
        let table = peer_with(ram);
        assert!(!follow_host(&mut host, &table, "m.gguf", me, ram, false));

        // Serving, it keeps the role against a peer with less than a tenth more.
        let mut host = None;
        assert!(follow_host(&mut host, &alone, "m.gguf", me, ram, true));
        let table = peer_with(ram + ram / 20);
        assert!(follow_host(&mut host, &table, "m.gguf", me, ram, true));
        // But not against one with more than a tenth over it.
        let table = peer_with(ram + ram / 5);
        assert!(!follow_host(&mut host, &table, "m.gguf", me, ram, true));
    }

    /// A node with a GPU takes what its RAM and its GPU hold together; without one,
    /// what its RAM holds.
    #[test]
    fn a_node_with_a_gpu_grows_into_both_memories() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let coverage = Coverage::from_network(&layout, TINY, std::iter::empty());
        let nothing = holding(vec![]);
        // Room in RAM for two layers and a half.
        let target = 1000 + Footprint::new(1000, false).real(layer * 5 / 2);
        let grown = |gpu| match decide(
            Adjust::Grow(target),
            &alone_with(&layout, &coverage, &nothing, 1000, gpu),
        ) {
            Change::Grow(want) => choose::bytes(&layout, &want),
            other => panic!("{other:?}"),
        };
        assert_eq!(grown(0), 2 * layer);
        assert_eq!(grown(2 * layer), 4 * layer);
    }

    /// The GPU takes whole layers: the room left by the last one does not add to the
    /// RAM's budget, or the node plans more RAM than it has.
    #[test]
    fn a_node_with_a_gpu_counts_only_what_the_gpu_takes() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let coverage = Coverage::from_network(&layout, TINY, std::iter::empty());
        let nothing = holding(vec![]);
        let footprint = Footprint::new(1000, false);
        // Room for two layers and three quarters in RAM, for one and a half on the
        // GPU: the half a layer left there cannot hold another one, so no more than
        // two of the RAM's layers fit alongside it.
        let target = 1000 + footprint.real(layer * 11 / 4);
        let gpu = layer * 3 / 2;
        let s = alone_with(&layout, &coverage, &nothing, 1000, gpu);
        let Change::Grow(want) = decide(Adjust::Grow(target), &s) else {
            panic!("with room in both memories it grows");
        };
        let budget = footprint.piece_budget(target, s.caches);
        assert!(
            s.in_ram(&want) <= budget,
            "of {} planned, the GPU takes {} and the RAM takes {} (budget {budget})",
            choose::bytes(&layout, &want),
            Placement::of(&layout, &want, gpu).gpu_bytes(&layout, &want),
            s.in_ram(&want),
        );
        // Deciding again on what it would hold leaves it be: no oscillation.
        let again = alone_with(&layout, &coverage, &want, 1000, gpu);
        assert_eq!(decide(Adjust::Grow(target), &again), Change::Hold);
    }

    /// A trunk lacking some of its experts still runs on the GPU; only the RAM it
    /// truly uses counts against the RAM's budget, however roomy the GPU is.
    #[test]
    fn a_trunk_lacking_experts_uses_the_gpu_for_its_trunk() {
        let layout = tiny_layout();
        let half = TINY_EXPERTS / 2;
        let some = holding(vec![tramo(0..layout.layers, true, 0..half)]);
        let rest = holding(vec![tramo(0..layout.layers, false, half..TINY_EXPERTS)]);
        let coverage = Coverage::from_network(&layout, TINY, [&rest].into_iter());
        let trunk =
            |layers: Range<u32>| choose::bytes(&layout, &holding(vec![tramo(layers, true, 0..0)]));
        let experts = |layers: Range<u32>| {
            choose::bytes(&layout, &holding(vec![tramo(layers, false, 0..half)]))
        };
        // An exact factor keeps the arithmetic of this budget obvious.
        let footprint = Footprint {
            baseline: 1000,
            factor: 1.0,
            guessed: false,
        };
        // The RAM holds the experts it has; the GPU holds just the trunk pieces.
        let own = 1000 + experts(0..layout.layers);
        let target = own;
        let gpu = trunk(0..layout.layers);
        let placed = Placement::of(&layout, &some, gpu);
        assert_eq!(
            placed,
            Placement {
                gpu: 0..0,
                gpu_trunk: 0..layout.layers,
                cpu: layout.layers..layout.layers,
            }
        );
        assert_eq!(placed.gpu_bytes(&layout, &some), gpu);
        let s = Situation {
            footprint,
            ..alone_with(&layout, &coverage, &some, own, gpu)
        };
        // The old `apart` counted the RAM alone here and shed the layers.
        assert_eq!(decide_gpu_shrink(target, &s), (Change::Hold, false));
        let again = Situation {
            footprint,
            ..alone_with(&layout, &coverage, &some, own, gpu)
        };
        assert_eq!(decide(Adjust::Grow(target), &again), Change::Hold);
    }

    /// The GPU short of memory: the layers that leave it go to the RAM if they fit
    /// there; what does not fit goes.
    #[test]
    fn the_layers_that_leave_the_gpu_go_to_ram_if_they_fit() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let coverage = Coverage::from_network(&layout, TINY, std::iter::empty());
        let all = whole(&layout);
        let footprint = Footprint::new(1000, false);
        // Two layers were on the GPU, which has room for one and a half now.
        let own = 1000 + footprint.real(2 * layer);
        let s = alone_with(&layout, &coverage, &all, own, layer * 3 / 2);
        let room = |pieces| 1000 + footprint.real(pieces);
        // Room in RAM for two and three quarters, and for one whole layer on the GPU:
        // the half layer left there is no budget for a third one in RAM.
        let three = holding(vec![tramo(0..3, true, 0..0)]);
        assert_eq!(
            decide_gpu_shrink(room(layer * 11 / 4), &s),
            (Change::Shrink(three.clone()), false)
        );
        let (Change::Shrink(keep), false) = decide_gpu_shrink(room(layer * 5 / 4), &s) else {
            panic!("it sheds what fits nowhere");
        };
        assert_eq!(choose::bytes(&layout, &keep), 2 * layer);
        // Running a disk tramo that leaves no room for them, the tramo goes instead:
        // without it three layers stay (one on the GPU, two in RAM).
        let disk = Situation {
            disk_work: footprint.real(layer),
            ..s
        };
        assert_eq!(
            decide_gpu_shrink(room(layer * 11 / 4), &disk),
            (Change::Shrink(three), true)
        );
    }

    /// The GPU short of memory sheds what others serve, not what they only take: the
    /// coverage it is given is the served one, so a layer another is still fetching is
    /// a sole copy and stays.
    #[test]
    fn a_gpu_shrink_sheds_the_layer_others_serve_and_keeps_the_one_they_take() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let footprint = Footprint::new(1000, false);
        let mine = holding(vec![tramo(0..2, true, 0..0)]);
        // Another node serves layer 0; one more only takes layer 1 (not in the coverage).
        let serving = holding(vec![tramo(0..1, true, 0..0)]);
        let coverage = Coverage::from_network(&layout, TINY, [&serving].into_iter());
        let own = 1000 + footprint.real(2 * layer);
        let s = alone_with(&layout, &coverage, &mine, own, 0);
        let target = 1000 + footprint.real(layer * 5 / 4);
        let (Change::Shrink(keep), false) = decide_gpu_shrink(target, &s) else {
            panic!("it sheds one layer");
        };
        assert_eq!(keep, holding(vec![tramo(1..2, true, 0..0)]));
    }

    /// The RAM goes first, but for the GPU short of memory: then the GPU's memory goes
    /// before the RAM grows (its caches trimmed and a grow too big for it stopped,
    /// even while one is under way), and the RAM's grow is postponed, not lost.
    #[test]
    fn the_gpu_short_of_memory_goes_before_the_ram_grows() {
        use Adjust::{Grow, Hold, Shrink};
        let combine = |ram, on_gpu, due| {
            let c = combine(ram, on_gpu, 7, due);
            (c.adjust, c.by_gpu, c.ram_grow_postponed)
        };
        assert_eq!(combine(Grow(5), Shrink(1), false), (Shrink(7), true, true));
        assert_eq!(combine(Hold, Shrink(1), false), (Shrink(7), true, false));
        // A grow already due waits for the GPU's shrink too, and is not lost.
        assert_eq!(combine(Hold, Shrink(1), true), (Shrink(7), true, true));
        assert_eq!(combine(Hold, Grow(1), true), (Grow(7), true, false));
        assert_eq!(
            combine(Shrink(5), Shrink(1), false),
            (Shrink(5), false, false)
        );
        assert_eq!(
            combine(Shrink(5), Grow(1), false),
            (Shrink(5), false, false)
        );
        assert_eq!(combine(Grow(5), Grow(1), false), (Grow(5), false, false));
        assert_eq!(combine(Hold, Grow(1), false), (Grow(7), true, false));
        assert_eq!(combine(Hold, Hold, true), (Grow(7), false, false));
        assert_eq!(combine(Hold, Hold, false), (Hold, false, false));
    }

    /// The caches on the GPU count apart from its weights: over the target there, they
    /// are trimmed (their memory) and the room of the layers stays. What the node takes
    /// there is never less than what its layers and caches do, whatever the meter says
    /// (it says less when more is free than when the node started).
    /// A node with a GPU configured but no layer of the trunk on it publishes
    /// no GPU cache memory: it would outlive the layers that left.
    #[test]
    fn no_gpu_cache_memory_is_published_without_a_gpu_trunk() {
        let dial = Arc::new(Dial::default());
        let side = GpuSide {
            device: Device::Cpu,
            meter: dial.clone(),
            dense_only: false,
        };
        let gpu = GpuMemory::new(side, &Hysteresis::new());
        let read = (1u64 << 30, 1u64 << 28);
        assert!(gpu_cache_memory(Some(&gpu), Some(read), false, false).is_none());
        assert!(gpu_cache_memory(Some(&gpu), None, true, false).is_none());
        assert!(gpu_cache_memory(None, Some(read), true, false).is_none());
        let sent = gpu_cache_memory(Some(&gpu), Some(read), true, false).unwrap();
        assert_eq!((sent.own, sent.trim), (read.1, false));
    }

    #[test]
    fn the_caches_on_the_gpu_never_make_its_layers_leave() {
        let dial = Arc::new(Dial::default());
        let side = GpuSide {
            device: Device::Cpu,
            meter: dial.clone(),
            dense_only: false,
        };
        let mut gpu = GpuMemory::new(side, &Hysteresis::new());
        let gb = 1u64 << 30;
        // 2 GB of pieces there and 3 GB of caches, 0.5 GB free: over its target.
        let weights = Footprint::on_gpu(0).real(2 * gb);
        dial.free.store(gb / 2, Ordering::Relaxed);
        dial.own.store(weights + 3 * gb, Ordering::Relaxed);
        gpu.caches = 3 * gb;
        let read = gpu.readings(2 * gb).unwrap();
        assert!(read.1 > gpu.target(read));
        assert!(gpu.room_of(read, 2 * gb) >= 2 * gb);
        dial.own.store(0, Ordering::Relaxed);
        assert_eq!(gpu.readings(2 * gb).unwrap().1, weights + 3 * gb);
    }

    /// A node with a GPU takes what its RAM and its GPU hold together, and runs the
    /// first layers that fit on the GPU, the others in RAM (here the GPU is the CPU).
    #[tokio::test(flavor = "multi_thread")]
    async fn a_mixed_node_runs_on_its_gpu_the_layers_that_fit_and_the_rest_in_ram() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, layout) = dense_online(&dir, 4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let free = free_for_dense(layer * 7 / 4);
        let gpu = Some(gpu_for(layer * 3 / 2));
        let mut n = DiskNode::start_with(&dir, manifest, free, quick(), None, &[], gpu).await;
        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        // The GPU takes one whole layer; the half layer of room it leaves is no budget
        // for a second one in RAM.
        assert_eq!(choose::bytes(&layout, &grown), 2 * layer, "{grown:?}");
        let trunk = grown.tramos[0].layers.start as usize;
        assert_eq!(
            n.trunk_parts(),
            vec![trunk..trunk + 1, trunk + 1..trunk + 2]
        );
        assert_eq!(n.next().await, Step::Announced(grown));
    }

    /// A node of a model with experts and a GPU takes what its RAM and its GPU hold
    /// together, and runs the first whole layers that fit on the GPU (here the GPU is
    /// the CPU), the others in RAM.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_mixed_node_of_a_model_with_experts_runs_whole_layers_on_its_gpu() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let layer = choose::layer_bytes(&layout, 0..1);
        // Room in RAM for one layer and a quarter, on the GPU for one and a half.
        let free = free_for(layer * 5 / 4);
        let gpu = Some(gpu_for(layer * 3 / 2));
        let mut n = DiskNode::start_with(&dir, manifest, free, quick(), None, &[], gpu).await;
        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(grown.tramos, whole(&layout).tramos, "{grown:?}");
        assert_eq!(n.trunk_parts(), vec![0..1, 1..2]);
        assert_eq!(n.next().await, Step::Announced(grown));
    }

    /// With room for every trunk piece and one layer's experts on the "GPU" (the CPU
    /// here), the node loads that layer whole and keeps the other layer's experts in
    /// RAM (`Held::extra`).
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_puts_its_trunk_on_the_gpu_and_some_experts_in_ram() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let trunk =
            |layers: Range<u32>| choose::bytes(&layout, &holding(vec![tramo(layers, true, 0..0)]));
        let experts = |layers: Range<u32>| {
            choose::bytes(
                &layout,
                &holding(vec![tramo(layers, false, 0..TINY_EXPERTS)]),
            )
        };
        let free = free_for(experts(0..layout.layers));
        let room = trunk(0..layout.layers) + experts(0..1);
        // `gpu_for` rounds its readings down a little: ask for a margin that still
        // leaves the second layer's experts out.
        let gpu = Some(gpu_for(room + 4096));
        let mut n = DiskNode::start_with(&dir, manifest, free, quick(), None, &[], gpu).await;
        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(grown.tramos, whole(&layout).tramos, "{grown:?}");
        assert_eq!(n.trunk_parts(), vec![0..1, 1..2]);
        assert!(!n.has_extra(0, 0), "layer 0 has its experts on the GPU");
        assert!(n.has_extra(1, 0), "layer 1's experts are in RAM");
        assert_eq!(n.next().await, Step::Announced(grown));
    }

    /// A ggml (Vulkan) GPU as `auto_gpu` stands one up: its own memory, candle's device
    /// the CPU, and only a dense trunk runs there.
    fn vulkan(meter: Arc<Dial>) -> GpuSide {
        GpuSide {
            device: Device::Cpu,
            meter,
            dense_only: true,
        }
    }

    /// An automatic node with a Vulkan GPU and `free` RAM, disk after `disk_after`.
    async fn start_on_vulkan(
        dir: &tempfile::TempDir,
        manifest: &'static Manifest,
        free: u64,
        gpu: Arc<Dial>,
        disk_after: Duration,
    ) -> DiskNode {
        let timing = Timing {
            disk_after,
            ..quick()
        };
        DiskNode::start_with_disk(
            dir,
            manifest,
            free,
            timing,
            None,
            &[],
            Some(vulkan(gpu)),
            true,
            true,
        )
        .await
    }

    /// Issue #182: a Vulkan GPU with room for the whole trunk takes it all, though the
    /// RAM has room for less than one layer.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_vulkan_gpu_with_room_takes_the_whole_trunk() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, layout) = dense_online(&dir, 4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let gpu = gpu_for(layer * 9 / 2);
        let mut n =
            start_on_vulkan(&dir, manifest, free_for_dense(layer / 2), gpu, DISK_AFTER).await;
        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(grown.tramos, whole(&layout).tramos, "{grown:?}");
        assert_eq!(n.next().await, Step::Announced(grown));
        assert_eq!(n.trunk_parts(), vec![0..4]);
        assert_eq!(n.own_gpu(), (vec![0..4], vec![]));
        assert!(n.runs_from_disk().is_empty());
    }

    /// Issue #182: with a Vulkan GPU short of memory, the first layers go to the GPU,
    /// the next to the RAM.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_short_vulkan_gpu_takes_the_first_layers_and_the_ram_the_next() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, layout) = dense_online(&dir, 4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let (free, gpu) = (free_for_dense(layer * 7 / 4), gpu_for(layer * 3 / 2));
        let mut n = start_on_vulkan(&dir, manifest, free, gpu, DISK_AFTER).await;
        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(choose::bytes(&layout, &grown), 2 * layer, "{grown:?}");
        let t = grown.tramos[0].layers.start;
        // The GPU layers are published with the announcement, which follows the swap.
        assert_eq!(n.next().await, Step::Announced(grown));
        assert_eq!(n.own_gpu(), (vec![t..t + 1], vec![]));
        let t = t as usize;
        assert_eq!(n.trunk_parts(), vec![t..t + 1, t + 1..t + 2]);
    }

    /// Issue #182: the GPU and the RAM both short, the layers neither holds run from
    /// disk: GPU first, then RAM, then disk. A Vulkan GPU with room for one layer takes
    /// the first; the RAM, with room for one layer and running one from disk, holds the
    /// second and runs the other two from disk. Counted in RAM, as before the GPU had a
    /// side, both layers left no room for the disk.
    #[test]
    fn short_vulkan_and_ram_leave_the_rest_to_the_disk() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let mut gpu = GpuMemory::new(vulkan(Arc::new(Dial::default())), &Hysteresis::new());
        gpu.room = layer * 3 / 2;
        let mine = holding(vec![tramo(0..2, true, 0..0)]);
        let placement = Placement::of(&layout, &mine, gpu.room_for(&layout));
        assert_eq!(placement.gpu, 0..1);
        assert_eq!(placement.cpu, 1..2);
        let footprint = Footprint::new(1000, false);
        let disk = [2..4];
        let need = layer + choose::disk_work_bytes(&layout, 2..4);
        let target = footprint.baseline + footprint.real(need) + 1 + chunk_cache(&layout, &disk[0]);
        let on_gpu = placement.gpu_bytes(&layout, &mine);
        assert!(runs_beside(
            &layout,
            footprint,
            target,
            (&mine, on_gpu),
            &disk,
            0
        ));
        assert!(!runs_beside(
            &layout,
            footprint,
            target,
            (&mine, 0),
            &disk,
            0
        ));
    }

    /// Issue #196: moving layers only with room in RAM for them and their caches.
    #[test]
    fn moving_layers_fits_in_ram_only_with_room_for_them_and_their_cache() {
        let footprint = Footprint::new(1000, false); // factor 2.4
        // 200 held + 100 moved fit beside 300 of cache held and 200 more...
        let target = 1000 + 720 + 500;
        assert!(fits_in_ram(footprint, target, 300, 200, 100, 200));
        // ...and not beside one byte more of it.
        assert!(!fits_in_ram(footprint, target, 300, 200, 100, 201));
    }

    /// Issue #196: layers lent to the caches run in RAM though the GPU has room for
    /// them.
    #[test]
    fn lent_layers_run_in_ram_and_are_not_counted_as_gpu_room() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let mut gpu = GpuMemory::new(vulkan(Arc::new(Dial::default())), &Hysteresis::new());
        gpu.room = layer * 9 / 2;
        let mine = holding(vec![tramo(0..4, true, 0..0)]);
        assert_eq!(gpu.placement(&layout, &mine).cpu, 4..4);
        assert_eq!(gpu.room_to_fill(&layout, &mine), gpu.room);
        gpu.layer_cap = Some(3);
        let lent = gpu.placement(&layout, &mine);
        assert_eq!((lent.gpu_layers(), lent.cpu.clone()), (3, 3..4));
        assert_eq!(lent.gpu_bytes(&layout, &mine), 3 * layer);
        assert_eq!(gpu.room_to_fill(&layout, &mine), 3 * layer);
        // The room moving while layers are lent moves none the caches did not take...
        for room in [layer * 7 / 2, layer * 11 / 2] {
            gpu.room = room;
            assert_eq!(gpu.placement(&layout, &mine), lent);
        }
        // ...and takes more only once what is on the GPU no longer fits.
        gpu.room = layer * 5 / 2;
        assert_eq!(gpu.placement(&layout, &mine).cpu, 2..4);
    }

    /// A node holding the dense model of four layers whole on its Vulkan GPU, and the
    /// cache bytes one position takes in one of its layers.
    async fn all_on_vulkan(
        dir: &tempfile::TempDir,
        manifest: &'static Manifest,
    ) -> (DiskNode, u64) {
        let layout = dense_layout(4);
        let gpu = gpu_for(choose::layer_bytes(&layout, 0..1) * 9 / 2);
        let mut n = start_on_vulkan(dir, manifest, 1 << 30, gpu, DISK_AFTER).await;
        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(n.next().await, Step::Announced(grown));
        assert_eq!(n.own_gpu(), (vec![0..4], vec![]));
        let per = current(&n.worker.shared).trunk_layer_cache_bytes(0..1)[0];
        (n, per)
    }

    /// The one PC whose turns these tests send.
    fn asker() -> PeerId {
        PeerId::from_bytes(&[0, 2, 1, 1]).unwrap()
    }

    /// A turn of `positions` the node pretends is short of GPU memory, with room there
    /// for the caches of `layers` layers: its answer.
    fn long_turn(
        n: &DiskNode,
        session: u64,
        positions: u64,
        per: u64,
        layers: u64,
    ) -> oneshot::Receiver<StageResponse> {
        let need = CacheNeed {
            ask: 0,
            asker: asker(),
            layers: 0..4,
            positions,
            // Far from the memory's floor: every byte freed adds one to that room.
            memory: GpuCacheMemory {
                target: positions * per * layers,
                own: 1 << 40,
                trim: false,
            },
            caches: 1 << 40,
            coordinating: 0,
            ram_per_position: 0,
            in_turn: 0,
        };
        n.worker.jobs.send(Job::PretendShort(need)).unwrap();
        let mut request = request_for(0..4, session, 0, hidden(2, session));
        request.asker = asker();
        request.until = 64;
        let (reply, answer) = oneshot::channel();
        n.worker
            .jobs
            .send(Job::Stage {
                request: Box::new(request),
                reply,
                own: false,
            })
            .unwrap();
        answer
    }

    /// Issue #196: moving layers drops every cache, so none moves once another turn
    /// started while the short one waited.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_turn_starting_meanwhile_keeps_the_layers_where_they_are() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, _) = dense_online(&dir, 4);
        let (n, per) = all_on_vulkan(&dir, manifest).await;
        let answer = long_turn(&n, 1, 10_000, per, 3);
        let mut request = request_for(0..4, 2, 0, hidden(2, 2));
        request.asker = asker();
        request.until = 64;
        let (reply, other) = oneshot::channel();
        n.worker
            .jobs
            .send(Job::Stage {
                request: Box::new(request),
                reply,
                own: false,
            })
            .unwrap();
        other.await.unwrap().unwrap();
        assert!(is_no_room_memory(&answer.await.unwrap().unwrap_err()));
        assert_eq!(n.own_gpu(), (vec![0..4], vec![]));
    }

    /// The two steps of a move of layers, and where they leave the node.
    async fn moved_to(n: &mut DiskNode, gpu_layers: u32) {
        let Step::Swapped(held) = n.next().await else {
            panic!("it moves layers");
        };
        assert_eq!(n.next().await, Step::Announced(held));
        assert_eq!(n.own_gpu(), (vec![0..gpu_layers], vec![]));
    }

    /// Issue #196: a turn that does not fit on the GPU moves just the layers it needs
    /// to the RAM, and the turn is then served. Once no conversation is left, the
    /// layers go back.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_turn_too_long_for_the_gpu_moves_the_last_layers_to_the_ram() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, _) = dense_online(&dir, 4);
        let (mut n, per) = all_on_vulkan(&dir, manifest).await;
        let answer = long_turn(&n, 1, 10_000, per, 3);
        moved_to(&mut n, 3).await;
        assert_eq!(n.trunk_parts(), vec![0..3, 3..4]);
        answer.await.unwrap().unwrap();
        // A longer turn needs one more.
        let answer = long_turn(&n, 1, 16_000, per, 2);
        moved_to(&mut n, 2).await;
        answer.await.unwrap().unwrap();
        // The conversation ends: its client says so with no rows.
        let mut request = request_for(0..4, 1, 0, Activations::default());
        request.asker = asker();
        let (reply, ended) = oneshot::channel();
        n.worker
            .jobs
            .send(Job::Stage {
                request: Box::new(request),
                reply,
                own: false,
            })
            .unwrap();
        ended.await.unwrap().unwrap();
        moved_to(&mut n, 4).await;
    }

    /// Issue #196: a short turn, or one the network covers without this node, is
    /// refused and no layer moves; asked again, the covered one is served.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_turn_another_node_can_take_moves_no_layer() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, layout) = dense_online(&dir, 4);
        let (mut n, per) = all_on_vulkan(&dir, manifest).await;
        let answer = long_turn(&n, 1, memory::RESERVED_TOKENS - 1, per, 3);
        assert!(is_no_room_memory(&answer.await.unwrap().unwrap_err()));
        n.hears(whole(&layout));
        let answer = long_turn(&n, 1, 10_000, per, 3);
        assert!(is_no_room_memory(&answer.await.unwrap().unwrap_err()));
        assert_eq!(n.own_gpu(), (vec![0..4], vec![]));
        let answer = long_turn(&n, 1, 10_000, per, 3);
        moved_to(&mut n, 3).await;
        answer.await.unwrap().unwrap();
    }

    /// Issue #182: a model the ggml trunk cannot run (here with experts) keeps every
    /// layer off a Vulkan GPU, whatever room it has.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_vulkan_gpu_takes_no_layer_of_a_model_with_experts() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let layout = tiny_layout();
        let layer = choose::layer_bytes(&layout, 0..1);
        let gpu = gpu_for(layer * 4);
        let mut n = start_on_vulkan(&dir, manifest, free_for(layer * 5 / 4), gpu, DISK_AFTER).await;
        let Step::Swapped(grown) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(choose::bytes(&layout, &grown), layer, "{grown:?}");
        assert_eq!(n.own_gpu(), (vec![], vec![]));
    }

    /// A node with two trunk parts and the experts of both in `extra` answers the same
    /// bits as one whose single part holds all the experts: on the CPU it is one and
    /// the same calculation.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_with_experts_in_ram_answers_the_bits_of_one_all_in_cpu() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let all = Held::trunk(stage(
            &path,
            0..TINY_LAYERS as usize,
            0..TINY_EXPERTS,
            false,
        ));
        let mut split = Held::in_parts(vec![
            stage(&path, 0..1, 0..0, false),
            stage(&path, 1..TINY_LAYERS as usize, 0..0, false),
        ])
        .unwrap();
        split.extra = bank(&path, 0..TINY_LAYERS, 0..TINY_EXPERTS);
        let (all, split) = (Worker::spawn(all), Worker::spawn(split));
        let peer = PeerId::random();
        async fn answer(worker: &Worker, peer: PeerId, request: StageRequest) -> Activations {
            timeout(Duration::from_secs(60), worker.stage(peer, request))
                .await
                .expect("answered in time")
                .unwrap()
        }
        let bits = |a: &Activations| a.data.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (session, offset, n) in [(1, 0, 5), (1, 5, 1), (1, 6, 1)] {
            let request = || {
                request_for(
                    0..TINY_LAYERS,
                    session,
                    offset,
                    hidden(n, session * 1000 + offset as u64),
                )
            };
            let want = answer(&all, peer, request()).await;
            let got = answer(&split, peer, request()).await;
            assert_eq!((got.rows, got.cols), (want.rows, want.cols));
            assert_eq!(bits(&got), bits(&want), "session {session} at {offset}");
        }
    }

    /// Whole model in hand, layers 0..2 on the GPU and 2..4 in RAM, its RAM roomy. The
    /// GPU's memory taken by another program, after the wait every layer moves to RAM;
    /// freed again, after the wait the first two move back. Each time the node holds
    /// the same and announces it again, at the speed it measured anew.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_layers_move_between_the_gpu_and_the_ram_as_its_memory_does() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, layout) = dense_online(&dir, 4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let gpu = gpu_for(layer * 5 / 2);
        let free = gpu.free.load(Ordering::Relaxed);
        let mut n = DiskNode::start_with(
            &dir,
            manifest,
            1 << 30,
            quick(),
            None,
            &[],
            Some(gpu.clone()),
        )
        .await;
        let Step::Swapped(all) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(all.tramos, whole(&layout).tramos);
        assert_eq!(n.next().await, Step::Announced(all.clone()));
        assert_eq!(n.trunk_parts(), vec![0..2, 2..4]);

        // Over its target by more than a layer there (it keeps only a tenth of the GPU
        // free, so that takes over ten layers): its room is less than one.
        gpu.free.store(0, Ordering::Relaxed);
        gpu.own.store(20 * layer, Ordering::Relaxed);
        assert_eq!(n.next().await, Step::Swapped(all.clone()));
        assert_eq!(n.trunk_parts(), vec![0..4]);
        assert_eq!(n.next().await, Step::Announced(all.clone()));

        gpu.free.store(free, Ordering::Relaxed);
        gpu.own.store(0, Ordering::Relaxed);
        assert_eq!(n.next().await, Step::Swapped(all.clone()));
        assert_eq!(n.trunk_parts(), vec![0..2, 2..4]);
        assert_eq!(n.next().await, Step::Announced(all));
    }

    /// The GPU's memory taken by another program during an answer, and freed before it
    /// ends: its layers stay where they are, then too. Taken for longer, they move once
    /// the answer ends.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_layers_do_not_leave_the_gpu_while_it_answers() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, layout) = dense_online(&dir, 4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let gpu = gpu_for(layer * 5 / 2);
        let free = gpu.free.load(Ordering::Relaxed);
        let on = Some(gpu.clone());
        let mut n = DiskNode::start_with(&dir, manifest, 1 << 30, quick(), None, &[], on).await;
        let Step::Swapped(all) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(n.next().await, Step::Announced(all.clone()));
        n.hears(all);
        // The two layers there, at the GPU's factor.
        let held = layer * 2 * 6 / 5;
        let taken = |by_others: bool| {
            let (free, own) = if by_others {
                (0, 20 * layer)
            } else {
                (free - held, held)
            };
            gpu.free.store(free, Ordering::Relaxed);
            gpu.own.store(own, Ordering::Relaxed);
        };
        let question = n.drain().question().expect("open");
        taken(true);
        n.changes_nothing().await;
        taken(false);
        tokio::time::sleep(Duration::from_millis(200)).await;
        drop(question);
        n.changes_nothing().await;
        assert_eq!(n.trunk_parts(), vec![0..2, 2..4]);

        let question = n.drain().question().expect("open");
        taken(true);
        n.changes_nothing().await;
        drop(question);
        assert!(matches!(n.next().await, Step::Swapped(_)));
        assert_eq!(n.trunk_parts(), vec![0..4]);
    }

    /// A call of two rows at `offset` of one conversation, which the node caches.
    async fn conversation(n: &DiskNode, offset: u32) {
        let mut request = request_for(0..4, 1, offset, hidden(2, 1));
        request.asker = asker();
        let (reply, answer) = oneshot::channel();
        n.worker
            .jobs
            .send(Job::Stage {
                request: Box::new(request),
                reply,
                own: false,
            })
            .unwrap();
        answer.await.unwrap().unwrap();
    }

    /// Room for two more layers on the GPU drops no cache of a conversation used
    /// lately: the layers move once it has been idle, and not before.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_conversation_used_lately_keeps_the_layers_off_a_freer_gpu() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, layout) = dense_online(&dir, 4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let gpu = gpu_for(layer * 5 / 2);
        let timing = Timing {
            idle_before_move: Duration::from_secs(4),
            idle_before_big_move: Duration::from_secs(4),
            ..quick()
        };
        let on = Some(gpu.clone());
        let mut n = DiskNode::start_with(&dir, manifest, 1 << 30, timing, None, &[], on).await;
        let Step::Swapped(all) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(n.next().await, Step::Announced(all.clone()));
        conversation(&n, 0).await;

        gpu.free.store(20 * layer, Ordering::Relaxed);
        // Several waits of the hysteresis.
        n.changes_nothing().await;
        assert_eq!(n.trunk_parts(), vec![0..2, 2..4]);
        // Its cache is still there.
        conversation(&n, 2).await;

        assert_eq!(n.next().await, Step::Swapped(all.clone()));
        assert_eq!(n.trunk_parts(), vec![0..4]);
        assert_eq!(n.own_gpu(), (vec![0..4], vec![]));
    }

    /// A node of the dense model of four layers, two on its Vulkan GPU, with `timing`
    /// and a conversation just used; then its GPU has room for all four.
    async fn freer_gpu_with_a_conversation(
        dir: &tempfile::TempDir,
        timing: Timing,
    ) -> (DiskNode, Arc<Dial>, u64) {
        let (_server, manifest, layout) = dense_online(dir, 4);
        let gpu = gpu_for(choose::layer_bytes(&layout, 0..1) * 5 / 2);
        let free = gpu.free.load(Ordering::Relaxed);
        let on = Some(gpu.clone());
        let mut n = DiskNode::start_with(dir, manifest, 1 << 30, timing, None, &[], on).await;
        let Step::Swapped(all) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(n.next().await, Step::Announced(all));
        conversation(&n, 0).await;
        gpu.free.store(free * 8, Ordering::Relaxed);
        (n, gpu, free)
    }

    /// A move put off reads the GPU again: the room taken meanwhile, no layer moves
    /// by the old figure.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_move_put_off_reads_the_gpu_again() {
        let dir = tempfile::tempdir().unwrap();
        let timing = Timing {
            idle_before_big_move: Duration::from_secs(4),
            ..quick()
        };
        let (mut n, gpu, free) = freer_gpu_with_a_conversation(&dir, timing).await;
        n.changes_nothing().await;
        // Beside the two layers there (the dial does not take them off): half a layer.
        gpu.free.store(free / 5, Ordering::Relaxed);
        tokio::time::sleep(Duration::from_secs(4)).await;
        n.changes_nothing().await;
        assert_eq!(n.trunk_parts(), vec![0..2, 2..4]);
    }

    /// A gain of half the trunk waits only for the short idle time.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_big_gain_waits_less_for_idle_conversations() {
        let dir = tempfile::tempdir().unwrap();
        let timing = Timing {
            idle_before_move: Duration::from_secs(3600),
            idle_before_big_move: Duration::from_secs(2),
            ..quick()
        };
        let (mut n, _gpu, _) = freer_gpu_with_a_conversation(&dir, timing).await;
        assert!(matches!(n.next().await, Step::Swapped(_)));
        assert_eq!(n.trunk_parts(), vec![0..4]);
    }

    /// With conversations never idle long enough, the move goes on after the longest
    /// wait, once, and the node then holds still.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_move_waits_no_longer_than_its_deadline_and_happens_once() {
        let dir = tempfile::tempdir().unwrap();
        let timing = Timing {
            idle_before_move: Duration::from_secs(3600),
            idle_before_big_move: Duration::from_secs(3600),
            max_move_wait: Duration::from_secs(3),
            ..quick()
        };
        let (mut n, _gpu, _) = freer_gpu_with_a_conversation(&dir, timing).await;
        let Step::Swapped(all) = n.next().await else {
            panic!("it moves layers");
        };
        assert_eq!(n.next().await, Step::Announced(all));
        assert_eq!(n.trunk_parts(), vec![0..4]);
        n.changes_nothing().await;
    }

    /// Layers lent to a long turn go back after the longest wait, though its
    /// conversation is still cached.
    #[tokio::test(flavor = "multi_thread")]
    async fn lent_layers_go_back_after_the_longest_wait() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, layout) = dense_online(&dir, 4);
        let gpu = gpu_for(choose::layer_bytes(&layout, 0..1) * 9 / 2);
        let timing = Timing {
            max_move_wait: Duration::from_secs(3),
            ..quick()
        };
        let on = Some(gpu);
        let mut n = DiskNode::start_with(&dir, manifest, 1 << 30, timing, None, &[], on).await;
        let Step::Swapped(all) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(n.next().await, Step::Announced(all));
        let per = current(&n.worker.shared).trunk_layer_cache_bytes(0..1)[0];
        let answer = long_turn(&n, 1, 10_000, per, 3);
        moved_to(&mut n, 3).await;
        answer.await.unwrap().unwrap();
        // The turn ends; the conversation stays.
        let mut request = request_for(0..4, 1, 2, Activations::default());
        request.asker = asker();
        let (reply, ended) = oneshot::channel();
        n.worker
            .jobs
            .send(Job::Stage {
                request: Box::new(request),
                reply,
                own: false,
            })
            .unwrap();
        ended.await.unwrap().unwrap();
        moved_to(&mut n, 4).await;
    }

    /// A shrink that only trims caches is told apart from a move up: the move waits.
    #[test]
    fn more_on_the_gpu_is_a_move_up() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let all = holding(vec![tramo(0..4, true, 0..0)]);
        let two = Placement::of(&layout, &all, layer * 5 / 2);
        let four = Placement::of(&layout, &all, layer * 9 / 2);
        assert!(four.goes_up_from(&two, &layout, &all));
        assert!(!two.goes_up_from(&four, &layout, &all));
        assert!(!two.goes_up_from(&two, &layout, &all));
    }

    /// The coordinator's room is what the role or what is loaded takes, and stays.
    #[test]
    fn the_coordinator_keeps_its_room_on_the_gpu() {
        assert_eq!(gpu::coordinator_room(0, 0, 1353, 1360), 1353);
        assert_eq!(gpu::coordinator_room(0, 1360, 0, 1360), 1360);
        assert_eq!(gpu::coordinator_room(1360, 0, 0, 1360), 1360);
        assert_eq!(gpu::coordinator_room(0, 0, 5000, 1360), 1700);
    }

    /// A trunk ggml could not bring up is candle's, which needs room for its marks.
    #[test]
    fn the_loaded_trunk_says_whose_state_the_gpu_holds() {
        assert!(state_in_ggml([].into_iter(), true));
        assert!(!state_in_ggml([].into_iter(), false));
        assert!(!state_in_ggml([false].into_iter(), true));
        assert!(state_in_ggml([true].into_iter(), false));
    }

    /// Qwen3.5-9B coordinating on the 8 GB card measured (7096 MiB free): with the
    /// token table in RAM, its 32 layers go there beside the head, a conversation
    /// with its state copies and the work memory, and none moves afterwards with the
    /// memory read while it served (measured with 27 layers there, shifted to 32).
    #[test]
    fn coordinating_places_every_layer_on_an_8_gb_card_and_moves_none() {
        const MB: u64 = 1 << 20;
        const LAYERS_32: u64 = 4_263_053_312;
        const TABLE: u64 = 546;
        let dial = Arc::new(Dial::default());
        let side = GpuSide {
            device: Device::Cpu,
            meter: dial.clone(),
            dense_only: false,
        };
        let mut gpu = GpuMemory::new(side, &Hysteresis::new());
        gpu.leave_beside("Qwen3.5-9B-Q4_K_M.gguf", (1353 - TABLE) * MB, None);
        assert!(gpu.room_of((7096 * MB, 0), 0) >= LAYERS_32);
        // Free memory and caches (the coordinator's included) as logged.
        for (free, caches) in [
            (3628, 0),
            (2026, 1490),
            (1802, 1508),
            (1738, 1720),
            (1834, 1720),
        ] {
            // What was there besides the 27 layers (3407 MiB) and the caches.
            let outside = (7096 - free - 3407 - caches) * MB;
            gpu.caches = u64::saturating_sub(caches, TABLE) * MB;
            let own = LAYERS_32 + gpu.caches + outside;
            dial.own.store(own, Ordering::Relaxed);
            dial.free.store(7096 * MB - own, Ordering::Relaxed);
            let read = gpu.readings(LAYERS_32).unwrap();
            assert!(gpu.room_of(read, LAYERS_32) >= LAYERS_32);
        }
        // Another program taking memory there still takes layers off.
        gpu.caches = 0;
        let read = (1000 * MB, 6096 * MB);
        assert!(gpu.room_of(read, LAYERS_32) < LAYERS_32);
        // A 6 GB card keeps some in RAM; with more memory nothing is left out.
        assert!(gpu.room_of((5048 * MB, 0), 0) < LAYERS_32);
        for total in [12_288 - 1096, 24_576 - 1096] {
            assert!(gpu.room_of((total * MB, 0), 0) > LAYERS_32);
        }
    }

    /// Under the valve, what is reserved and unused goes first: enough, no layer
    /// moves and no cache is dropped.
    #[tokio::test(flavor = "multi_thread")]
    async fn under_the_valve_what_is_reserved_goes_before_the_layers() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, layout) = dense_online(&dir, 4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let gpu = gpu_for(layer * 5 / 2);
        let hour = Duration::from_secs(3600);
        let timing = Timing {
            hysteresis: Hysteresis::with_waits(hour, hour, 1),
            ..quick()
        };
        let on = Some(gpu.clone());
        let mut n = DiskNode::start_with(&dir, manifest, 1 << 30, timing, None, &[], on).await;
        let Step::Swapped(all) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(n.next().await, Step::Announced(all));
        conversation(&n, 0).await;
        gpu.reserved.store(layer, Ordering::Relaxed);
        gpu.own.store(5 * layer, Ordering::Relaxed);
        gpu.free.store(0, Ordering::Relaxed);
        n.changes_nothing().await;
        assert_eq!(n.trunk_parts(), vec![0..2, 2..4]);
        assert_eq!(gpu.reserved.load(Ordering::Relaxed), 0);
        conversation(&n, 2).await;
    }

    /// The figures of an 8 GB card running 31 of the 32 layers of Qwen3.5-9B: its
    /// weights stop short of the target, so memory calls to grow for good. Without
    /// a coordinator the room found is under what is held (nothing to gain); with
    /// its ends counted as cache, the last layer fits.
    #[test]
    fn the_room_of_an_8_gb_card_coordinating() {
        const MB: u64 = 1 << 20;
        let dial = Arc::new(Dial::default());
        dial.free.store(2259 * MB, Ordering::Relaxed);
        dial.own.store(5255 * MB, Ordering::Relaxed);
        let mut gpu = GpuMemory::new(vulkan(dial), &Hysteresis::new());
        let held = 3941 * MB;
        let read = gpu.readings(held).unwrap();
        assert!(gpu.room_of(read, held) < held);
        gpu.caches = 1341 * MB;
        let read = gpu.readings(held).unwrap();
        assert!(gpu.room_of(read, held) >= 4066 * MB);
    }

    /// With every piece held and on the GPU, or no room for one more layer, a
    /// different room is of no use.
    #[test]
    fn a_room_that_places_nothing_more_is_of_no_use() {
        let layout = dense_layout(4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let mut gpu = GpuMemory::new(vulkan(Arc::new(Dial::default())), &Hysteresis::new());
        gpu.room = layer * 9 / 2;
        let all = holding(vec![tramo(0..4, true, 0..0)]);
        let now = gpu.placement(&layout, &all);
        assert!(!gpu.gains(&layout, &all, &now, layer * 20));
        let half = holding(vec![tramo(0..2, true, 0..0)]);
        let now = gpu.placement(&layout, &half);
        assert!(!gpu.gains(&layout, &half, &now, gpu.room + layer / 2));
        assert!(gpu.gains(&layout, &half, &now, gpu.room + layer));
    }

    /// Under the valve of free memory on the GPU, the layers leave it at once.
    #[tokio::test(flavor = "multi_thread")]
    async fn under_the_valve_of_the_gpu_the_layers_leave_it_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest, layout) = dense_online(&dir, 4);
        let layer = choose::layer_bytes(&layout, 0..1);
        let gpu = gpu_for(layer * 5 / 2);
        // Waits no test outlasts: only the valve (any free memory at all) acts.
        let hour = Duration::from_secs(3600);
        let timing = Timing {
            hysteresis: Hysteresis::with_waits(hour, hour, 1),
            ..quick()
        };
        let mut n = DiskNode::start_with(
            &dir,
            manifest,
            1 << 30,
            timing,
            None,
            &[],
            Some(gpu.clone()),
        )
        .await;
        let Step::Swapped(all) = n.next().await else {
            panic!("it grows");
        };
        assert_eq!(n.next().await, Step::Announced(all.clone()));
        assert_eq!(n.trunk_parts(), vec![0..2, 2..4]);

        // Even while it answers, and with a conversation just used.
        conversation(&n, 0).await;
        n.hears(all.clone());
        let _question = n.drain().question().expect("open");
        gpu.free.store(0, Ordering::Relaxed);
        gpu.own.store(5 * layer, Ordering::Relaxed);
        let started = Instant::now();
        assert_eq!(n.next().await, Step::Swapped(all.clone()));
        assert_eq!(n.trunk_parts(), vec![0..4]);
        assert_eq!(n.next().await, Step::Announced(all));
        assert!(started.elapsed() < Duration::from_secs(60));
    }

    /// The offer of a node with a GPU is what its RAM holds and what its GPU holds.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_offers_its_ram_and_its_gpu() {
        let rungs = two_rungs();
        let waits = Waits {
            listen: Duration::from_secs(600),
            ..quick_waits()
        };
        let gpu = Arc::new(Dial::default());
        gpu.free.store(12 * OFFER_UNIT, Ordering::Relaxed);
        let (task, _steps, node, addr) =
            start_ladder_on(&rungs, dial_of(ROOMY), Some(gpu), &[], waits).await;
        let heard = heard_from(&addr, node.peer_id(), |h| h.offer > 0).await;
        let ram = Footprint::new(1000, false).piece_budget(memory::target(ROOMY, 1000), 0);
        // Its weights may take what the reserve for caches leaves of its target there.
        let target = quick().hysteresis.for_gpu().target(12 * OFFER_UNIT, 0);
        let weights = (target as f64 * (1.0 - memory::CACHE_RESERVE)) as u64;
        let on_gpu = Footprint::on_gpu(0).room(weights, 0, 0);
        assert_eq!(heard.offer, offer_units(ram + on_gpu));
        assert!(heard.offer > offer_units(ram) + 4, "{}", heard.offer);
        task.abort();
    }

    /// A node announces the real RAM it can give, what its target leaves over its
    /// process; loading the coordinator moves bytes from `free` to `own` and leaves it.
    #[tokio::test(flavor = "multi_thread")]
    async fn loading_the_coordinator_leaves_the_offer() {
        let rungs = two_rungs();
        let waits = Waits {
            listen: Duration::from_secs(600),
            ..quick_waits()
        };
        let dial = dial_of(ROOMY);
        let (task, _steps, node, addr) =
            start_ladder_on(&rungs, dial.clone(), None, &[], waits).await;
        let heard = heard_from(&addr, node.peer_id(), |h| h.ram > 0 && h.offer > 0).await;
        assert_eq!(heard.ram, offer_units(memory::target(ROOMY, 1000) - 1000));
        // The coordinator loads: own memory grows by what free memory loses.
        let coordinator = 3 * OFFER_UNIT;
        dial.own.fetch_add(coordinator, Ordering::Relaxed);
        dial.free.fetch_sub(coordinator, Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(600)).await;
        let later = heard_from(&addr, node.peer_id(), |h| h.ram > 0 && h.offer > 0).await;
        assert_eq!((later.offer, later.ram), (heard.offer, heard.ram));
        task.abort();
    }

    // ---- Pieces from other nodes ----

    /// An automatic node with plenty of memory that serves the tiny model from `store`,
    /// dialing `bootstrap`. Its steps, node and address come with it.
    async fn start_peer_node(
        served: Served,
        bootstrap: Vec<Multiaddr>,
    ) -> (
        tokio::task::JoinHandle<()>,
        mpsc::UnboundedReceiver<Step>,
        NodeHandle,
        Multiaddr,
    ) {
        let dial = Arc::new(Dial::default());
        dial.free.store(1 << 30, Ordering::Relaxed);
        dial.own.store(1000, Ordering::Relaxed);
        let (watch, steps) = mpsc::unbounded_channel();
        let auto = Auto {
            served,
            meter: dial,
            gpu: None,
            timing: quick(),
            watch: Some(watch),
            ladder: None,
        };
        let (node, mut events) = iamule_net::spawn(loopback(bootstrap)).unwrap();
        let addr = listening_addr(&mut events).await.unwrap();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let rtt = Arc::new(AtomicU64::new(0));
        let task = tokio::spawn(serve_auto(auto, node.clone(), events, rtt, peers));
        (task, steps, node, addr)
    }

    /// Waits for the step of the node that says it serves what it chose.
    async fn swapped(steps: &mut mpsc::UnboundedReceiver<Step>) -> Holdings {
        timeout(Duration::from_secs(30), async {
            loop {
                if let Some(Step::Swapped(held)) = steps.recv().await {
                    return held;
                }
            }
        })
        .await
        .expect("the node serves what it took")
    }

    /// A node of the network that announces all the tiny model and counts the requests
    /// for pieces it gets, answering each with an error.
    async fn announcing_bare_node() -> (NodeHandle, Multiaddr, Arc<std::sync::atomic::AtomicUsize>)
    {
        let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
        let addr = listening_addr(&mut events).await.unwrap();
        let layout = tiny_layout();
        node.announce(Some(whole(&layout)));
        let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = asked.clone();
        tokio::spawn(async move {
            while let Some(event) = events.recv().await {
                if let NetEvent::PieceRequest { reply, .. } = event {
                    counted.fetch_add(1, Ordering::Relaxed);
                    let _ = reply.send(Err("this node does not serve pieces".into()));
                }
            }
        });
        (node, addr, asked)
    }

    fn peer_of_addr(node: &NodeHandle, addr: &Multiaddr) -> Multiaddr {
        addr.clone().with(Protocol::P2p(node.peer_id()))
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_takes_its_pieces_from_another_node() {
        let dir = tempfile::tempdir().unwrap();
        let (server, manifest) = tiny_online(&dir);
        let store_a = Arc::new(PieceStore::open(dir.path().join("a"), manifest).unwrap());
        let (task_a, mut steps_a, node_a, addr_a) =
            start_peer_node(Served::from_store(manifest, store_a.clone(), true), vec![]).await;
        // A downloads everything and serves it.
        let layout = tiny_layout();
        let all = whole(&layout);
        let held = swapped(&mut steps_a).await;
        assert_eq!(
            choose::pieces(&layout, &held),
            choose::pieces(&layout, &all)
        );

        // From here the server has nothing for anyone (its 404s are the HTTP source
        // failing in the queue): what B stores comes from A. B has the header, which
        // only the server has.
        server.set_mode(Mode::Gone);
        let store_b = Arc::new(PieceStore::open(dir.path().join("b"), manifest).unwrap());
        store_b
            .import_header(0, &store_a.headers().unwrap()[0])
            .unwrap();
        let (task_b, mut steps_b, _node_b, _addr_b) = start_peer_node(
            Served::from_store(manifest, store_b.clone(), true),
            vec![peer_of_addr(&node_a, &addr_a)],
        )
        .await;
        let held = swapped(&mut steps_b).await;
        for id in choose::pieces(&layout, &held) {
            assert_eq!(store_b.read(&id).unwrap(), store_a.read(&id).unwrap());
        }
        assert!(!choose::pieces(&layout, &held).is_empty());
        task_a.abort();
        task_b.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_falls_back_to_http_when_the_announcer_does_not_serve() {
        let dir = tempfile::tempdir().unwrap();
        let (server, manifest) = tiny_online(&dir);
        // It announces every layer and drops every request for a piece.
        let (bare, addr_bare, _asked) = announcing_bare_node().await;
        let store = Arc::new(PieceStore::open(dir.path().join("b"), manifest).unwrap());
        let (task, mut steps, _node, _addr) = start_peer_node(
            Served::from_store(manifest, store.clone(), true),
            vec![peer_of_addr(&bare, &addr_bare)],
        )
        .await;
        let layout = tiny_layout();
        let held = swapped(&mut steps).await;
        // Every piece it serves is stored and verified, from the server.
        let pieces = choose::pieces(&layout, &held);
        assert!(!pieces.is_empty());
        for id in &pieces {
            assert!(store.read(id).is_ok(), "{id:?}");
        }
        assert!(
            server.starts.try_iter().count() > 0,
            "the server was not asked"
        );
        task.abort();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_that_may_not_download_asks_no_peer_either() {
        let dir = tempfile::tempdir().unwrap();
        let (_server, manifest) = tiny_online(&dir);
        let (bare, addr_bare, asked) = announcing_bare_node().await;
        let store = Arc::new(PieceStore::open(dir.path().join("b"), manifest).unwrap());
        let (task, mut steps, _node, _addr) = start_peer_node(
            Served::from_store(manifest, store.clone(), false),
            vec![peer_of_addr(&bare, &addr_bare)],
        )
        .await;
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert_eq!(asked.load(Ordering::Relaxed), 0, "a node was asked");
        assert!(steps.try_recv().is_err(), "it served without the pieces");
        assert!(!store.has_node_pieces());
        task.abort();
    }

    #[test]
    fn moving_down_by_the_split_is_not_logged_as_the_network_lacking_memory() {
        const GB: u64 = 1 << 30;
        let ladder = Ladder::builtin();
        let rung = |id| {
            (ladder.rungs.iter())
                .position(|r| r.id == id)
                .expect("rung")
        };
        let (nine, four) = (rung(ModelId::Qwen35_9b), rung(ModelId::Qwen3_4b));
        let offer = |key, bytes, accepts| Offer {
            rung: Some(nine),
            bytes,
            key,
            accepts,
            ram: u64::MAX,
        };
        let offers = [
            offer(1, 13 * GB / 10, 0xff),
            offer(2, 72 * GB / 10, 0xff),
            offer(3, 55 * GB / 10, 1 << four),
        ];
        let split = ladder.split(&offers);
        let line = |me| moved_down(ladder, &split, me, nine, four);
        assert!(line(1).starts_with("other computers serve "), "{}", line(1));
        assert!(line(1).contains(" apart: switching from "), "{}", line(1));
        // Node 2 is not on the fast side, and a lone node has no sides at all.
        assert!(
            line(2).starts_with("the network no longer affords "),
            "{}",
            line(2)
        );
        let alone = ladder.split(&offers[..1]);
        let line = moved_down(ladder, &alone, 1, nine, four);
        assert!(line.starts_with("the network no longer affords "), "{line}");
    }
}
