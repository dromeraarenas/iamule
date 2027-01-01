//! The node process: serves stage requests for any number of conversations at
//! once, one `KvCache` per (peer, session), asks helpers for the experts its
//! trunk does not hold, computes experts for other nodes, and answers the
//! peers' questions while it computes.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, TryLockError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, ensure};
use candle_core::{Device, Tensor};
use iamule_control::CHANGING_MODELS;
use iamule_model::{
    CHUNK, DiskLayers, ExpertBank, ExpertCompute, KvCache, ModelConfig, Positions, ROWWISE_MAX,
    Stage, TensorSource, kv,
};
use iamule_net::{
    Activations, CACHE_LOST, ExpertRequest, ExpertResponse, Holdings, Ledger, MAX_GRID_ROWS,
    NO_ROOM_MEMORY, NetEvent, NodeHandle, PeerId, Scope, StagePositions, StageRequest,
    StageResponse,
};
use tokio::sync::{Semaphore, mpsc, oneshot};
use tracing::{debug, info, warn};

use crate::admission::{self, Ask, COMMIT_IDLE, Cached, Key, Refused};
use crate::auto::Auto;
use crate::backlog::{Backlog, Fair, Ticket};
use crate::chain::Cooling;
use crate::client::Downloads;
use crate::coordinate::{Coordinator, Loads, Source};
use crate::drain::Drain;
use crate::engine;
use crate::memory::{self, Meter, Unreadable};
use crate::outward::{Plain, outward};
use crate::peers::{HEARTBEAT, PeerTable};
use crate::pieces::{PieceLane, short_peer};
use crate::remote::Stages;
use crate::ui_status::Counters;

/// Extra delay added before every reply, in milliseconds. Emulates the round
/// trip to a peer that is far away, so latency can be studied on one machine.
pub type InjectedRtt = Arc<AtomicU64>;

/// A session nobody has used for this long loses its cache; its client finds
/// out through `CACHE_LOST` if it comes back and computes it again. Long, so
/// a conversation survives someone reading an answer or an agent running a
/// command: memory decides first, since a node short of memory trims its
/// caches (`Sessions::trim`) whatever their age.
pub const SESSION_TTL: Duration = Duration::from_secs(1800);
/// How often idle sessions are looked for.
const EXPIRE_EVERY: Duration = Duration::from_secs(30);

/// The node's cache memory as whoever measures memory finds it
/// (`Job::SetCacheMemory`). The work loop turns it into bytes when it is set.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CacheMemory {
    /// So many bytes: an automatic node's, what its target leaves next to the
    /// pieces (design 5.2.1).
    Bytes(u64),
    /// So many bytes, or what the sessions take if that is more (their caches
    /// and the room kept for turns in progress, `Sessions::taken`): no cache goes.
    /// An automatic node's at every sample, since only a lack of memory that
    /// lasts trims caches (the hysteresis of a shrink, which sets `Bytes`).
    Untrimmed(u64),
    /// A node of fixed layers (design 5.2.2): `memory::fixed_cache_memory` of
    /// what is free out of `total`, counting what the caches take when it is
    /// set, since dropping them frees it.
    Free { free: u64, total: u64 },
}

/// How often, at most, serving a call tells the status how the caches stand.
const STATUS_EVERY: Duration = Duration::from_secs(1);

/// One conversation's cache on this node.
struct Session {
    /// The cache of each part of its trunk (by its index in `Held::trunk`), each where
    /// that part runs.
    trunk: Vec<KvCache>,
    /// The cache of each disk tramo (by its index in `Held::disk`), once a call went
    /// through it.
    disk: Vec<Option<KvCache>>,
    /// When it was last used, and the number of that use (uses are numbered
    /// in order, so the idlest session is never a tie).
    used: Instant,
    use_: u64,
    /// The room kept for its turn in progress, if it announced one.
    commitment: Option<Commitment>,
    /// The last room it announced, kept once over or lapsed: the calls it covers
    /// are still those of an announced turn.
    granted: Option<Commitment>,
}

/// Its caches on a GPU (if any) are freed in the GPU's context, as `Held`'s weights.
impl Drop for Session {
    fn drop(&mut self) {
        iamule_model::bind_gpu();
    }
}

impl Session {
    /// Its caches: in memory and on disk. Together they are one cache of the
    /// layers the node runs, which grow together (`KvCache::len`, `capacity`).
    fn caches(&self) -> impl Iterator<Item = &KvCache> {
        self.trunk.iter().chain(self.disk.iter().flatten())
    }

    /// Positions cached.
    fn len(&self) -> usize {
        self.caches().map(KvCache::len).max().unwrap_or(0)
    }

    /// Positions reserved now.
    fn capacity(&self) -> usize {
        self.caches().map(KvCache::capacity).max().unwrap_or(0)
    }

    /// Bytes of memory its caches take.
    fn bytes(&self) -> u64 {
        self.caches().map(KvCache::bytes).sum()
    }

    /// Bytes of fixed state of its recurrent layers: in all, and of that on a GPU.
    fn state_bytes(&self, on_gpu: &[bool]) -> (u64, u64) {
        let all = self.caches().map(KvCache::state_bytes).sum();
        let gpu = (self.trunk.iter().zip(on_gpu))
            .filter(|(_, gpu)| **gpu)
            .map(|(cache, _)| cache.state_bytes())
            .sum();
        (all, gpu)
    }

    /// Bytes its caches take on a GPU: those of the parts of the trunk that `on_gpu`
    /// says run there.
    fn gpu_bytes(&self, on_gpu: &[bool]) -> u64 {
        (self.trunk.iter().zip(on_gpu))
            .filter(|(_, gpu)| **gpu)
            .map(|(cache, _)| cache.bytes())
            .sum()
    }

    /// Empties its caches: the conversation starts over.
    fn start_over(&mut self) -> Result<()> {
        for cache in self.trunk.iter_mut().chain(self.disk.iter_mut().flatten()) {
            cache.truncate(0)?;
        }
        Ok(())
    }
}

/// The room an announced turn keeps until it is over: until the session
/// reaches `until`, announces another turn, or goes `COMMIT_IDLE` without calls.
#[derive(Clone, Copy, Debug)]
pub struct Commitment {
    until: usize,
    /// What its cache may reserve by then, and of that what is on a GPU: counted there
    /// once it has a memory of its own (`Sessions::split`), so a commitment made before
    /// counts right after.
    bytes: u64,
    gpu: u64,
    /// The layers it was made for, as what they take.
    costs: Costs,
}

impl Commitment {
    /// Whether its room is for `call`, which reaches `end`: no further, and through
    /// no more layers than it was made for.
    fn covers(&self, call: &Call, end: usize) -> bool {
        end <= self.until
            && call.costs.per_position <= self.costs.per_position
            && call.costs.gpu_per_position <= self.costs.gpu_per_position
            && call.costs.fixed <= self.costs.fixed
            && call.costs.gpu_fixed <= self.costs.gpu_fixed
    }
}

/// What the layers a call runs take of memory for a conversation.
#[derive(Debug, Clone, Copy, Default)]
pub struct Costs {
    /// Bytes of cache one position takes.
    pub per_position: u64,
    /// Of those, the bytes in the layers run on a GPU.
    pub gpu_per_position: u64,
    /// Bytes of fixed state the recurrent layers keep, however long the
    /// conversation, and of those, the bytes on a GPU.
    pub fixed: u64,
    pub gpu_fixed: u64,
    /// Of `fixed` and `gpu_fixed`, the bytes of layers that keep no marks: held once.
    pub unmarked: u64,
    pub gpu_unmarked: u64,
}

/// A stage call as the admission sees it.
pub struct Call {
    pub key: Key,
    pub offset: usize,
    pub rows: usize,
    /// Where the turn will end, if the call announces it (0: no announcement).
    pub until: usize,
    /// What the layers it runs take.
    pub costs: Costs,
    /// Positions the model takes: the cache never reserves more.
    pub max_positions: usize,
}

/// What an announced turn the GPU had no room for needs there once layers move
/// (which drops every cache): the turn's positions, and what the GPU's cache memory
/// will be worked out from then (`CacheNeed::room_after`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CacheNeed {
    /// Which of the work loop's questions this is: its answer says so (`Relieved`).
    pub ask: u64,
    /// The PC whose turn it is.
    pub asker: PeerId,
    /// The layers the call runs: only those take cache.
    pub layers: Range<u32>,
    /// Positions its caches reserve: `kv::capacity_to(0, until, max_positions)`.
    pub positions: u64,
    /// The GPU's cache memory as last set, and what the caches there took then.
    pub memory: GpuCacheMemory,
    pub caches: u64,
    /// Bytes of cache on the GPU the node's coordinator keeps whatever moves.
    pub coordinating: u64,
    /// Bytes of cache one position takes in the layers it already runs off the GPU.
    pub ram_per_position: u64,
    /// Conversations with a turn in progress when the call started waiting.
    pub in_turn: usize,
}

impl CacheNeed {
    /// Bytes the turn's caches may take on the GPU once every other cache is gone and
    /// the layers leaving it gave back `freed` real bytes. Not just the room now plus
    /// `freed`: the memory set now may sit on its floor (`GpuCacheMemory::bytes`),
    /// which the first bytes freed do not raise.
    pub fn room_after(&self, freed: u64) -> u64 {
        let after = GpuCacheMemory {
            own: self.memory.own.saturating_sub(freed),
            trim: false,
            ..self.memory
        };
        (after.bytes(self.caches, self.coordinating)).saturating_sub(self.coordinating)
    }
}

/// How this node's caches stand, for the network status. With a cache memory of its
/// GPU (`Sessions::gpu_memory`), `held` and `droppable` are those in RAM, and the
/// GPU's are apart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStatus {
    pub held: u64,
    /// Bytes of `held` that the node's coordinator takes in RAM.
    pub coordinating: u64,
    /// Bytes of `held` a trim may drop: the caches of no turn in progress.
    pub droppable: u64,
    /// The same on the GPU.
    pub gpu_held: u64,
    pub gpu_droppable: u64,
    /// Bytes of `gpu_held` that the node's coordinator takes.
    pub gpu_coordinating: u64,
    /// `None` until measured: everything fits.
    pub cache_memory: Option<u64>,
    pub conversations: usize,
    /// When the latest used of them was; `None` without any.
    pub last_used: Option<Instant>,
    /// Of those, the ones with a turn in progress.
    pub in_turn: usize,
    /// PCs above their share: their caches go first.
    pub over_share: usize,
}

/// What `copies` of the `fixed` state of the recurrent layers take, the `unmarked`
/// bytes of it being held only once.
fn state_copies(fixed: u64, unmarked: u64, copies: u64) -> u64 {
    (fixed - unmarked)
        .saturating_mul(copies)
        .saturating_add(unmarked)
}

/// The conversations one PC may hold on a node before its cache memory is
/// measured (`Sessions::admit`).
const UNMEASURED_SESSIONS: usize = 16;

/// The KV caches of every conversation this node serves.
#[derive(Default)]
pub struct Sessions {
    map: HashMap<Key, Session>,
    uses: u64,
    /// Which parts of the trunk run on a GPU (`Held::gpu_parts`).
    on_gpu: Vec<bool>,
    /// The memory the caches on the GPU may take, once a mixed node set it: from
    /// then on they count against it, and those in RAM against the cache memory.
    /// Until then (and on a node of fixed layers) every cache counts against the
    /// cache memory.
    gpu_memory: Option<u64>,
    /// What `gpu_memory` was last worked out from, and what the caches on the GPU
    /// took then.
    gpu_read: (GpuCacheMemory, u64),
    /// What the node's coordinator holds: one more holder of the cache memory, in
    /// RAM and on the GPU, whose memory no question uses goes before any cache of
    /// a session.
    coordinating: Arc<Loads>,
    /// The node's ledger: what each PC weighs here (`weight_of`).
    ledger: Ledger,
    /// The peers whose refusal was logged lately, when, and how many more came since.
    refused: HashMap<PeerId, (Instant, u64)>,
    /// Tests run their GPU layers on the CPU, so no turn is ever short there: each
    /// of the next announced calls is refused as if it needed one of these
    /// (`Job::PretendShort`).
    #[cfg(test)]
    pretend_short: Vec<CacheNeed>,
}

/// How often the refusals of one peer get a line in the log, and of how many peers.
const REFUSAL_LOG_EVERY: Duration = Duration::from_secs(60);
const REFUSALS_LOGGED: usize = 64;

/// What a trim dropped: sessions, and the bytes they freed in the memory trimmed (a
/// visit with no cache there frees none, but goes with its conversation).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Trimmed {
    /// The cache memory trimmed to.
    pub memory: u64,
    pub sessions: usize,
    pub freed: u64,
}

/// Where the caches a count is about live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Memory {
    Ram,
    Gpu,
}

impl Sessions {
    /// No session yet, next to what the node's coordinator holds (`coordinating`).
    pub(crate) fn beside(coordinating: Arc<Loads>) -> Self {
        Self {
            coordinating,
            ..Self::default()
        }
    }

    /// The same, weighing each PC by what `ledger` says it has done for this node.
    pub(crate) fn with_ledger(mut self, ledger: Ledger) -> Self {
        self.ledger = ledger;
        self
    }

    /// How much `pc` weighs here: by the work it did for this node, as this node
    /// signed receipts for it (`admission::weight`). What `pc` signed for proves
    /// nothing: signing costs nothing.
    fn weight_of(&self, pc: &PeerId) -> u32 {
        admission::weight(self.ledger.account(pc).receipted)
    }

    /// Hands every session over (to a blocking thread), leaving none here but
    /// the same settings and the same coordinator's memory: if they never come
    /// back (a panic), the node still counts what its coordinator holds.
    fn lend(&mut self) -> Self {
        let left = Self {
            on_gpu: self.on_gpu.clone(),
            uses: self.uses,
            gpu_memory: self.gpu_memory,
            gpu_read: self.gpu_read,
            coordinating: self.coordinating.clone(),
            ledger: self.ledger.clone(),
            ..Self::default()
        };
        std::mem::replace(self, left)
    }

    /// The bytes `session`'s caches take in `memory`.
    fn bytes_in(&self, session: &Session, memory: Memory) -> u64 {
        self.split(session.bytes(), session.gpu_bytes(&self.on_gpu), memory)
    }

    /// Of `bytes`, `gpu` of them on a GPU, those that count in `memory`: until the GPU
    /// has a memory of its own, all of them in the RAM's.
    fn split(&self, bytes: u64, gpu: u64, memory: Memory) -> u64 {
        let gpu = match self.gpu_memory {
            Some(_) => gpu,
            None => 0,
        };
        match memory {
            Memory::Ram => bytes - gpu,
            Memory::Gpu => gpu,
        }
    }

    /// Bytes of cache held in `memory` across all sessions.
    fn held_in(&self, memory: Memory) -> u64 {
        self.map.values().map(|s| self.bytes_in(s, memory)).sum()
    }

    /// Bytes of cache held on the GPU (0 before its memory is set), what
    /// coordinating holds there included.
    pub fn gpu_bytes(&self) -> u64 {
        self.held_in(Memory::Gpu) + self.coordinating.usage().gpu.held
    }

    /// What the sessions take from `memory`, as the admission policy counts it.
    fn sessions_taken(&self, memory: Memory) -> u64 {
        admission::taken(&self.cached(memory))
    }

    /// The room `limit` of `memory` leaves the sessions, taking `taken` there:
    /// what coordinating holds there and no question uses goes first, as far
    /// as needed.
    fn room_for_sessions(&self, memory: Memory, taken: u64, limit: u64) -> u64 {
        limit.saturating_sub(self.coordinating.make_room(memory, taken, limit))
    }

    /// Whether to log a refusal of `peer` at `now`, and if so how many of its own
    /// went unlogged since its last line. Anyone can send requests to be refused:
    /// they must not fill the log.
    fn refusal_to_log(&mut self, peer: PeerId, now: Instant) -> Option<u64> {
        let recent = |at: Instant| now.saturating_duration_since(at) < REFUSAL_LOG_EVERY;
        if let Some((at, unlogged)) = self.refused.get_mut(&peer)
            && recent(*at)
        {
            *unlogged += 1;
            return None;
        }
        if self.refused.len() >= REFUSALS_LOGGED && !self.refused.contains_key(&peer) {
            self.refused.retain(|_, (at, _)| recent(*at));
            if self.refused.len() >= REFUSALS_LOGGED {
                return None;
            }
        }
        let before = self.refused.insert(peer, (now, 0));
        Some(before.map_or(0, |(_, unlogged)| unlogged))
    }

    /// Whether session `key` can go on at `offset`. A request that starts beyond
    /// what the cache holds (including any request of an unknown session that
    /// does not start at 0) cannot be served: the positions in between are gone.
    fn check(&mut self, key: Key, offset: usize) -> Result<(), String> {
        let known = self.map.get(&key).map_or(0, Session::len);
        if offset > known {
            let (peer, session, _) = key;
            if let Some(unlogged) = self.refusal_to_log(peer, Instant::now()) {
                info!(
                    asker = %short_peer(&peer),
                    holds = known,
                    asked = offset,
                    unlogged,
                    "conversation memory not held: its client has to start over"
                );
            }
            return Err(format!(
                "{CACHE_LOST}: session {session} of {peer} holds {known} positions, asked for {offset}"
            ));
        }
        Ok(())
    }

    /// The cache of the one-part trunk of session `key`, made by `fresh` if it is new,
    /// for a request that passed `check` (tests; `run` takes the whole `session`).
    #[cfg(test)]
    pub fn get(&mut self, key: Key, fresh: impl FnOnce() -> KvCache) -> &mut KvCache {
        &mut self.session(key, || vec![fresh()]).trunk[0]
    }

    /// Session `key`, with the trunk caches `fresh` makes if it is new, for a request
    /// that passed `check`.
    fn session(&mut self, key: Key, fresh: impl FnOnce() -> Vec<KvCache>) -> &mut Session {
        self.uses += 1;
        let now = Instant::now();
        let session = self.map.entry(key).or_insert_with(|| Session {
            trunk: fresh(),
            disk: Vec::new(),
            used: now,
            use_: 0,
            commitment: None,
            granted: None,
        });
        session.used = now;
        session.use_ = self.uses;
        session
    }

    /// Whether the caches of session `key` hold `offset` positions in each layer of
    /// `parts`.
    fn reaches(&self, key: Key, parts: &[Part], offset: usize) -> bool {
        self.map.get(&key).is_some_and(|s| {
            parts.iter().all(|part| {
                let cache = match part.place {
                    Place::Trunk(i) => s.trunk.get(i),
                    Place::Disk(i) => s.disk.get(i).and_then(Option::as_ref),
                };
                cache.is_some_and(|cache| cache.reaches(part.local.clone(), offset))
            })
        })
    }

    /// The disk tramos changed from layers `old` to `new`: forgets the sessions that
    /// went through one that is gone, since their caches no longer match. The others
    /// keep the caches of the tramos that stay, and get an empty cache of a new one
    /// when they first go through it.
    fn leave_disk(&mut self, old: &[Range<usize>], new: &[Range<usize>]) -> usize {
        let before = self.map.len();
        self.map.retain(|_, s| {
            let mut caches = std::mem::take(&mut s.disk);
            caches.resize_with(old.len(), || None);
            s.disk = (new.iter())
                .map(|layers| {
                    let kept = old.iter().position(|o| o == layers);
                    kept.and_then(|i| caches[i].take())
                })
                .collect();
            caches.iter().flatten().all(|cache| cache.bytes() == 0)
        });
        before - self.map.len()
    }

    /// What coordinating holds in `memory` and no trim of it drops.
    fn kept_by_coordinating(&self, memory: Memory) -> u64 {
        let side = self.coordinating.usage().of(memory);
        side.held.saturating_sub(side.droppable)
    }

    /// What `call`, an announced turn, would need on the GPU with every cache gone, if
    /// it is short of room there even so and moving layers would hurt nobody: `None`
    /// for an unannounced call, a node without a GPU memory or without GPU layers in
    /// the call, another conversation with a turn in progress, or a turn that fits.
    pub(crate) fn gpu_need(&self, call: &Call, layers: Range<u32>) -> Option<CacheNeed> {
        let limit = self.gpu_memory?;
        if call.until == 0 || (call.costs.gpu_per_position == 0 && call.costs.gpu_fixed == 0) {
            return None;
        }
        let busy = self.map.iter().any(|((peer, session, _), s)| {
            s.commitment.is_some() && (*peer, *session) != (call.key.0, call.key.1)
        });
        if busy {
            return None;
        }
        let target = call.until.max(call.offset + call.rows);
        let positions = grown_by(None, call, target);
        let coordinating = self.kept_by_coordinating(Memory::Gpu);
        let room = limit.saturating_sub(coordinating);
        let (memory, caches) = self.gpu_read;
        let needed = (positions.saturating_mul(call.costs.gpu_per_position)).saturating_add(
            state_copies(call.costs.gpu_fixed, call.costs.gpu_unmarked, 2),
        );
        (needed > room).then_some(CacheNeed {
            ask: 0,
            asker: call.key.0,
            layers,
            positions,
            memory,
            caches,
            coordinating,
            ram_per_position: call.costs.per_position - call.costs.gpu_per_position,
            in_turn: 0,
        })
    }

    /// Makes room for `call` as the admission policy says, dropping other
    /// sessions if needed, or says why it does not fit in `cache_memory` (none
    /// before it is measured: everything fits); refused, nothing changes but
    /// lapsed commitments. Answers the room to keep for the turn, if the call
    /// announced one (`commit` keeps it once the call is done).
    pub fn admit(
        &mut self,
        call: &Call,
        cache_memory: Option<u64>,
        now: Instant,
    ) -> Result<Option<Commitment>, Refused> {
        self.release(now);
        let session = self.map.get(&call.key);
        if cache_memory.is_none() && session.is_none() {
            // Before the cache memory is measured nothing else bounds a PC: cap
            // how many conversations it may open meanwhile.
            let pc = call.key.0;
            let open: HashSet<u64> = (self.map.keys())
                .filter(|key| key.0 == pc)
                .map(|key| key.1)
                .collect();
            if open.len() >= UNMEASURED_SESSIONS && !open.contains(&call.key.1) {
                return Err(Refused::Quota {
                    needed: 0,
                    share: 0,
                });
            }
        }
        let end = call.offset + call.rows;
        let announced = call.until > 0;
        let within_commitment = session
            .and_then(|s| s.commitment)
            .is_some_and(|c| c.covers(call, end));
        if !announced && within_commitment {
            return Ok(None); // its room is kept
        }
        let target = if announced { call.until.max(end) } else { end };
        let grown = grown_by(session, call, target);
        // Starting over gives back what the caches held.
        let (kept, kept_gpu) = match session {
            Some(s) if call.offset > 0 => (s.bytes(), s.gpu_bytes(&self.on_gpu)),
            _ => (0, 0),
        };
        // The recurrent layers keep their state and, to roll back inside a short
        // call, a copy of it per position and one more; a turn announced makes such
        // calls of one position. What the session holds of it is in its bytes.
        let marks = if call.rows <= kv::MAX_MARKS {
            call.rows as u64 + 1
        } else {
            1
        };
        let copies = if announced { marks.max(2) } else { marks };
        let (state, gpu_state) = match session {
            Some(s) if call.offset > 0 => s.state_bytes(&self.on_gpu),
            _ => (0, 0),
        };
        let commitment_of = |copies| Commitment {
            until: target,
            bytes: kept
                + call.costs.per_position * grown
                + state_copies(call.costs.fixed, call.costs.unmarked, copies).saturating_sub(state),
            gpu: kept_gpu
                + call.costs.gpu_per_position * grown
                + state_copies(call.costs.gpu_fixed, call.costs.gpu_unmarked, copies)
                    .saturating_sub(gpu_state),
            costs: call.costs,
        };
        // A session that never announced a turn that covers this call answers for
        // its share like one that announces it.
        let counts_as_announced = announced
            || !session
                .and_then(|s| s.granted)
                .is_some_and(|c| c.covers(call, end));
        let weight = self.weight_of(&call.key.0);
        // The sessions to drop for `commitment` to fit.
        let room_for = |commitment: &Commitment| {
            let then = |memory| self.split(commitment.bytes, commitment.gpu, memory);
            let mut go = Vec::new();
            for (memory, limit) in [(Memory::Ram, cache_memory), (Memory::Gpu, self.gpu_memory)] {
                let ask = Ask {
                    key: call.key,
                    extra: then(memory)
                        .saturating_sub(session.map_or(0, |s| self.bytes_in(s, memory))),
                    announced: counts_as_announced,
                    weight,
                };
                // Most calls need nothing more (a decoding step inside the room its
                // cache reserved): no need to describe every session to the policy.
                let Some(limit) = limit.filter(|_| ask.extra > 0) else {
                    continue;
                };
                let cached = self.cached(memory);
                // What coordinating holds and no question uses counts as room: a
                // call refused even with it leaves it there. Its ends and draft are
                // loaded before the turn is admitted, though, and may be larger than
                // the cache memory the room_of reserve left: that mandatory memory
                // still has to have its turn's cache beside it (the node's share left
                // 30% of the memory free for just such a load).
                let in_use = self.kept_by_coordinating(memory);
                // Only when the mandatory load itself is over the published memory:
                // a turn still needs its cache beside it. With no such overrun the
                // limit stays the policy's and oversized turns are refused as before.
                let limit = if in_use > limit {
                    in_use.saturating_add(ask.extra)
                } else {
                    limit
                };
                admission::make_room(&cached, &ask, limit.saturating_sub(in_use)).inspect_err(
                    |refused| {
                        debug!(
                            ?memory,
                            limit_mb = limit >> 20,
                            coordinating_mb = in_use >> 20,
                            extra_mb = ask.extra >> 20,
                            "turn refused: {refused}"
                        );
                    },
                )?;
                // It goes first, as far as needed; then the sessions, as far as still
                // needed (a question may have taken some of it meanwhile).
                let taken = admission::taken(&cached) + ask.extra;
                let room = self.room_for_sessions(memory, taken, limit);
                go.extend(admission::make_room(&cached, &ask, room)?);
            }
            Ok(go)
        };
        let mut commitment = commitment_of(copies);
        let go = match room_for(&commitment) {
            // The marks of a short first call do not refuse a turn that fits with one
            // copy of the state. The later calls of an announced turn make marks
            // unchecked anyway, so this lets a peer hold no more than that does.
            Err(_) if announced && copies > 2 => {
                commitment = commitment_of(2);
                room_for(&commitment)?
            }
            go => go?,
        };
        for key in go {
            self.forget(key, "its memory is needed for another turn");
        }
        Ok(announced.then_some(commitment))
    }

    /// Keeps `commitment` for session `key`, unless it already reached its end.
    pub fn commit(&mut self, key: Key, commitment: Commitment) {
        if let Some(session) = self.map.get_mut(&key) {
            session.granted = Some(commitment);
            session.commitment = (session.len() < commitment.until).then_some(commitment);
        }
    }

    /// Whether session `key` has a turn in progress.
    fn in_turn(&self, key: Key) -> bool {
        self.map.get(&key).is_some_and(|s| s.commitment.is_some())
    }

    /// Lets go of the commitments that are over as of `now`: the session
    /// reached its end, or went `COMMIT_IDLE` without calls.
    fn release(&mut self, now: Instant) {
        for session in self.map.values_mut() {
            let idle = now.saturating_duration_since(session.used) > COMMIT_IDLE;
            if session
                .commitment
                .is_some_and(|c| idle || session.len() >= c.until)
            {
                session.commitment = None;
            }
        }
    }

    /// Forgets the sessions with no turn in progress that were unused for `idle` as
    /// of `now`; the cache memory they count against stays.
    fn drop_idle(&mut self, idle: Duration, now: Instant) {
        self.release(now);
        let before = self.map.len();
        self.map
            .retain(|_, s| s.commitment.is_some() || now.saturating_duration_since(s.used) < idle);
        if before > self.map.len() {
            info!(
                sessions = before - self.map.len(),
                "the GPU is short of memory: idle conversations' caches dropped"
            );
        }
    }

    /// Drops caches as the admission policy says until what is held fits in
    /// `cache_memory` (turns in progress are spared); answers what went.
    pub fn trim(&mut self, cache_memory: u64, now: Instant) -> Trimmed {
        self.release(now);
        let taken = self.sessions_taken(Memory::Ram);
        let room = self.room_for_sessions(Memory::Ram, taken, cache_memory);
        Trimmed {
            memory: cache_memory,
            ..self.trim_in(Memory::Ram, room)
        }
    }

    /// Sets the memory the caches on the GPU may take (`gpu_memory`) to what `set`
    /// stands for, and drops caches as the admission policy says until those there fit
    /// in it; answers what went.
    pub fn trim_gpu(&mut self, set: GpuCacheMemory, now: Instant) -> Trimmed {
        self.release(now);
        // The caches already on the GPU count there from now on, also in what `set`
        // stands for: its `own` includes them.
        self.gpu_memory.get_or_insert(0);
        let caches = self.gpu_bytes();
        self.gpu_read = (set, caches);
        let memory = set.bytes(caches, self.gpu_taken());
        self.gpu_memory = Some(memory);
        let taken = self.sessions_taken(Memory::Gpu);
        let room = self.room_for_sessions(Memory::Gpu, taken, memory);
        Trimmed {
            memory,
            ..self.trim_in(Memory::Gpu, room)
        }
    }

    /// Drops caches as the admission policy says until those in `memory` fit in
    /// `limit`, the commitments that are over already released; answers what went.
    fn trim_in(&mut self, memory: Memory, limit: u64) -> Trimmed {
        let mut trimmed = Trimmed {
            memory: limit,
            ..Trimmed::default()
        };
        for key in admission::trim(&self.cached(memory), limit) {
            if let Some(session) = self.map.remove(&key) {
                trimmed.sessions += 1;
                trimmed.freed += self.bytes_in(&session, memory);
            }
        }
        trimmed
    }

    /// Which parts of the trunk run on a GPU from now on. When none do, the
    /// caches are all in RAM: forget their GPU memory, so no more of it is
    /// published for layers that left.
    pub(crate) fn set_on_gpu(&mut self, on_gpu: Vec<bool>) {
        self.on_gpu = on_gpu;
        if self.on_gpu.iter().all(|&on| !on) {
            self.gpu_memory = None;
        }
    }

    /// Whether some part of the trunk runs on a GPU.
    fn uses_gpu(&self) -> bool {
        self.on_gpu.iter().any(|&on| on)
    }

    /// Gives the GPU's memory pool back to the driver, if this node has a GPU trunk.
    fn trim_gpu_pool(&self) {
        if self.uses_gpu() {
            iamule_model::cuda::trim_memory_pool();
        }
    }

    /// Every session as the admission policy sees it, by its caches in `memory`.
    fn cached(&self, memory: Memory) -> Vec<Cached> {
        self.map
            .iter()
            .map(|(key, s)| Cached {
                key: *key,
                bytes: self.bytes_in(s, memory),
                last_use: s.use_,
                committed: s.commitment.map(|c| self.split(c.bytes, c.gpu, memory)),
                weight: self.weight_of(&key.0),
            })
            .collect()
    }

    /// How the caches stand against `cache_memory`, what coordinating holds included.
    pub fn status(&self, cache_memory: Option<u64>) -> CacheStatus {
        let coordinating = self.coordinating.usage();
        let droppable = |memory| {
            (self.map.values())
                .filter(|s| s.commitment.is_none())
                .map(|s| self.bytes_in(s, memory))
                .sum::<u64>()
        };
        CacheStatus {
            held: self.held_in(Memory::Ram) + coordinating.ram.held,
            coordinating: coordinating.ram.held,
            droppable: droppable(Memory::Ram) + coordinating.ram.droppable,
            gpu_held: self.held_in(Memory::Gpu) + coordinating.gpu.held,
            gpu_droppable: droppable(Memory::Gpu) + coordinating.gpu.droppable,
            gpu_coordinating: coordinating.gpu.held,
            cache_memory,
            conversations: self.len(),
            last_used: self.map.values().map(|s| s.used).max(),
            in_turn: (self.map.iter())
                .filter(|(_, s)| s.commitment.is_some())
                .map(|((peer, session, _), _)| (*peer, *session))
                .collect::<HashSet<_>>()
                .len(),
            over_share: cache_memory
                .map_or(0, |m| admission::over_share(&self.cached(Memory::Ram), m)),
        }
    }

    /// Forgets every session; the memories they count against stay.
    fn forget_all(&mut self) {
        self.map.clear();
    }

    /// Forgets session `key`, saying `why`: its client has to start it over.
    pub fn forget(&mut self, key: Key, why: &str) {
        if let Some(session) = self.map.remove(&key) {
            info!(
                asker = %short_peer(&key.0),
                positions = session.len(),
                "conversation memory dropped: {why}"
            );
        }
    }

    /// Ends the turn of session `key`, as its client announced. When `kept` the
    /// conversation goes on: its cache stays, only its room is given back. Otherwise
    /// nothing of it is left: the session is forgotten, and the bytes it held (RAM
    /// and GPU) are answered.
    pub fn end_turn(&mut self, key: Key, kept: bool) -> Option<u64> {
        if kept {
            if let Some(session) = self.map.get_mut(&key) {
                session.commitment = None;
            }
            return None;
        }
        let session = self.map.remove(&key)?;
        Some(session.bytes())
    }

    /// Forgets the sessions unused for more than `ttl` as of `now`.
    pub fn expire(&mut self, now: Instant, ttl: Duration) {
        let before = self.map.len();
        self.map
            .retain(|_, s| now.saturating_duration_since(s.used) <= ttl);
        if before > self.map.len() {
            info!(
                sessions = before - self.map.len(),
                "conversation memory dropped: unused for {} minutes",
                ttl.as_secs() / 60
            );
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Bytes of cache held across all sessions, and what coordinating holds in RAM.
    pub fn bytes(&self) -> u64 {
        self.map.values().map(Session::bytes).sum::<u64>() + self.coordinating.usage().ram.held
    }

    /// Bytes the sessions take from the cache memory: each its cache or the
    /// room kept for its turn in progress, whichever is bigger; and what
    /// coordinating holds in RAM. `trim` drops nothing while the cache memory is
    /// at least this.
    pub fn taken(&self) -> u64 {
        self.sessions_taken(Memory::Ram) + self.coordinating.usage().ram.held
    }

    /// `taken` on the GPU.
    pub fn gpu_taken(&self) -> u64 {
        self.sessions_taken(Memory::Gpu) + self.coordinating.usage().gpu.held
    }
}

/// The positions the caches of a session (`session`, if it exists) grow by to
/// reach `target`, as `LayerKv` does: `target` rounded up to the granule, however
/// the calls of the turn get there. A call at 0 starts over.
fn grown_by(session: Option<&Session>, call: &Call, target: usize) -> u64 {
    let capacity = match session {
        Some(session) if call.offset > 0 => session.capacity(),
        _ => 0,
    };
    (kv::capacity_to(capacity, target, call.max_positions) - capacity) as u64
}

/// What this node loaded: a run of layers (the trunk) with whatever experts of them
/// it holds, and experts it holds besides them (as a helper), which it computes for
/// any trunk, its own included; and whole layers it runs reading them from disk on
/// every call (an automatic node's disk tramos: at most one right before the trunk,
/// one right after and one detached from it, or one alone), which hold no weights.
/// A chain reaches a detached tramo on a visit of its own (`StageRequest::visit`):
/// each visit keeps its own caches.
///
/// The trunk runs in up to three parts, contiguous and each on its device: a mixed node
/// (design 5.3) runs its first layers on its GPU with their experts, the next ones on
/// its GPU with their experts in RAM (`extra`), and the rest on the CPU.
pub struct Held {
    /// The model it is a part of, as peers announce it. The constructors leave it
    /// empty: whoever serves the `Held` sets it (`of`; `run_node` does for the one it
    /// starts with, and an automatic node's loads take it from what they load).
    pub(crate) model: Arc<str>,
    /// The parts of the trunk, in layer order, each starting where the one before
    /// ends; none without a trunk.
    pub(crate) trunk: Vec<Stage>,
    pub(crate) extra: ExpertBank,
    /// Width of the model's rows.
    pub(crate) hidden_size: usize,
    /// The disk tramos, in layer order. Not warmed up: nothing of them stays in memory.
    pub disk: Vec<DiskTramo>,
}

/// Weights on a GPU are freed in the context current on the thread that drops them,
/// which is not always one that computed (the work loop's, say): the GPU's is made
/// current first.
impl Drop for Held {
    fn drop(&mut self) {
        if self.trunk.iter().any(|stage| !stage.device().is_cpu()) {
            iamule_model::bind_gpu();
        }
    }
}

/// Where a part of a call runs: a part of the trunk (its index in `Held::trunk`), or a
/// disk tramo (its index in `Held::disk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Trunk(usize),
    Disk(usize),
}

/// A part of a call: the layers it runs in one place, and the same as positions in
/// that place's cache.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Part {
    place: Place,
    layers: Range<usize>,
    local: Range<usize>,
}

/// Where a disk tramo reads its layers.
pub trait DiskReads: Send + Sync {
    /// A source of the model's tensors for one call: dropped with the call, so no
    /// piece it read stays in memory.
    fn source(&self) -> Result<Box<dyn TensorSource + Send + '_>>;
}

/// Calls whose speed counts for `DiskRuns::micros`.
pub(crate) const RECENT_DISK_CALLS: usize = 8;

/// How the disk tramos of a node run, whichever it holds: one call at a time, never
/// while the node measures its memory (`idle`), each timed.
#[derive(Default)]
pub struct DiskRuns {
    /// Held while disk layers run.
    running: Mutex<()>,
    /// Microseconds per layer of the last decoding calls, newest last.
    recent: Mutex<VecDeque<u32>>,
}

impl DiskRuns {
    /// Runs `f` (disk layers) once no other call runs disk layers.
    fn run<T>(&self, f: impl FnOnce() -> T) -> T {
        let _running = lock(&self.running);
        f()
    }

    /// Counts a call that ran `layers` disk layers on `rows` positions in `took`, if
    /// it was a decoding call (at most `ROWWISE_MAX` rows: a step, or the check of
    /// the drafts). A prompt's chunk spreads the reading of each layer over its rows,
    /// so it says nothing of what one step costs, which is what clients weigh (as
    /// `Holdings::layer_micros`: one layer on one position).
    fn record(&self, took: Duration, layers: usize, rows: usize) {
        if rows > ROWWISE_MAX {
            return;
        }
        let micros = (took.as_micros() / layers.max(1) as u128).max(1);
        let mut recent = lock(&self.recent);
        if recent.len() == RECENT_DISK_CALLS {
            recent.pop_front();
        }
        recent.push_back(u32::try_from(micros).unwrap_or(u32::MAX));
    }

    /// The best time per layer of the last decoding calls, in microseconds; 0 before
    /// any.
    pub fn micros(&self) -> u32 {
        lock(&self.recent).iter().copied().min().unwrap_or(0)
    }

    /// `f`, run while no disk layer does (none starts until it ends), or `None` if
    /// one is running now: what a disk call reads takes memory only while it runs,
    /// so a measurement of the node's memory must not see it.
    pub fn idle<T>(&self, f: impl FnOnce() -> T) -> Option<T> {
        let _idle = match self.running.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        Some(f())
    }
}

/// Whole layers a node runs reading them on every call (an automatic node's disk
/// tramo): `DiskLayers` and where it reads them.
pub struct DiskTramo {
    layers: DiskLayers,
    max_positions: usize,
    reads: Arc<dyn DiskReads>,
    runs: Arc<DiskRuns>,
}

impl DiskTramo {
    /// `layers` of the model `config` describes, read through `reads`, run as `runs`
    /// says (the node's, the same across swaps).
    pub fn new(
        config: ModelConfig,
        layers: Range<usize>,
        reads: Arc<dyn DiskReads>,
        runs: Arc<DiskRuns>,
    ) -> Result<Self> {
        let max_positions = config.max_positions();
        Ok(Self {
            layers: DiskLayers::new(config, layers, &Device::Cpu)?,
            max_positions,
            reads,
            runs,
        })
    }

    pub fn layers(&self) -> Range<usize> {
        self.layers.layers()
    }

    /// Runs `layers` (within `self.layers()`) on `hidden`, with `cache` of the
    /// conversation, reading them for this call alone; on the CPU.
    fn forward(
        &self,
        hidden: &Tensor,
        offset: usize,
        positions: &Positions,
        cache: &mut KvCache,
        layers: Range<usize>,
    ) -> Result<Tensor> {
        let hidden = hidden.to_device(&Device::Cpu)?;
        let rows = hidden.dim(1)?;
        self.runs.run(|| {
            let started = Instant::now();
            let mut source = self.reads.source()?;
            let out = self.layers.forward_at(
                &mut *source,
                &hidden,
                offset,
                positions,
                cache,
                layers.clone(),
            )?;
            drop(source);
            self.runs.record(started.elapsed(), layers.len(), rows);
            Ok(out)
        })
    }
}

impl Held {
    /// A run of layers, with whatever experts of them `stage` holds.
    pub fn trunk(stage: Stage) -> Self {
        Self::in_parts(vec![stage]).expect("one part is contiguous")
    }

    /// A run of layers in parts (`stages`, in layer order and contiguous, perhaps on
    /// different devices), with whatever experts of them each holds.
    pub fn in_parts(stages: Vec<Stage>) -> Result<Self> {
        let hidden_size = stages.first().map_or(0, |s| s.config().hidden_size);
        for pair in stages.windows(2) {
            let (a, b) = (&pair[0].spec().layers, &pair[1].spec().layers);
            ensure!(
                a.end == b.start,
                "the parts of a trunk must be contiguous: {a:?} and {b:?}"
            );
        }
        Ok(Self {
            model: Arc::from(""),
            hidden_size,
            trunk: stages,
            extra: ExpertBank::default(),
            disk: Vec::new(),
        })
    }

    /// Only experts, no trunk.
    pub fn helper(bank: ExpertBank, hidden_size: usize) -> Self {
        Self {
            model: Arc::from(""),
            trunk: Vec::new(),
            extra: bank,
            hidden_size,
            disk: Vec::new(),
        }
    }

    /// Nothing yet.
    pub fn nothing() -> Self {
        Self::helper(ExpertBank::default(), 0)
    }

    /// Whether it holds any part of its model: layers, or experts.
    pub fn holds_any(&self) -> bool {
        !self.trunk.is_empty() || !self.disk.is_empty() || self.extra.bytes() > 0
    }

    /// This, as a part of `model` (see [`Held::model`]).
    pub fn of(mut self, model: impl Into<Arc<str>>) -> Self {
        self.model = model.into();
        self
    }

    /// The layers of the trunk, if there is one.
    pub fn trunk_layers(&self) -> Option<Range<usize>> {
        let (first, last) = (self.trunk.first()?, self.trunk.last()?);
        Some(first.spec().layers.start..last.spec().layers.end)
    }

    /// The layers of each part of the trunk, in order.
    pub fn trunk_parts(&self) -> Vec<Range<usize>> {
        (self.trunk.iter())
            .map(|s| s.spec().layers.clone())
            .collect()
    }

    /// Whether each part of the trunk runs on a GPU, in order.
    pub fn gpu_parts(&self) -> Vec<bool> {
        (self.trunk.iter()).map(Stage::on_gpu).collect()
    }

    /// The layers of the disk tramos, in order.
    pub fn disk_layers(&self) -> Vec<Range<usize>> {
        self.disk.iter().map(DiskTramo::layers).collect()
    }

    /// `asked` as the parts a call runs, in layer order: up to five, the disk tramo
    /// before the trunk, the trunk's parts and the disk tramo after it; or `None` if
    /// they do not hold it all. A layer in the trunk and on disk (a trunk that grew
    /// into a disk tramo, until the tramo leaves it out) runs in the trunk alone: never
    /// twice.
    fn parts(&self, asked: &Range<usize>) -> Option<Vec<Part>> {
        let trunk = self.trunk_layers();
        let trunk_parts = self.trunk_parts();
        let mut parts = Vec::new();
        let mut at = asked.start;
        while at < asked.end {
            let in_trunk = (trunk_parts.iter().enumerate()).find(|(_, t)| t.contains(&at));
            let (place, held, end) = match in_trunk {
                Some((i, t)) => (Place::Trunk(i), t.clone(), t.end),
                None => {
                    let (i, held) = (self.disk.iter().map(DiskTramo::layers).enumerate())
                        .find(|(_, d)| d.contains(&at))?;
                    // It stops where the trunk starts, if it does in it.
                    let end = match &trunk {
                        Some(t) if at < t.start => held.end.min(t.start),
                        _ => held.end,
                    };
                    (Place::Disk(i), held, end)
                }
            };
            let layers = at..end.min(asked.end);
            at = layers.end;
            parts.push(Part {
                place,
                local: layers.start - held.start..layers.end - held.start,
                layers,
            });
        }
        Some(parts)
    }

    /// Runs `hidden` through `parts` in order, at `offset` of `session`, its rows at
    /// `positions`; `remote` computes the experts the trunk lacks.
    fn forward(
        &self,
        hidden: Tensor,
        offset: usize,
        positions: &Positions,
        session: &mut Session,
        remote: &dyn ExpertCompute,
        parts: &[Part],
    ) -> Result<Tensor> {
        session.disk.resize_with(self.disk.len(), || None);
        parts.iter().try_fold(hidden, |h, part| match part.place {
            Place::Trunk(i) => {
                let stage = &self.trunk[i];
                // The activations move to where the part runs: a row per position.
                let h = h.to_device(stage.device())?;
                let cache = &mut session.trunk[i];
                let layers = part.layers.clone();
                stage.forward_layers_at(&h, offset, positions, cache, remote, layers)
            }
            Place::Disk(i) => {
                let tramo = &self.disk[i];
                let cache = session.disk[i].get_or_insert_with(|| tramo.layers.new_cache());
                tramo.forward(&h, offset, positions, cache, part.layers.clone())
            }
        })
    }

    /// The layers of the trunk part `i` that take cache when `local` of them run: a
    /// ggml trunk allocates it for all of them at once.
    fn cached(&self, i: usize, local: &Range<usize>) -> Range<usize> {
        match self.trunk[i].cache_is_whole() {
            true => 0..self.trunk[i].spec().layers.len(),
            false => local.clone(),
        }
    }

    /// Bytes of fixed state the recurrent layers of `parts` keep for a conversation,
    /// and of those, the bytes of layers that keep no marks: each in all, and on a
    /// GPU.
    fn fixed_state_bytes(&self, parts: &[Part]) -> [(u64, u64); 2] {
        parts.iter().fold([(0, 0); 2], |sums, part| {
            let layers = part.layers.clone();
            let (bytes, on_gpu) = match part.place {
                Place::Trunk(i) => {
                    let stage = &self.trunk[i];
                    (stage.state_costs(layers), stage.on_gpu())
                }
                Place::Disk(i) => {
                    let config = self.disk[i].layers.config();
                    let bytes = [
                        config.fixed_state_bytes(layers.clone()),
                        config.unmarked_state_bytes(layers),
                    ];
                    (bytes, false)
                }
            };
            std::array::from_fn(|k| {
                let (all, gpu) = sums[k];
                (all + bytes[k], gpu + if on_gpu { bytes[k] } else { 0 })
            })
        })
    }

    /// Bytes of cache one position takes in the layers of `parts`.
    fn cache_bytes_per_position(&self, parts: &[Part]) -> u64 {
        (parts.iter())
            .map(|part| match part.place {
                Place::Trunk(i) => {
                    self.trunk[i].cache_bytes_per_position(self.cached(i, &part.local))
                }
                Place::Disk(i) => self.disk[i]
                    .layers
                    .cache_bytes_per_position(part.layers.clone()),
            })
            .sum()
    }

    /// Cache bytes one position takes in each trunk layer of `layers`, in order.
    pub(crate) fn trunk_layer_cache_bytes(&self, layers: Range<usize>) -> Vec<u64> {
        (self.trunk.iter())
            .flat_map(|stage| {
                let held = stage.spec().layers.clone();
                let asked = layers.start.max(held.start)..layers.end.min(held.end);
                asked.map(move |layer| {
                    let local = layer - held.start;
                    stage.cache_bytes_per_position(local..local + 1)
                })
            })
            .collect()
    }

    /// Of `cache_bytes_per_position`, the bytes in the parts that run on a GPU.
    fn gpu_cache_bytes_per_position(&self, parts: &[Part]) -> u64 {
        (parts.iter())
            .filter_map(|part| match part.place {
                Place::Trunk(i) if self.trunk[i].on_gpu() => {
                    Some(self.trunk[i].cache_bytes_per_position(self.cached(i, &part.local)))
                }
                _ => None,
            })
            .sum()
    }

    /// Positions the model takes (the caches' limit); 0 holding no layers.
    fn max_positions(&self) -> usize {
        match (self.trunk.first(), self.disk.first()) {
            (Some(stage), _) => stage.max_positions(),
            (None, Some(tramo)) => tramo.max_positions,
            (None, None) => 0,
        }
    }

    /// `0..12`, `0..12 and 12..20 on disk`, `12..20 on disk`, `2..3 on disk and 3..12
    /// and 12..20 on disk`, `0..8 on the GPU and 8..12`.
    fn describe_layers(&self) -> String {
        let trunk = (self.trunk.iter()).map(|stage| {
            let t = &stage.spec().layers;
            let on = if !stage.on_gpu() { "" } else { " on the GPU" };
            (t.start, format!("{t:?}{on}"))
        });
        let on_disk = (self.disk_layers().into_iter()).map(|d| (d.start, format!("{d:?} on disk")));
        let mut all: Vec<(usize, String)> = trunk.chain(on_disk).collect();
        all.sort();
        let all: Vec<String> = all.into_iter().map(|(_, s)| s).collect();
        all.join(" and ")
    }

    /// The bank that holds expert `expert` of `layer`, if any does, and the device it
    /// computes on.
    fn bank_of(&self, layer: u32, expert: u32) -> Option<(&ExpertBank, &Device)> {
        (self
            .trunk
            .iter()
            .map(|stage| (stage.experts(), stage.device())))
        .chain([(&self.extra, &Device::Cpu)])
        .find(|(bank, _)| bank.has(layer, expert))
    }

    /// Runs everything held once, so the first request does not pay for it:
    /// the trunk's blocks, and then every expert (the trunk's own warm-up
    /// only reaches the experts a zero input routes to).
    pub fn warm_up(&self, cancel: Option<&AtomicBool>) -> Result<()> {
        let started = Instant::now();
        let mut experts = 0;
        for stage in &self.trunk {
            stage.warm_up(cancel)?;
            experts += stage
                .experts()
                .warm_up(self.hidden_size, stage.device(), cancel)?;
        }
        experts += self.extra.warm_up(self.hidden_size, &Device::Cpu, cancel)?;
        info!(experts, took = ?started.elapsed(), "warmed up");
        Ok(())
    }
}

impl Held {
    /// How long the trunk takes to run one of its layers on one position, in
    /// microseconds (the best of a few runs, warmed up; experts held elsewhere answer
    /// zeros, so it is the node's own speed). A trunk in parts gives one figure, so
    /// that clients weigh chains as before (design 5.3): the time of every part over
    /// all their layers, the mean of the parts weighted by their layers. 0 without a
    /// trunk.
    pub fn layer_micros(&self) -> Result<u32> {
        if self.trunk.is_empty() {
            return Ok(0);
        }
        let mut took = 0;
        for stage in &self.trunk {
            took += stage.time_one_position(3)?.as_micros();
        }
        let layers: usize = self.trunk.iter().map(|s| s.spec().layers.len()).sum();
        let micros = took / layers.max(1) as u128;
        Ok(u32::try_from(micros.max(1)).unwrap_or(u32::MAX))
    }
}

/// The experts a trunk lacks: those its node holds as a helper are computed here,
/// the others by `remote`, each answer in the order asked.
struct LocalFirst<'a> {
    bank: &'a ExpertBank,
    remote: &'a dyn ExpertCompute,
}

impl ExpertCompute for LocalFirst<'_> {
    fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
        let (here, away): (Vec<_>, Vec<_>) = work
            .into_iter()
            .enumerate()
            .partition(|(_, (expert, _))| self.bank.has(layer, *expert));
        if here.is_empty() {
            return self
                .remote
                .compute(layer, away.into_iter().map(|(_, w)| w).collect());
        }
        let mut out: Vec<Option<Tensor>> = vec![None; here.len() + away.len()];
        let (here_at, here): (Vec<usize>, Vec<_>) = here.into_iter().unzip();
        for (i, t) in here_at.into_iter().zip(self.bank.compute(layer, here)?) {
            out[i] = Some(t);
        }
        if !away.is_empty() {
            let (away_at, away): (Vec<usize>, Vec<_>) = away.into_iter().unzip();
            for (i, t) in away_at.into_iter().zip(self.remote.compute(layer, away)?) {
                out[i] = Some(t);
            }
        }
        Ok(out
            .into_iter()
            .map(|t| t.expect("every expert computed"))
            .collect())
    }
}

/// Computes the experts a trunk does not hold on the peers that announce
/// them. Called from a blocking thread (the node computes in
/// `spawn_blocking`), where waiting on the runtime with `block_on` is allowed.
pub struct RemoteExperts {
    pub node: NodeHandle,
    pub peers: Arc<Mutex<PeerTable>>,
    pub rt: tokio::runtime::Handle,
    /// The model the experts must belong to, as peers announce it: that of the
    /// layers whose calls ask for them.
    pub model: Arc<str>,
    /// Helpers that failed, answered something else or took too long lately:
    /// asked only when no other peer holds the expert.
    pub cooling: Cooling,
}

impl ExpertCompute for RemoteExperts {
    /// Asks each expert of the closest peer that holds it, one request per
    /// peer, all at once. Any expert that cannot be had (nobody holds it, its
    /// peer fails or answers something else) fails the call with an error
    /// that starts with `CACHE_LOST`: the trunk drops the session's cache and
    /// the client rebuilds its chain.
    fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
        let Some(device) = work.first().map(|(_, rows)| rows.device().clone()) else {
            return Ok(Vec::new());
        };
        let asked: Vec<u32> = work.iter().map(|(expert, _)| *expert).collect();
        let model = &self.model;
        let scope = self.node.scope();
        let helpers = choose_helpers(
            &lock(&self.peers),
            &self.cooling,
            scope,
            model,
            layer,
            &asked,
        )
        .map_err(|e| anyhow!(e))?;
        let mut inputs = work
            .iter()
            .map(|(_, rows)| rows_to_activations(rows).map(Some))
            .collect::<Result<Vec<_>>>()?;
        let shapes: Vec<(u32, u32)> = inputs
            .iter()
            .flatten()
            .map(|rows| (rows.rows, rows.cols))
            .collect();

        // The experts each helper is asked for, in the order of `work`.
        let mut groups: Vec<(PeerId, Vec<usize>)> = Vec::new();
        for (i, helper) in helpers.into_iter().enumerate() {
            match groups.iter_mut().find(|(peer, _)| *peer == helper) {
                Some((_, experts)) => experts.push(i),
                None => groups.push((helper, vec![i])),
            }
        }
        let calls: Vec<_> = groups
            .iter()
            .map(|(peer, experts)| {
                let expected: Vec<(u32, u32)> =
                    experts.iter().map(|&i| (asked[i], shapes[i].0)).collect();
                let cols = shapes[experts[0]].1;
                let request = ExpertRequest {
                    model: model.to_string(),
                    layer,
                    work: experts
                        .iter()
                        .map(|&i| (asked[i], inputs[i].take().expect("one helper per expert")))
                        .collect(),
                };
                let (node, peer, cooling) = (&self.node, *peer, &self.cooling);
                async move {
                    let asked_at = Instant::now();
                    let answer = node.experts(peer, request).await;
                    let answer = answer
                        .map_err(|e| format!("{e:#}"))
                        .and_then(|answer| check_answer(&expected, answer, cols));
                    // A helper that fails, lies about its shapes or keeps the
                    // trunk waiting goes last for a while: others are asked first.
                    if answer.is_err() || asked_at.elapsed() > SLOW_HELPER {
                        warn!(%peer, layer, ok = answer.is_ok(), "expert helper cooled");
                        cooling.cool(peer);
                    }
                    answer.map_err(|e| {
                        let ids: Vec<u32> = expected.iter().map(|(id, _)| *id).collect();
                        anyhow!("{CACHE_LOST}: experts {ids:?} of layer {layer} from {peer}: {e}")
                    })
                }
            })
            .collect();
        // The first helper to fail fails the call at once: the others'
        // answers are no use without its own.
        let answers = self.rt.block_on(futures::future::try_join_all(calls))?;

        let mut outputs: Vec<Option<Tensor>> = vec![None; work.len()];
        for ((_, experts), got) in groups.iter().zip(answers) {
            for (&i, rows) in experts.iter().zip(got) {
                outputs[i] = Some(rows_to_tensor(rows, &device)?);
            }
        }
        Ok(outputs
            .into_iter()
            .map(|out| out.expect("every expert was asked of a helper"))
            .collect())
    }
}

/// An expert helper whose answer takes longer than this is cooled: one layer
/// of experts should come back well within it (the tests wait less).
const SLOW_HELPER: Duration = if cfg!(test) {
    Duration::from_millis(300)
} else {
    Duration::from_secs(10)
};

/// For each expert of `layer` in `experts`, the peer to ask for it: the
/// closest by round trip among the peers `scope` allows that announce it for `model` (in a
/// helper or a trunk tramo), those `cooling` leaves out only when no other
/// holds it. An expert nobody holds is a lost cache.
fn choose_helpers(
    peers: &PeerTable,
    cooling: &Cooling,
    scope: &Scope,
    model: &str,
    layer: u32,
    experts: &[u32],
) -> Result<Vec<PeerId>, String> {
    // Not cooling first, then closest; peers not measured yet last, and ties
    // always the same way.
    let mut holders: Vec<(bool, Duration, PeerId, &Holdings)> = peers
        .peers()
        .filter(|(peer, _)| scope.allows(peer))
        .filter_map(|(peer, entry)| match &entry.holdings {
            Some(Some(holdings)) if holdings.model == model => Some((
                cooling.contains(peer),
                entry.rtt.unwrap_or(Duration::MAX),
                *peer,
                holdings,
            )),
            _ => None,
        })
        .collect();
    holders.sort_by_key(|(cold, rtt, peer, _)| (*cold, *rtt, *peer));
    experts
        .iter()
        .map(|&expert| {
            holders
                .iter()
                .find(|(_, _, _, holdings)| {
                    holdings
                        .tramos
                        .iter()
                        .any(|t| t.layers.contains(&layer) && t.experts.contains(&expert))
                })
                .map(|(_, _, peer, _)| *peer)
                .ok_or_else(|| {
                    format!(
                        "{CACHE_LOST}: no peer holds expert {expert} of layer {layer} of {model}"
                    )
                })
        })
        .collect()
}

/// The outputs of a helper's answer, if it holds exactly the experts asked
/// for, in order, each with as many rows as it was sent and `cols` columns.
/// `asked` lists (expert, rows).
fn check_answer(
    asked: &[(u32, u32)],
    answer: Vec<(u32, Activations)>,
    cols: u32,
) -> Result<Vec<Activations>, String> {
    let got: Vec<u32> = answer.iter().map(|(expert, _)| *expert).collect();
    let want: Vec<u32> = asked.iter().map(|(expert, _)| *expert).collect();
    if got != want {
        return Err(format!("answered experts {got:?}, asked for {want:?}"));
    }
    answer
        .into_iter()
        .zip(asked)
        .map(|((expert, out), &(_, rows))| {
            let values = rows as usize * cols as usize;
            if out.rows != rows || out.cols != cols || out.data.len() != values {
                return Err(format!(
                    "expert {expert} answered {}x{} ({} values), expected {rows}x{cols}",
                    out.rows,
                    out.cols,
                    out.data.len()
                ));
            }
            if !out.data.iter().all(|x| x.is_finite()) {
                return Err(format!(
                    "expert {expert} answered values that are not finite"
                ));
            }
            Ok(out)
        })
        .collect()
}

/// A peer's request for experts, computed with this node's own.
fn answer_experts(held: &Held, request: ExpertRequest) -> Result<Vec<(u32, Activations)>> {
    let model: &str = &held.model;
    ensure!(
        request.model == model,
        Plain(format!("this node holds {model}, not {}", request.model))
    );
    let hidden_size = held.hidden_size;
    let layer = request.layer;
    let missing: Vec<u32> = request
        .work
        .iter()
        .map(|(expert, _)| *expert)
        .filter(|&expert| held.bank_of(layer, expert).is_none())
        .collect();
    ensure!(
        missing.is_empty(),
        Plain(format!(
            "experts {missing:?} of layer {layer} are not held here"
        ))
    );
    request
        .work
        .into_iter()
        .map(|(expert, rows)| {
            ensure!(
                rows.cols as usize == hidden_size,
                Plain(format!(
                    "expert {expert}: rows of {} values, the model's are {hidden_size}",
                    rows.cols
                ))
            );
            let started = Instant::now();
            let (bank, device) = held.bank_of(layer, expert).expect("checked above");
            // Where the expert is, alone there if it is the GPU: the work loop may be
            // computing on it.
            let mut out = iamule_model::computing_on(device, || -> Result<Activations> {
                let input = rows_to_tensor(rows, device)?;
                let out = bank.compute(layer, vec![(expert, input)])?;
                rows_to_activations(&out[0])
            })?;
            out.compute_micros = started.elapsed().as_micros().try_into().unwrap_or(u32::MAX);
            Ok((expert, out))
        })
        .collect()
}

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How many peers' expert requests this node computes at once.
const EXPERT_LANES: usize = 1;

/// Where the peers' expert requests run: beside the sessions' queue, not in
/// it. They touch no session and never wait on the network, while a stage
/// request may wait on a peer's experts; were they queued behind it, two
/// trunks that each need the other's experts would wait on each other until
/// the request timed out.
#[derive(Clone)]
struct ExpertLane {
    held: Shared,
    permits: Arc<Semaphore>,
    rtt: InjectedRtt,
    /// What each peer has waiting here: capped, and served one peer at a time.
    backlog: Backlog,
    /// Hears that the node is helping with experts.
    drain: Arc<Drain>,
}

impl ExpertLane {
    fn new(held: Shared, rtt: InjectedRtt, drain: Arc<Drain>) -> Self {
        Self {
            held,
            permits: Arc::new(Semaphore::new(EXPERT_LANES)),
            rtt,
            backlog: Backlog::default(),
            drain,
        }
    }

    /// Computes `request` as soon as a lane is free and answers through `reply`,
    /// or refuses it at once if its peer, or the node, has too much waiting. A
    /// peer queues for the lanes one call at a time, so peers take turns.
    fn answer(&self, peer: PeerId, request: ExpertRequest, reply: oneshot::Sender<ExpertResponse>) {
        self.drain.experts_asked();
        let bytes = (request.work.iter())
            .map(|(_, states)| activation_bytes(states))
            .sum();
        let ticket = match self.backlog.enter(peer, bytes) {
            Ok(ticket) => ticket,
            Err(why) => {
                let _ = reply.send(Err(why));
                return;
            }
        };
        let lane = self.clone();
        tokio::spawn(async move {
            let turn = ticket.turn();
            let Ok(_turn) = turn.acquire().await else {
                return; // never closed
            };
            let Ok(_permit) = lane.permits.acquire().await else {
                return; // never closed
            };
            if reply.is_closed() {
                return; // nobody waits for it any more
            }
            let held = current(&lane.held);
            let layer = request.layer;
            let result = tokio::task::spawn_blocking(move || answer_experts(&held, request)).await;
            let result = match result {
                Ok(result) => result.map_err(|e| outward(&e)),
                Err(e) => Err(outward(&anyhow!("the computation failed: {e}"))),
            };
            debug!(%peer, layer, ok = result.is_ok(), "experts request");
            reply_later(&lane.rtt, reply, result);
            drop(ticket);
        });
    }
}

/// What the node serves now: the work loop swaps it, the expert lane reads it.
pub(crate) type Shared = Arc<RwLock<Arc<Held>>>;

pub(crate) fn current(shared: &Shared) -> Arc<Held> {
    shared
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

pub(crate) enum Job {
    Stage {
        request: Box<StageRequest>,
        reply: oneshot::Sender<StageResponse>,
        /// From this node's own coordinator: part of a question already let in.
        own: bool,
    },
    Expire,
    /// Serve `held` from now on. Sessions of another run of layers are forgotten:
    /// their caches no longer match.
    Swap {
        held: Arc<Held>,
        done: oneshot::Sender<()>,
    },
    /// The cache memory from now on: what is held is trimmed to it at once
    /// (as the admission policy says, sparing turns in progress), and calls are
    /// admitted against it.
    SetCacheMemory(CacheMemory),
    /// The memory the caches on the GPU may take from now on (a mixed node's):
    /// `GpuCacheMemory::bytes`. From then on they count against it, and those in
    /// RAM against the cache memory.
    SetGpuCacheMemory(GpuCacheMemory),
    /// How the caches stand now.
    Caches(oneshot::Sender<CacheStatus>),
    /// Drops the caches of the conversations with no turn in progress, idle this long.
    DropIdle(Duration),
    /// Gives the GPU's memory held unused back to the driver, between two calls:
    /// answered once done.
    Release(oneshot::Sender<()>),
    /// The planner of an automatic node listens here for turns the GPU has no room
    /// for (issue #196): such a call waits for its answer (`Relieved`).
    Relief(mpsc::UnboundedSender<CacheNeed>),
    /// The planner's answer for the call that waits: room was made (run it again) or
    /// not (refuse it). It names the question it answers (`CacheNeed::ask`): the call
    /// that waits may be a later one.
    Relieved(u64, bool),
    #[cfg(test)]
    PretendShort(CacheNeed),
}

/// How long a call waits for the planner to make room before it is refused.
const ROOM_WAIT: Duration = if cfg!(test) {
    Duration::from_secs(1)
} else {
    Duration::from_secs(120)
};

/// A stage call waiting for the planner to make room for it.
struct Parked {
    /// The question asked of the planner for it (`CacheNeed::ask`).
    ask: u64,
    request: Box<StageRequest>,
    reply: oneshot::Sender<StageResponse>,
    /// The refusal it gets if no room is made.
    refused: String,
    since: Instant,
}

impl Parked {
    /// The session of the call waiting.
    fn key(&self) -> Key {
        let request = &self.request;
        (request.asker, request.session, request.visit)
    }
}

/// The cache memory of a mixed node's GPU, as its memory was read: what its target
/// there leaves next to what the node takes there but the caches (its weights, and
/// its context and scratch memory). The work loop counts the caches, as it does for
/// `CacheMemory::Free`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GpuCacheMemory {
    /// The real bytes the node may take on the GPU.
    pub target: u64,
    /// What it takes there, caches included.
    pub own: u64,
    /// Trim the caches to it (a shrink); otherwise no lower than what they take,
    /// as `CacheMemory::Untrimmed`.
    pub trim: bool,
}

impl GpuCacheMemory {
    /// The bytes it stands for, the caches on the GPU taking `caches` and `taken`
    /// with the room kept for turns in progress. The GPU's meter reads all the VRAM
    /// used since the node started, including another local process's (the asker's
    /// draft or MTP): that must not take the room `room_of` reserved for the caches.
    /// A shrink does trim even that reserve.
    fn bytes(self, caches: u64, taken: u64) -> u64 {
        let memory = (self.target + caches).saturating_sub(self.own);
        if self.trim {
            memory
        } else {
            let reserve = (self.target as f64 * memory::CACHE_RESERVE) as u64;
            memory.max(taken).max(reserve)
        }
    }
}

/// Serves `held`, a part of `model`, until the node stops. Stage requests run
/// one at a time in the order they arrived, off the event loop, which keeps
/// answering the peers' pings and heartbeats meanwhile; the peers' expert
/// requests run beside them (`ExpertLane`). The experts a trunk lacks are
/// asked of the peers in `peers` through `node`. The caches follow the memory
/// `meter` reads (`watch_memory`).
pub async fn serve(
    held: Held,
    node: NodeHandle,
    model: String,
    events: mpsc::UnboundedReceiver<NetEvent>,
    rtt: InjectedRtt,
    peers: Arc<Mutex<PeerTable>>,
    meter: Arc<dyn Meter>,
) {
    let held = held.of(model);
    let measure = Measure::Fixed(meter);
    run_node(
        held,
        node,
        events,
        rtt,
        peers,
        measure,
        Source {
            engine: engine::asked_or_candle(),
            ..Source::new(Downloads::No)
        },
    )
    .await
}

/// Who measures the node's memory and sets its cache memory.
pub(crate) enum Measure {
    /// A node of fixed layers: a watcher of the free memory (`watch_memory`).
    Fixed(Arc<dyn Meter>),
    /// An automatic node: the adjuster that also chooses what it holds.
    Auto(Box<Auto>),
}

/// The watcher of a node of fixed layers (design 5.2.2). Every `every` it reads
/// the free memory and sets the cache memory from it (`CacheMemory::Free`),
/// which trims the caches if they take more. While the memory cannot be read,
/// the cache memory stays as it was; without the total, it is never limited.
pub(crate) async fn watch_memory(
    meter: Arc<dyn Meter>,
    jobs: mpsc::UnboundedSender<Job>,
    every: Duration,
) {
    let total = match meter.total_ram() {
        Ok(total) => total,
        Err(e) => {
            warn!("cannot read the total memory, so the caches take what they need: {e:#}");
            return;
        }
    };
    let mut tick = tokio::time::interval(every);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut unreadable = Unreadable::default();
    loop {
        tick.tick().await;
        let Some(free) = unreadable.check(meter.free_ram(), "the cache memory stays as it was")
        else {
            continue;
        };
        if jobs
            .send(Job::SetCacheMemory(CacheMemory::Free { free, total }))
            .is_err()
        {
            return;
        }
    }
}

/// Aborts its task when dropped.
pub(crate) struct AbortOnDrop<T = ()>(pub(crate) tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Serves as `serve` says `held`, a part of its model ([`Held::of`]); `measure`
/// sets the cache memory every stage call is admitted against (and, for an
/// automatic node, adjusts what it holds). Its coordinator answers the clients'
/// questions, with the parts of the model it gets from `parts`.
pub(crate) async fn run_node(
    held: Held,
    node: NodeHandle,
    events: mpsc::UnboundedReceiver<NetEvent>,
    rtt: InjectedRtt,
    peers: Arc<Mutex<PeerTable>>,
    measure: Measure,
    parts: Source,
) {
    let (jobs, queue) = mpsc::unbounded_channel();
    run_node_with_jobs(
        held,
        node,
        events,
        rtt,
        peers,
        measure,
        parts,
        (jobs, queue),
    )
    .await
}

/// [`run_node`] with the work loop's queue made by the caller, who can send it jobs (a
/// test swaps what the node holds).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_node_with_jobs(
    held: Held,
    node: NodeHandle,
    mut events: mpsc::UnboundedReceiver<NetEvent>,
    rtt: InjectedRtt,
    peers: Arc<Mutex<PeerTable>>,
    measure: Measure,
    parts: Source,
    (jobs, queue): (mpsc::UnboundedSender<Job>, mpsc::UnboundedReceiver<Job>),
) {
    let held = Arc::new(held);
    let shared: Shared = Arc::new(RwLock::new(held.clone()));
    let me = node.peer_id();
    let remote = remote_experts(node.clone(), peers.clone());
    let experts = ExpertLane::new(shared.clone(), rtt.clone(), lock(&peers).drain());
    // What each peer has waiting of the stage work: the work loop serves it
    // one peer at a time (`Fair`).
    let stage_backlog = Backlog::default();
    let counters = Arc::new(Counters::default());
    lock(&peers).set_counters(counters.clone());
    let ledger = node.ledger().clone();
    let piece_ledger = node.piece_ledger().clone();
    lock(&peers).set_ledgers(ledger.clone(), piece_ledger.clone());
    let pieces = PieceLane::new(
        match &measure {
            Measure::Fixed(_) => Vec::new(),
            Measure::Auto(auto) => auto.stores(),
        },
        counters.clone(),
        piece_ledger.clone(),
    );
    let counted = counts_coordinating(matches!(measure, Measure::Fixed(_)), &held);
    // The RAM's: a node of fixed layers on a GPU measures the GPU's memory, and
    // the coordinator's parts go in RAM there.
    let meter: Arc<dyn Meter> = match &measure {
        Measure::Fixed(_) => Arc::new(memory::System),
        Measure::Auto(auto) => auto.meter.clone(),
    };
    let stages = Stages::of_node(node.clone(), &jobs);
    let coordinator = Arc::new(Coordinator::new(
        stages,
        peers.clone(),
        shared.clone(),
        parts,
        meter,
        counters,
    ));
    // Gone with this function, whether it returns or is dropped.
    let _ready = matches!(measure, Measure::Auto(_))
        .then(|| AbortOnDrop(tokio::spawn(coordinator.clone().stay_ready())));
    let _measuring = AbortOnDrop(match measure {
        Measure::Fixed(meter) => {
            tokio::spawn(watch_memory(meter, jobs.clone(), memory::SAMPLE_EVERY))
        }
        Measure::Auto(auto) => tokio::spawn(crate::auto::adjust(
            *auto,
            node,
            peers.clone(),
            jobs.clone(),
            shared.clone(),
        )),
    });
    let loads = match counted {
        true => coordinator.loads(),
        false => Arc::default(),
    };
    tokio::spawn(work(
        held,
        shared,
        remote,
        queue,
        rtt,
        peers.clone(),
        loads,
        ledger,
    ));
    let mut heartbeat = tokio::time::interval(HEARTBEAT);
    let mut expire = tokio::time::interval(EXPIRE_EVERY);
    loop {
        let event = tokio::select! {
            event = events.recv() => match event {
                Some(event) => event,
                None => return,
            },
            _ = heartbeat.tick() => {
                lock(&peers).heartbeat();
                crate::transfers::global().flush();
                continue;
            }
            _ = expire.tick() => {
                let _ = jobs.send(Job::Expire);
                continue;
            }
        };
        lock(&peers).apply(&event);
        let job = match event {
            NetEvent::StageRequest {
                peer,
                request,
                reply,
            } => match stage_backlog.enter(peer, request_bytes(&request)) {
                Ok(ticket) => match stage_job(me, peer, request, holding(ticket, reply)) {
                    Some(job) => job,
                    None => continue,
                },
                Err(why) => {
                    let _ = reply.send(Err(why));
                    continue;
                }
            },
            NetEvent::ExpertRequest {
                peer,
                request,
                reply,
            } => {
                experts.answer(peer, request, reply);
                continue;
            }
            NetEvent::PieceRequest {
                peer,
                request,
                reply,
            } => {
                pieces.answer(peer, request, reply);
                continue;
            }
            NetEvent::ChatRequest {
                peer,
                own,
                request,
                reply,
            } => {
                coordinator.ask(peer, own, request, reply);
                continue;
            }
            _ => continue,
        };
        let _ = jobs.send(job);
    }
}

/// Whether the caches of a node (`fixed`: of fixed layers) holding `held` count
/// what its coordinator takes: not on a node of fixed layers on a GPU, whose cache
/// memory is the GPU's (`memory::fixed_meter`) while the coordinator's parts go in
/// RAM, which that node does not follow.
fn counts_coordinating(fixed: bool, held: &Held) -> bool {
    !(fixed && held.gpu_parts().contains(&true))
}

/// What computes the experts a trunk lacks, for one call: for the model of the
/// layers it runs, among the peers its scope allows.
type RemoteFor = Box<dyn Fn(Arc<str>, &Scope) -> Arc<dyn ExpertCompute + Send + Sync> + Send>;

/// The experts of each call asked of the peers in `peers` through `node`.
fn remote_experts(node: NodeHandle, peers: Arc<Mutex<PeerTable>>) -> RemoteFor {
    let rt = tokio::runtime::Handle::current();
    // Kept across calls and models: a helper that misbehaves does so for any.
    let cooling = Cooling::default();
    Box::new(move |model, scope: &Scope| {
        Arc::new(RemoteExperts {
            node: node.within(scope),
            peers: peers.clone(),
            rt: rt.clone(),
            model,
            cooling: cooling.clone(),
        })
    })
}

/// The bytes of hidden states `states` carries, as they wait in memory.
fn activation_bytes(states: &Activations) -> u64 {
    (states.data.len() * size_of::<f32>()) as u64
}

/// The bytes a stage call takes as it waits: its hidden states and, after a
/// picture, a position of three axes per row.
fn request_bytes(request: &StageRequest) -> u64 {
    let grid = match &request.positions {
        StagePositions::Run(_) => 0,
        StagePositions::Grid(grid) => size_of_val(grid.as_slice()) as u64,
    };
    activation_bytes(&request.hidden) + grid
}

// A grid longer than a chunk would be refused on the wire.
const _: () = assert!(CHUNK <= MAX_GRID_ROWS);

/// A sender that passes its answer on to `reply` and holds `ticket` until the
/// call is answered, dropped, or its caller stops waiting (then the work loop
/// sees the sender closed and skips the call).
fn holding<T: Send + 'static>(ticket: Ticket, mut reply: oneshot::Sender<T>) -> oneshot::Sender<T> {
    let (sender, answer) = oneshot::channel();
    tokio::spawn(async move {
        tokio::select! {
            answer = answer => {
                if let Ok(answer) = answer {
                    let _ = reply.send(answer);
                }
            }
            () = reply.closed() => {}
        }
        drop(ticket);
    });
    sender
}

/// The job of a stage call `peer` sent. The quota and the caches go to that
/// peer, the one that really sent it: a call does not say whose question it is.
/// A coordinator's calls for several PCs share its quota; their random session
/// ids keep their caches apart.
/// `me`, this node, runs nothing of a question whose scope leaves it out: `None`,
/// the call refused.
fn stage_job(
    me: PeerId,
    peer: PeerId,
    mut request: StageRequest,
    reply: oneshot::Sender<StageResponse>,
) -> Option<Job> {
    if !request.scope.allows(&me) {
        let _ = reply.send(Err("this PC is not one the question may reach".into()));
        return None;
    }
    request.asker = peer;
    Some(Job::Stage {
        request: Box::new(request),
        reply,
        own: false,
    })
}

/// The node's work loop: runs the stage calls one at a time, and keeps the caches
/// within the cache memory, beside what its coordinator loaded (`loads`).
#[allow(clippy::too_many_arguments)]
async fn work(
    mut held: Arc<Held>,
    shared: Shared,
    remote_for: RemoteFor,
    mut queue: mpsc::UnboundedReceiver<Job>,
    rtt: InjectedRtt,
    peers: Arc<Mutex<PeerTable>>,
    loads: Arc<Loads>,
    ledger: Ledger,
) {
    // Owned by this loop and lent to one request at a time: requests run
    // one after another, and nothing is left poisoned if one panics.
    let mut sessions = Sessions::beside(loads).with_ledger(ledger);
    // Not measured yet: everything fits.
    let mut cache_memory: Option<u64> = None;
    let mut status_due = Instant::now();
    sessions.set_on_gpu(held.gpu_parts());
    let drain = lock(&peers).drain();
    // Stage calls waiting, served one peer at a time; other jobs keep their place.
    let mut waiting = Fair::default();
    // Where to ask for room on the GPU, and the one call that waits for it.
    let mut relief: Option<mpsc::UnboundedSender<CacheNeed>> = None;
    let mut parked: Option<Parked> = None;
    let mut asks = 0;
    loop {
        while let Ok(job) = queue.try_recv() {
            let peer = match &job {
                Job::Stage { request, .. } => Some(request.asker),
                _ => None,
            };
            waiting.push(peer, job);
        }
        let job = match waiting.pop(|pc| sessions.weight_of(pc)) {
            Some(job) => job,
            None => match queue.recv().await {
                Some(job) => job,
                None => break,
            },
        };
        match job {
            Job::Expire => {
                sessions.expire(Instant::now(), SESSION_TTL);
                let done =
                    parked.take_if(|p| p.reply.is_closed() || p.since.elapsed() >= ROOM_WAIT);
                if let Some(p) = done {
                    let key = p.key();
                    drain.after(key, sessions.in_turn(key));
                    reply_later(&rtt, p.reply, Err(p.refused));
                }
            }
            Job::Relief(planner) => relief = Some(planner),
            #[cfg(test)]
            Job::PretendShort(need) => sessions.pretend_short.push(need),
            Job::Swap { held: new, done } => {
                // Layers that moved between the parts of the trunk, or to another
                // device, count as other layers: their caches are where they were.
                let other_layers = new.model != held.model
                    || new.trunk_parts() != held.trunk_parts()
                    || new.gpu_parts() != held.gpu_parts();
                if other_layers && !sessions.is_empty() {
                    info!(
                        sessions = sessions.len(),
                        "{}: the sessions' caches are dropped",
                        why_other_layers(
                            new.model != held.model,
                            new.trunk_parts() != held.trunk_parts()
                        )
                    );
                    sessions.forget_all();
                    // Closed, the turns stay known: their clients announce them again,
                    // and a forgotten one would be refused as new.
                    if !drain.closed() {
                        drain.forget_turns();
                    }
                } else if new.disk_layers() != held.disk_layers() {
                    let forgotten = sessions.leave_disk(&held.disk_layers(), &new.disk_layers());
                    if forgotten > 0 {
                        info!(
                            sessions = forgotten,
                            "other layers on disk from now on: the caches of the sessions \
                             that went through them are dropped"
                        );
                    }
                }
                let had_gpu = sessions.uses_gpu();
                let had_gpu_memory = sessions.gpu_memory.is_some();
                sessions.set_on_gpu(new.gpu_parts());
                if had_gpu_memory && sessions.gpu_memory.is_none() {
                    status_due = publish_caches(&sessions, cache_memory, &peers);
                }
                *shared.write().unwrap_or_else(PoisonError::into_inner) = new.clone();
                held = new;
                // What the weights that left the GPU took goes back to the driver
                // before whoever asked for the swap reads its memory.
                if other_layers && had_gpu {
                    iamule_model::cuda::trim_memory_pool();
                }
                let _ = done.send(());
            }
            Job::SetCacheMemory(set) => {
                let now = Instant::now();
                // Turns that are over keep no room: not counted as taken.
                sessions.release(now);
                let memory = match set {
                    CacheMemory::Bytes(bytes) => bytes,
                    CacheMemory::Untrimmed(bytes) => bytes.max(sessions.taken()),
                    CacheMemory::Free { free, total } => {
                        memory::fixed_cache_memory(free, sessions.bytes(), total)
                    }
                };
                cache_memory = Some(memory);
                let trimmed = sessions.trim(memory, now);
                if trimmed.sessions > 0 {
                    info!(
                        sessions = trimmed.sessions,
                        freed_mb = trimmed.freed >> 20,
                        cache_memory_mb = memory >> 20,
                        "less cache memory: caches dropped"
                    );
                    sessions.trim_gpu_pool();
                }
                status_due = publish_caches(&sessions, cache_memory, &peers);
            }
            Job::SetGpuCacheMemory(set) => {
                let trimmed = sessions.trim_gpu(set, Instant::now());
                if trimmed.sessions > 0 {
                    info!(
                        sessions = trimmed.sessions,
                        freed_mb = trimmed.freed >> 20,
                        gpu_cache_memory_mb = trimmed.memory >> 20,
                        "less cache memory on the GPU: caches dropped"
                    );
                    sessions.trim_gpu_pool();
                    status_due = publish_caches(&sessions, cache_memory, &peers);
                }
            }
            Job::DropIdle(idle) => sessions.drop_idle(idle, Instant::now()),
            Job::Release(done) => {
                sessions.trim_gpu_pool();
                let _ = done.send(());
            }
            Job::Caches(reply) => {
                // Turns that are over keep no room: their caches may go.
                sessions.release(Instant::now());
                let _ = reply.send(sessions.status(cache_memory));
            }
            // Its caller gave up waiting (timed out, or went away): nobody to compute it for.
            Job::Stage { reply, .. } if reply.is_closed() => {}
            // No rows: the client announces its turn is over (see `protocol.rs`).
            // Nothing to compute, so it neither takes a thread nor the GPU.
            Job::Stage { request, reply, .. } if request.hidden.rows == 0 => {
                let key = (request.asker, request.session, request.visit);
                drain.after(key, false);
                if let Some(freed) = sessions.end_turn(key, request.offset > 0) {
                    info!(
                        asker = %key.0,
                        session = key.1,
                        freed_mb = freed >> 20,
                        "the client left the turn: its cache and its room are released"
                    );
                }
                // What the turn freed on the GPU goes back to the driver.
                sessions.trim_gpu_pool();
                reply_later(&rtt, reply, Ok(Activations::default()));
                status_due = publish_caches(&sessions, cache_memory, &peers);
            }
            Job::Stage {
                request,
                reply,
                own,
            } => {
                let key = (request.asker, request.session, request.visit);
                // Its own coordinator's calls are of a question let in before closing.
                if !own && !drain.stage(key, request.until > 0) {
                    // Said as a node with no room: the client tries the others.
                    let refused = format!("{NO_ROOM_MEMORY}: {CHANGING_MODELS}");
                    reply_later(&rtt, reply, Err(refused));
                    continue;
                }
                let remote = remote_for(held.model.clone(), &request.scope);
                match compute(&held, &remote, &mut sessions, *request, cache_memory).await {
                    Ran::Done(result) => {
                        drain.after(key, sessions.in_turn(key));
                        reply_later(&rtt, reply, result.map_err(|e| outward(&e)));
                    }
                    Ran::Short(request, mut need, refused) => match &relief {
                        Some(planner)
                            if parked.is_none() && {
                                asks += 1;
                                need.ask = asks;
                                need.in_turn = sessions.status(cache_memory).in_turn;
                                planner.send(need).is_ok()
                            } =>
                        {
                            parked = Some(Parked {
                                ask: asks,
                                request,
                                reply,
                                refused,
                                since: Instant::now(),
                            });
                        }
                        _ => {
                            drain.after(key, sessions.in_turn(key));
                            reply_later(&rtt, reply, Err(refused));
                        }
                    },
                }
                // After the reply, and not on every call: the status is for
                // people, who can wait a second.
                if Instant::now() >= status_due {
                    status_due = publish_caches(&sessions, cache_memory, &peers);
                }
            }
            Job::Relieved(ask, made) => {
                let waited = parked.take_if(|p| p.ask == ask);
                let Some(p) = waited else {
                    continue;
                };
                let key = p.key();
                if p.reply.is_closed() {
                    drain.after(key, sessions.in_turn(key));
                    continue;
                }
                let result = if made {
                    let request = *p.request;
                    let remote = remote_for(held.model.clone(), &request.scope);
                    let ran = compute(&held, &remote, &mut sessions, request, cache_memory).await;
                    // Still short, it is refused: a call waits only once.
                    ran.result().map_err(|e| outward(&e))
                } else {
                    Err(p.refused)
                };
                drain.after(key, sessions.in_turn(key));
                reply_later(&rtt, p.reply, result);
                status_due = publish_caches(&sessions, cache_memory, &peers);
            }
        }
    }
}

/// Runs one stage call on a blocking thread, the sessions lent to it meanwhile.
async fn compute(
    held: &Arc<Held>,
    remote: &Arc<dyn ExpertCompute + Send + Sync>,
    sessions: &mut Sessions,
    request: StageRequest,
    cache_memory: Option<u64>,
) -> Ran {
    let (held, remote) = (held.clone(), remote.clone());
    let mut lent = sessions.lend();
    let done = tokio::task::spawn_blocking(move || {
        // Alone on the GPU if its trunk starts there (`computing_on`).
        let device = held
            .trunk
            .first()
            .map_or(Device::Cpu, |s| s.device().clone());
        // Only the chunks of a prompt: a token of an answer waits for nothing.
        let prompt = request.hidden.rows as usize > kv::MAX_MARKS;
        let out = iamule_model::computing_on(&device, || {
            let out = run(
                &held,
                &held.model,
                &mut lent,
                request,
                &*remote,
                cache_memory,
            );
            if prompt && device.is_cuda() {
                iamule_model::cuda::trim_excess_memory();
            }
            out
        });
        (out, lent)
    })
    .await;
    match done {
        Ok((ran, back)) => {
            *sessions = back;
            ran
        }
        // `run` catches the computation's panics; one anywhere else takes
        // every session with it, and their clients start over.
        Err(e) => Ran::Done(Err(anyhow!("the request failed: {e}"))),
    }
}

/// Tells the status file how the caches stand; answers when to tell it again.
/// Never waits: while the heartbeat holds the table (it writes the status file
/// then), it tells nothing and answers to try again at the next chance.
fn publish_caches(
    sessions: &Sessions,
    cache_memory: Option<u64>,
    peers: &Mutex<PeerTable>,
) -> Instant {
    let mut table = match peers.try_lock() {
        Ok(table) => table,
        Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(TryLockError::WouldBlock) => return Instant::now(),
    };
    table.set_caches(sessions.status(cache_memory));
    Instant::now() + STATUS_EVERY
}

/// Sends `result` through `reply` after the injected round trip.
fn reply_later<T: Send + 'static>(rtt: &InjectedRtt, reply: oneshot::Sender<T>, result: T) {
    let delay = rtt.load(Ordering::Relaxed);
    tokio::spawn(async move {
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        let _ = reply.send(result);
    });
}

/// How a stage call ended.
enum Ran {
    Done(Result<Activations>),
    /// Refused for the GPU's cache memory, with what it would need there: handed
    /// back whole so it can wait for the planner.
    Short(Box<StageRequest>, CacheNeed, String),
}

impl Ran {
    fn result(self) -> Result<Activations> {
        match self {
            Ran::Done(result) => result,
            Ran::Short(_, _, refused) => Err(anyhow!(refused)),
        }
    }
}

/// Runs `request` on `held`, or hands it back if the GPU has no room for its turn.
fn run(
    held: &Held,
    model: &str,
    sessions: &mut Sessions,
    mut request: StageRequest,
    remote: &dyn ExpertCompute,
    cache_memory: Option<u64>,
) -> Ran {
    let started = Instant::now();
    // Taken out to be checked and computed; put back if the call has to wait.
    let positions = std::mem::replace(&mut request.positions, StagePositions::Run(0));
    let positions = to_positions(positions);
    let admitted = admit_call(
        held,
        model,
        sessions,
        &request,
        &positions,
        cache_memory,
        started,
    );
    match admitted {
        Ok(Admitted::Yes(parts, commitment)) => Ran::Done(compute_call(
            held, sessions, request, positions, remote, parts, commitment, started,
        )),
        Ok(Admitted::Short(need, refused)) => {
            request.positions = to_stage_positions(positions);
            Ran::Short(Box::new(request), need, refused)
        }
        Err(e) => Ran::Done(Err(e)),
    }
}

/// What admitting a call came to.
enum Admitted {
    /// Its parts, and the room to keep for its turn.
    Yes(Vec<Part>, Option<Commitment>),
    /// No room on the GPU, and what it would need there.
    Short(CacheNeed, String),
}

/// Checks that `request` can be served and makes room for it: nothing is computed,
/// and a refused call leaves its session as it was, and starts none.
fn admit_call(
    held: &Held,
    model: &str,
    sessions: &mut Sessions,
    request: &StageRequest,
    positions: &Positions,
    cache_memory: Option<u64>,
    started: Instant,
) -> Result<Admitted> {
    // A client that expects other layers (or another model) heard of what this
    // node held before: its answer would be hidden states of the wrong layers.
    if held.trunk.is_empty() && held.disk.is_empty() {
        return Err(anyhow!(Plain(format!(
            "{CACHE_LOST}: this node holds no layers of {model} now, asked for {:?} of {}",
            request.layers, request.model
        ))));
    }
    let asked = request.layers.start as usize..request.layers.end as usize;
    // The layers asked for in the trunk and in each disk tramo, in order.
    let parts = held.parts(&asked).filter(|_| request.model == model);
    let Some(parts) = parts else {
        return Err(anyhow!(Plain(format!(
            "{CACHE_LOST}: this node serves layers {} of {model}, asked for {:?} of {}",
            held.describe_layers(),
            request.layers,
            request.model
        ))));
    };
    // Charge the cache to the PC that asked, not to the coordinator that
    // happened to make the call on its behalf.
    let key = (request.asker, request.session, request.visit);
    let offset = request.offset as usize;
    sessions.check(key, offset).map_err(Plain)?;
    // A conversation comes through the same layers from start to end. One that starts
    // over leaves nothing behind in layers it no longer uses, and one that goes on
    // through layers that do not hold it is refused, never answered from what they
    // hold of something else.
    if offset > 0 && !sessions.reaches(key, &parts, offset) {
        sessions.forget(key, "these layers do not hold what it has read");
        return Err(anyhow!(Plain(format!(
            "{CACHE_LOST}: layers {asked:?} do not hold {offset} positions of this session"
        ))));
    }
    // Our clients send a prefill in chunks of `CHUNK` positions, as wide as
    // the model: anything else is refused before it takes room.
    let rows = request.hidden.rows as usize;
    ensure!(
        rows <= CHUNK,
        Plain(format!(
            "{rows} positions in one call, at most {CHUNK} are taken"
        ))
    );
    let cols = request.hidden.cols as usize;
    if let Some(stage) = held.trunk.first() {
        let width = stage.config().width_entering(asked.start);
        ensure!(
            cols == width,
            Plain(format!(
                "hidden states of {cols} values, layer {} takes {width}",
                asked.start
            ))
        );
    }
    // No conversation goes past the positions of the model, and no turn keeps room
    // for more.
    let max_positions = held.max_positions();
    ensure!(
        offset + rows <= max_positions,
        Plain(format!(
            "{} positions, the model takes {max_positions}",
            offset + rows
        ))
    );
    check_activations(&request.hidden)?;
    // The blocks check them too, but by then the call has taken room, perhaps
    // other caches', and a failure forgets the session.
    let config = (held.trunk.first().map(Stage::config))
        .or_else(|| held.disk.first().map(|tramo| tramo.layers.config()))
        .context("no layers to run")?;
    config
        .check_positions(positions, offset, rows)
        .map_err(|err| anyhow!(Plain(format!("bad positions: {err:#}"))))?;
    let [(fixed, gpu_fixed), (unmarked, gpu_unmarked)] = held.fixed_state_bytes(&parts);
    let call = Call {
        key,
        offset,
        rows,
        until: (request.until as usize).min(max_positions),
        costs: Costs {
            per_position: held.cache_bytes_per_position(&parts),
            gpu_per_position: held.gpu_cache_bytes_per_position(&parts),
            fixed,
            gpu_fixed,
            unmarked,
            gpu_unmarked,
        },
        max_positions,
    };
    #[cfg(test)]
    if call.until > 0
        && let Some(need) = sessions.pretend_short.pop()
    {
        let refused = Refused::Memory { needed: 1, room: 0 };
        return Ok(Admitted::Short(need, refused.to_string()));
    }
    match sessions.admit(&call, cache_memory, started) {
        Ok(commitment) => Ok(Admitted::Yes(parts, commitment)),
        Err(refused @ Refused::Memory { .. }) => {
            match sessions.gpu_need(&call, request.layers.clone()) {
                Some(need) => Ok(Admitted::Short(need, refused.to_string())),
                None => Err(anyhow!(Plain(refused.to_string()))),
            }
        }
        Err(refused) => Err(anyhow!(Plain(refused.to_string()))),
    }
}

/// Runs an admitted call through `parts`.
#[allow(clippy::too_many_arguments)] // what `admit_call` settled, and what it computes with
fn compute_call(
    held: &Held,
    sessions: &mut Sessions,
    request: StageRequest,
    positions: Positions,
    remote: &dyn ExpertCompute,
    parts: Vec<Part>,
    commitment: Option<Commitment>,
    started: Instant,
) -> Result<Activations> {
    let with_extra;
    let remote = if held.extra.bytes() == 0 {
        remote
    } else {
        with_extra = LocalFirst {
            bank: &held.extra,
            remote,
        };
        &with_extra
    };
    let key = (request.asker, request.session, request.visit);
    let offset = request.offset as usize;
    let first = held.trunk.first().map_or(&Device::Cpu, Stage::device);
    let hidden = to_tensor(request.hidden, first)?;
    let session = sessions.session(key, || held.trunk.iter().map(Stage::new_cache).collect());
    if offset == 0 {
        session.start_over()?;
    }
    let forwarded = panic::catch_unwind(AssertUnwindSafe(|| {
        held.forward(hidden, offset, &positions, session, remote, &parts)
    }))
    .unwrap_or_else(|panicked| {
        // The panic's own words may name files of this PC.
        warn!("the computation panicked: {}", panic_message(&*panicked));
        Err(anyhow!(Plain(
            "the computation panicked (details in that node's log)".into()
        )))
    });
    let out = match forwarded {
        Ok(out) => out,
        Err(e) => {
            // The layers before the failure took the new positions and the
            // rest did not: the cache no longer holds one conversation. If a
            // lost helper did it, `outward` says `CACHE_LOST` first.
            sessions.forget(key, "a call failed half way through");
            return Err(e);
        }
    };
    if let Some(commitment) = commitment {
        sessions.commit(key, commitment);
    }
    let mut out = to_activations(&out)?;
    out.compute_micros = started.elapsed().as_micros().try_into().unwrap_or(u32::MAX);
    Ok(out)
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message")
}

/// The positions of a call as the model takes them.
pub fn to_positions(positions: StagePositions) -> Positions {
    match positions {
        StagePositions::Run(base) => Positions::Run(base),
        StagePositions::Grid(grid) => Positions::Grid(grid),
    }
}

/// The positions of a call as they travel.
pub fn to_stage_positions(positions: Positions) -> StagePositions {
    match positions {
        Positions::Run(base) => StagePositions::Run(base),
        Positions::Grid(grid) => StagePositions::Grid(grid),
    }
}

/// (1, rows, cols) tensor → wire activations.
pub fn to_activations(t: &Tensor) -> Result<Activations> {
    let (b, rows, cols) = t.dims3()?;
    ensure!(b == 1, "batch size {b} is not supported");
    Ok(Activations {
        rows: rows as u32,
        cols: cols as u32,
        data: t.flatten_all()?.to_vec1()?,
        compute_micros: 0,
    })
}

/// Refuses hidden states no model computes, as a broken or hostile peer may
/// send them: no rows, fewer or more values than `rows × cols`, or values that
/// are not finite.
pub(crate) fn check_activations(a: &Activations) -> Result<()> {
    ensure!(a.rows > 0, Plain("bad activations: no rows".into()));
    let values = a.rows as usize * a.cols as usize;
    ensure!(
        a.data.len() == values,
        Plain(format!(
            "bad activations: {} values for {}x{}",
            a.data.len(),
            a.rows,
            a.cols
        ))
    );
    ensure!(
        a.data.iter().all(|x| x.is_finite()),
        Plain("bad activations: values that are not finite".into())
    );
    Ok(())
}

pub fn to_tensor(a: Activations, device: &Device) -> Result<Tensor> {
    check_activations(&a)?;
    let shape = (1, a.rows as usize, a.cols as usize);
    Tensor::from_vec(a.data, shape, device).map_err(|e| anyhow!("bad activations: {e}"))
}

/// (rows, cols) tensor → wire activations: the rows of one expert.
fn rows_to_activations(t: &Tensor) -> Result<Activations> {
    let (rows, cols) = t.dims2()?;
    Ok(Activations {
        rows: rows as u32,
        cols: cols as u32,
        data: t.flatten_all()?.to_vec1()?,
        compute_micros: 0,
    })
}

fn rows_to_tensor(a: Activations, device: &Device) -> Result<Tensor> {
    check_activations(&a)?;
    let shape = (a.rows as usize, a.cols as usize);
    Tensor::from_vec(a.data, shape, device).map_err(|e| anyhow!("bad activations: {e}"))
}

/// Why the layers that are not the same count as other layers.
fn why_other_layers(model: bool, layers: bool) -> &'static str {
    match (model, layers) {
        (true, _) => "another model from now on",
        (false, true) => "other layers from now on",
        (false, false) => "layers moved between the GPU and the CPU",
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::ops::Range;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicBool;

    use iamule_model::testing::{
        TINY_EXPERTS, TINY_HIDDEN, TINY_LAYERS, TINY_VOCAB, rows, tiny_dense_gguf_of,
        tiny_mla_gguf, tiny_moe_gguf, tiny_moe_gguf_of, tiny_qwen35_mrope_gguf,
    };
    use iamule_model::{
        GgufFile, GreedyLm, ModelConfig, NoExperts, PositionMap, SharedLm, StageSpec, generate,
    };
    use iamule_net::{
        Holdings, Multiaddr, NO_ROOM_QUOTA, Protocol, Tramo, is_cache_lost, is_no_room_memory,
        node_said,
    };
    use tokio::time::timeout;

    use super::*;
    use crate::bench::{listening_addr, loopback, wait_connected};
    use crate::chain::ChainFinder;
    use crate::client::ModelParts;
    use crate::conversation::{Conversation, Turn};
    use crate::remote::{Hop, RemoteTarget};

    fn cache() -> KvCache {
        KvCache::new(2)
    }

    /// Once a mixed node sets the cache memory of its GPU, the caches of the parts of
    /// the trunk there count against it, and those in RAM against the cache memory:
    /// a call short of room on the GPU makes it there, dropping the idlest session,
    /// whatever room the RAM has; and the GPU's trim drops what is over its memory.
    #[test]
    fn the_caches_on_the_gpu_count_against_their_own_memory() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let parts = [
            stage(&path, 0..1, 0..TINY_EXPERTS, false),
            stage(&path, 1..2, 0..TINY_EXPERTS, false),
        ];
        let mut sessions = Sessions::default();
        sessions.set_on_gpu(vec![true, false]);
        let fill = |sessions: &mut Sessions, key| {
            let hidden = rows(5, TINY_HIDDEN, 1).unsqueeze(0).unwrap();
            let caches = (parts.iter())
                .map(|stage| {
                    let mut cache = stage.new_cache();
                    stage.forward(&hidden, 0, &mut cache, &NoExperts).unwrap();
                    cache
                })
                .collect();
            sessions.session(key, || caches);
        };
        let (a, b, c) = (
            (PeerId::random(), 1, 0),
            (PeerId::random(), 2, 0),
            (PeerId::random(), 3, 0),
        );
        fill(&mut sessions, a);
        fill(&mut sessions, b);
        let on_gpu = sessions.map[&a].gpu_bytes(&[true, false]);
        let all = sessions.map[&a].bytes();
        assert!(0 < on_gpu && on_gpu < all);
        // Until the GPU has a memory, every cache counts against the cache memory.
        let status = sessions.status(None);
        assert_eq!((status.held, status.gpu_held), (2 * all, 0));
        let now = Instant::now();
        // The first memory set there: the caches already there count in it, as they do
        // in what the node takes there (here 1 000 bytes besides), and stay.
        let set = |target, own, trim| GpuCacheMemory { target, own, trim };
        let own = 1_000 + 2 * on_gpu;
        assert_eq!(
            sessions.trim_gpu(set(own, own, false), now),
            Trimmed {
                memory: 2 * on_gpu,
                ..Trimmed::default()
            }
        );
        let status = sessions.status(None);
        assert_eq!(status.held, 2 * (all - on_gpu));
        assert_eq!(
            (status.gpu_held, status.gpu_droppable),
            (2 * on_gpu, 2 * on_gpu)
        );

        let per_position = |stage: &Stage| stage.cache_bytes_per_position(0..1);
        let call = Call {
            key: c,
            offset: 0,
            rows: 5,
            until: 0,
            costs: Costs {
                per_position: per_position(&parts[0]) + per_position(&parts[1]),
                gpu_per_position: per_position(&parts[0]),
                ..Default::default()
            },
            max_positions: 4096,
        };
        sessions.admit(&call, None, now).unwrap();
        assert!(
            !sessions.map.contains_key(&a),
            "the idlest went for room on the GPU"
        );
        assert!(sessions.map.contains_key(&b));
        // The GPU's memory shrinks to nothing: what is there goes, and what it freed
        // there is what it held there.
        let dropped = Trimmed {
            memory: 0,
            sessions: 1,
            freed: on_gpu,
        };
        assert_eq!(sessions.trim_gpu(set(0, own, true), now), dropped);
        assert!(sessions.is_empty());
    }

    /// A turn announced before the GPU had a cache memory of its own keeps its room on
    /// the GPU there once it has one, and no longer in RAM.
    #[test]
    fn a_turn_committed_before_the_gpu_memory_was_set_counts_there_after() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let parts = [
            stage(&path, 0..1, 0..TINY_EXPERTS, false),
            stage(&path, 1..2, 0..TINY_EXPERTS, false),
        ];
        let mut sessions = Sessions::default();
        sessions.set_on_gpu(vec![true, false]);
        let key = (PeerId::random(), 1, 0);
        let hidden = rows(5, TINY_HIDDEN, 1).unsqueeze(0).unwrap();
        let caches = (parts.iter())
            .map(|stage| {
                let mut cache = stage.new_cache();
                stage.forward(&hidden, 0, &mut cache, &NoExperts).unwrap();
                cache
            })
            .collect();
        sessions.session(key, || caches);
        let per_position = |stage: &Stage| stage.cache_bytes_per_position(0..1);
        let call = Call {
            key,
            offset: 5,
            rows: 1,
            until: 400,
            costs: Costs {
                per_position: per_position(&parts[0]) + per_position(&parts[1]),
                gpu_per_position: per_position(&parts[0]),
                ..Default::default()
            },
            max_positions: 4096,
        };
        let now = Instant::now();
        let commitment = sessions.admit(&call, None, now).unwrap().unwrap();
        sessions.commit(key, commitment);
        let reserved = sessions.taken();
        assert!(reserved > sessions.bytes(), "the turn reserves more");
        assert_eq!(sessions.gpu_taken(), 0);

        let own = 1_000 + sessions.map[&key].gpu_bytes(&[true, false]);
        let set = GpuCacheMemory {
            target: own,
            own,
            trim: false,
        };
        assert_eq!(sessions.trim_gpu(set, now).sessions, 0);
        // Its room splits between the two memories as its caches do.
        assert!(sessions.gpu_taken() > sessions.gpu_bytes());
        assert_eq!(sessions.taken() + sessions.gpu_taken(), reserved);
    }

    /// Issue #189: an announced turn reserves its `until` rounded up to the granule,
    /// not one and a half times it.
    #[test]
    fn an_announced_turn_reserves_exact_granule_not_one_and_a_half() {
        let call = Call {
            key: (PeerId::random(), 1, 0),
            offset: 0,
            rows: 0,
            until: 0,
            costs: Costs {
                per_position: 1,
                gpu_per_position: 1,
                ..Default::default()
            },
            max_positions: 40960,
        };
        let granule = kv::GRANULE;
        assert_eq!(grown_by(None, &call, 50 * granule), 50 * granule as u64);
        assert_eq!(grown_by(None, &call, 50 * granule + 1), 51 * granule as u64);
    }

    /// Issue #189: the commitment of an announced turn is exactly its `until` rounded up
    /// to the granule, from an empty cache and after a tool call (`offset > 0`, where
    /// it adds only the exact delta to what the session holds).
    #[test]
    fn an_announced_turn_commits_exact_bytes_from_empty_and_after_a_tool() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let trunk = stage(&path, 0..TINY_LAYERS as usize, 0..TINY_EXPERTS, false);
        let per_position = trunk.cache_bytes_per_position(0..TINY_LAYERS as usize);
        let granule = kv::GRANULE;
        let key = (PeerId::random(), 1, 0);
        let call = |offset, rows, until| Call {
            key,
            offset,
            rows,
            until,
            costs: Costs {
                per_position,
                ..Default::default()
            },
            max_positions: 40960,
        };
        let mut sessions = Sessions::default();
        let now = Instant::now();

        // From an empty cache: `until` rounded up to the granule, not 1.5 times it.
        let first = sessions
            .admit(&call(0, 5, 12 * granule), None, now)
            .unwrap()
            .unwrap();
        assert_eq!(first.bytes, per_position * 12 * granule as u64);
        sessions.commit(key, first);

        // The turn's first call fills the cache to its announced room.
        let hidden = rows(5, TINY_HIDDEN, 1).unsqueeze(0).unwrap();
        let mut cache = trunk.new_cache();
        trunk.forward(&hidden, 0, &mut cache, &NoExperts).unwrap();
        sessions.session(key, || vec![cache]);
        let held = sessions.map[&key].bytes();
        let capacity = sessions.map[&key].capacity();
        assert!(capacity >= 5);

        // After a tool: a longer `until` past the session's capacity reserves only the
        // exact delta to the next granule, on top of what it holds.
        let until = capacity + 1;
        let after = sessions
            .admit(&call(5, 1, until), None, now)
            .unwrap()
            .unwrap();
        let delta = kv::capacity_to(capacity, until, 40960) - capacity;
        assert_eq!(delta, granule);
        assert_eq!(after.bytes, held + per_position * delta as u64);
    }

    /// Issue #182: a node with its whole trunk on the GPU admits a turn against the GPU's
    /// cache memory, however small the RAM's is (its caches are not in RAM), and refuses
    /// it once the GPU's has no room for it.
    #[test]
    fn a_turn_on_the_gpu_is_admitted_against_the_gpu_memory_not_the_ram() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let trunk = stage(&path, 0..TINY_LAYERS as usize, 0..TINY_EXPERTS, false);
        let per_position = trunk.cache_bytes_per_position(0..TINY_LAYERS as usize);
        let mut sessions = Sessions::default();
        sessions.set_on_gpu(vec![true]);
        let call = |session| Call {
            key: (PeerId::random(), session, 0),
            offset: 0,
            rows: 5,
            until: 2_000,
            costs: Costs {
                per_position,
                gpu_per_position: per_position,
                ..Default::default()
            },
            max_positions: 4096,
        };
        let needs = per_position * kv::capacity_to(0, 2_000, 4096) as u64;
        let now = Instant::now();
        let gpu = |sessions: &mut Sessions, room: u64| {
            let set = GpuCacheMemory {
                target: 1_000 + room,
                own: 1_000,
                trim: true,
            };
            sessions.trim_gpu(set, now);
        };
        // The RAM has no room for caches at all; the GPU has just enough.
        let no_ram = Some(0);
        gpu(&mut sessions, needs);
        assert!(sessions.admit(&call(1), no_ram, now).unwrap().is_some());
        // The GPU short by a byte: refused, whatever the RAM has.
        gpu(&mut sessions, needs - 1);
        let refused = sessions.admit(&call(2), Some(u64::MAX), now).unwrap_err();
        assert!(matches!(refused, Refused::Memory { .. }), "{refused}");
    }

    /// The cache memory of a GPU is what its target leaves next to what the node takes
    /// there but the caches; set at every sample it never trims them, set by a shrink it
    /// does. Another process using the same GPU must not take the reserved room.
    #[test]
    fn the_gpu_cache_memory_is_what_its_target_leaves_next_to_the_weights() {
        let memory = |trim, own| GpuCacheMemory {
            target: 7_000,
            own,
            trim,
        };
        // 4 000 of weights and context, 2 000 of caches (2 500 with turns in progress).
        assert_eq!(memory(true, 6_000).bytes(2_000, 2_500), 3_000);
        assert_eq!(memory(false, 6_000).bytes(2_000, 2_500), 3_000);
        assert_eq!(memory(false, 6_000).bytes(500, 4_000), 4_000);
        assert_eq!(memory(true, 6_000).bytes(500, 4_000), 1_500);
        // The asker's draft on the same GPU reads as 3 000 bytes of our own: the
        // layers only left 1 750 for the caches, and that is what stays.
        assert_eq!(memory(false, 9_000).bytes(0, 0), 1_750);
        assert_eq!(memory(true, 9_000).bytes(0, 0), 0);
    }

    /// Issue #196: an announced turn too long for the GPU even with every cache gone
    /// says what it needs there; one that fits, a call that announces nothing or a node
    /// with another turn in progress say nothing.
    #[test]
    fn a_turn_too_long_for_the_gpu_says_what_it_needs_there() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let trunk = stage(&path, 0..TINY_LAYERS as usize, 0..TINY_EXPERTS, false);
        let per_position = trunk.cache_bytes_per_position(0..TINY_LAYERS as usize);
        let mut sessions = Sessions::default();
        sessions.set_on_gpu(vec![true]);
        let pc = PeerId::random();
        let call = |session, until| Call {
            key: (pc, session, 0),
            offset: 0,
            rows: 5,
            until,
            costs: Costs {
                per_position,
                gpu_per_position: per_position,
                ..Default::default()
            },
            max_positions: 4096,
        };
        let positions = kv::capacity_to(0, 2_000, 4096) as u64;
        let needs = per_position * positions;
        let now = Instant::now();
        let gpu = |sessions: &mut Sessions, room: u64| {
            let set = GpuCacheMemory {
                target: 1_000 + room,
                own: 1_000,
                trim: true,
            };
            sessions.trim_gpu(set, now);
        };
        assert_eq!(sessions.gpu_need(&call(1, 2_000), 0..1), None); // no GPU memory yet
        gpu(&mut sessions, needs - 1);
        let need = CacheNeed {
            ask: 0,
            asker: pc,
            layers: 0..1,
            positions,
            memory: GpuCacheMemory {
                target: 1_000 + needs - 1,
                own: 1_000,
                trim: true,
            },
            caches: 0,
            coordinating: 0,
            ram_per_position: 0,
            in_turn: 0,
        };
        assert_eq!(sessions.gpu_need(&call(1, 2_000), 0..1), Some(need));
        assert_eq!(sessions.gpu_need(&call(1, 0), 0..1), None);
        gpu(&mut sessions, needs);
        assert_eq!(sessions.gpu_need(&call(1, 2_000), 0..1), None);
        // Another conversation has a turn in progress.
        let commitment = sessions.admit(&call(2, 100), None, now).unwrap().unwrap();
        sessions.session((pc, 2, 0), Vec::new);
        sessions.commit((pc, 2, 0), commitment);
        gpu(&mut sessions, needs - 1);
        assert_eq!(sessions.gpu_need(&call(1, 2_000), 0..1), None);
        assert!(sessions.gpu_need(&call(2, 2_000), 0..1).is_some());
    }

    /// A worker over a one-layer trunk, and a call of a turn it pretends to be short
    /// of GPU memory for: the call, sent, and its answer.
    fn short_turn(worker: &Worker, session: u64) -> oneshot::Receiver<StageResponse> {
        worker.jobs.send(Job::PretendShort(pretended())).unwrap();
        let mut request = request_for(0..1, session, 0, hidden(2, session));
        request.until = 64;
        let (reply, answer) = oneshot::channel();
        let own = false;
        worker
            .jobs
            .send(Job::Stage {
                request: Box::new(request),
                reply,
                own,
            })
            .unwrap();
        answer
    }

    fn pretended() -> CacheNeed {
        CacheNeed {
            ask: 0,
            asker: PeerId::from_bytes(&[0, 2, 1, 1]).unwrap(),
            layers: 0..1,
            positions: 9_000,
            memory: GpuCacheMemory::default(),
            caches: 0,
            coordinating: 0,
            ram_per_position: 0,
            in_turn: 0,
        }
    }

    /// The valve waits for this answer before it reads the GPU's memory again.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_worker_says_when_it_gave_its_memory_back() {
        let dir = tempfile::tempdir().unwrap();
        let worker = one_layer_worker(&dir);
        let (done, released) = oneshot::channel();
        worker.jobs.send(Job::Release(done)).unwrap();
        released.await.unwrap();
    }

    fn one_layer_worker(dir: &tempfile::TempDir) -> Worker {
        let path = tiny_file(dir);
        Worker::spawn(Held::trunk(stage(&path, 0..1, 0..TINY_EXPERTS, false)))
    }

    /// Issue #196: with a planner listening, the refused turn waits; told that room was
    /// made it runs, told it was not it is refused in the node's usual words. A second
    /// short turn does not wait behind it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_turn_short_of_gpu_memory_waits_for_the_planner() {
        let dir = tempfile::tempdir().unwrap();
        let worker = one_layer_worker(&dir);
        let (planner, mut asked) = mpsc::unbounded_channel();
        worker.jobs.send(Job::Relief(planner)).unwrap();
        for made in [true, false] {
            let mut answer = short_turn(&worker, u64::from(made));
            let need = asked.recv().await.unwrap();
            assert_eq!(need.positions, pretended().positions);
            assert!(answer.try_recv().is_err(), "it waits");
            let second = short_turn(&worker, 7);
            assert!(is_no_room_memory(&second.await.unwrap().unwrap_err()));
            worker.jobs.send(Job::Relieved(need.ask, made)).unwrap();
            let answer = answer.await.unwrap();
            assert_eq!(answer.is_ok(), made);
            assert!(made || is_no_room_memory(&answer.unwrap_err()));
        }
        assert!(asked.try_recv().is_err());
    }

    /// Issue #196: a turn still short after room was made is refused, not parked again.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_turn_still_short_after_relief_is_refused_once() {
        let dir = tempfile::tempdir().unwrap();
        let worker = one_layer_worker(&dir);
        let (planner, mut asked) = mpsc::unbounded_channel();
        worker.jobs.send(Job::Relief(planner)).unwrap();
        // Two needs queued: the retry pops the second one.
        worker.jobs.send(Job::PretendShort(pretended())).unwrap();
        let answer = short_turn(&worker, 1);
        let ask = asked.recv().await.unwrap().ask;
        worker.jobs.send(Job::Relieved(ask, true)).unwrap();
        assert!(is_no_room_memory(&answer.await.unwrap().unwrap_err()));
        assert!(asked.try_recv().is_err(), "no second ask");
    }

    /// A turn refused for memory is not under way: a change of models does not wait
    /// for it, however it was refused.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_turn_refused_for_memory_is_not_under_way() {
        for way in ["no planner", "no room made", "client gone", "too late"] {
            let dir = tempfile::tempdir().unwrap();
            let worker = one_layer_worker(&dir);
            let (planner, mut asked) = mpsc::unbounded_channel();
            if way != "no planner" {
                worker.jobs.send(Job::Relief(planner)).unwrap();
            }
            let answer = short_turn(&worker, 1);
            let ask = match way {
                "no planner" => 0,
                _ => asked.recv().await.unwrap().ask,
            };
            match way {
                "no room made" => worker.jobs.send(Job::Relieved(ask, false)).unwrap(),
                "client gone" => {
                    drop(answer);
                    worker.jobs.send(Job::Relieved(ask, true)).unwrap();
                }
                "too late" => {
                    drop(answer);
                    worker.jobs.send(Job::Expire).unwrap();
                }
                _ => {
                    answer.await.unwrap().unwrap_err();
                }
            }
            // Served after what was sent before it.
            worker.caches().await;
            assert!(!lock(&worker.peers).drain().busy(), "{way}");
        }
    }

    /// While the node is closed, layers that move under a turn do not end it: the
    /// client announces it again along the new chain.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_new_trunk_while_closed_keeps_the_turns_under_way() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let all = 0..TINY_LAYERS as usize;
        let worker = Worker::spawn(Held::trunk(stage(&path, all, 0..TINY_EXPERTS, false)));
        let pc = PeerId::random();
        let turn = |layers: Range<u32>| {
            let mut request = request_for(layers, 1, 0, hidden(3, 1));
            request.until = 12;
            worker.stage(pc, request)
        };
        turn(0..TINY_LAYERS).await.unwrap();
        lock(&worker.peers).drain().close();
        worker
            .swap(Held::trunk(stage(&path, 0..1, 0..TINY_EXPERTS, false)))
            .await;
        turn(0..1).await.expect("the turn goes on");
    }

    /// Issue #196: without a planner (fixed layers) the turn is refused at once.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_without_a_planner_refuses_the_turn_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let worker = one_layer_worker(&dir);
        let answer = short_turn(&worker, 1);
        assert!(is_no_room_memory(&answer.await.unwrap().unwrap_err()));
    }

    /// Issue #196: a parked call whose client left, or older than `ROOM_WAIT` at an
    /// `Expire`, is dropped or refused, and the next short turn can wait in its place.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_parked_turn_does_not_wait_for_ever() {
        let dir = tempfile::tempdir().unwrap();
        let worker = one_layer_worker(&dir);
        let (planner, mut asked) = mpsc::unbounded_channel();
        worker.jobs.send(Job::Relief(planner)).unwrap();
        let gone = short_turn(&worker, 1);
        assert!(asked.recv().await.is_some());
        drop(gone);
        worker.jobs.send(Job::Expire).unwrap();
        let answer = short_turn(&worker, 2);
        let late = asked.recv().await.unwrap().ask;
        // The answer to the call that left says nothing about this one.
        worker.jobs.send(Job::Relieved(late - 1, true)).unwrap();
        tokio::time::sleep(ROOM_WAIT).await;
        worker.jobs.send(Job::Expire).unwrap();
        assert!(is_no_room_memory(&answer.await.unwrap().unwrap_err()));
        // A late answer of the planner finds nothing to run.
        worker.jobs.send(Job::Relieved(late, true)).unwrap();
        assert_eq!(worker.caches().await.conversations, 0);
    }

    #[test]
    fn a_new_session_must_start_at_zero() {
        let mut sessions = Sessions::default();
        let key = (PeerId::random(), 1, 0);
        let err = sessions.check(key, 5).unwrap_err();
        assert!(err.starts_with(CACHE_LOST), "{err}");
        assert!(is_cache_lost(&err));
        assert!(sessions.check(key, 0).is_ok());
        sessions.get(key, cache);
        // An empty cache holds nothing, so a later position is still lost.
        assert!(is_cache_lost(&sessions.check(key, 1).unwrap_err()));
    }

    #[test]
    fn a_stage_call_whose_scope_leaves_the_node_out_is_refused() {
        let [me, sender, other] = [(); 3].map(|_| PeerId::random());
        let mut request = call(0..1, 7, 0, 1);
        request.scope = Scope::only([sender, other]);
        let (reply, mut answer) = oneshot::channel();
        assert!(stage_job(me, sender, request.clone(), reply).is_none());
        let said = answer.try_recv().unwrap().unwrap_err();
        assert!(said.contains("may reach"), "{said}");
        request.scope = Scope::only([sender, me]);
        let (reply, _answer) = oneshot::channel();
        assert!(stage_job(me, sender, request, reply).is_some());
    }

    #[test]
    fn an_excluded_pc_computes_nothing() {
        let [me, sender, other] = [(); 3].map(|_| PeerId::random());
        let mut request = call(0..1, 7, 0, 1);
        request.scope = Scope::except([me]);
        let (reply, mut answer) = oneshot::channel();
        assert!(stage_job(me, sender, request.clone(), reply).is_none());
        assert!(answer.try_recv().unwrap().is_err());
        request.scope = Scope::except([other]);
        let (reply, _answer) = oneshot::channel();
        assert!(stage_job(me, sender, request, reply).is_some());
        // Nor is it chosen to help with experts.
        let mut table = PeerTable::new();
        for peer in [sender, other] {
            announce(&mut table, peer, TINY, vec![tramo(0..4, false, 0..8)]);
        }
        let scope = Scope::except([other]);
        let chosen = choose_helpers(&table, &Cooling::default(), &scope, TINY, 0, &[1, 2]);
        assert_eq!(chosen, Ok(vec![sender, sender]));
    }

    #[test]
    fn a_stage_call_is_charged_to_the_peer_that_sent_it() {
        let (sender, claimed) = (PeerId::random(), PeerId::random());
        let mut request = call(0..1, 7, 0, 1);
        request.asker = claimed;
        let (reply, _answer) = oneshot::channel();
        let me = PeerId::random();
        let Some(Job::Stage { request, .. }) = stage_job(me, sender, request, reply) else {
            panic!("a stage call is a stage job");
        };
        assert_eq!(request.asker, sender);
        assert_eq!(request.session, 7);
    }

    #[test]
    fn before_the_memory_is_measured_a_pc_opens_only_so_many_conversations() {
        let mut sessions = Sessions::default();
        let now = Instant::now();
        let (pc, other) = (PeerId::random(), PeerId::random());
        let ask = |key: Key| Call {
            key,
            offset: 0,
            rows: 1,
            until: 0,
            costs: Costs {
                per_position: 1,
                ..Default::default()
            },
            max_positions: 8,
        };
        for session in 0..UNMEASURED_SESSIONS as u64 {
            sessions.admit(&ask((pc, session, 0)), None, now).unwrap();
            sessions.get((pc, session, 0), cache);
        }
        let refused = sessions.admit(&ask((pc, 99, 0)), None, now).unwrap_err();
        assert!(matches!(refused, Refused::Quota { .. }), "{refused:?}");
        // Its open conversations go on, another visit of one of them too, and
        // another PC is not held back.
        assert!(sessions.admit(&ask((pc, 3, 0)), None, now).is_ok());
        assert!(sessions.admit(&ask((pc, 3, 1)), None, now).is_ok());
        assert!(sessions.admit(&ask((other, 99, 0)), None, now).is_ok());
        // Once measured, the admission policy decides instead.
        assert!(
            sessions
                .admit(&ask((pc, 99, 0)), Some(1 << 30), now)
                .is_ok()
        );
    }

    #[test]
    fn sessions_are_independent() {
        let mut sessions = Sessions::default();
        let (a, b) = ((PeerId::random(), 1, 0), (PeerId::random(), 1, 0));
        let c = (a.0, 2, 0);
        for key in [a, b, c] {
            sessions.get(key, cache);
        }
        // Same session number from another peer, and another number from the
        // same peer, are different conversations: three caches, each kept.
        assert_eq!(sessions.map.len(), 3);
        sessions.get(a, || panic!("a was kept"));
        sessions.expire(Instant::now() + Duration::from_secs(10), Duration::ZERO);
        assert!(sessions.map.is_empty());
        // Forgetting one leaves the others as they were.
        for key in [a, b, c] {
            sessions.get(key, cache);
        }
        sessions.forget(a, "test");
        assert_eq!(sessions.map.len(), 2);
        sessions.get(b, || panic!("b was kept"));
        sessions.get(c, || panic!("c was kept"));
        sessions.forget(b, "test");
        assert_eq!(sessions.map.len(), 1);
        assert!(sessions.map.contains_key(&c));
    }

    #[test]
    fn idle_sessions_expire_after_the_ttl() {
        let mut sessions = Sessions::default();
        let (old, young) = ((PeerId::random(), 1, 0), (PeerId::random(), 2, 0));
        sessions.get(old, cache);
        std::thread::sleep(Duration::from_millis(30));
        sessions.get(young, cache);
        let ttl = Duration::from_secs(300);
        // Nothing is older than the ttl yet.
        sessions.expire(Instant::now() + ttl - Duration::from_secs(1), ttl);
        assert_eq!(sessions.map.len(), 2);
        // Only the older one is past it a moment later.
        let now = sessions.map[&old].used + ttl + Duration::from_millis(10);
        sessions.expire(now, ttl);
        assert_eq!(sessions.map.len(), 1);
        assert!(sessions.map.contains_key(&young));
        sessions.expire(Instant::now() + ttl * 2, ttl);
        assert!(sessions.map.is_empty());
        // The session that expired starts over, and only from the beginning.
        assert!(is_cache_lost(&sessions.check(old, 3).unwrap_err()));
    }

    // ---- The work loop swaps what it serves ----

    /// A work loop of its own, and what it tells.
    pub(crate) struct Worker {
        pub(crate) jobs: mpsc::UnboundedSender<Job>,
        pub(crate) shared: Shared,
        /// Where it tells how the caches stand.
        pub(crate) peers: Arc<Mutex<PeerTable>>,
    }

    impl Worker {
        /// Serving `held`, with no peers to ask for experts.
        pub(crate) fn spawn(held: Held) -> Self {
            Self::with_remote(held, Arc::new(NoExperts))
        }

        /// Serving `held`, asking `remote` for the experts it lacks.
        fn with_remote(held: Held, remote: Arc<dyn ExpertCompute + Send + Sync>) -> Self {
            Self::with_remote_for(held, Box::new(move |_, _: &Scope| remote.clone()))
        }

        /// Serving `held`, getting what computes each call's experts from `remote_for`.
        fn with_remote_for(held: Held, remote_for: RemoteFor) -> Self {
            let held = Arc::new(held.of(TINY));
            let shared: Shared = Arc::new(RwLock::new(held.clone()));
            let (jobs, queue) = mpsc::unbounded_channel();
            let peers = Arc::new(Mutex::new(PeerTable::new()));
            tokio::spawn(work(
                held,
                shared.clone(),
                remote_for,
                queue,
                Arc::new(AtomicU64::new(0)),
                peers.clone(),
                Arc::default(),
                Ledger::default(),
            ));
            Self {
                jobs,
                shared,
                peers,
            }
        }

        /// What it answers to `request` from `peer`: in these tests the caller is
        /// the asking PC, whose identity goes into the request. In the network a
        /// coordinator relays a request that already says whose it is.
        pub(crate) async fn stage(&self, peer: PeerId, mut request: StageRequest) -> StageResponse {
            request.asker = peer;
            let (reply, answer) = oneshot::channel();
            let own = false;
            self.jobs
                .send(Job::Stage {
                    request: Box::new(request),
                    reply,
                    own,
                })
                .unwrap();
            answer.await.unwrap()
        }

        /// `n` positions of session `session` of `peer` at `offset`, in calls
        /// of at most `CHUNK` positions as a client makes them: the last answer.
        pub(crate) async fn ask(
            &self,
            peer: PeerId,
            session: u64,
            offset: u32,
            n: usize,
        ) -> StageResponse {
            let mut answer = Err("no positions asked for".to_string());
            for at in (0..n).step_by(CHUNK) {
                let rows = hidden((n - at).min(CHUNK), session);
                let request = request(session, offset + at as u32, rows);
                answer = Ok(self.stage(peer, request).await?);
            }
            answer
        }

        async fn swap(&self, held: Held) {
            let (done, swapped) = oneshot::channel();
            self.jobs
                .send(Job::Swap {
                    held: Arc::new(held.of(TINY)),
                    done,
                })
                .unwrap();
            swapped.await.unwrap();
        }

        fn set_cache_memory(&self, bytes: u64) {
            let set = Job::SetCacheMemory(CacheMemory::Bytes(bytes));
            self.jobs.send(set).unwrap();
        }

        pub(crate) async fn caches(&self) -> CacheStatus {
            let (reply, status) = oneshot::channel();
            self.jobs.send(Job::Caches(reply)).unwrap();
            status.await.unwrap()
        }
    }

    /// Before the node starts over, the turns under way go on and new ones are
    /// refused in words that send the client to another node.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_about_to_change_models_takes_no_new_turns() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let whole = stage(&path, 0..TINY_LAYERS as usize, 0..TINY_EXPERTS, false);
        let worker = Worker::spawn(Held::trunk(whole));
        let pc = PeerId::random();
        let turn = |session, offset, until| {
            let mut request = request(session, offset, hidden(3, session));
            request.until = until;
            worker.stage(pc, request)
        };
        turn(1, 0, 12).await.unwrap();
        let drain = lock(&worker.peers).drain();
        drain.close();
        let refused = turn(2, 0, 12).await.unwrap_err();
        assert!(iamule_net::is_no_room_memory(&refused), "{refused}");
        assert!(refused.contains(CHANGING_MODELS), "{refused}");
        assert!(drain.busy(), "the first turn");
        turn(1, 3, 0).await.expect("the turn under way goes on");
        // Its client says the turn is over.
        let mut over = request(1, 6, Activations::default());
        over.until = 0;
        worker.stage(pc, over).await.unwrap();
        assert!(!drain.busy());
        drain.open();
        turn(2, 0, 12).await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_new_trunk_forgets_the_sessions_of_the_old_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let all = 0..TINY_LAYERS as usize;
        let first = Held::trunk(stage(&path, all.clone(), 0..TINY_EXPERTS, false));
        let granule = granules(&first, 1);
        let worker = Worker::spawn(first);
        let layers = Arc::new(Mutex::new(0..TINY_LAYERS));
        let ask = |session: u64, offset: u32, n: usize| {
            let request = request_for(
                lock(&layers).clone(),
                session,
                offset,
                hidden(n, offset as u64),
            );
            worker.stage(PeerId::from_bytes(&[0, 2, 1, 1]).unwrap(), request)
        };
        ask(1, 0, 3).await.unwrap();
        ask(2, 0, 2).await.unwrap();
        assert_eq!(worker.caches().await.conversations, 2);

        // The same layers, half the experts in the trunk and half beside it: the
        // caches still fit, and the extra experts are computed here.
        let mut half = Held::trunk(stage(&path, all.clone(), 0..4, false));
        half.extra = bank(&path, 0..TINY_LAYERS, 4..TINY_EXPERTS);
        worker.swap(half).await;
        let has = |expert| {
            let held = current(&worker.shared);
            held.trunk[0].experts().has(0, expert)
        };
        assert!(has(3));
        assert!(!has(4));
        ask(1, 3, 1).await.unwrap();

        // Room for one session alone (each takes a granule): trimming drops the
        // idlest.
        worker.set_cache_memory(granule);
        let status = worker.caches().await;
        assert_eq!((status.held, status.conversations), (granule, 1));
        worker.set_cache_memory(u64::MAX);
        assert!(is_cache_lost(&ask(2, 2, 1).await.unwrap_err()));
        ask(2, 0, 2).await.unwrap();

        // Other layers: the old caches are gone, new sessions start fine.
        worker
            .swap(Held::trunk(stage(&path, 0..1, 0..TINY_EXPERTS, false)))
            .await;
        assert_eq!(worker.caches().await.conversations, 0);
        *lock(&layers) = 0..1;
        assert!(is_cache_lost(&ask(1, 4, 1).await.unwrap_err()));
        ask(3, 0, 2).await.unwrap();
    }

    /// A call of more than a prefill chunk, of another width or with values no model
    /// computes is refused, and starts no session. (One of no positions is the
    /// "turn over" notice, which starts none either.)
    #[tokio::test(flavor = "multi_thread")]
    async fn a_stage_call_with_hostile_hidden_states_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let worker = Worker::spawn(Held::trunk(stage(&path, 0..1, 0..TINY_EXPERTS, false)));
        let peer = PeerId::from_bytes(&[0, 2, 1, 1]).unwrap();
        let mut odd = hidden(2, 1);
        odd.data[1] = f32::NAN;
        let narrow = rows_to_activations(&rows(2, TINY_HIDDEN - 1, 1)).unwrap();
        for bad in [hidden(CHUNK + 1, 1), narrow, odd] {
            let shape = (bad.rows, bad.cols);
            let answer = worker.stage(peer, request_for(0..1, 1, 0, bad)).await;
            assert!(answer.is_err(), "{shape:?}");
        }
        assert_eq!(worker.caches().await.conversations, 0);
        worker
            .stage(peer, request_for(0..1, 1, 0, hidden(2, 1)))
            .await
            .unwrap();
    }

    /// A peer with many calls waiting does not keep another's waiting behind
    /// them all: the work loop serves the waiting calls one peer at a time.
    #[tokio::test]
    async fn peers_with_calls_waiting_take_turns() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let worker = Worker::spawn(Held::trunk(stage(&path, 0..1, 0..TINY_EXPERTS, false)));
        let (flood, other) = (PeerId::random(), PeerId::random());
        // Everything is sent before the work loop first runs (one thread).
        let mut answers = Vec::new();
        for (who, session) in [(flood, 1), (flood, 2), (flood, 3), (flood, 4), (other, 5)] {
            let mut request = request_for(0..1, session, 0, hidden(2, session));
            request.asker = who;
            let (reply, answer) = oneshot::channel();
            let own = false;
            worker
                .jobs
                .send(Job::Stage {
                    request: Box::new(request),
                    reply,
                    own,
                })
                .unwrap();
            answers.push((session, answer));
        }
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let done: Vec<_> = (answers.into_iter())
            .map(|(session, answer)| {
                let order = order.clone();
                tokio::spawn(async move {
                    answer.await.unwrap().unwrap();
                    lock(&order).push(session);
                })
            })
            .collect();
        for task in done {
            task.await.unwrap();
        }
        let order = lock(&order).clone();
        let other_at = order.iter().position(|s| *s == 5).unwrap();
        assert!(
            other_at <= 1,
            "the other peer waited behind the flood: {order:?}"
        );
    }

    /// A call whose caller stopped waiting before its turn came is not computed.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_call_nobody_waits_for_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let worker = Worker::spawn(Held::trunk(stage(&path, 0..1, 0..TINY_EXPERTS, false)));
        let mut request = request_for(0..1, 1, 0, hidden(2, 1));
        request.asker = PeerId::from_bytes(&[0, 2, 1, 1]).unwrap();
        let (reply, answer) = oneshot::channel();
        drop(answer);
        let own = false;
        worker
            .jobs
            .send(Job::Stage {
                request: Box::new(request),
                reply,
                own,
            })
            .unwrap();
        assert_eq!(worker.caches().await.conversations, 0);
    }

    /// A client that still believes what the node held before a swap gets
    /// `CACHE_LOST`, never hidden states of other layers, whichever way the node
    /// changed; so does one of another model. Refused requests leave no session.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_request_for_other_layers_or_another_model_is_cache_lost() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let worker = Worker::spawn(Held::trunk(stage(&path, 0..1, 0..TINY_EXPERTS, false)));
        let ask = |request: StageRequest| {
            worker.stage(PeerId::from_bytes(&[0, 2, 1, 1]).unwrap(), request)
        };
        let lost = |answer: StageResponse| {
            let err = answer.expect_err("refused");
            assert!(is_cache_lost(&err), "{err}");
        };

        ask(request_for(0..1, 1, 0, hidden(2, 1))).await.unwrap();
        // The node grew from 0..1 to both layers. For a client that does not know yet
        worker
            .swap(Held::trunk(stage(&path, 0..2, 0..TINY_EXPERTS, false)))
            .await;
        // it is still served: any run of the layers held will do, since a client has
        // nodes that hold the same layers run a share each.
        ask(request_for(0..1, 2, 0, hidden(2, 2))).await.unwrap();
        ask(request_for(1..2, 2, 0, hidden(2, 2))).await.unwrap();
        ask(request_for(0..2, 3, 0, hidden(2, 3))).await.unwrap();
        // But a conversation goes through the same layers from start to end: one that
        // began in layer 0 cannot go on in layer 1, which holds nothing of it...
        ask(request_for(0..1, 8, 0, hidden(2, 8))).await.unwrap();
        lost(ask(request_for(1..2, 8, 2, hidden(1, 8))).await);
        // ...not even when layer 1 holds as many positions of an earlier run of the
        // same session: starting over emptied every layer.
        ask(request_for(0..2, 9, 0, hidden(2, 9))).await.unwrap();
        ask(request_for(0..1, 9, 0, hidden(2, 9))).await.unwrap();
        lost(ask(request_for(1..2, 9, 2, hidden(1, 9))).await);
        // It shrank back to 0..1; a client that still expects both layers:
        worker
            .swap(Held::trunk(stage(&path, 0..1, 0..TINY_EXPERTS, false)))
            .await;
        lost(ask(request_for(0..2, 4, 0, hidden(2, 4))).await);
        // Another model, with the right layers.
        let mut other = request_for(0..1, 5, 0, hidden(2, 5));
        other.model = "other.gguf".into();
        lost(ask(other).await);
        assert_eq!(
            worker.caches().await.conversations,
            0,
            "refused requests start no session"
        );
        ask(request_for(0..1, 6, 0, hidden(2, 6))).await.unwrap();
        // Holding no layers at all.
        worker.swap(Held::nothing()).await;
        lost(ask(request_for(0..1, 7, 0, hidden(2, 7))).await);
    }

    // ---- Cache admission ----

    /// Bytes the whole tiny model's cache reserves for `n` granules of positions.
    fn granules(held: &Held, n: u64) -> u64 {
        let stage = &held.trunk[0];
        n * kv::GRANULE as u64 * stage.cache_bytes_per_position(0..TINY_LAYERS as usize)
    }

    /// A node with the whole tiny model (its experts beside the trunk, so it can
    /// tell whether anything was computed) and `granules` of cache memory.
    struct Admitting {
        held: Held,
        experts: Scripted,
        sessions: Sessions,
        memory: u64,
    }

    impl Admitting {
        fn new(path: &Path, n: u64) -> Self {
            let (held, experts) = split_tiny(path);
            let memory = granules(&held, n);
            Self {
                held,
                experts,
                sessions: Sessions::default(),
                memory,
            }
        }

        /// `rows` positions of session `session` of `pc` at `offset`, announcing
        /// that the turn reaches `until` (0: no announcement).
        fn call(
            &mut self,
            pc: PeerId,
            session: u64,
            offset: u32,
            rows: usize,
            until: u32,
        ) -> Result<(), String> {
            let mut request = request(session, offset, hidden(rows, session + offset as u64));
            request.asker = pc;
            request.until = until;
            self.send(request)
        }

        fn send(&mut self, request: StageRequest) -> Result<(), String> {
            run(
                &self.held,
                TINY,
                &mut self.sessions,
                request,
                &self.experts,
                Some(self.memory),
            )
            .result()
            .map(drop)
            .map_err(|e| format!("{e:#}"))
        }

        /// `call` through `layers` only.
        fn call_layers(
            &mut self,
            layers: Range<u32>,
            pc: PeerId,
            session: u64,
            offset: u32,
            rows: usize,
            until: u32,
        ) -> Result<(), String> {
            let rows = hidden(rows, session + offset as u64);
            let mut request = request_for(layers, session, offset, rows);
            request.asker = pc;
            request.until = until;
            self.send(request)
        }

        fn holds(&self, pc: PeerId, session: u64) -> bool {
            self.sessions.map.contains_key(&(pc, session, 0))
        }
    }

    /// The tiny model's parts as a coordinator would hold them, `bytes` in RAM. The
    /// parts are returned so a test can keep them in use (as an answering turn does).
    fn coordinating(path: &Path, bytes: u64) -> (Arc<Loads>, Arc<ModelParts>) {
        use crate::client::{ModelParts, tiny_tokenizer};
        use crate::models::ModelId;
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let parts = ModelParts::tiny(ModelId::Qwen3_4b, path, TINY, &tiny_tokenizer(), peers);
        let parts = Arc::new(parts.unwrap());
        (Arc::new(Loads::given(&[(parts.clone(), bytes)])), parts)
    }

    /// Short of cache memory, what coordinating takes and no question uses goes
    /// before any session's cache.
    #[test]
    fn coordinating_memory_goes_before_the_sessions_caches() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let mut node = Admitting::new(&path, 1);
        let pc = PeerId::random();
        node.call(pc, 1, 0, 3, 0).unwrap();
        let cached = node.sessions.bytes();
        let (loads, _) = coordinating(&path, 1000);
        node.sessions.coordinating = loads.clone();
        // What coordinating takes counts with the caches the node reports.
        let status = node.sessions.status(Some(cached));
        assert_eq!(
            (status.held, status.droppable),
            (cached + 1000, cached + 1000)
        );
        // Room for the sessions alone: what coordinating took goes, they stay.
        let trimmed = node.sessions.trim(cached, Instant::now());
        assert_eq!((trimmed.sessions, loads.usage().ram.held), (0, 0));
        assert!(node.holds(pc, 1));
        // Room for nothing: then the sessions go too.
        let trimmed = node.sessions.trim(0, Instant::now());
        assert_eq!(trimmed.sessions, 1);
    }

    #[test]
    fn a_node_counts_what_coordinating_takes_where_it_measures_its_caches() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let on_cpu = Held::trunk(stage(
            &path,
            0..TINY_LAYERS as usize,
            0..TINY_EXPERTS,
            false,
        ));
        // In RAM, as its caches and the coordinator's parts are.
        assert!(counts_coordinating(true, &on_cpu));
        assert!(counts_coordinating(false, &on_cpu));
        assert!(counts_coordinating(false, &Held::nothing()));
    }

    /// A session that needs the room of what coordinating takes and no question
    /// uses makes it go.
    #[test]
    fn sessions_take_the_room_of_idle_coordinating_memory() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let mut node = Admitting::new(&path, 1);
        let (loads, _) = coordinating(&path, node.memory);
        node.sessions.coordinating = loads.clone();
        // A turn that would not fit even so leaves it as it was.
        let pc = PeerId::random();
        assert!(node.call(pc, 1, 0, 3, 1000).is_err());
        assert_eq!(loads.usage().ram.held, node.memory);
        node.call(pc, 1, 0, 3, 0).unwrap();
        assert_eq!(loads.usage().ram.held, 0);
    }

    /// A turn keeps its cache beside what an answering coordinator must hold, even
    /// when that load is larger than the cache memory the node published: with GLM
    /// and the 30B, the ends and MTP (1.6 GB) exceed the 25% reserve on the GPU.
    #[test]
    fn a_turn_fits_beside_what_coordinating_must_hold() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let mut node = Admitting::new(&path, 1);
        // Keeping `parts` alive makes the load in use, as it is while answering.
        let (loads, _parts) = coordinating(&path, node.memory * 2);
        node.sessions.coordinating = loads.clone();
        assert!(loads.usage().ram.held > loads.usage().ram.droppable);
        let pc = PeerId::random();
        node.call(pc, 1, 0, 3, 0).unwrap();
        assert!(node.holds(pc, 1));
        assert_eq!(loads.usage().ram.held, node.memory * 2);
    }

    /// Short of GPU memory, a conversation used lately, perhaps mid-answer, keeps its
    /// cache while the older ones can go; the memory the caches may take stays.
    #[test]
    fn idle_caches_go_before_those_used_lately() {
        let mut sessions = Sessions {
            gpu_memory: Some(1 << 30),
            ..Sessions::default()
        };
        let pc = PeerId::random();
        let (old, recent) = ((pc, 1, 0), (pc, 2, 0));
        sessions.session(old, Vec::new);
        sessions.session(recent, Vec::new);
        let now = Instant::now();
        sessions.map.get_mut(&old).unwrap().used = now;
        sessions.map.get_mut(&recent).unwrap().used = now + Duration::from_secs(20);
        sessions.drop_idle(memory::RECENT_CACHE, now + Duration::from_secs(40));
        assert!(!sessions.map.contains_key(&old));
        assert!(sessions.map.contains_key(&recent));
        sessions.drop_idle(Duration::ZERO, now + Duration::from_secs(40));
        assert_eq!((sessions.len(), sessions.gpu_memory), (0, Some(1 << 30)));
    }

    /// When every layer goes back to the CPU the caches go with them: no GPU
    /// memory is left to trim them against, and all of them count in RAM.
    #[test]
    fn a_gpu_memory_is_cleared_when_every_layer_returns_to_cpu() {
        let loads = Arc::new(Loads::default());
        let mut sessions = Sessions::beside(loads);
        sessions.set_on_gpu(vec![true, false]);
        sessions.gpu_memory = Some(1 << 30);
        sessions.set_on_gpu(vec![false, false]);
        assert_eq!(sessions.gpu_memory, None);
        assert_eq!(sessions.status(Some(1 << 30)).gpu_held, 0);
    }

    /// Sessions lent to a blocking thread leave the coordinator's memory counted,
    /// and the node's settings, even if they never come back.
    #[test]
    fn sessions_lent_leave_what_coordinating_takes_counted() {
        let loads = Arc::new(Loads::default());
        let mut sessions = Sessions::beside(loads.clone());
        sessions.on_gpu = vec![true, false];
        sessions.gpu_memory = Some(5);
        let lent = sessions.lend();
        assert!(Arc::ptr_eq(&lent.coordinating, &loads));
        assert!(Arc::ptr_eq(&sessions.coordinating, &loads));
        assert_eq!(
            (sessions.on_gpu, sessions.gpu_memory),
            (vec![true, false], Some(5))
        );
    }

    /// A ledger where `pc` ran `units` layer-tokens for this node, receipted.
    fn ledger_crediting(pc: PeerId, units: u64) -> Ledger {
        let ledger = Ledger::default();
        ledger.receive(pc, units);
        ledger.receipted(pc, units);
        ledger
    }

    #[test]
    fn a_ring_of_peers_gains_no_priority() {
        let honest = PeerId::random();
        let ledger = ledger_crediting(honest, admission::FIRST_STEP);
        let ring = [(); 3].map(|_| PeerId::random());
        // What they claim to owe each other never reaches this ledger; what they
        // take here and sign for does, and counts for nothing.
        for peer in ring {
            ledger.serve(peer, 1_000 * admission::FIRST_STEP);
            ledger.confirm(peer, 1_000 * admission::FIRST_STEP).unwrap();
        }
        let sessions = Sessions::default().with_ledger(ledger);
        assert_eq!(sessions.weight_of(&honest), 2);
        let mut fair = crate::backlog::Fair::default();
        for peer in ring {
            assert_eq!(sessions.weight_of(&peer), 1);
            fair.push(Some(peer), peer);
        }
        fair.push(Some(honest), honest);
        assert_eq!(fair.pop(|p| sessions.weight_of(p)), Some(honest));
    }

    /// Only the work a PC did for this node counts: not what this node did for
    /// it, however much it signs for.
    #[test]
    fn a_peer_this_node_signed_receipts_for_weighs_more() {
        let (gave, took) = (PeerId::random(), PeerId::random());
        let ledger = ledger_crediting(gave, admission::FIRST_STEP);
        ledger.serve(took, 10 * admission::FIRST_STEP);
        ledger.confirm(took, 10 * admission::FIRST_STEP).unwrap();
        let sessions = Sessions::default().with_ledger(ledger);
        assert_eq!(sessions.weight_of(&gave), 2);
        assert_eq!(sessions.weight_of(&took), 1);
    }

    #[test]
    fn lent_sessions_keep_the_ledger() {
        let pc = PeerId::random();
        let mut sessions =
            Sessions::default().with_ledger(ledger_crediting(pc, admission::FIRST_STEP));
        let lent = sessions.lend();
        assert_eq!((lent.weight_of(&pc), sessions.weight_of(&pc)), (2, 2));
    }

    #[test]
    fn a_pc_with_credits_keeps_its_idle_cache_when_a_new_one_asks() {
        let dir = tempfile::tempdir().unwrap();
        let stage = stage(
            &tiny_file(&dir),
            0..TINY_LAYERS as usize,
            0..TINY_EXPERTS,
            false,
        );
        let (known, other, new) = (
            (PeerId::random(), 1, 0),
            (PeerId::random(), 2, 0),
            (PeerId::random(), 3, 0),
        );
        let mut sessions =
            Sessions::default().with_ledger(ledger_crediting(known.0, admission::FIRST_STEP));
        // The PC with credits is the idlest.
        for key in [known, other] {
            let hidden = rows(5, TINY_HIDDEN, 1).unsqueeze(0).unwrap();
            let mut cache = stage.new_cache();
            stage.forward(&hidden, 0, &mut cache, &NoExperts).unwrap();
            sessions.session(key, || vec![cache]);
        }
        let held = sessions.map[&known].bytes();
        let call = Call {
            key: new,
            offset: 0,
            rows: 5,
            until: 0,
            costs: Costs {
                per_position: 1,
                ..Default::default()
            },
            max_positions: 4096,
        };
        sessions
            .admit(&call, Some(2 * held), Instant::now())
            .unwrap();
        assert!(sessions.map.contains_key(&known));
        assert!(!sessions.map.contains_key(&other));
    }

    /// The room a turn announced is for the layers it runs: a call that runs more
    /// of them is not covered by it.
    #[test]
    fn a_commitment_does_not_cover_more_layers_than_announced() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 1);
        let pc = PeerId::random();
        let granule = kv::GRANULE as u32;
        let one = |node: &mut Admitting, offset, rows, until| {
            node.call_layers(0..1, pc, 1, offset, rows, until)
        };
        // Room for one granule of every layer: two of one layer fit in it.
        one(&mut node, 0, 1, TINY_LAYERS * granule).unwrap();
        // Up to the announced position, the same layers go on...
        one(&mut node, 1, 1, 0).unwrap();
        // ...and all of them, started over, are asked for room again.
        let err = node.call(pc, 1, 0, kv::GRANULE + 1, 0).unwrap_err();
        assert!(is_no_room_memory(&err), "{err}");
    }

    /// A turn that says it ends past the context reserves no more than the context.
    #[test]
    fn a_turn_announced_past_the_context_reserves_the_context() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let mut node = Admitting::new(&path, 1);
        let max = node.held.max_positions();
        node.memory = granules(&node.held, max.div_ceil(kv::GRANULE) as u64);
        let pc = PeerId::random();
        node.call(pc, 1, 0, 3, u32::MAX).unwrap();
        let per_position = node.memory / max as u64;
        assert_eq!(node.sessions.taken(), max as u64 * per_position);
    }

    /// No call takes a conversation past the positions of the model.
    #[test]
    fn a_call_past_the_context_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 1);
        node.memory = u64::MAX;
        let pc = PeerId::random();
        let max = node.held.max_positions();
        for offset in (0..max).step_by(CHUNK) {
            let rows = CHUNK.min(max - offset);
            node.call(pc, 1, offset as u32, rows, 0).unwrap();
        }
        let held = node.sessions.bytes();
        let err = node.call(pc, 1, max as u32, 1, 0).unwrap_err();
        assert!(err.contains("positions"), "{err}");
        assert_eq!(node.sessions.bytes(), held);
        assert!(node.holds(pc, 1));
    }

    /// A PC that never announces a turn answers for its share like the others.
    #[test]
    fn a_session_that_never_announced_is_held_to_its_share() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 4);
        let (a, b) = (PeerId::random(), PeerId::random());
        node.call(b, 1, 0, 3, 0).unwrap();
        let granule = kv::GRANULE;
        let refused = (0..8).find_map(|i| node.call(a, 1, (i * granule) as u32, granule, 0).err());
        let err = refused.expect("A takes B's cache");
        assert!(err.contains(NO_ROOM_QUOTA), "{err}");
        assert!(node.holds(b, 1));
    }

    /// A turn that announced keeps being treated as announced once its
    /// reservation lapsed (a slow chain).
    #[test]
    fn a_turn_whose_reservation_lapsed_is_not_refused_for_quota() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 4);
        let (a, b) = (PeerId::random(), PeerId::random());
        let granule = kv::GRANULE as u32;
        node.call(a, 1, 0, 3, 3 * granule).unwrap();
        node.sessions
            .release(Instant::now() + admission::COMMIT_IDLE + Duration::from_secs(1));
        node.call(b, 1, 0, 3, 0).unwrap();
        node.call(b, 2, 0, 3, 0).unwrap();
        for offset in [3, granule, 2 * granule] {
            let rows = (granule - offset % granule) as usize;
            node.call(a, 1, offset, rows, 0).unwrap();
        }
    }

    /// The fixed state of linear layers takes memory too: it is charged, for the
    /// calls of a turn that announces nothing and for one that does.
    #[test]
    fn the_fixed_state_of_linear_layers_is_charged() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, iamule_model::testing::tiny_qwen35_dense_gguf()).unwrap();
        let held = Held::trunk(stage(&path, 0..4, 0..0, false));
        let fixed = held.trunk[0].config().fixed_state_bytes(0..3);
        assert!(fixed > 0);
        let memory = 6 * fixed;
        let mut sessions = Sessions::default();
        let pc = PeerId::random();
        let call = |sessions: &mut Sessions, session, rows, until| {
            let mut request = request_for(0..3, session, 0, hidden(rows, session));
            request.asker = pc;
            request.until = until;
            run(&held, TINY, sessions, request, &NoExperts, Some(memory)).result()
        };
        call(&mut sessions, 100, 1, 1000).unwrap();
        assert!(sessions.map[&(pc, 100, 0)].commitment.unwrap().bytes >= fixed);
        for session in 0..8 {
            let _ = call(&mut sessions, session, 16, 0);
            assert!(
                sessions.bytes() <= memory,
                "{} held of {memory} after session {session}",
                sessions.bytes()
            );
        }
    }

    /// A short call that opens a turn asks for a copy of the recurrent state per row:
    /// a turn that fits with one copy is still taken.
    #[test]
    fn a_turn_that_fits_is_not_refused_for_the_marks_of_its_first_call() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, iamule_model::testing::tiny_qwen35_dense_gguf()).unwrap();
        let held = Held::trunk(stage(&path, 0..4, 0..0, false));
        let fixed = held.trunk[0].config().fixed_state_bytes(0..3);
        let pc = PeerId::random();
        let turn = |rows, memory| {
            let mut sessions = Sessions::default();
            let mut request = request_for(0..3, 1, 0, hidden(rows, 1));
            request.asker = pc;
            request.until = 16;
            let done = run(
                &held,
                TINY,
                &mut sessions,
                request,
                &NoExperts,
                Some(memory),
            )
            .result()
            .map_err(|e| format!("{e:#}"));
            done.map(|_| sessions.map[&(pc, 1, 0)].granted.unwrap().bytes)
        };
        let one_row = turn(1, u64::MAX).unwrap();
        turn(16, one_row + fixed).unwrap();
        let err = turn(16, one_row - 1).unwrap_err();
        assert!(is_no_room_memory(&err), "{err}");
    }

    /// A recurrent layer cannot go back before its last call: the node says it lost
    /// the cache, and the conversation starts over.
    #[test]
    fn rolling_back_too_far_says_the_cache_is_lost() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, iamule_model::testing::tiny_qwen35_dense_gguf()).unwrap();
        let held = Held::trunk(stage(&path, 0..4, 0..0, false));
        let mut sessions = Sessions::default();
        let pc = PeerId::random();
        let mut call = |offset, rows| {
            let mut request = request_for(0..3, 1, offset, hidden(rows, 1));
            request.asker = pc;
            run(&held, TINY, &mut sessions, request, &NoExperts, None).result()
        };
        call(0, 20).unwrap();
        let said = outward(&call(10, 1).unwrap_err());
        assert!(is_cache_lost(&said), "{said}");
        call(0, 11).unwrap();
    }

    /// A Mamba2 layer keeps no marks: its state is charged once.
    #[test]
    fn the_state_of_mamba2_layers_is_charged_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, iamule_model::testing::tiny_nemotron_h_gguf()).unwrap();
        let held = Held::trunk(stage(&path, 0..4, 0..TINY_EXPERTS, false));
        let fixed = held.trunk[0].config().fixed_state_bytes(0..4);
        assert!(fixed > 0);
        let per_position = held.cache_bytes_per_position(&held.parts(&(0..4)).unwrap());
        let reserved = kv::capacity_to(0, 16, held.max_positions()) as u64;
        let mut sessions = Sessions::default();
        let mut request = request_for(0..4, 1, 0, hidden(1, 1));
        request.until = 16;
        let asker = request.asker;
        run(
            &held,
            TINY,
            &mut sessions,
            request,
            &NoExperts,
            Some(u64::MAX),
        )
        .result()
        .unwrap();
        let granted = sessions.map[&(asker, 1, 0)].granted.unwrap();
        assert_eq!(granted.bytes, per_position * reserved + fixed);
    }

    #[test]
    fn a_turn_that_does_not_fit_is_refused_before_computing() {
        let dir = tempfile::tempdir().unwrap();
        // Room for one granule: 256 positions.
        let mut node = Admitting::new(&tiny_file(&dir), 1);
        let pc = PeerId::random();
        node.call(pc, 1, 0, 3, 0).unwrap();
        let (held, computed) = (
            node.sessions.bytes(),
            node.experts.calls.load(Ordering::Relaxed),
        );
        // A turn of 1000 positions would reserve far more than the node has.
        let err = node.call(pc, 2, 0, 3, 1000).unwrap_err();
        assert!(is_no_room_memory(&err), "{err}");
        assert!(!node.holds(pc, 2), "a refused call starts no session");
        // A session that goes on is refused the same way, and keeps its cache.
        let err = node.call(pc, 1, 3, 1, 1000).unwrap_err();
        assert!(is_no_room_memory(&err), "{err}");
        assert_eq!(node.sessions.map[&(pc, 1, 0)].trunk[0].len(), 3);
        assert_eq!(node.sessions.bytes(), held);
        assert_eq!(node.experts.calls.load(Ordering::Relaxed), computed);
        node.call(pc, 1, 3, 1, 0).unwrap();
    }

    #[test]
    fn a_turn_in_progress_keeps_its_room() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 3);
        let (a, b) = (PeerId::random(), PeerId::random());
        // A's turn reaches 300 positions: two granules are kept for it.
        node.call(a, 1, 0, 3, 300).unwrap();
        // B's turn of as many would fit only if A's cache went.
        let err = node.call(b, 1, 0, 3, 300).unwrap_err();
        assert!(is_no_room_memory(&err), "{err}");
        assert!(!node.holds(b, 1));
        // A goes on without announcing, up to its until, and keeps its room.
        node.call(a, 1, 3, 200, 0).unwrap();
        let err = node.call(b, 1, 0, 3, 300).unwrap_err();
        assert!(is_no_room_memory(&err), "{err}");
        node.call(a, 1, 203, 97, 0).unwrap();
        assert!(node.sessions.bytes() <= node.memory);
    }

    #[test]
    fn the_commitment_ends_at_until() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 3);
        let (a, b) = (PeerId::random(), PeerId::random());
        node.call(a, 1, 0, 3, 300).unwrap();
        assert!(is_no_room_memory(&node.call(b, 1, 0, 3, 300).unwrap_err()));
        node.call(a, 1, 3, 297, 0).unwrap();
        // A reached its until: its cache is like any other now, and above A's
        // share, so it goes to make room.
        node.call(b, 1, 0, 3, 300).unwrap();
        assert!(!node.holds(a, 1));
        assert!(node.sessions.bytes() <= node.memory);
    }

    #[test]
    fn a_turn_within_what_its_cache_reserves_needs_no_room() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 4);
        let (a, b) = (PeerId::random(), PeerId::random());
        // Each holds 300 positions in two granules: the node is full.
        node.call(a, 1, 0, 300, 0).unwrap();
        node.call(b, 1, 0, 300, 0).unwrap();
        assert_eq!(node.sessions.bytes(), node.memory);
        // A regenerates from 250 up to 400, inside the 512 its cache reserves.
        node.call(a, 1, 250, 3, 400).unwrap();
        assert!(node.holds(b, 1), "nothing had to go");
        assert_eq!(node.sessions.bytes(), node.memory);
    }

    /// Issue #193: a client that cut its turn leaves nothing behind: the node
    /// forgets the session, so the room it reserved is there for the next turn.
    #[test]
    fn an_abandoned_turn_frees_its_room() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 3);
        let (a, b) = (PeerId::random(), PeerId::random());
        node.call(a, 1, 0, 3, 300).unwrap();
        assert!(is_no_room_memory(&node.call(b, 1, 0, 3, 300).unwrap_err()));
        let held = node.sessions.map[&(a, 1, 0)].bytes();
        assert_eq!(node.sessions.end_turn((a, 1, 0), false), Some(held));
        node.call(b, 1, 0, 3, 300).unwrap();
        assert!(!node.holds(a, 1));
        assert_eq!(node.sessions.len(), 1);
    }

    /// A turn that ended and whose conversation goes on gives back its room and
    /// keeps its cache, which is a candidate to go like any other.
    #[test]
    fn a_finished_turn_keeps_its_cache_but_no_room() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 3);
        let (a, b) = (PeerId::random(), PeerId::random());
        node.call(a, 1, 0, 3, 300).unwrap();
        assert_eq!(node.sessions.end_turn((a, 1, 0), true), None);
        assert!(node.holds(a, 1));
        let status = node.sessions.status(Some(node.memory));
        assert_eq!(status.droppable, status.held);
        node.call(b, 1, 0, 3, 300).unwrap();
    }

    #[test]
    fn a_commitment_lapses_after_a_minute_without_calls() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 3);
        let (a, b) = (PeerId::random(), PeerId::random());
        node.call(a, 1, 0, 3, 300).unwrap();
        assert!(is_no_room_memory(&node.call(b, 1, 0, 3, 300).unwrap_err()));
        node.sessions
            .release(Instant::now() + COMMIT_IDLE + Duration::from_secs(1));
        assert!(node.sessions.map[&(a, 1, 0)].commitment.is_none());
        // What A holds and B's turn fit together.
        node.call(b, 1, 0, 3, 300).unwrap();
        assert!(node.holds(a, 1));
    }

    #[test]
    fn a_dropped_session_answers_cache_lost() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 2);
        let (a, b) = (PeerId::random(), PeerId::random());
        node.call(a, 1, 0, 3, 0).unwrap();
        node.call(a, 2, 0, 3, 0).unwrap();
        assert_eq!(node.sessions.status(Some(node.memory)).over_share, 1);
        // B's turn of one granule: A's idlest cache goes, and A is back within its share.
        node.call(b, 1, 0, 3, 100).unwrap();
        let status = node.sessions.status(Some(node.memory));
        assert_eq!(
            (status.conversations, status.over_share, status.held),
            (2, 0, node.memory)
        );
        assert!(is_cache_lost(&node.call(a, 1, 3, 1, 0).unwrap_err()));
        node.call(a, 2, 3, 1, 0).unwrap();
        node.call(b, 1, 3, 1, 0).unwrap();
    }

    #[test]
    fn held_cache_never_passes_the_cache_memory() {
        let dir = tempfile::tempdir().unwrap();
        let mut node = Admitting::new(&tiny_file(&dir), 3);
        let pc = PeerId::random();
        for session in 0..12u64 {
            let rows = 1 + (session as usize * 53) % 280;
            // Every other turn is announced, and ends with the next call.
            let until = if session % 2 == 0 { rows as u32 + 1 } else { 0 };
            node.call(pc, session, 0, rows, until).unwrap();
            assert!(node.sessions.bytes() <= node.memory, "session {session}");
            node.call(pc, session, rows as u32, 1, 0).unwrap();
            assert!(node.sessions.bytes() <= node.memory, "session {session}");
        }
        assert!(node.sessions.len() < 12, "older conversations made room");
        let status = node.sessions.status(Some(node.memory));
        assert_eq!(status.held, node.sessions.bytes());
        assert_eq!(status.cache_memory, Some(node.memory));
        assert_eq!(status.conversations, node.sessions.len());
    }

    /// Warming up is cancelable: no block or expert runs after the signal, and the
    /// same held model warms up normally once it is cleared.
    #[test]
    fn a_cancelled_warm_up_stops_before_the_first_block() {
        let dir = tempfile::tempdir().unwrap();
        let held = Held::trunk(stage(
            &tiny_file(&dir),
            0..TINY_LAYERS as usize,
            0..TINY_EXPERTS,
            false,
        ));
        let cancel = AtomicBool::new(true);
        assert_eq!(
            held.warm_up(Some(&cancel)).unwrap_err().to_string(),
            "cancelled"
        );
        cancel.store(false, Ordering::Relaxed);
        held.warm_up(None).unwrap();
    }

    /// GLM caches one latent row per position and block: a turn is admitted by
    /// that size, not by the keys and values of plain attention.
    #[test]
    fn a_glm_turn_is_admitted_by_its_latent_cache_size() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, tiny_mla_gguf()).unwrap();
        let cfg = ModelConfig::read(&path).unwrap();
        let all = 0..cfg.num_layers;
        let held = Held::trunk(stage(&path, all.clone(), 0..cfg.expert_count as u32, false));
        // Two blocks of kv_lora + rope = 64 + 32 values of 2 bytes.
        let per_position = held.trunk[0].cache_bytes_per_position(all);
        assert_eq!(per_position, 2 * (64 + 32) * 2);
        // Room for one granule of positions.
        let memory = kv::GRANULE as u64 * per_position;
        let mut sessions = Sessions::default();
        let pc = PeerId::random();
        let mut call = |session: u64, until: u32| {
            let layers = 0..cfg.num_layers as u32;
            let mut request = request_for(layers, session, 0, hidden(3, session));
            request.asker = pc;
            request.until = until;
            run(
                &held,
                TINY,
                &mut sessions,
                request,
                &NoExperts,
                Some(memory),
            )
            .result()
            .map(drop)
            .map_err(|e| format!("{e:#}"))
        };
        // A turn of 300 positions would reserve two granules: it does not fit...
        let err = call(1, 300).unwrap_err();
        assert!(is_no_room_memory(&err), "{err}");
        // ...one of 100 fits in one, and its cache takes exactly that.
        call(2, 100).unwrap();
        assert_eq!(sessions.bytes(), memory);
    }

    // ---- Layers run from disk ----

    /// Reads the disk layers from a GGUF file, as an automatic node does from its store.
    struct FileReads(PathBuf);

    impl DiskReads for FileReads {
        fn source(&self) -> Result<Box<dyn TensorSource + Send + '_>> {
            Ok(Box::new(GgufFile::open(&self.0)?))
        }
    }

    /// `held` running `layers` of the model at `path` from disk too (one more disk
    /// tramo), timed in `runs`.
    fn and_disk(mut held: Held, path: &Path, layers: Range<usize>, runs: Arc<DiskRuns>) -> Held {
        let config = ModelConfig::read(path).unwrap();
        let reads = Arc::new(FileReads(path.to_path_buf()));
        held.disk
            .push(DiskTramo::new(config, layers, reads, runs).unwrap());
        held
    }

    /// Only disk layers, no trunk.
    fn disk_only(path: &Path, layers: Range<usize>) -> Held {
        let nothing = Held::helper(ExpertBank::default(), TINY_HIDDEN);
        and_disk(nothing, path, layers, Arc::default())
    }

    /// A trunk of `layers` of the model at `path` with every expert, in memory.
    fn in_memory(path: &Path, layers: Range<usize>) -> Held {
        let experts = ModelConfig::read(path).unwrap().expert_count as u32;
        Held::trunk(stage(path, layers, 0..experts, false))
    }

    /// What `worker` answers, waiting no more than a minute.
    async fn answer(worker: &Worker, peer: PeerId, request: StageRequest) -> StageResponse {
        timeout(Duration::from_secs(60), worker.stage(peer, request))
            .await
            .expect("answered in time")
    }

    /// The rows of call `offset` of session `session`.
    fn call(layers: Range<u32>, session: u64, offset: u32, n: usize) -> StageRequest {
        request_for(
            layers,
            session,
            offset,
            hidden(n, session * 1000 + offset as u64),
        )
    }

    /// Each call of `calls` ((peer, session, offset, rows)), in order, through
    /// `layers`: `node` answers the bits `memory` does.
    async fn same_bits(
        memory: &Worker,
        node: &Worker,
        layers: Range<u32>,
        calls: &[(PeerId, u64, u32, usize)],
    ) {
        for &(peer, session, offset, n) in calls {
            let request = || call(layers.clone(), session, offset, n);
            let want = answer(memory, peer, request()).await.unwrap();
            let got = answer(node, peer, request()).await.unwrap();
            let bits = |a: &Activations| a.data.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!((got.rows, got.cols), (want.rows, want.cols));
            assert!(
                bits(&got) == bits(&want),
                "layers {layers:?}: session {session} at {offset} differs"
            );
        }
    }

    /// A prompt of 5 positions, then steps of one.
    fn prompt_and_steps(peer: PeerId, session: u64) -> Vec<(PeerId, u64, u32, usize)> {
        vec![
            (peer, session, 0, 5),
            (peer, session, 5, 1),
            (peer, session, 6, 1),
            (peer, session, 7, 1),
        ]
    }

    /// The tiny models, Qwen3-MoE and GLM, each in a directory of its own as `TINY`.
    fn tiny_models() -> Vec<(tempfile::TempDir, PathBuf)> {
        [tiny_moe_gguf(), tiny_mla_gguf()]
            .into_iter()
            .map(|gguf| {
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join(TINY);
                std::fs::write(&path, gguf).unwrap();
                (dir, path)
            })
            .collect()
    }

    /// A node with some layers in memory and the others on disk answers the bits of
    /// all of them in memory, whether the disk layers come after or before.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_call_through_trunk_and_disk_gives_the_bits_of_memory() {
        for (_dir, path) in tiny_models() {
            let memory = Worker::spawn(in_memory(&path, 0..2));
            let runs = Arc::new(DiskRuns::default());
            for (ram, disk) in [(0..1, 1..2), (1..2, 0..1)] {
                let held = and_disk(in_memory(&path, ram), &path, disk, runs.clone());
                let node = Worker::spawn(held);
                let calls = prompt_and_steps(PeerId::random(), 1);
                same_bits(&memory, &node, 0..TINY_LAYERS, &calls).await;
            }
            assert!(runs.micros() > 0, "the disk calls were timed");
        }
    }

    /// A trunk in two parts (a mixed node's GPU and CPU parts, both on the CPU here)
    /// answers the bits of the same layers in one, through all of them or some, and a
    /// call reserves the cache of every part it goes through.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_trunk_in_two_parts_gives_the_bits_of_one() {
        timeout(Duration::from_secs(300), async {
            let mut models = tiny_models();
            let dense = tempfile::tempdir().unwrap();
            let path = dense.path().join(TINY);
            std::fs::write(&path, tiny_dense_gguf_of(4)).unwrap();
            models.push((dense, path));
            for (_dir, path) in &models {
                let config = ModelConfig::read(path).unwrap();
                let (n, experts) = (config.num_layers, config.expert_count as u32);
                let split = n / 2;
                let one = in_memory(path, 0..n);
                let two = Held::in_parts(vec![
                    stage(path, 0..split, 0..experts, false),
                    stage(path, split..n, 0..experts, false),
                ])
                .unwrap();
                let per_position = |held: &Held| {
                    let parts = held.parts(&(0..n)).unwrap();
                    held.cache_bytes_per_position(&parts)
                };
                assert_eq!(per_position(&two), per_position(&one));
                let (one, two) = (Worker::spawn(one), Worker::spawn(two));
                let calls = [0..n, 0..split, split - 1..n, split..n];
                for (session, layers) in (1..).zip(calls) {
                    let calls = prompt_and_steps(PeerId::random(), session);
                    let layers = layers.start as u32..layers.end as u32;
                    same_bits(&one, &two, layers, &calls).await;
                }
            }
        })
        .await
        .expect("in time");
    }

    /// The tiny dense Qwen3.5 with M-RoPE sections, in a directory of its own as `TINY`.
    fn mrope_file() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, tiny_qwen35_mrope_gguf()).unwrap();
        (dir, path)
    }

    /// Text with a 2x2 picture from row 2: 4 rows, 2 positions.
    fn small_picture() -> PositionMap {
        let mut map = PositionMap::default();
        let grid = vec![[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]];
        map.push(2, grid, 2).unwrap();
        map
    }

    /// The call of `rows` of session 1, at the positions `map` gives them.
    fn media_call(rows: Range<usize>, map: &PositionMap) -> StageRequest {
        let offset = rows.start as u32;
        StageRequest {
            positions: to_stage_positions(map.of(rows.clone())),
            ..call(0..4, 1, offset, rows.len())
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_stage_call_takes_its_media_positions() {
        let (_dir, path) = mrope_file();
        let node = Worker::spawn(in_memory(&path, 0..4));
        let (peer, map) = (PeerId::random(), small_picture());
        let request = media_call(0..8, &map);
        assert!(matches!(request.positions, StagePositions::Grid(_)));

        let memory = stage(&path, 0..4, 0..0, false);
        let input = to_tensor(request.hidden.clone(), &Device::Cpu).unwrap();
        let out = memory
            .forward_layers_at(
                &input,
                0,
                &map.of(0..8),
                &mut memory.new_cache(),
                &NoExperts,
                0..4,
            )
            .unwrap();
        let want = to_activations(&out).unwrap();

        let got = answer(&node, peer, request).await.unwrap();
        assert_eq!(got.data, want.data);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn bad_media_positions_are_refused_and_leave_the_session_alone() {
        let (_dir, path) = mrope_file();
        let node = Worker::spawn(in_memory(&path, 0..4));
        let peer = PeerId::random();
        let max = ModelConfig::read(&path).unwrap().max_positions() as u32;
        answer(&node, peer, call(0..4, 1, 0, 5)).await.unwrap();
        for grid in [vec![[0; 3]; 3], vec![[0; 3], [0, max, 0]]] {
            let request = StageRequest {
                positions: StagePositions::Grid(grid),
                ..call(0..4, 1, 5, 2)
            };
            let err = answer(&node, peer, request).await.unwrap_err();
            assert!(err.contains("bad positions"), "{err}");
        }
        answer(&node, peer, call(0..4, 1, 5, 2)).await.unwrap();
    }

    /// A model without M-RoPE refuses a grid before anything is touched: the
    /// session goes on. In memory and from disk.
    #[tokio::test(flavor = "multi_thread")]
    async fn media_positions_a_model_cannot_take_are_refused_at_admission() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let all = 0..TINY_LAYERS as usize;
        for held in [in_memory(&path, all.clone()), disk_only(&path, all)] {
            let node = Worker::spawn(held);
            let peer = PeerId::random();
            answer(&node, peer, call(0..TINY_LAYERS, 1, 0, 5))
                .await
                .unwrap();
            let request = StageRequest {
                positions: StagePositions::Grid(vec![[0; 3]; 2]),
                ..call(0..TINY_LAYERS, 1, 5, 2)
            };
            let err = answer(&node, peer, request).await.unwrap_err();
            assert!(err.contains("bad positions"), "{err}");
            answer(&node, peer, call(0..TINY_LAYERS, 1, 5, 2))
                .await
                .unwrap();
        }
    }

    #[test]
    fn media_positions_count_as_bytes_waiting() {
        let text = call(0..TINY_LAYERS, 1, 0, 2);
        let states = activation_bytes(&text.hidden);
        assert_eq!(request_bytes(&text), states);
        let media = StageRequest {
            positions: StagePositions::Grid(vec![[0; 3]; 2]),
            ..text
        };
        assert_eq!(request_bytes(&media), states + 24);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn media_positions_cross_a_trunk_in_two_parts_and_a_disk_tramo() {
        let (_dir, path) = mrope_file();
        let two = Held::in_parts(vec![
            stage(&path, 0..2, 0..0, false),
            stage(&path, 2..4, 0..0, false),
        ])
        .unwrap();
        let runs = Arc::new(DiskRuns::default());
        let disk = and_disk(in_memory(&path, 0..2), &path, 2..4, runs);
        let memory = Worker::spawn(in_memory(&path, 0..4));
        let others = [Worker::spawn(two), Worker::spawn(disk)];
        let (peer, map) = (PeerId::random(), small_picture());
        // The second call starts inside the picture.
        for rows in [0..4, 4..8, 8..9] {
            let want = answer(&memory, peer, media_call(rows.clone(), &map)).await;
            let want = want.unwrap();
            for node in &others {
                let got = answer(node, peer, media_call(rows.clone(), &map)).await;
                assert_eq!(got.unwrap().data, want.data, "rows {rows:?}");
            }
        }
    }

    /// How far logits on a GPU may be from those on the CPU, as a share of the largest
    /// one: candle's CUDA kernels round differently (Qwen3-4B, measured: 5 % with half
    /// its layers on the GPU, 10 % with all of them).
    #[cfg(feature = "cuda")]
    const GPU_TOLERANCE: f32 = 0.12;

    /// Layers `0..split` of the model at `path` on the GPU and the rest, if any, on
    /// the CPU, against all of them on the CPU (design 5.6): over `prompt` and then `steps`
    /// greedy steps (the CPU's tokens fed to both), the largest difference of their
    /// logits over the largest logit (in absolute value), and whether their top tokens
    /// agreed at every position. The CPU part shares its weights with the whole CPU
    /// trunk.
    #[cfg(feature = "cuda")]
    fn gpu_and_cpu_against_cpu(
        path: &Path,
        split: usize,
        prompt: &[u32],
        steps: usize,
        ram_experts: bool,
    ) -> (f32, bool) {
        use candle_core::D;
        let gpu = iamule_model::testing::gpu();
        let config = ModelConfig::read(path).unwrap();
        let (n, experts) = (config.num_layers, config.expert_count as u32);
        let load = |layers: Range<usize>, ends: bool, device: &Device, reuse: Option<&Stage>| {
            let spec = StageSpec {
                layers,
                embed: ends,
                head: ends,
                experts: 0..experts,
            };
            Stage::load_reusing(&mut GgufFile::open(path).unwrap(), spec, device, reuse).unwrap()
        };
        let ends = load(0..0, true, &Device::Cpu, None);
        let cpu = load(0..n, false, &Device::Cpu, None);
        let trunk = |layers: Range<usize>, device: &Device| {
            let spec = StageSpec {
                layers,
                embed: false,
                head: false,
                experts: if ram_experts { 0..0 } else { 0..experts },
            };
            Stage::load(&mut GgufFile::open(path).unwrap(), spec, device).unwrap()
        };
        let mut parts = vec![trunk(0..split, &gpu)];
        if split < n {
            parts.push(trunk(split..n, &Device::Cpu));
        }
        let mut mixed = Held::in_parts(parts).unwrap();
        if ram_experts {
            mixed.extra = bank(path, 0..n as u32, 0..experts);
        }
        let cancel = AtomicBool::new(true);
        assert_eq!(
            mixed.warm_up(Some(&cancel)).unwrap_err().to_string(),
            "cancelled"
        );
        cancel.store(false, Ordering::Relaxed);
        mixed.warm_up(None).unwrap();
        let parts = mixed.parts(&(0..n)).unwrap();
        let mut sessions = Sessions::default();
        let key = (PeerId::random(), 1, 0);
        let mut cache = cpu.new_cache();
        let with_extra;
        let remote: &dyn ExpertCompute = if ram_experts {
            with_extra = LocalFirst {
                bank: &mixed.extra,
                remote: &NoExperts,
            };
            &with_extra
        } else {
            &NoExperts
        };
        let (mut worst, mut scale, mut agree) = (0f32, 0f32, true);
        let largest = |t: &Tensor| -> f32 {
            let abs = t.abs().unwrap().flatten_all().unwrap();
            abs.max(0).unwrap().to_scalar().unwrap()
        };
        let (mut tokens, mut offset) = (prompt.to_vec(), 0);
        for _ in 0..=steps {
            let hidden = ends.embed(&tokens).unwrap();
            let want = cpu
                .forward(&hidden, offset, &mut cache, &NoExperts)
                .unwrap();
            let want = ends.logits(&want).unwrap();
            let session =
                sessions.session(key, || mixed.trunk.iter().map(Stage::new_cache).collect());
            let got = mixed
                .forward(
                    hidden,
                    offset,
                    &Positions::Run(offset as u32),
                    session,
                    remote,
                    &parts,
                )
                .unwrap();
            let got = ends.logits(&got.to_device(&Device::Cpu).unwrap()).unwrap();
            worst = worst.max(largest(&(&want - &got).unwrap()));
            scale = scale.max(largest(&want));
            let top = |logits: &Tensor| -> Vec<u32> {
                logits
                    .argmax(D::Minus1)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1()
                    .unwrap()
            };
            let (top_want, top_got) = (top(&want), top(&got));
            if top_want != top_got {
                eprintln!(
                    "at {offset}: {top_want:?} on the CPU, {top_got:?} on the GPU and the CPU"
                );
                agree = false;
            }
            offset += tokens.len();
            tokens = vec![*top_want.last().unwrap()];
        }
        eprintln!("largest difference of the logits: {worst} of {scale}");
        (worst / scale, agree)
    }

    /// A node of fixed layers on a GPU does not count what its coordinator takes
    /// with its caches (they are on the GPU, the coordinator's parts in RAM); one
    /// that chooses its pieces does.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_fixed_node_on_a_gpu_does_not_count_what_coordinating_takes() {
        let gpu = iamule_model::testing::gpu();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, tiny_dense_gguf_of(2)).unwrap();
        let spec = StageSpec {
            layers: 0..2,
            embed: false,
            head: false,
            experts: 0..0,
        };
        let stage = Stage::load(&mut GgufFile::open(&path).unwrap(), spec, &gpu).unwrap();
        let held = Held::trunk(stage);
        assert!(!counts_coordinating(true, &held));
        assert!(counts_coordinating(false, &held));
    }

    /// The same layers moved from the GPU to the CPU are other layers: the sessions
    /// through them are dropped (their caches are on the GPU), and one that goes on
    /// is told its cache is lost, not served from a cache on another device.
    #[cfg(feature = "cuda")]
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs an NVIDIA GPU"]
    async fn layers_moved_off_the_gpu_drop_the_sessions_there() {
        let gpu = iamule_model::testing::gpu();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, tiny_dense_gguf_of(2)).unwrap();
        let on = |device: &Device| {
            let spec = StageSpec {
                layers: 0..2,
                embed: false,
                head: false,
                experts: 0..0,
            };
            Held::trunk(Stage::load(&mut GgufFile::open(&path).unwrap(), spec, device).unwrap())
        };
        let worker = Worker::spawn(on(&gpu));
        let pc = PeerId::random();
        worker.ask(pc, 1, 0, 3).await.unwrap();
        // The weights and caches on the GPU go on the work loop's thread.
        worker.swap(on(&Device::Cpu)).await;
        let err = worker.ask(pc, 1, 3, 1).await.unwrap_err();
        assert!(is_cache_lost(&err), "{err}");
        worker.ask(pc, 1, 0, 3).await.unwrap();
        // Freed in the GPU's context, they leave no error for its next call.
        let ones = Tensor::ones(4, candle_core::DType::F32, &gpu).unwrap();
        assert_eq!(ones.to_vec1::<f32>().unwrap(), vec![1.0; 4]);
    }

    /// The tiny dense model with its first layers on the GPU and the rest on the CPU
    /// answers within the tolerance of all of them on the CPU.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_tiny_trunk_on_the_gpu_and_the_cpu_answers_as_on_the_cpu() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TINY);
        std::fs::write(&path, tiny_dense_gguf_of(4)).unwrap();
        let (worst, agree) = gpu_and_cpu_against_cpu(&path, 2, &[1, 5, 9, 2, 7, 3], 8, false);
        assert!(worst < GPU_TOLERANCE, "{worst}");
        assert!(agree, "the top tokens differ");
    }

    /// Qwen3-4B with half its layers on the GPU and half on the CPU answers within the
    /// tolerance of all of them on the CPU, the same top token over a short sequence.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU and models/Qwen3-4B-Q4_K_M.gguf"]
    fn qwen3_4b_on_the_gpu_and_the_cpu_answers_as_on_the_cpu() {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-4B-Q4_K_M.gguf");
        // "The capital of France is", in Qwen3's tokens. Four steps: the fifth is a near
        // tie (23.31 against 23.11 on the CPU) that the GPU turns the other way.
        let prompt = [785, 6722, 315, 9625, 374];
        let (worst, agree) = gpu_and_cpu_against_cpu(&path, 18, &prompt, 4, false);
        assert!(worst < GPU_TOLERANCE, "{worst}");
        assert!(agree, "the top tokens differ");
    }

    /// The tiny models with experts (Qwen3-MoE, and GLM with its latent attention and
    /// its dense first layer), their first layer on the GPU and the other on the CPU,
    /// and both on the GPU, answer within the tolerance of all of them on the CPU.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn tiny_models_with_experts_on_the_gpu_answer_as_on_the_cpu() {
        for ((_dir, path), name) in tiny_models().into_iter().zip(["qwen3moe", "deepseek2"]) {
            for split in [1, 2] {
                let (worst, agree) =
                    gpu_and_cpu_against_cpu(&path, split, &[1, 5, 9, 2, 7, 3], 8, false);
                eprintln!("{name}, {split} layers on the GPU: {worst}");
                assert!(worst < GPU_TOLERANCE, "{name}, split {split}: {worst}");
                assert!(agree, "{name}, split {split}: the top tokens differ");
            }
        }
    }

    /// The tiny MoE with both layers' trunks on the GPU and all their experts in RAM
    /// (how an automatic node with a roomy GPU places them) answers within the tolerance
    /// of the whole model on the CPU, the same top token.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_node_on_the_gpu_with_experts_in_ram_answers_as_on_the_cpu() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (worst, agree) = gpu_and_cpu_against_cpu(&path, 2, &[1, 5, 9, 2, 7, 3], 8, true);
        eprintln!("worst {worst}");
        assert!(worst < GPU_TOLERANCE, "{worst}");
        assert!(agree, "the top tokens differ");
    }

    /// The 4-layer cut of Qwen3-30B-A3B, half on the GPU, answers within the tolerance
    /// of all of it on the CPU, the same top token over a short sequence.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU and IAMULE_TEST_MOE (a Qwen3-MoE GGUF)"]
    fn the_moe_cut_on_the_gpu_answers_as_on_the_cpu() {
        // "The capital of" in Qwen3's tokens. The next two of that sentence (" France
        // is") are a near tie at the third position (115935, 9720 and 6722 within 0.12
        // of each other on the CPU), which the GPU's rounding turns the other way; the
        // logits still agree within the tolerance. Keep the prompt where the top token
        // is not a coin flip, so this measures the cut and not that tie.
        let prompt = [785, 6722];
        let (worst, agree) = gpu_and_cpu_against_cpu(&moe_path(), 2, &prompt, 4, false);
        assert!(worst < GPU_TOLERANCE, "{worst}");
        assert!(agree, "the top tokens differ");
    }

    /// A peer's request for experts of layer 1, held by a trunk on the GPU.
    #[cfg(feature = "cuda")]
    fn asked_of_layer_1(expert: u32, seed: u64) -> ExpertRequest {
        let rows = iamule_model::testing::rows(5, TINY_HIDDEN, seed);
        ExpertRequest {
            model: TINY.into(),
            layer: 1,
            work: vec![(expert, rows_to_activations(&rows).unwrap())],
        }
    }

    /// The tiny model whole on `device`, all its experts in its trunk, serving as TINY.
    #[cfg(feature = "cuda")]
    fn tiny_trunk_on(path: &Path, device: &Device) -> Held {
        let spec = StageSpec {
            layers: 0..TINY_LAYERS as usize,
            embed: false,
            head: false,
            experts: 0..TINY_EXPERTS,
        };
        let stage = Stage::load(&mut GgufFile::open(path).unwrap(), spec, device).unwrap();
        Held::trunk(stage).of(TINY)
    }

    /// A peer asking for experts that a trunk on the GPU holds gets what the same trunk
    /// on the CPU answers, within the tolerance.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_peer_gets_the_experts_of_a_trunk_on_the_gpu() {
        use iamule_model::testing::{GPU_PART_TOLERANCE, relative_gap};
        let gpu = iamule_model::testing::gpu();
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let answered = |held: &Held| {
            let (expert, out) = answer_experts(held, asked_of_layer_1(3, 21))
                .unwrap()
                .remove(0);
            assert_eq!(expert, 3);
            let shape = (out.rows as usize, out.cols as usize);
            Tensor::from_vec(out.data, shape, &Device::Cpu).unwrap()
        };
        let want = answered(&tiny_trunk_on(&path, &Device::Cpu));
        let got = answered(&tiny_trunk_on(&path, &gpu));
        let gap = relative_gap(&want, &got);
        eprintln!("relative gap {gap}");
        assert!(gap < GPU_PART_TOLERANCE, "{gap}");
    }

    /// A peer's expert request and a call through the trunk, both on the GPU and at
    /// once on two threads (the expert lane beside the work loop), answer what each
    /// answers alone: they take turns there (`computing_on`).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn experts_asked_while_the_trunk_on_the_gpu_computes_answer_as_alone() {
        let gpu = iamule_model::testing::gpu();
        let dir = tempfile::tempdir().unwrap();
        let held = tiny_trunk_on(&tiny_file(&dir), &gpu);
        let hidden = iamule_model::testing::rows(7, TINY_HIDDEN, 3)
            .unsqueeze(0)
            .unwrap()
            .to_device(&gpu)
            .unwrap();
        let trunk = || -> Vec<f32> {
            let stage = &held.trunk[0];
            iamule_model::computing_on(&gpu, || {
                let out = (stage.forward(&hidden, 0, &mut stage.new_cache(), &NoExperts)).unwrap();
                out.flatten_all().unwrap().to_vec1().unwrap()
            })
        };
        let experts = || {
            answer_experts(&held, asked_of_layer_1(3, 21))
                .unwrap()
                .remove(0)
                .1
                .data
        };
        let (trunk_alone, experts_alone) = (trunk(), experts());
        std::thread::scope(|s| {
            s.spawn(|| {
                for _ in 0..50 {
                    assert!(trunk() == trunk_alone, "the trunk's numbers changed");
                }
            });
            s.spawn(|| {
                for _ in 0..50 {
                    assert!(experts() == experts_alone, "the experts' numbers changed");
                }
            });
        });
    }

    /// Two nodes in this process, each with half the experts and its trunk on the GPU,
    /// ask each other for the experts they lack while the other computes on the GPU:
    /// the case rule 5.4 used to forbid. Both answer inside a minute, as on the CPU.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn two_nodes_on_one_gpu_each_with_half_the_experts_answer_each_other() {
        use iamule_model::testing::relative_gap;
        let gpu = iamule_model::testing::gpu();
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let half = TINY_EXPERTS / 2;
        let load = |experts: Range<u32>| {
            let spec = StageSpec {
                layers: 0..TINY_LAYERS as usize,
                embed: false,
                head: false,
                experts,
            };
            let stage = Stage::load(&mut GgufFile::open(&path).unwrap(), spec, &gpu).unwrap();
            Arc::new(Held::trunk(stage).of(TINY))
        };
        let (a, b) = (load(0..half), load(half..TINY_EXPERTS));

        /// The other node's expert lane, in this very process.
        struct Other(Arc<Held>);
        impl ExpertCompute for Other {
            fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
                let work = work
                    .into_iter()
                    .map(|(e, t)| Ok((e, rows_to_activations(&t.to_device(&Device::Cpu)?)?)))
                    .collect::<Result<Vec<_>>>()?;
                let out = answer_experts(
                    &self.0,
                    ExpertRequest {
                        model: TINY.into(),
                        layer,
                        work,
                    },
                )?;
                out.into_iter()
                    .map(|(_, a)| rows_to_tensor(a, &Device::Cpu))
                    .collect()
            }
        }

        /// As the work loop does (`Job::Stage`): the call takes its turn on the GPU, which
        /// it gives up while it waits for the other node's experts.
        fn ask(held: &Held, remote: &dyn ExpertCompute, seed: u64) -> Activations {
            let mut sessions = Sessions::default();
            let device = held
                .trunk
                .first()
                .map_or(Device::Cpu, |s| s.device().clone());
            iamule_model::computing_on(&device, || {
                run(
                    held,
                    TINY,
                    &mut sessions,
                    request_for(0..TINY_LAYERS, 1, 0, hidden(5, seed)),
                    remote,
                    None,
                )
                .result()
            })
            .unwrap()
        }

        let whole = in_memory(&path, 0..TINY_LAYERS as usize);
        let want = ask(&whole, &NoExperts, 21);
        let want = to_tensor(want, &Device::Cpu).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        for (held, other) in [(a.clone(), b.clone()), (b, a)] {
            let tx = tx.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                tx.send(ask(&held, &Other(other), 21)).unwrap();
            });
        }
        let got_a = rx
            .recv_timeout(Duration::from_secs(60))
            .expect("the first node answered in time");
        let got_b = rx
            .recv_timeout(Duration::from_secs(60))
            .expect("the second node answered in time");
        for got in [got_a, got_b] {
            let got = to_tensor(got, &Device::Cpu).unwrap();
            let gap = relative_gap(&want, &got);
            eprintln!("relative gap {gap}");
            assert!(gap < GPU_TOLERANCE, "{gap}");
        }
    }

    /// Layers 1..3 in memory between disk tramos 0..1 and 3..4.
    fn disk_trunk_disk(path: &Path, runs: Arc<DiskRuns>) -> Held {
        let held = and_disk(in_memory(path, 1..3), path, 0..1, runs.clone());
        and_disk(held, path, 3..4, runs)
    }

    /// A node with gaps on both sides of its trunk runs a disk tramo on each: one call
    /// through the three answers the bits of all of them in memory, and so does one
    /// through any run of them.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_call_through_disk_trunk_and_disk_gives_the_bits_of_memory() {
        timeout(Duration::from_secs(300), async {
            let dir = tempfile::tempdir().unwrap();
            let path = tiny_file_of(&dir, 4);
            let memory = Worker::spawn(in_memory(&path, 0..4));
            let runs = Arc::new(DiskRuns::default());
            let node = Worker::spawn(disk_trunk_disk(&path, runs.clone()));
            for (session, layers) in [(1, 0..4), (2, 0..3), (3, 1..4), (4, 0..2), (5, 3..4)] {
                let calls = prompt_and_steps(PeerId::random(), session);
                same_bits(&memory, &node, layers, &calls).await;
            }
            assert!(runs.micros() > 0, "the disk calls were timed");
        })
        .await
        .expect("in time");
    }

    /// A node with trunk 0..1 runs 2..4 on disk, detached from it; another holds 1..2.
    /// A chain through the first node twice, each visit its own (`visit` 0, then 1),
    /// answers the bits of all of them in memory. As one visit, the second would
    /// start the trunk's cache over.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_chain_through_a_node_twice_gives_the_bits_of_memory() {
        timeout(Duration::from_secs(300), async {
            let dir = tempfile::tempdir().unwrap();
            let path = tiny_file_of(&dir, 4);
            let memory = Worker::spawn(in_memory(&path, 0..4));
            let spawn_a = || {
                let held = and_disk(in_memory(&path, 0..1), &path, 2..4, Arc::default());
                Worker::spawn(held)
            };
            let b = Worker::spawn(in_memory(&path, 1..2));
            let client = PeerId::random();
            let bits = |a: &Activations| a.data.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            // A call through A (0..1), B (1..2) and A again (2..4, as `second`).
            let through = async |a: &Worker, second: u8, session, offset, n| {
                let mut h = call(0..4, session, offset, n).hidden;
                for (worker, layers, visit) in [(a, 0..1, 0), (&b, 1..2, 0), (a, 2..4, second)] {
                    let request = StageRequest {
                        visit,
                        ..request_for(layers, session, offset, h)
                    };
                    h = answer(worker, client, request).await?;
                }
                Ok::<_, String>(h)
            };
            let a = spawn_a();
            for (_, session, offset, n) in prompt_and_steps(client, 1) {
                let want = answer(&memory, client, call(0..4, session, offset, n)).await;
                let got = through(&a, 1, session, offset, n).await.unwrap();
                assert!(bits(&got) == bits(&want.unwrap()), "at {offset} differs");
            }
            // As one visit: the trunk's cache is lost.
            let a = spawn_a();
            let mut lost = None;
            for (_, session, offset, n) in prompt_and_steps(client, 2) {
                if let Err(e) = through(&a, 0, session, offset, n).await {
                    lost = Some(e);
                    break;
                }
            }
            assert!(lost.is_some_and(|e| e.starts_with(CACHE_LOST)));
        })
        .await
        .expect("in time");
    }

    /// A trunk inside a disk tramo (a node without a trunk that took RAM in the middle
    /// of its tramo): the layers of the trunk run there, those on either side of it on
    /// disk, and the answer is the bits of memory.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_trunk_inside_a_disk_tramo_gives_the_bits_of_memory() {
        timeout(Duration::from_secs(300), async {
            let dir = tempfile::tempdir().unwrap();
            let path = tiny_file_of(&dir, 4);
            let memory = Worker::spawn(in_memory(&path, 0..4));
            let held = and_disk(in_memory(&path, 1..3), &path, 0..4, Arc::default());
            let node = Worker::spawn(held);
            for (session, layers) in [(1, 0..4), (2, 0..2), (3, 2..4)] {
                let calls = prompt_and_steps(PeerId::random(), session);
                same_bits(&memory, &node, layers, &calls).await;
            }
        })
        .await
        .expect("in time");
    }

    /// A session keeps a cache for each disk tramo it goes through, apart, and the
    /// admission counts the three parts of a call. A disk tramo that changes drops
    /// only the sessions that went through it.
    #[test]
    fn each_disk_tramo_keeps_its_own_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file_of(&dir, 4);
        let held = disk_trunk_disk(&path, Arc::default());
        let per_layer = held.trunk[0].cache_bytes_per_position(0..1);
        let granule = kv::GRANULE as u64 * per_layer;
        let mut sessions = Sessions::default();
        let pc = PeerId::random();
        let mut ask = |layers: Range<u32>, session: u64, memory: Option<u64>| {
            let mut request = call(layers, session, 0, 3);
            request.asker = pc;
            run(&held, TINY, &mut sessions, request, &NoExperts, memory)
                .result()
                .map(drop)
                .map_err(|e| format!("{e:#}"))
        };
        // Through all four layers: a granule each, two of them on disk.
        let err = ask(0..4, 1, Some(3 * granule)).unwrap_err();
        assert!(is_no_room_memory(&err), "{err}");
        ask(0..4, 1, Some(4 * granule)).unwrap();
        ask(3..4, 2, None).unwrap();
        ask(0..2, 3, None).unwrap();
        let lens = |sessions: &Sessions, session: u64| {
            let disk = &sessions.map[&(pc, session, 0)].disk;
            let len = |i: usize| disk.get(i).and_then(Option::as_ref).map(KvCache::len);
            (len(0), len(1))
        };
        assert_eq!(lens(&sessions, 1), (Some(3), Some(3)));
        assert_eq!(lens(&sessions, 2).1, Some(3));
        assert!(lens(&sessions, 2).0.is_none_or(|len| len == 0));
        assert_eq!(lens(&sessions, 3).0, Some(3));
        assert!(lens(&sessions, 3).1.is_none_or(|len| len == 0));
        assert_eq!(sessions.map[&(pc, 1, 0)].bytes(), 4 * granule);
        // The tramo after the trunk goes: the sessions through it go, the one
        // through the tramo before keeps its cache.
        let forgotten = sessions.leave_disk(&[0..1, 3..4], &[0..1]);
        assert_eq!(forgotten, 2);
        assert_eq!(lens(&sessions, 3).0, Some(3));
    }

    /// A trunk that grew into the disk tramo (until the tramo leaves those layers out):
    /// a layer in both runs once, in the trunk, whatever layers a call goes through.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_layer_in_the_trunk_and_on_disk_runs_once() {
        for (_dir, path) in tiny_models() {
            let all = Worker::spawn(in_memory(&path, 0..2));
            for (ram, disk) in [(0..1, 0..2), (1..2, 0..2)] {
                let both = || {
                    and_disk(
                        in_memory(&path, ram.clone()),
                        &path,
                        disk.clone(),
                        Arc::default(),
                    )
                };
                let calls = prompt_and_steps(PeerId::random(), 1);
                same_bits(&all, &Worker::spawn(both()), 0..TINY_LAYERS, &calls).await;
                let trunk = Worker::spawn(in_memory(&path, ram.clone()));
                let layers = ram.start as u32..ram.end as u32;
                same_bits(&trunk, &Worker::spawn(both()), layers, &calls).await;
            }
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_call_through_the_disk_tramo_alone_works() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        // A node with nothing in memory.
        let memory = Worker::spawn(in_memory(&path, 0..2));
        let node = Worker::spawn(disk_only(&path, 0..2));
        let calls = prompt_and_steps(PeerId::random(), 1);
        same_bits(&memory, &node, 0..TINY_LAYERS, &calls).await;
        // Only the disk layers of a node with a trunk.
        let memory = Worker::spawn(in_memory(&path, 1..2));
        let held = and_disk(in_memory(&path, 0..1), &path, 1..2, Arc::default());
        let node = Worker::spawn(held);
        same_bits(&memory, &node, 1..2, &calls).await;
    }

    /// A coordinator relays the calls, but the identity of the asking PC travels
    /// with them: two PCs using one conversation id keep two sessions here.
    #[test]
    fn two_pcs_behind_a_coordinator_have_separate_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let held = in_memory(&path, 0..TINY_LAYERS as usize);
        let mut sessions = Sessions::default();
        let (a, b) = (PeerId::random(), PeerId::random());
        for (asker, seed) in [(a, 1), (b, 2)] {
            let mut request = request(7, 0, hidden(3, seed));
            request.asker = asker;
            run(&held, TINY, &mut sessions, request, &NoExperts, None)
                .result()
                .unwrap();
        }
        assert_eq!(sessions.status(None).conversations, 2);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn two_sessions_keep_their_own_disk_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let memory = Worker::spawn(in_memory(&path, 0..2));
        let held = and_disk(in_memory(&path, 0..1), &path, 1..2, Arc::default());
        let node = Worker::spawn(held);
        // Two PCs; their calls alternate.
        let (a, b) = (
            prompt_and_steps(PeerId::random(), 1),
            prompt_and_steps(PeerId::random(), 2),
        );
        let calls: Vec<_> = a.into_iter().zip(b).flat_map(|(a, b)| [a, b]).collect();
        same_bits(&memory, &node, 0..TINY_LAYERS, &calls).await;
        assert_eq!(node.caches().await.conversations, 2);
    }

    /// Layers neither in the trunk nor on disk are refused with `CACHE_LOST`, and so is
    /// a conversation that goes on through disk layers that hold nothing of it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_call_beyond_trunk_and_disk_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let peer = PeerId::random();
        let lost = |answer: StageResponse| {
            let err = answer.expect_err("refused");
            assert!(is_cache_lost(&err), "{err}");
        };
        let node = Worker::spawn(disk_only(&path, 1..2));
        lost(answer(&node, peer, call(0..2, 1, 0, 3)).await);
        lost(answer(&node, peer, call(0..1, 2, 0, 3)).await);
        assert_eq!(node.caches().await.conversations, 0);
        answer(&node, peer, call(1..2, 3, 0, 3)).await.unwrap();

        let held = and_disk(in_memory(&path, 0..1), &path, 1..2, Arc::default());
        let node = Worker::spawn(held);
        let mut other = call(0..2, 1, 0, 3);
        other.model = "other.gguf".into();
        lost(answer(&node, peer, other).await);
        assert_eq!(node.caches().await.conversations, 0);
        // Begun in the trunk alone, it cannot go on through the disk layers.
        answer(&node, peer, call(0..1, 2, 0, 3)).await.unwrap();
        lost(answer(&node, peer, call(0..2, 2, 3, 1)).await);
        answer(&node, peer, call(0..2, 2, 0, 4)).await.unwrap();
        answer(&node, peer, call(0..2, 2, 4, 1)).await.unwrap();
    }

    /// A turn is admitted by the cache of every layer it runs, those on disk too.
    #[test]
    fn admission_counts_the_disk_layers() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let held = and_disk(in_memory(&path, 0..1), &path, 1..2, Arc::default());
        let per_layer = held.trunk[0].cache_bytes_per_position(0..1);
        // A granule of positions for the trunk alone.
        let trunk_granule = kv::GRANULE as u64 * per_layer;
        let mut sessions = Sessions::default();
        let pc = PeerId::random();
        let mut ask = |layers: Range<u32>, session: u64, memory: Option<u64>| {
            let mut request = call(layers, session, 0, 3);
            request.asker = pc;
            run(&held, TINY, &mut sessions, request, &NoExperts, memory)
                .result()
                .map(drop)
                .map_err(|e| format!("{e:#}"))
        };
        ask(0..1, 1, Some(trunk_granule)).unwrap();
        let err = ask(0..2, 2, Some(trunk_granule)).unwrap_err();
        assert!(is_no_room_memory(&err), "{err}");
        // Through both, a session holds a granule in each.
        ask(0..2, 3, None).unwrap();
        assert_eq!(sessions.map[&(pc, 3, 0)].bytes(), 2 * trunk_granule);
        assert!(!sessions.map.contains_key(&(pc, 2, 0)));
    }

    /// A disk tramo that changes forgets the sessions that went through it; those of
    /// the trunk alone go on.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_new_disk_tramo_forgets_the_sessions_through_the_old_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let peer = PeerId::random();
        let both = || and_disk(in_memory(&path, 0..1), &path, 1..2, Arc::default());
        let node = Worker::spawn(both());
        answer(&node, peer, call(0..2, 1, 0, 3)).await.unwrap();
        answer(&node, peer, call(0..1, 2, 0, 3)).await.unwrap();
        node.swap(in_memory(&path, 0..1)).await;
        assert_eq!(node.caches().await.conversations, 1);
        let err = answer(&node, peer, call(0..1, 1, 3, 1)).await.unwrap_err();
        assert!(is_cache_lost(&err), "{err}");
        answer(&node, peer, call(0..1, 2, 3, 1)).await.unwrap();
        // The disk tramo back: the trunk's session still goes on in the trunk.
        node.swap(both()).await;
        answer(&node, peer, call(0..1, 2, 4, 1)).await.unwrap();
    }

    /// A change of disk alone leaves the trunk sessions alone: the one that ran
    /// only the trunk goes on at its offset once the new tramo is published.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_disk_only_swap_keeps_the_trunk_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let peer = PeerId::random();
        let node = Worker::spawn(in_memory(&path, 0..1));
        answer(&node, peer, call(0..1, 1, 0, 3)).await.unwrap();
        node.swap(and_disk(
            in_memory(&path, 0..1),
            &path,
            1..2,
            Arc::default(),
        ))
        .await;
        assert_eq!(current(&node.shared).disk_layers(), vec![1..2]);
        assert_eq!(node.caches().await.conversations, 1);
        answer(&node, peer, call(0..1, 1, 3, 1)).await.unwrap();
    }

    /// A disk-only swap drops the sessions that went through the old disk tramo,
    /// while the ones that only ran in RAM keep their offset.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_disk_only_swap_forgets_disk_sessions_and_keeps_ram_ones() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file_of(&dir, 4);
        let peer = PeerId::random();
        let node = Worker::spawn(and_disk(
            in_memory(&path, 0..1),
            &path,
            1..3,
            Arc::default(),
        ));
        answer(&node, peer, call(0..2, 1, 0, 3)).await.unwrap();
        answer(&node, peer, call(0..1, 2, 0, 3)).await.unwrap();
        node.swap(and_disk(
            in_memory(&path, 0..1),
            &path,
            1..2,
            Arc::default(),
        ))
        .await;
        assert_eq!(current(&node.shared).disk_layers(), vec![1..2]);
        assert_eq!(node.caches().await.conversations, 1);
        let err = answer(&node, peer, call(0..2, 1, 3, 1)).await.unwrap_err();
        assert!(is_cache_lost(&err), "{err}");
        answer(&node, peer, call(0..1, 2, 3, 1)).await.unwrap();
    }

    /// The best time of the last calls, per layer and position; and a measurement
    /// of memory never runs while a disk call does.
    #[test]
    fn disk_calls_are_timed_and_never_measured() {
        let runs = DiskRuns::default();
        assert_eq!(runs.micros(), 0, "not measured yet");
        // Per layer, whatever the rows of a decoding call.
        runs.record(Duration::from_micros(3000), 3, 1);
        runs.record(Duration::from_micros(3000), 2, 2);
        assert_eq!(runs.micros(), 1000);
        for _ in 0..RECENT_DISK_CALLS {
            runs.record(Duration::from_micros(4000), 2, 1);
        }
        assert_eq!(runs.micros(), 2000, "only the last calls count");

        assert_eq!(runs.idle(|| 7), Some(7));
        let _running = lock(&runs.running);
        assert_eq!(runs.idle(|| 7), None);
    }

    /// A prompt spreads the reading of a layer over its rows: it says nothing of a
    /// decoding step, and leaves the speed as it was (none before any step).
    #[tokio::test(flavor = "multi_thread")]
    async fn a_long_prompt_does_not_change_the_disk_speed() {
        let runs = DiskRuns::default();
        runs.record(Duration::from_micros(50_000), 2, 100);
        assert_eq!(runs.micros(), 0, "only prompts seen");
        runs.record(Duration::from_micros(2_000_000), 2, 1);
        runs.record(Duration::from_micros(10_000), 2, ROWWISE_MAX + 1);
        assert_eq!(runs.micros(), 1_000_000);
        runs.record(Duration::from_micros(1_600_000), 2, ROWWISE_MAX);
        assert_eq!(runs.micros(), 800_000, "a verify of the drafts counts");

        // Through a node: its prompt is not timed, its first step is.
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let runs = Arc::new(DiskRuns::default());
        let nothing = Held::helper(ExpertBank::default(), TINY_HIDDEN);
        let node = Worker::spawn(and_disk(nothing, &path, 0..2, runs.clone()));
        let (peer, prompt) = (PeerId::random(), ROWWISE_MAX as u32 + 1);
        answer(&node, peer, call(0..2, 1, 0, prompt as usize))
            .await
            .unwrap();
        assert_eq!(runs.micros(), 0);
        answer(&node, peer, call(0..2, 1, prompt, 1)).await.unwrap();
        assert!(runs.micros() > 0);
    }

    /// A work loop serving the whole tiny model, and the bytes of a granule of
    /// its cache.
    pub(crate) fn tiny_worker(dir: &tempfile::TempDir) -> (Worker, u64) {
        let all = 0..TINY_LAYERS as usize;
        let held = Held::trunk(stage(&tiny_file(dir), all, 0..TINY_EXPERTS, false));
        let granule = granules(&held, 1);
        (Worker::spawn(held), granule)
    }

    /// Lowering the cache memory drops caches at once, not at the next call.
    #[tokio::test(flavor = "multi_thread")]
    async fn less_cache_memory_trims_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let (worker, granule) = tiny_worker(&dir);
        let pc = PeerId::random();
        worker.ask(pc, 1, 0, 3).await.unwrap();
        worker.ask(pc, 2, 0, 3).await.unwrap();
        worker.set_cache_memory(4 * granule);
        assert_eq!(worker.caches().await.held, 2 * granule, "room for both");
        worker.set_cache_memory(granule);
        let status = worker.caches().await;
        assert_eq!(status.cache_memory, Some(granule));
        assert_eq!((status.held, status.conversations), (granule, 1));
        assert_eq!(published(&worker.peers), Some(granule));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn trim_follows_the_policy() {
        let dir = tempfile::tempdir().unwrap();
        let (worker, granule) = tiny_worker(&dir);
        let (a, b) = (PeerId::random(), PeerId::random());
        worker.ask(a, 1, 0, 3).await.unwrap(); // one granule
        worker.ask(a, 2, 0, 3).await.unwrap(); // one granule
        worker.ask(b, 1, 0, 300).await.unwrap(); // two granules
        // Half the memory: both PCs are above their share. The idlest cache goes
        // (A's first), then B's, which is still above its share; A's other one,
        // within its share now, stays, though it is idler than B's.
        worker.set_cache_memory(2 * granule);
        assert_eq!(worker.caches().await.held, granule);
        assert!(is_cache_lost(&worker.ask(a, 1, 3, 1).await.unwrap_err()));
        assert!(is_cache_lost(&worker.ask(b, 1, 300, 1).await.unwrap_err()));
        worker.ask(a, 2, 3, 1).await.unwrap();
    }

    /// Issue #193: a call without rows ends a turn: the session goes, and the status
    /// published to the table says so.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_turn_over_call_frees_the_session() {
        let dir = tempfile::tempdir().unwrap();
        let (worker, _) = tiny_worker(&dir);
        let peer = PeerId::random();
        let mut turn = request(1, 0, hidden(3, 1));
        turn.until = 300;
        worker.stage(peer, turn).await.unwrap();
        assert_eq!(worker.caches().await.conversations, 1);

        let over = request(1, 0, Activations::default());
        let answer = worker.stage(peer, over).await.unwrap();
        assert_eq!(answer.rows, 0);
        assert_eq!(worker.caches().await.conversations, 0);
    }

    /// A moment's dip (`Untrimmed`) lowers the cache memory no further than what
    /// the sessions take, the room kept for turns in progress included: no cache
    /// goes. A lasting one (`Bytes`) trims as before.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dip_in_memory_drops_no_cache_while_a_turn_keeps_room() {
        let dir = tempfile::tempdir().unwrap();
        let (worker, granule) = tiny_worker(&dir);
        let (a, b) = (PeerId::random(), PeerId::random());
        // A's turn reaches 300 positions: it holds one granule and keeps two.
        let mut turn = request(1, 0, hidden(3, 1));
        turn.until = 300;
        worker.stage(a, turn).await.unwrap();
        // B holds one granule and keeps no room.
        worker.ask(b, 1, 0, 3).await.unwrap();
        assert_eq!(worker.caches().await.held, 2 * granule);

        worker
            .jobs
            .send(Job::SetCacheMemory(CacheMemory::Untrimmed(granule)))
            .unwrap();
        let status = worker.caches().await;
        assert_eq!((status.held, status.conversations), (2 * granule, 2));
        assert_eq!(status.cache_memory, Some(3 * granule));
        assert_eq!(published(&worker.peers), Some(3 * granule));

        // It lasts: B's cache goes, A's turn keeps its room.
        worker.set_cache_memory(2 * granule);
        let status = worker.caches().await;
        assert_eq!((status.held, status.conversations), (granule, 1));
        assert!(is_cache_lost(&worker.ask(b, 1, 3, 1).await.unwrap_err()));
    }

    /// Memory numbers the test sets.
    #[derive(Default)]
    pub(crate) struct Dial {
        pub free: AtomicU64,
        pub own: AtomicU64,
        /// Free disk; 0 is more than any test fills.
        pub disk: AtomicU64,
        pub total: u64,
        /// Reserved and unused: free once released.
        pub reserved: AtomicU64,
        /// Readings fail, as on a system that does not report them.
        pub broken: AtomicBool,
    }

    impl Dial {
        /// More memory than any test fills.
        pub(crate) fn roomy() -> Arc<Self> {
            Arc::new(Self {
                free: AtomicU64::new(1 << 40),
                total: 1 << 40,
                ..Self::default()
            })
        }

        fn read(&self, value: &AtomicU64) -> Result<u64> {
            anyhow::ensure!(!self.broken.load(Ordering::Relaxed), "no readings here");
            Ok(value.load(Ordering::Relaxed))
        }
    }

    impl Meter for Dial {
        fn free_ram(&self) -> Result<u64> {
            self.read(&self.free)
        }
        fn own_ram(&self) -> Result<u64> {
            self.read(&self.own)
        }
        fn free_disk(&self, _: &Path) -> Result<u64> {
            Ok(match self.disk.load(Ordering::Relaxed) {
                0 => 1 << 40,
                free => free,
            })
        }
        fn total_ram(&self) -> Result<u64> {
            Ok(self.total)
        }
        fn release(&self) {
            let reserved = self.reserved.swap(0, Ordering::Relaxed);
            self.free.fetch_add(reserved, Ordering::Relaxed);
        }
    }

    /// The heartbeat holds the table while it writes the status file: the work
    /// loop does not wait for it, and tells the status at its next chance.
    #[test]
    fn publishing_the_caches_never_waits_for_the_status_file() {
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let sessions = Sessions::default();
        let (taken, held) = std::sync::mpsc::channel();
        let heartbeat = {
            let peers = peers.clone();
            std::thread::spawn(move || {
                let _table = lock(&peers);
                taken.send(()).unwrap();
                std::thread::sleep(Duration::from_secs(2));
            })
        };
        held.recv().unwrap();
        let started = Instant::now();
        let due = publish_caches(&sessions, Some(7), &peers);
        assert!(started.elapsed() < Duration::from_secs(1), "it waited");
        assert!(due <= Instant::now(), "it tries again at the next chance");
        heartbeat.join().unwrap();
        assert_eq!(published(&peers), None);
        publish_caches(&sessions, Some(7), &peers);
        assert_eq!(published(&peers), Some(7));
    }

    /// The cache memory the work loop that tells `peers` last published.
    pub(crate) fn published(peers: &Mutex<PeerTable>) -> Option<u64> {
        lock(peers).caches().and_then(|status| status.cache_memory)
    }

    /// Waits until the work loop that tells `peers` publishes `want` as its cache
    /// memory.
    pub(crate) async fn publishes(peers: &Mutex<PeerTable>, want: u64) {
        timeout(Duration::from_secs(20), async {
            while published(peers) != Some(want) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{:?} published, {want} wanted", published(peers)));
    }

    /// A node of fixed layers follows the free memory: its cache memory is what is
    /// free plus what its caches take, less the margin, and when another program
    /// takes the memory its caches go.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_fixed_node_trims_when_memory_drops() {
        let dir = tempfile::tempdir().unwrap();
        let (worker, granule) = tiny_worker(&dir);
        let (a, b) = (PeerId::random(), PeerId::random());
        worker.ask(a, 1, 0, 3).await.unwrap(); // one granule
        worker.ask(b, 1, 0, 300).await.unwrap(); // two granules
        // A margin of one granule.
        let meter = Arc::new(Dial {
            free: AtomicU64::new(100 * granule),
            total: 10 * granule,
            ..Dial::default()
        });
        tokio::spawn(watch_memory(
            meter.clone(),
            worker.jobs.clone(),
            Duration::from_millis(20),
        ));
        publishes(&worker.peers, 100 * granule + 3 * granule - granule).await;
        worker.ask(a, 1, 3, 1).await.unwrap();
        worker.ask(b, 1, 300, 1).await.unwrap();

        // Another program takes what was free: the caches go, and the cache memory
        // falls to nothing.
        meter.free.store(0, Ordering::Relaxed);
        publishes(&worker.peers, 0).await;
        assert_eq!(worker.caches().await.conversations, 0, "the caches go");
        assert!(is_cache_lost(&worker.ask(a, 1, 4, 1).await.unwrap_err()));
        assert!(is_cache_lost(&worker.ask(b, 1, 301, 1).await.unwrap_err()));
    }

    // ---- Choosing helpers and checking what they answer ----

    /// `table` hears that `peer` holds `holdings`, from no address.
    pub(crate) fn hear(table: &mut PeerTable, peer: PeerId, holdings: Option<Holdings>) {
        table.apply(&NetEvent::PeerInfo {
            peer,
            holdings,
            addrs: Vec::new(),
        });
    }

    pub(crate) fn announce(table: &mut PeerTable, peer: PeerId, model: &str, tramos: Vec<Tramo>) {
        hear(
            table,
            peer,
            Some(Holdings {
                model: model.into(),
                tramos,
                taking: Vec::new(),
                layer_micros: 0,
                ..Default::default()
            }),
        );
    }

    pub(crate) fn tramo(layers: Range<u32>, trunk: bool, experts: Range<u32>) -> Tramo {
        Tramo {
            layers,
            trunk,
            experts,
        }
    }

    pub(crate) fn rtt(table: &mut PeerTable, peer: PeerId, ms: u64) {
        table.apply(&NetEvent::Rtt {
            peer,
            rtt: Duration::from_millis(ms),
        });
    }

    #[test]
    fn helpers_are_chosen_by_rtt_among_peers_that_hold_the_expert() {
        let m = "m.gguf";
        let [far, near, other, unmeasured, empty] = [(); 5].map(|_| PeerId::random());
        let mut table = PeerTable::new();
        announce(&mut table, far, m, vec![tramo(0..48, false, 0..128)]);
        rtt(&mut table, far, 30);
        // A trunk computes its own experts for others too.
        announce(&mut table, near, m, vec![tramo(0..24, true, 64..96)]);
        rtt(&mut table, near, 5);
        announce(
            &mut table,
            other,
            "other.gguf",
            vec![tramo(0..48, false, 0..128)],
        );
        rtt(&mut table, other, 1);
        announce(
            &mut table,
            unmeasured,
            m,
            vec![tramo(0..48, false, 96..100)],
        );
        announce(&mut table, empty, m, vec![]);
        rtt(&mut table, empty, 1);

        let cooling = Cooling::default();
        let choose = |table: &PeerTable, layer, experts: &[u32]| {
            choose_helpers(table, &cooling, &Scope::Everyone, m, layer, experts)
        };
        assert_eq!(choose(&table, 3, &[70, 10, 97]), Ok(vec![near, far, far]));
        // `near` holds its experts for layers 0..24 only.
        assert_eq!(choose(&table, 30, &[70]), Ok(vec![far]));
        let err = choose(&table, 3, &[10, 128]).unwrap_err();
        assert!(is_cache_lost(&err), "{err}");
        assert!(err.contains("128"), "{err}");

        // A cooled helper is asked only for what no other peer holds.
        cooling.cool(near);
        assert_eq!(choose(&table, 3, &[70, 10]), Ok(vec![far, far]));
        cooling.cool(far);
        assert_eq!(choose(&table, 3, &[70, 97]), Ok(vec![near, unmeasured]));

        // Once `far` is gone, a peer with no round trip measured yet will do,
        // and what only `far` held is lost.
        table.apply(&NetEvent::PeerDisconnected(far));
        assert_eq!(choose(&table, 3, &[97]), Ok(vec![unmeasured]));
        assert!(is_cache_lost(&choose(&table, 3, &[10]).unwrap_err()));
    }

    fn matrix(rows: u32, cols: u32) -> Activations {
        Activations {
            rows,
            cols,
            data: vec![0.5; (rows * cols) as usize],
            compute_micros: 0,
        }
    }

    #[test]
    fn answers_must_be_the_experts_asked_for() {
        let asked = [(5, 2), (1, 3)];
        let good = check_answer(&asked, vec![(5, matrix(2, 4)), (1, matrix(3, 4))], 4).unwrap();
        assert_eq!(good, vec![matrix(2, 4), matrix(3, 4)]);
        let refused = |answer: Vec<(u32, Activations)>| check_answer(&asked, answer, 4).is_err();
        // Other order, one missing, one too many.
        assert!(refused(vec![(1, matrix(3, 4)), (5, matrix(2, 4))]));
        assert!(refused(vec![(5, matrix(2, 4))]));
        assert!(refused(vec![
            (5, matrix(2, 4)),
            (1, matrix(3, 4)),
            (7, matrix(1, 4))
        ]));
        // Wrong shapes, or fewer values than the shape says.
        assert!(refused(vec![(5, matrix(1, 4)), (1, matrix(3, 4))]));
        assert!(refused(vec![(5, matrix(2, 5)), (1, matrix(3, 4))]));
        let mut short = matrix(3, 4);
        short.data.pop();
        assert!(refused(vec![(5, matrix(2, 4)), (1, short)]));
        // Values no expert computes.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut odd = matrix(3, 4);
            odd.data[7] = bad;
            assert!(refused(vec![(5, matrix(2, 4)), (1, odd)]));
        }
    }

    #[test]
    fn hidden_states_with_no_rows_or_odd_values_are_refused() {
        let device = Device::Cpu;
        assert!(to_tensor(matrix(2, 4), &device).is_ok());
        assert!(rows_to_tensor(matrix(2, 4), &device).is_ok());
        let mut odd = vec![matrix(0, 4)];
        for bad in [f32::NAN, f32::INFINITY] {
            let mut m = matrix(2, 4);
            m.data[3] = bad;
            odd.push(m);
        }
        let mut short = matrix(2, 4);
        short.data.pop();
        odd.push(short);
        for a in odd {
            assert!(to_tensor(a.clone(), &device).is_err(), "{a:?}");
            assert!(rows_to_tensor(a.clone(), &device).is_err(), "{a:?}");
        }
    }

    // ---- The tiny MoE model: a node's work, in process ----

    pub(crate) const TINY: &str = "tiny.gguf";

    pub(crate) fn tiny_file(dir: &tempfile::TempDir) -> PathBuf {
        tiny_file_of(dir, TINY_LAYERS)
    }

    /// The tiny model with `layers` layers, written in `dir` as [`TINY`].
    pub(crate) fn tiny_file_of(dir: &tempfile::TempDir, layers: u32) -> PathBuf {
        let path = dir.path().join(TINY);
        std::fs::write(&path, tiny_moe_gguf_of(layers)).unwrap();
        path
    }

    pub(crate) fn stage(
        path: &Path,
        layers: Range<usize>,
        experts: Range<u32>,
        ends: bool,
    ) -> Stage {
        let spec = StageSpec {
            layers,
            embed: ends,
            head: ends,
            experts,
        };
        Stage::load(&mut GgufFile::open(path).unwrap(), spec, &Device::Cpu).unwrap()
    }

    pub(crate) fn bank(path: &Path, layers: Range<u32>, experts: Range<u32>) -> ExpertBank {
        let pieces = layers.flat_map(|l| experts.clone().map(move |e| (l, e)));
        ExpertBank::load(&mut GgufFile::open(path).unwrap(), pieces, &Device::Cpu).unwrap()
    }

    /// `n` rows of the tiny model's width.
    pub(crate) fn hidden(n: usize, seed: u64) -> Activations {
        rows_to_activations(&rows(n, TINY_HIDDEN, seed)).unwrap()
    }

    pub(crate) fn request(session: u64, offset: u32, hidden: Activations) -> StageRequest {
        request_for(0..TINY_LAYERS, session, offset, hidden)
    }

    /// A request of the tiny model that expects the node to run `layers`.
    pub(crate) fn request_for(
        layers: Range<u32>,
        session: u64,
        offset: u32,
        hidden: Activations,
    ) -> StageRequest {
        StageRequest {
            asker: PeerId::random(),
            model: TINY.into(),
            layers,
            session,
            visit: 0,
            offset,
            until: 0,
            hidden,
            positions: StagePositions::Run(offset),
            scope: Scope::Everyone,
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Trouble {
        /// Fails the way `RemoteExperts` does when a helper goes away
        /// (wrapped in some context on the way up).
        HelperLost,
        /// Fails for any other reason.
        Broken,
        Panic,
    }

    /// Experts computed in this process, with trouble on demand: the next
    /// call for one chosen layer goes wrong.
    struct Scripted {
        bank: ExpertBank,
        trouble: Mutex<Option<(u32, Trouble)>>,
        calls: AtomicU64,
    }

    impl Scripted {
        fn new(bank: ExpertBank) -> Self {
            Self {
                bank,
                trouble: Mutex::new(None),
                calls: AtomicU64::new(0),
            }
        }

        fn trouble_at(&self, layer: u32, trouble: Trouble) {
            *lock(&self.trouble) = Some((layer, trouble));
        }
    }

    impl ExpertCompute for Scripted {
        fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let trouble = {
                let mut planned = lock(&self.trouble);
                match *planned {
                    Some((at, _)) if at == layer => planned.take().map(|(_, t)| t),
                    _ => None,
                }
            };
            match trouble {
                Some(Trouble::HelperLost) => Err(anyhow!("{CACHE_LOST}: the helper went away")
                    .context(format!("asking for the experts of layer {layer}"))),
                Some(Trouble::Broken) => anyhow::bail!("layer {layer}: something broke"),
                Some(Trouble::Panic) => panic!("layer {layer}: the experts panicked"),
                None => self.bank.compute(layer, work),
            }
        }
    }

    /// A trunk with experts 0..2 of the tiny model, and the others in `Scripted`.
    fn split_tiny(path: &Path) -> (Held, Scripted) {
        let layers = TINY_LAYERS as usize;
        let trunk = Held::trunk(stage(path, 0..layers, 0..2, false));
        let others = Scripted::new(bank(path, 0..TINY_LAYERS, 2..TINY_EXPERTS));
        (trunk, others)
    }

    #[test]
    fn a_failed_forward_forgets_the_session() {
        let dir = tempfile::tempdir().unwrap();
        let (trunk, remote) = split_tiny(&tiny_file(&dir));
        let mut sessions = Sessions::default();
        let peer = PeerId::random();
        let mut call = |session, offset: u32, n, seed| {
            let mut request = request(session, offset, hidden(n, seed));
            request.asker = peer;
            run(&trunk, TINY, &mut sessions, request, &remote, None).result()
        };
        call(1, 0, 3, 1).unwrap();
        call(7, 0, 3, 2).unwrap();
        call(1, 3, 1, 3).unwrap();
        assert!(remote.calls.load(Ordering::Relaxed) > 0);

        // A helper goes away at the last layer, after the first one took
        // position 4: the call fails as a lost cache...
        remote.trouble_at(TINY_LAYERS - 1, Trouble::HelperLost);
        let err = outward(&call(1, 4, 1, 4).unwrap_err());
        assert!(is_cache_lost(&err), "{err}");
        // ...and so does any try to go on, though the helper is back.
        let err = outward(&call(1, 4, 1, 4).unwrap_err());
        assert!(is_cache_lost(&err), "{err}");
        // The other session is untouched; the lost one starts over.
        call(7, 3, 1, 5).unwrap();
        call(1, 0, 5, 6).unwrap();

        // Any other failure also forgets the session, and says what it was.
        remote.trouble_at(0, Trouble::Broken);
        let err = call(7, 4, 1, 7).unwrap_err();
        let why = format!("{err:#}");
        assert!(
            !is_cache_lost(&outward(&err)) && why.contains("something broke"),
            "{why}"
        );
        assert!(is_cache_lost(&outward(&call(7, 4, 1, 7).unwrap_err())));
        call(1, 5, 1, 8).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_panicking_request_answers_an_error_and_the_node_keeps_serving() {
        let dir = tempfile::tempdir().unwrap();
        let (trunk, remote) = split_tiny(&tiny_file(&dir));
        let remote = Arc::new(remote);
        let worker = Worker::with_remote(trunk, remote.clone());
        let drain: Arc<Drain> = Arc::default();
        let rtt = Arc::new(AtomicU64::new(0));
        let experts = ExpertLane::new(worker.shared.clone(), rtt, drain.clone());
        let peer = PeerId::random();
        let stage = |session, offset, n, seed| {
            worker.stage(peer, request(session, offset, hidden(n, seed)))
        };
        stage(1, 0, 3, 1).await.unwrap();
        stage(2, 0, 3, 2).await.unwrap();

        remote.trouble_at(0, Trouble::Panic);
        let err = stage(1, 3, 1, 3).await.unwrap_err();
        assert!(err.contains("panicked"), "{err}");
        // The node goes on: the other conversation where it was, the one
        // that panicked from the start, and everything else.
        stage(2, 3, 1, 4).await.unwrap();
        worker.jobs.send(Job::Expire).unwrap();
        assert!(is_cache_lost(&stage(1, 3, 1, 5).await.unwrap_err()));
        stage(1, 0, 3, 6).await.unwrap();
        let (reply, answer) = oneshot::channel();
        let request = ExpertRequest {
            model: TINY.into(),
            layer: 0,
            work: vec![(1, hidden(2, 7))],
        };
        experts.answer(peer, request, reply);
        assert_eq!(answer.await.unwrap().unwrap().len(), 1);
    }

    #[test]
    fn a_node_answers_only_for_its_model_and_its_experts() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let helper =
            Held::helper(bank(&path, 0..TINY_LAYERS, 4..TINY_EXPERTS), TINY_HIDDEN).of(TINY);
        let ask = |held: &Held, model: &str, layer, work| {
            let request = ExpertRequest {
                model: String::from(model),
                layer,
                work,
            };
            answer_experts(held, request).map_err(|e| format!("{e:#}"))
        };
        let work = vec![(6, hidden(2, 1)), (4, hidden(1, 2))];
        let got = ask(&helper, TINY, 1, work.clone()).unwrap();
        // Each output comes with its expert, in the order asked, with the
        // bits the experts give here.
        let tensors = work
            .iter()
            .map(|(e, a)| (*e, rows_to_tensor(a.clone(), &Device::Cpu).unwrap()))
            .collect();
        let want = helper.extra.compute(1, tensors).unwrap();
        assert_eq!(got.len(), 2);
        for ((expert, out), (want_expert, want)) in got.iter().zip([6, 4].iter().zip(&want)) {
            assert_eq!(expert, want_expert);
            assert_eq!(
                (out.rows as usize, out.cols as usize),
                want.dims2().unwrap()
            );
            assert_eq!(out.data, flat(want));
        }

        let err = ask(&helper, "other.gguf", 1, work.clone()).unwrap_err();
        assert!(err.contains("other.gguf"), "{err}");
        let err = ask(&helper, TINY, 1, vec![(6, hidden(1, 3)), (2, hidden(1, 4))]).unwrap_err();
        assert!(err.contains("[2]"), "{err}");
        assert!(ask(&helper, TINY, TINY_LAYERS, work.clone()).is_err());
        let narrow = rows_to_activations(&rows(1, 16, 5)).unwrap();
        assert!(ask(&helper, TINY, 1, vec![(6, narrow)]).is_err());

        // A trunk answers for the experts it holds.
        let trunk = split_tiny(&path).0.of(TINY);
        assert_eq!(
            ask(&trunk, TINY, 0, vec![(1, hidden(1, 6))]).unwrap().len(),
            1
        );
        assert!(ask(&trunk, TINY, 0, vec![(3, hidden(1, 6))]).is_err());
    }

    // ---- Over the network, on loopback ----

    /// A node serving `held` as part of `model`, announcing `tramo`.
    struct Running {
        peer: PeerId,
        addr: Multiaddr,
        model: String,
        layers: Range<u32>,
        peers: Arc<Mutex<PeerTable>>,
        task: tokio::task::JoinHandle<()>,
        _node: NodeHandle,
    }

    impl Running {
        async fn start(held: Held, model: &str, tramo: Tramo, bootstrap: Vec<Multiaddr>) -> Self {
            let tramo_layers = tramo.layers.clone();
            let mut config = loopback(bootstrap);
            config.holdings = Some(Holdings {
                model: model.into(),
                tramos: vec![tramo],
                taking: Vec::new(),
                layer_micros: 0,
                ..Default::default()
            });
            let (node, mut events) = iamule_net::spawn(config).unwrap();
            let addr = listening_addr(&mut events).await.unwrap();
            let peers = Arc::new(Mutex::new(PeerTable::new()));
            let task = tokio::spawn(serve(
                held,
                node.clone(),
                model.into(),
                events,
                Arc::new(AtomicU64::new(0)),
                peers.clone(),
                Dial::roomy(),
            ));
            Self {
                peer: node.peer_id(),
                addr: addr.with(Protocol::P2p(node.peer_id())),
                model: model.into(),
                layers: tramo_layers,
                peers,
                task,
                _node: node,
            }
        }

        /// Waits until `peer` has told this node what it holds.
        async fn knows(&self, peer: PeerId) {
            timeout(Duration::from_secs(20), async {
                while !lock(&self.peers)
                    .peers()
                    .any(|(p, e)| *p == peer && e.holds_something())
                {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .expect("the peer's holdings arrive");
        }

        /// The node goes away: its process stops, connections and all.
        fn stop(self) {
            self.task.abort();
        }
    }

    /// A client of the chain made of `trunk` alone, with the ends of the model.
    async fn client(ends: Stage, trunk: &Running, session: u64) -> RemoteTarget {
        let (node, mut events) = iamule_net::spawn(loopback(vec![trunk.addr.clone()])).unwrap();
        wait_connected(&mut events, &[trunk.peer]).await.unwrap();
        tokio::spawn(async move { while events.recv().await.is_some() {} });
        RemoteTarget {
            ends: Arc::new(ends),
            stages: node.into(),
            model: trunk.model.clone(),
            chain: vec![Hop {
                detached: false,
                peer: trunk.peer,
                layers: trunk.layers.clone(),
            }],
            asker: PeerId::random(),
            conversation: None,
            session,
            timing: Default::default(),
            finder: None,
            turn: Default::default(),
            mtp: None,
            audit: None,
            audited: false,
            seen: Vec::new(),
            whole: Default::default(),
            media: Default::default(),
        }
    }

    /// A peer that answers expert requests with `answer`, once `ready` lets it.
    async fn fake_helper(
        answer: fn(ExpertRequest) -> ExpertResponse,
        ready: Arc<tokio::sync::Barrier>,
    ) -> (PeerId, Multiaddr) {
        let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
        let peer = node.peer_id();
        let addr = listening_addr(&mut events).await.unwrap();
        tokio::spawn(async move {
            let _node = node;
            while let Some(event) = events.recv().await {
                if let NetEvent::ExpertRequest { request, reply, .. } = event {
                    let ready = ready.clone();
                    tokio::spawn(async move {
                        ready.wait().await;
                        let _ = reply.send(answer(request));
                    });
                }
            }
        });
        (peer, addr.with(Protocol::P2p(peer)))
    }

    /// `RemoteExperts` of a trunk connected to `helpers`, each announcing its tramo.
    async fn remote_over(helpers: &[(PeerId, Multiaddr, Tramo)]) -> RemoteExperts {
        let bootstrap = helpers.iter().map(|h| h.1.clone()).collect();
        let (node, mut events) = iamule_net::spawn(loopback(bootstrap)).unwrap();
        let ids: Vec<PeerId> = helpers.iter().map(|h| h.0).collect();
        wait_connected(&mut events, &ids).await.unwrap();
        tokio::spawn(async move { while events.recv().await.is_some() {} });
        let mut table = PeerTable::new();
        for (peer, _, tramo) in helpers {
            announce(&mut table, *peer, TINY, vec![tramo.clone()]);
        }
        RemoteExperts {
            node,
            peers: Arc::new(Mutex::new(table)),
            rt: tokio::runtime::Handle::current(),
            model: TINY.into(),
            cooling: Cooling::default(),
        }
    }

    fn echo(request: ExpertRequest) -> ExpertResponse {
        Ok(request.work)
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn requests_to_different_helpers_go_out_together() {
        // Each helper answers only once both have been asked: asking one
        // after the other would wait for the first answer until it times out.
        let both = Arc::new(tokio::sync::Barrier::new(2));
        let (a, a_addr) = fake_helper(echo, both.clone()).await;
        let (b, b_addr) = fake_helper(echo, both).await;
        let remote = remote_over(&[
            (a, a_addr, tramo(0..2, false, 0..1)),
            (b, b_addr, tramo(0..2, false, 1..3)),
        ])
        .await;
        let work = vec![(0, rows(2, 8, 1)), (1, rows(3, 8, 2)), (2, rows(1, 8, 3))];
        let want: Vec<Vec<f32>> = work.iter().map(|(_, t)| flat(t)).collect();
        let out = timeout(
            Duration::from_secs(15),
            tokio::task::spawn_blocking(move || remote.compute(1, work)),
        )
        .await
        .expect("both helpers asked at once")
        .unwrap()
        .unwrap();
        // Each output where its expert was in the request.
        assert_eq!(out.iter().map(flat).collect::<Vec<_>>(), want);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_closed_call_asks_no_helper_outside_the_list() {
        let alone = Arc::new(tokio::sync::Barrier::new(1));
        let (a, a_addr) = fake_helper(echo, alone.clone()).await;
        let (b, b_addr) = fake_helper(echo, alone).await;
        let remote = remote_over(&[
            (a, a_addr, tramo(0..2, false, 0..1)),
            (b, b_addr, tramo(0..2, false, 1..3)),
        ])
        .await;
        let of_call = remote_experts(remote.node.clone(), remote.peers.clone());
        let work = || vec![(0, rows(1, 8, 1)), (1, rows(1, 8, 2))];
        let closed = of_call(TINY.into(), &Scope::only([a]));
        let err = tokio::task::spawn_blocking(move || closed.compute(1, work()))
            .await
            .unwrap()
            .unwrap_err();
        assert!(err.to_string().contains("no peer holds expert 1"), "{err}");
        let open = of_call(TINY.into(), &Scope::Everyone);
        tokio::task::spawn_blocking(move || open.compute(1, work()))
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn two_calls_at_once_keep_their_own_scope() {
        fn doubled(mut request: ExpertRequest) -> ExpertResponse {
            for (_, rows) in &mut request.work {
                rows.data.iter_mut().for_each(|x| *x *= 2.0);
            }
            Ok(request.work)
        }
        // Each answers only once both have been asked.
        let both = Arc::new(tokio::sync::Barrier::new(2));
        let (a, a_addr) = fake_helper(echo, both.clone()).await;
        let (b, b_addr) = fake_helper(doubled, both).await;
        let remote = remote_over(&[
            (a, a_addr, tramo(0..2, false, 0..1)),
            (b, b_addr, tramo(0..2, false, 0..1)),
        ])
        .await;
        let of_call = remote_experts(remote.node.clone(), remote.peers.clone());
        let sent = rows(1, 8, 1);
        let only = |peer: PeerId| {
            let remote = of_call(TINY.into(), &Scope::only([peer]));
            let sent = sent.clone();
            tokio::task::spawn_blocking(move || remote.compute(1, vec![(0, sent)]))
        };
        let (first, second) = timeout(Duration::from_secs(15), async {
            tokio::join!(only(a), only(b))
        })
        .await
        .expect("each call asked its own helper");
        let want = flat(&sent);
        let twice: Vec<f32> = want.iter().map(|x| x * 2.0).collect();
        assert_eq!(flat(&first.unwrap().unwrap()[0]), want);
        assert_eq!(flat(&second.unwrap().unwrap()[0]), twice);
    }

    /// A call parked until the planner made room is run with its own scope.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_relieved_call_keeps_its_scope() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let held = Held::trunk(stage(&path, 0..1, 0..TINY_EXPERTS, false));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let record = seen.clone();
        let none: Arc<dyn ExpertCompute + Send + Sync> = Arc::new(NoExperts);
        let remote_for: RemoteFor = Box::new(move |_, scope: &Scope| {
            lock(&record).push(scope.clone());
            none.clone()
        });
        let worker = Worker::with_remote_for(held, remote_for);
        let (planner, mut asked) = mpsc::unbounded_channel();
        worker.jobs.send(Job::Relief(planner)).unwrap();
        worker.jobs.send(Job::PretendShort(pretended())).unwrap();
        let scope = Scope::only([PeerId::random()]);
        let mut request = request_for(0..1, 1, 0, hidden(2, 1));
        request.until = 64;
        request.scope = scope.clone();
        let (reply, answer) = oneshot::channel();
        worker
            .jobs
            .send(Job::Stage {
                request: Box::new(request),
                reply,
                own: false,
            })
            .unwrap();
        let need = asked.recv().await.unwrap();
        worker.jobs.send(Job::Relieved(need.ask, true)).unwrap();
        answer.await.unwrap().unwrap();
        assert_eq!(*lock(&seen), [scope.clone(), scope]);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_helper_answering_other_experts_counts_as_lost() {
        fn reversed(request: ExpertRequest) -> ExpertResponse {
            Ok(request.work.into_iter().rev().collect())
        }
        let alone = Arc::new(tokio::sync::Barrier::new(1));
        let (a, a_addr) = fake_helper(reversed, alone).await;
        let remote = remote_over(&[(a, a_addr, tramo(0..2, false, 0..8))]).await;
        let cooling = remote.cooling.clone();
        let work = vec![(0, rows(1, 8, 1)), (1, rows(1, 8, 2))];
        let err = tokio::task::spawn_blocking(move || remote.compute(0, work))
            .await
            .unwrap()
            .unwrap_err();
        assert!(is_cache_lost(&format!("{err:#}")), "{err:#}");
        assert!(
            cooling.contains(&a),
            "a helper that lies is asked last for a while"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_slow_helper_still_answers_but_goes_last() {
        fn slow(request: ExpertRequest) -> ExpertResponse {
            std::thread::sleep(SLOW_HELPER * 2);
            Ok(request.work)
        }
        let alone = Arc::new(tokio::sync::Barrier::new(1));
        let (a, a_addr) = fake_helper(slow, alone).await;
        let remote = remote_over(&[(a, a_addr, tramo(0..2, false, 0..8))]).await;
        let cooling = remote.cooling.clone();
        let work = vec![(0, rows(1, 8, 1))];
        let out = tokio::task::spawn_blocking(move || remote.compute(0, work))
            .await
            .unwrap();
        assert!(out.is_ok(), "its answer is still used");
        assert!(cooling.contains(&a));
    }

    /// The MTP layer of the tiny MLA model (its block `TINY_LAYERS`), read
    /// from a piece as a client's store keeps it.
    fn tiny_mtp() -> iamule_model::Mtp {
        use iamule_model::{Mtp, MtpSource, SafetensorsHeader};
        let file = iamule_model::testing::tiny_mtp_safetensors(TINY_LAYERS);
        let (header, _) = SafetensorsHeader::parse(&file).unwrap();
        let piece: Vec<u8> = header
            .tensors
            .iter()
            .flat_map(|t| &file[t.offset as usize..(t.offset + t.len) as usize])
            .copied()
            .collect();
        let gguf = tiny_mla_gguf();
        let metadata =
            candle_core::quantized::gguf_file::Content::read(&mut std::io::Cursor::new(&gguf))
                .unwrap()
                .metadata;
        let config = ModelConfig::from_metadata(&metadata).unwrap();
        let mut source = MtpSource::new(&piece, &header.tensors, TINY_LAYERS, &metadata).unwrap();
        Mtp::load(&mut source, &config, &Device::Cpu).unwrap()
    }

    /// The tiny MLA model's file in `dir`, a node serving all of it (every
    /// expert), and the whole model loaded here.
    async fn tiny_glm(dir: &tempfile::TempDir) -> (PathBuf, Running, Stage) {
        let path = dir.path().join(TINY);
        std::fs::write(&path, tiny_mla_gguf()).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        let (layers, experts) = (config.num_layers, 0..config.expert_count as u32);
        let whole = stage(&path, 0..layers, experts.clone(), true);
        let trunk = Running::start(
            Held::trunk(stage(&path, 0..layers, experts.clone(), false)),
            TINY,
            tramo(0..layers as u32, true, experts),
            vec![],
        )
        .await;
        (path, trunk, whole)
    }

    /// A new MTP draft of the tiny MLA model at `path`.
    fn tiny_mtp_draft(path: &Path) -> Arc<Mutex<iamule_model::MtpDraft>> {
        Arc::new(Mutex::new(iamule_model::MtpDraft::new(
            Arc::new(tiny_mtp()),
            Arc::new(stage(path, 0..0, 0..0, true)),
        )))
    }

    /// A conversation of a client of `trunk` drafting with `draft`, which the
    /// chain's states reach through `RemoteTarget::mtp`.
    async fn glm_chat(
        path: &Path,
        trunk: &Running,
        session: u64,
        draft: &Arc<Mutex<iamule_model::MtpDraft>>,
    ) -> Conversation<RemoteTarget, crate::conversation::Hidden<iamule_model::MtpDraft>> {
        let mut target = client(stage(path, 0..0, 0..0, true), trunk, session).await;
        target.mtp = Some(draft.clone());
        Conversation::new(target, crate::conversation::Hidden(draft.clone()))
    }

    /// GLM's client from end to end: a node serves the tiny MLA model and
    /// the client drafts with its MTP layer, which every chunk of the chain's
    /// states reaches through `RemoteTarget::mtp`. The answers are plain
    /// generation's, turn after turn. Calls stay within 16 rows, so the bits
    /// do not depend on the batches.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_glm_client_drafts_with_the_mtp_through_the_chain() {
        let dir = tempfile::tempdir().unwrap();
        let (path, trunk, mut whole) = tiny_glm(&dir).await;
        let mut c = glm_chat(&path, &trunk, 1, &tiny_mtp_draft(&path)).await;

        let prompt1 = [3u32, 14, 15, 9];
        let want1 = generate(&mut whole, &prompt1, 8, &[]).await.unwrap().0;
        let first = c
            .turn(&prompt1, 1, 8, iamule_model::Pace::Fixed(2), 0, &[], |_| {})
            .await
            .unwrap();
        assert_eq!(first.tokens, want1);
        assert!(first.stats.drafted > 0, "{:?}", first.stats);

        let prompt2: Vec<u32> = prompt1
            .iter()
            .chain(&want1)
            .chain(&[7, 8])
            .copied()
            .collect();
        let want2 = generate(&mut whole, &prompt2, 2, &[]).await.unwrap().0;
        let second = c
            .turn(
                &prompt2,
                prompt2.len() - 2,
                2,
                iamule_model::Pace::Fixed(2),
                0,
                &[],
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(second.tokens, want2);
        assert!(second.reused > prompt1.len(), "{}", second.reused);
    }

    /// A GLM prompt longer than a chunk reaches the MTP chunk by chunk, each
    /// with the tokens after its positions (the first of the next chunk
    /// included): the MTP holds what a draft fed the chain's states by hand
    /// holds, and the answer is plain generation's through the same chain.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_glm_prompt_longer_than_a_chunk_reaches_the_mtp_whole() {
        use iamule_model::{CHUNK, HiddenDraft};

        let dir = tempfile::tempdir().unwrap();
        let (path, trunk, whole) = tiny_glm(&dir).await;
        let prompt: Vec<u32> = (0..2 * CHUNK as u32 + 5)
            .map(|i| (i * 7 + 3) % TINY_VOCAB as u32)
            .collect();
        // Plain generation through the chain, in the same chunks: the answer.
        let mut plain = client(stage(&path, 0..0, 0..0, true), &trunk, 1).await;
        let want = generate(&mut plain, &prompt, 6, &[]).await.unwrap().0;

        let started = Instant::now();
        let draft = tiny_mtp_draft(&path);
        let mut c = glm_chat(&path, &trunk, 2, &draft).await;
        let got = c
            .turn(&prompt, 10, 6, iamule_model::Pace::Fixed(2), 0, &[], |_| {})
            .await
            .unwrap();
        eprintln!(
            "{} positions with the MTP in {:?}",
            prompt.len(),
            started.elapsed()
        );
        assert_eq!(got.tokens, want);
        assert!(got.stats.drafted > 0, "{:?}", got.stats);

        // The chain's final states, chunk by chunk as a node computes them,
        // handed to another draft with the tokens after each position.
        let reference = tiny_mtp_draft(&path);
        let mut cache = whole.new_cache();
        for (i, chunk) in prompt.chunks(CHUNK).enumerate() {
            let at = i * CHUNK;
            let states = whole
                .forward(&whole.embed(chunk).unwrap(), at, &mut cache, &NoExperts)
                .unwrap();
            let next = &prompt[at + 1..(at + chunk.len() + 1).min(prompt.len())];
            lock(&reference).absorb(at, &states, next).unwrap();
        }
        // Every position of the prompt whose next token it knows, chunk
        // boundaries included.
        let known = prompt.len() - 1;
        assert_eq!(
            lock(&draft).cache_bits(known).unwrap(),
            lock(&reference).cache_bits(known).unwrap()
        );
    }

    /// Prompts of the tiny models whose answers soon repeat themselves (a
    /// vocabulary of 32), so the lookup has something to propose.
    const LOOPING_PROMPTS: [&[u32]; 4] = [
        &[1, 7, 3, 9, 4, 1, 7, 3, 9, 4, 1, 7],
        &[5, 5, 5, 5, 5, 5],
        &[2, 4, 6, 8, 2, 4, 6, 8, 2, 4],
        &[11, 3, 11, 3, 11, 3, 11],
    ];

    /// A client looking up the conversation, no draft model, through a node:
    /// the answers are those without it. Checks of up to 16 rows give the
    /// bits of one row at a time.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_conversation_looking_up_the_context_answers_as_without() {
        use iamule_model::LOOKUP_MAX;
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let a = whole_tiny(&path).await;
        let mut looked_up = 0;
        for prompt in LOOPING_PROMPTS {
            let mut with = tiny_conversation(&path, &a, &[&a], None).await;
            let mut without = tiny_conversation(&path, &a, &[&a], None).await;
            let last = prompt.len() - 3;
            let got = with
                .turn(
                    prompt,
                    last,
                    40,
                    iamule_model::Pace::Fixed(0),
                    LOOKUP_MAX,
                    &[],
                    |_| {},
                )
                .await
                .unwrap();
            let want = without
                .turn(
                    prompt,
                    last,
                    40,
                    iamule_model::Pace::Fixed(0),
                    0,
                    &[],
                    |_| {},
                )
                .await
                .unwrap();
            assert_eq!(got.tokens, want.tokens, "prompt {prompt:?}");
            assert_eq!(want.stats.looked_up, 0);
            looked_up += got.stats.looked_up;
        }
        assert!(
            looked_up > 0,
            "no prompt gave the lookup anything to propose"
        );
    }

    /// GLM's client with its MTP and the lookup together: plain generation's
    /// answers, and the MTP keeps up with the conversation.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_glm_client_looking_up_the_context_answers_as_plain_generation() {
        use iamule_model::LOOKUP_MAX;
        let dir = tempfile::tempdir().unwrap();
        let (path, trunk, mut whole) = tiny_glm(&dir).await;
        let mut looked_up = 0;
        for (session, prompt) in (10..).zip(LOOPING_PROMPTS) {
            let mut c = glm_chat(&path, &trunk, session, &tiny_mtp_draft(&path)).await;
            let want = generate(&mut whole, prompt, 40, &[]).await.unwrap().0;
            let got = c
                .turn(
                    prompt,
                    1,
                    40,
                    iamule_model::Pace::Fixed(2),
                    LOOKUP_MAX,
                    &[],
                    |_| {},
                )
                .await
                .unwrap();
            assert_eq!(got.tokens, want, "prompt {prompt:?}");
            looked_up += got.stats.looked_up;
        }
        assert!(
            looked_up > 0,
            "no prompt gave the lookup anything to propose"
        );
    }

    /// GLM through disk layers, from end to end: the network holds only layer 0 in
    /// memory and the rest on disk, on the same node. The client's chain goes
    /// through them in one stop, drafts with the MTP over a prompt longer than a
    /// chunk, and answers what a node with everything in memory answers.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_glm_answer_through_disk_layers_is_the_answer_from_memory() {
        use iamule_model::CHUNK;

        let dir = tempfile::tempdir().unwrap();
        let (path, in_ram, _) = tiny_glm(&dir).await;
        let experts = 0..TINY_EXPERTS;
        let runs = Arc::new(DiskRuns::default());
        let held = and_disk(
            in_memory(&path, 0..1),
            &path,
            1..TINY_LAYERS as usize,
            runs.clone(),
        );
        let node = Running::start(held, TINY, tramo(0..1, true, experts.clone()), vec![]).await;
        let prompt: Vec<u32> = (0..CHUNK as u32 + 7)
            .map(|i| (i * 5 + 2) % TINY_VOCAB as u32)
            .collect();
        let mut plain = client(stage(&path, 0..0, 0..0, true), &in_ram, 1).await;
        let want = generate(&mut plain, &prompt, 6, &[]).await.unwrap().0;

        // The network as the client sees it: layer 0 in memory, the rest on disk.
        let mut table = PeerTable::new();
        hear(
            &mut table,
            node.peer,
            Some(Holdings {
                model: TINY.into(),
                tramos: vec![tramo(0..1, true, experts)],
                disk: vec![1..TINY_LAYERS],
                ..Default::default()
            }),
        );
        let finder = ChainFinder {
            peers: Arc::new(Mutex::new(table)),
            model: TINY.into(),
            layers: TINY_LAYERS,
            experts: TINY_EXPERTS,
            dense_layers: 1,
            coordinator: 0,
            tail: None,
            scope: Scope::Everyone,
        };
        let chain = finder.find(&std::collections::HashSet::new()).unwrap();
        assert_eq!(chain.len(), 1);
        assert_eq!(
            (chain[0].0, chain[0].1.layers.clone()),
            (node.peer, 0..TINY_LAYERS)
        );
        assert!(finder.slow_notice(&chain).is_some());

        let mut c = glm_chat(&path, &node, 2, &tiny_mtp_draft(&path)).await;
        c.target.inner.chain = crate::remote::hops(&chain);
        let got = timeout(
            Duration::from_secs(120),
            c.turn(&prompt, 10, 6, iamule_model::Pace::Fixed(2), 0, &[], |_| {}),
        )
        .await
        .expect("answered in time")
        .unwrap();
        assert_eq!(got.tokens, want);
        assert!(got.stats.drafted > 0, "{:?}", got.stats);
        assert!(runs.micros() > 0, "the answer went through the disk layers");
    }

    /// The glue point (red estable 5.4), from end to end on the tiny model of four
    /// layers: Z runs layer 0 in memory and 1..4 on disk; W comes with layer 1 in RAM,
    /// right where Z's disk was glued. Z keeps its disk tramo whole while W takes the
    /// cut-off layers 2..4 on disk, and meanwhile the client's chain goes through Z
    /// alone: the network answers at once, what a node with everything in memory
    /// answers.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_taking_ram_at_the_glue_point_leaves_the_network_answering() {
        timeout(Duration::from_secs(300), async {
            let dir = tempfile::tempdir().unwrap();
            let path = tiny_file_of(&dir, 4);
            let mut file = std::fs::File::open(&path).unwrap();
            let content = candle_core::quantized::gguf_file::Content::read(&mut file).unwrap();
            let layout = iamule_model::layout::Layout::from_headers(&[content]).unwrap();
            let experts = 0..TINY_EXPERTS;
            let holding = |trunk: Range<u32>, disk: Vec<Range<u32>>| Holdings {
                model: TINY.into(),
                tramos: vec![tramo(trunk, true, experts.clone())],
                disk,
                ..Default::default()
            };
            let (z, w) = (PeerId::random(), PeerId::random());
            let z_had = holding(0..1, vec![1..4]);
            let w_has = holding(1..2, Vec::new());

            // What each node runs on disk now.
            let z_disk = crate::choose::disk_tramos(
                &layout,
                &z_had,
                std::slice::from_ref(&w_has),
                z,
                &[],
                u64::MAX,
            );
            assert_eq!(z_disk, vec![1..4], "Z keeps its disk tramo whole");
            let z_has = holding(0..1, z_disk.clone());
            let w_disk = crate::choose::disk_tramos(
                &layout,
                &w_has,
                std::slice::from_ref(&z_has),
                w,
                &[],
                u64::MAX,
            );
            assert_eq!(w_disk, vec![2..4], "W takes the cut-off layers on disk");
            let w_has = Holdings {
                disk_taking: w_disk,
                ..w_has
            };

            // The chain the client finds goes through Z alone.
            let mut table = PeerTable::new();
            for (peer, holdings) in [(z, &z_has), (w, &w_has)] {
                hear(&mut table, peer, Some(holdings.clone()));
            }
            let finder = ChainFinder {
                peers: Arc::new(Mutex::new(table)),
                model: TINY.into(),
                layers: 4,
                experts: TINY_EXPERTS,
                dense_layers: 0,
                coordinator: 0,
                tail: None,
                scope: Scope::Everyone,
            };
            let chain = finder.find(&std::collections::HashSet::new()).unwrap();
            assert_eq!(
                chain
                    .iter()
                    .map(|(p, t)| (*p, t.layers.clone()))
                    .collect::<Vec<_>>(),
                vec![(z, 0..4)]
            );

            // Z, serving that, answers what the whole model in memory answers.
            let in_ram = Running::start(
                in_memory(&path, 0..4),
                TINY,
                tramo(0..4, true, experts.clone()),
                vec![],
            )
            .await;
            let runs = Arc::new(DiskRuns::default());
            let held = and_disk(in_memory(&path, 0..1), &path, 1..4, runs.clone());
            let node = Running::start(held, TINY, tramo(0..1, true, experts), vec![]).await;
            let ends = || stage(&path, 0..0, 0..0, true);
            let prompt = [3u32, 14, 15, 9, 2];
            let mut plain = client(ends(), &in_ram, 1).await;
            let want = generate(&mut plain, &prompt, 6, &[]).await.unwrap().0;
            let mut through = client(ends(), &node, 2).await;
            through.chain = vec![Hop {
                detached: false,
                peer: node.peer,
                layers: chain[0].1.layers.clone(),
            }];
            let got = generate(&mut through, &prompt, 6, &[]).await.unwrap().0;
            assert_eq!(got, want);
            assert!(runs.micros() > 0, "the answer went through the disk layers");
        })
        .await
        .expect("in time");
    }

    /// A node serving the whole tiny model and a client of it that has answered
    /// a turn announced up to `until`; `Running` keeps its peers table, where the
    /// work loop publishes how its caches stand.
    async fn after_a_turn(dir: &tempfile::TempDir, until: usize) -> (Running, RemoteTarget) {
        let path = tiny_file(dir);
        let layers = TINY_LAYERS as usize;
        let trunk = Running::start(
            Held::trunk(stage(&path, 0..layers, 0..TINY_EXPERTS, false)),
            TINY,
            tramo(0..TINY_LAYERS, true, 0..TINY_EXPERTS),
            vec![],
        )
        .await;
        let mut client = client(stage(&path, 0..0, 0..0, true), &trunk, 1).await;
        client.turn.announce(until);
        generate(&mut client, &[3u32, 14, 15, 9, 2], 4, &[])
            .await
            .unwrap();
        (trunk, client)
    }

    /// Waits until what the node published of its caches satisfies `want`.
    async fn caches_become(peers: &Mutex<PeerTable>, want: impl Fn(CacheStatus) -> bool) {
        timeout(Duration::from_secs(10), async {
            while !lock(peers).caches().is_some_and(&want) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the node publishes the caches it should hold");
    }

    /// Issue #193: a conversation that goes away (cut, failed, evicted) makes
    /// its nodes forget its cache at once.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dropped_conversation_tells_its_nodes() {
        let dir = tempfile::tempdir().unwrap();
        let (trunk, client) = after_a_turn(&dir, 300).await;
        caches_become(&trunk.peers, |c| c.conversations == 1).await;
        drop(client);
        caches_become(&trunk.peers, |c| c.conversations == 0 && c.held == 0).await;
    }

    /// Issue #193: a turn that ends gives its room back, and the conversation's
    /// cache stays for the next turn.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_kept_turn_gives_back_its_room() {
        let dir = tempfile::tempdir().unwrap();
        let (trunk, client) = after_a_turn(&dir, 300).await;
        caches_become(&trunk.peers, |c| c.conversations == 1 && c.droppable == 0).await;
        client.turn_over(true);
        caches_become(&trunk.peers, |c| {
            c.conversations == 1 && c.held > 0 && c.droppable == c.held
        })
        .await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_vanished_helper_fails_the_call_with_cache_lost() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let layers = TINY_LAYERS as usize;
        let prompt = [3u32, 14, 15, 9, 2];
        let tokens = 12;
        let mut whole = stage(&path, 0..layers, 0..TINY_EXPERTS, true);
        let want = generate(&mut whole, &prompt, tokens, &[]).await.unwrap().0;

        // A trunk with experts 0..2, so every position needs the helper's.
        let trunk = Running::start(
            Held::trunk(stage(&path, 0..layers, 0..2, false)),
            TINY,
            tramo(0..TINY_LAYERS, true, 0..2),
            vec![],
        )
        .await;
        let helper = Running::start(
            Held::helper(bank(&path, 0..TINY_LAYERS, 2..TINY_EXPERTS), TINY_HIDDEN),
            TINY,
            tramo(0..TINY_LAYERS, false, 2..TINY_EXPERTS),
            vec![trunk.addr.clone()],
        )
        .await;
        trunk.knows(helper.peer).await;
        let mut client = client(stage(&path, 0..0, 0..0, true), &trunk, 1).await;
        let got = generate(&mut client, &prompt, tokens, &[]).await.unwrap().0;
        assert_eq!(got, want);

        // The helper goes away in the middle of the conversation: the next
        // call fails, and the trunk says the cache is lost.
        helper.stop();
        let offset = prompt.len() + got.len() - 1;
        let started = Instant::now();
        let err = client.argmax(&got[tokens - 1..], offset).await.unwrap_err();
        assert!(node_said(&err).is_some_and(is_cache_lost), "{err:#}");
        eprintln!("the call failed after {:?}: {err:#}", started.elapsed());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_failing_helper_fails_the_call_without_waiting_for_the_others() {
        fn gone(_: ExpertRequest) -> ExpertResponse {
            Err("this helper is shutting down".into())
        }
        // `slow` waits for a second request that never comes: it answers
        // only when its own request times out.
        let (slow, slow_addr) = fake_helper(echo, Arc::new(tokio::sync::Barrier::new(2))).await;
        let (failing, failing_addr) =
            fake_helper(gone, Arc::new(tokio::sync::Barrier::new(1))).await;
        let remote = remote_over(&[
            (slow, slow_addr, tramo(0..2, false, 0..1)),
            (failing, failing_addr, tramo(0..2, false, 1..2)),
        ])
        .await;
        let work = vec![(0, rows(1, 8, 1)), (1, rows(1, 8, 2))];
        let started = Instant::now();
        let err = timeout(
            Duration::from_secs(10),
            tokio::task::spawn_blocking(move || remote.compute(0, work)),
        )
        .await
        .expect("the call fails as soon as one helper does")
        .unwrap()
        .unwrap_err();
        let err = format!("{err:#}");
        assert!(
            is_cache_lost(&err) && err.contains("shutting down"),
            "{err}"
        );
        eprintln!("failed after {:?}: {err}", started.elapsed());
    }

    /// A helper that answers `answers` requests with `held`'s experts, and
    /// then, on the next one, stops: no answer, its node gone.
    async fn vanishing_helper(held: Held, answers: usize) -> (PeerId, Multiaddr) {
        let held = held.of(TINY);
        let (node, mut events) = iamule_net::spawn(loopback(vec![])).unwrap();
        let peer = node.peer_id();
        let addr = listening_addr(&mut events).await.unwrap();
        tokio::spawn(async move {
            let _node = node;
            let mut left = answers;
            while let Some(event) = events.recv().await {
                if let NetEvent::ExpertRequest { request, reply, .. } = event {
                    if left == 0 {
                        return; // the reply, the events and the node go with it
                    }
                    left -= 1;
                    let answer = answer_experts(&held, request).map_err(|e| e.to_string());
                    let _ = reply.send(answer);
                }
            }
        });
        (peer, addr.with(Protocol::P2p(peer)))
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_helper_lost_in_the_middle_of_a_call_fails_it_with_cache_lost() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (trunk, _) = split_tiny(&path);
        let helper = Held::helper(bank(&path, 0..TINY_LAYERS, 2..TINY_EXPERTS), TINY_HIDDEN);
        // The trunk holds 2 of the 8 experts and each position uses 4: every
        // layer of every call asks the helper once. It answers the prefill
        // (2 layers) and the first layer of the next call, then vanishes.
        let (peer, addr) = vanishing_helper(helper, TINY_LAYERS as usize + 1).await;
        let remote =
            remote_over(&[(peer, addr, tramo(0..TINY_LAYERS, false, 2..TINY_EXPERTS))]).await;
        let client = PeerId::random();
        let key = (client, 1, 0);
        let (first, second, sessions) = timeout(
            Duration::from_secs(10),
            tokio::task::spawn_blocking(move || {
                let mut sessions = Sessions::default();
                let mut call = |offset, n, seed| {
                    let mut request = request(1, offset, hidden(n, seed));
                    request.asker = client;
                    run(&trunk, TINY, &mut sessions, request, &remote, None)
                        .result()
                        .map_err(|e| format!("{e:#}"))
                };
                let first = call(0, 5, 1);
                let second = call(5, 1, 2);
                (first, second, sessions)
            }),
        )
        .await
        .expect("the lost helper is noticed at once")
        .unwrap();
        first.unwrap();
        let err = second.unwrap_err();
        assert!(is_cache_lost(&err), "{err}");
        // Layer 0 had taken position 5 and layer 1 had not: the session is gone.
        assert!(!sessions.map.contains_key(&key));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_trunk_with_remote_experts_gives_the_bits_of_one_with_all() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let layers = TINY_LAYERS as usize;
        let helper = Running::start(
            Held::helper(bank(&path, 0..TINY_LAYERS, 2..TINY_EXPERTS), TINY_HIDDEN),
            TINY,
            tramo(0..TINY_LAYERS, false, 2..TINY_EXPERTS),
            vec![],
        )
        .await;
        let remote = remote_over(&[(
            helper.peer,
            helper.addr.clone(),
            tramo(0..TINY_LAYERS, false, 2..TINY_EXPERTS),
        )])
        .await;
        let trunk = Held::trunk(stage(&path, 0..layers, 0..2, false));
        let whole = stage(&path, 0..layers, 0..TINY_EXPERTS, false);
        tokio::task::spawn_blocking(move || {
            let mut sessions = Sessions::default();
            let mut cache = whole.new_cache();
            let peer = PeerId::random();
            // A prefill, then one position at a time.
            for (offset, n, seed) in [(0, 5, 1), (5, 1, 2), (6, 1, 3), (7, 3, 4)] {
                let mut request = request(1, offset, hidden(n, seed));
                request.asker = peer;
                let got = run(&trunk, TINY, &mut sessions, request, &remote, None)
                    .result()
                    .unwrap();
                let input = to_tensor(hidden(n, seed), &Device::Cpu).unwrap();
                let want = whole
                    .forward(&input, offset as usize, &mut cache, &NoExperts)
                    .unwrap();
                assert_eq!(got.data, flat(&want), "offset {offset}");
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn two_trunks_that_need_each_others_experts_do_not_wait_on_each_other() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let layers = TINY_LAYERS as usize;
        let half = TINY_EXPERTS / 2;
        let prompt_a = [3u32, 14, 15, 9, 2, 6, 5, 3];
        let prompt_b = [2u32, 7, 18, 28, 18, 2, 8];
        let tokens = 16;
        let mut whole = stage(&path, 0..layers, 0..TINY_EXPERTS, true);
        let want_a = generate(&mut whole, &prompt_a, tokens, &[])
            .await
            .unwrap()
            .0;
        let want_b = generate(&mut whole, &prompt_b, tokens, &[])
            .await
            .unwrap()
            .0;

        // Each trunk holds the half of the experts the other lacks.
        let a = Running::start(
            Held::trunk(stage(&path, 0..layers, 0..half, false)),
            TINY,
            tramo(0..TINY_LAYERS, true, 0..half),
            vec![],
        )
        .await;
        let b = Running::start(
            Held::trunk(stage(&path, 0..layers, half..TINY_EXPERTS, false)),
            TINY,
            tramo(0..TINY_LAYERS, true, half..TINY_EXPERTS),
            vec![a.addr.clone()],
        )
        .await;
        a.knows(b.peer).await;
        b.knows(a.peer).await;
        let mut on_a = client(stage(&path, 0..0, 0..0, true), &a, 1).await;
        let mut on_b = client(stage(&path, 0..0, 0..0, true), &b, 1).await;

        // Both conversations at once: each trunk asks the other for experts
        // while the other is asking it. Waiting on each other would last
        // until the expert requests time out (30 s).
        let started = Instant::now();
        let (got_a, got_b) = timeout(Duration::from_secs(20), async {
            tokio::join!(
                generate(&mut on_a, &prompt_a, tokens, &[]),
                generate(&mut on_b, &prompt_b, tokens, &[]),
            )
        })
        .await
        .expect("the trunks did not wait on each other");
        assert_eq!(got_a.unwrap().0, want_a);
        assert_eq!(got_b.unwrap().0, want_b);
        eprintln!("both conversations in {:?}", started.elapsed());
    }

    // ---- Real models ----

    pub(crate) fn moe_path() -> PathBuf {
        std::env::var_os("IAMULE_TEST_MOE").map_or_else(
            || {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../models/Qwen3-30B-A3B-first4.gguf")
            },
            PathBuf::from,
        )
    }

    /// A trunk with half the experts and a helper with the other half give
    /// the tokens one stage with everything gives. On the 4-layer cut of
    /// Qwen3-30B-A3B by default; the reference runs before the two nodes
    /// load, so the model is never twice in memory.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs IAMULE_TEST_MOE (a Qwen3-MoE GGUF)"]
    async fn trunk_with_a_helper_answers_like_one_node() {
        let path = moe_path();
        let cfg = ModelConfig::read(&path).unwrap();
        let (layers, experts) = (cfg.num_layers, cfg.expert_count as u32);
        let half = experts / 2;
        let prompt = [785u32, 6722, 315, 9625, 374];
        let tokens = 12;
        let started = Instant::now();
        let want = {
            let mut whole = stage(&path, 0..layers, 0..experts, true);
            generate(&mut whole, &prompt, tokens, &[]).await.unwrap().0
        };
        eprintln!("one stage: {want:?} in {:?}", started.elapsed());

        let model = path.file_name().unwrap().to_string_lossy().into_owned();
        let started = Instant::now();
        let trunk = Running::start(
            Held::trunk(stage(&path, 0..layers, 0..half, false)),
            &model,
            tramo(0..layers as u32, true, 0..half),
            vec![],
        )
        .await;
        let helper = Running::start(
            Held::helper(
                bank(&path, 0..layers as u32, half..experts),
                cfg.hidden_size,
            ),
            &model,
            tramo(0..layers as u32, false, half..experts),
            vec![trunk.addr.clone()],
        )
        .await;
        trunk.knows(helper.peer).await;
        let mut client = client(stage(&path, 0..0, 0..0, true), &trunk, 1).await;
        eprintln!("trunk, helper and client loaded in {:?}", started.elapsed());
        let started = Instant::now();
        let got = generate(&mut client, &prompt, tokens, &[]).await.unwrap().0;
        eprintln!("trunk + helper: {got:?} in {:?}", started.elapsed());
        assert_eq!(got, want);
    }

    /// A `gemma4` model with per-layer embeddings and shared keys: a node that runs
    /// its layers and a client that holds the ends (and sends the wide stream) give
    /// the tokens the whole model gives.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_gemma4_node_answers_like_the_whole_model() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gemma4.gguf");
        std::fs::write(&path, iamule_model::testing::tiny_gemma4_dense_gguf()).unwrap();
        let layers = ModelConfig::read(&path).unwrap().num_layers;
        let prompt = [3u32, 7, 11, 5, 2];
        let want = {
            let mut whole = stage(&path, 0..layers, 0..0, true);
            generate(&mut whole, &prompt, 8, &[]).await.unwrap().0
        };
        let node = Running::start(
            Held::trunk(stage(&path, 0..layers, 0..0, false)),
            "gemma4.gguf",
            tramo(0..layers as u32, true, 0..0),
            vec![],
        )
        .await;
        let mut client = client(stage(&path, 0..0, 0..0, true), &node, 1).await;
        let got = generate(&mut client, &prompt, 8, &[]).await.unwrap().0;
        assert_eq!(got, want);
    }

    /// Two clients with sessions of their own, generating at the same time on
    /// one node, get the tokens each would get alone.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs models/Qwen3-0.6B-Q8_0.gguf"]
    async fn two_clients_interleave_on_one_node() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-0.6B-Q8_0.gguf");
        let layers = ModelConfig::read(&path).unwrap().num_layers;
        let server = Running::start(
            Held::trunk(stage(&path, 0..layers, 0..0, false)),
            "Qwen3-0.6B-Q8_0.gguf",
            tramo(0..layers as u32, true, 0..0),
            vec![],
        )
        .await;

        let mut targets = Vec::new();
        for session in [1u64, 2, 11, 12] {
            targets.push(client(stage(&path, 0..0, 0..0, true), &server, session).await);
        }
        let [mut a, mut b, mut alone_a, mut alone_b]: [RemoteTarget; 4] =
            targets.try_into().ok().unwrap();

        let prompt_a = [9707u32, 11, 1246, 525];
        let prompt_b = [785u32, 6722, 315, 9625, 374];
        let tokens = 24;
        // Alone: one after the other, so nothing overlaps.
        let want_a = generate(&mut alone_a, &prompt_a, tokens, &[])
            .await
            .unwrap()
            .0;
        let want_b = generate(&mut alone_b, &prompt_b, tokens, &[])
            .await
            .unwrap()
            .0;
        assert_ne!(want_a, want_b);
        // Together: both conversations alive in the node at once.
        let (got_a, got_b) = tokio::join!(
            generate(&mut a, &prompt_a, tokens, &[]),
            generate(&mut b, &prompt_b, tokens, &[]),
        );
        assert_eq!(got_a.unwrap().0, want_a);
        assert_eq!(got_b.unwrap().0, want_b);
    }

    // ---- A conversation going on, turn after turn ----

    /// A node with the whole tiny model, every expert included.
    async fn whole_tiny(path: &Path) -> Running {
        Running::start(
            Held::trunk(stage(path, 0..TINY_LAYERS as usize, 0..TINY_EXPERTS, false)),
            TINY,
            tramo(0..TINY_LAYERS, true, 0..TINY_EXPERTS),
            vec![],
        )
        .await
    }

    /// A conversation on the chain `[on]`, connected to every node of `reach`,
    /// with the whole tiny model as its draft. `finder` chooses the chain again.
    async fn tiny_conversation(
        path: &Path,
        on: &Running,
        reach: &[&Running],
        finder: Option<ChainFinder>,
    ) -> Conversation<RemoteTarget, SharedLm> {
        let addrs = reach.iter().map(|r| r.addr.clone()).collect();
        let (node, mut events) = iamule_net::spawn(loopback(addrs)).unwrap();
        let ids: Vec<PeerId> = reach.iter().map(|r| r.peer).collect();
        wait_connected(&mut events, &ids).await.unwrap();
        tokio::spawn(async move { while events.recv().await.is_some() {} });
        let layers = TINY_LAYERS as usize;
        let target = RemoteTarget {
            ends: Arc::new(stage(path, 0..0, 0..0, true)),
            stages: node.into(),
            model: TINY.into(),
            chain: vec![Hop {
                detached: false,
                peer: on.peer,
                layers: on.layers.clone(),
            }],
            asker: PeerId::random(),
            conversation: None,
            session: crate::client::new_session(),
            timing: Default::default(),
            finder,
            turn: Default::default(),
            mtp: None,
            audit: None,
            audited: false,
            seen: Vec::new(),
            whole: Default::default(),
            media: Default::default(),
        };
        let draft = SharedLm::new(Arc::new(stage(path, 0..layers, 0..TINY_EXPERTS, true)));
        Conversation::new(target, draft)
    }

    /// Short prompts and answers: no call goes past 16 rows, so the bits are
    /// the same however the positions are batched.
    async fn say(c: &mut Conversation<RemoteTarget, SharedLm>, prompt: &[u32]) -> Turn {
        c.turn(
            prompt,
            prompt.len() - 3,
            6,
            iamule_model::Pace::Fixed(4),
            0,
            &[],
            |_| {},
        )
        .await
        .unwrap()
    }

    fn then(before: &[u32], answer: &[u32], new: &[u32]) -> Vec<u32> {
        before.iter().chain(answer).chain(new).copied().collect()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_conversation_reuses_its_cache_on_the_node() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let a = whole_tiny(&path).await;
        let mut c = tiny_conversation(&path, &a, &[&a], None).await;
        let prompt1 = [1u32, 7, 3, 9, 4];
        let first = say(&mut c, &prompt1).await;
        let prompt2 = then(&prompt1, &first.tokens, &[5, 2, 8]);
        let second = say(&mut c, &prompt2).await;
        assert!(second.reused >= prompt1.len(), "{}", second.reused);
        assert_eq!(second.rebuilds, 0);
        // The same prompt in a conversation of its own, from scratch.
        let mut fresh = tiny_conversation(&path, &a, &[&a], None).await;
        assert_eq!(second.tokens, say(&mut fresh, &prompt2).await.tokens);
    }

    /// What `work` logs.
    fn logged(work: impl FnOnce()) -> String {
        let written = Arc::new(Mutex::new(Vec::new()));
        struct Into(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Into {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                lock(&self.0).extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let into = written.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || Into(into.clone()))
            .finish();
        tracing::subscriber::with_default(subscriber, work);
        String::from_utf8(lock(&written).clone()).unwrap()
    }

    #[test]
    fn dropping_a_conversation_is_logged_with_why_and_no_whole_id() {
        let pc = PeerId::random();
        let key = (pc, 77_000_111, 0);
        let mut sessions = Sessions::default();
        let log = logged(|| {
            sessions.session(key, Vec::new);
            sessions.forget(key, "a call failed half way through");
            // Nothing held: nothing to say.
            sessions.forget(key, "twice");
            sessions.check(key, 5632).unwrap_err();
            sessions.session(key, Vec::new);
            sessions.expire(Instant::now() + 2 * SESSION_TTL, SESSION_TTL);
        });
        assert!(
            log.contains("conversation memory dropped: a call failed half way through"),
            "{log}"
        );
        assert!(!log.contains("twice"), "{log}");
        assert!(log.contains("conversation memory not held"), "{log}");
        assert!(log.contains("unused for 30 minutes"), "{log}");
        assert!(log.contains(&short_peer(&pc)), "{log}");
        assert!(!log.contains(&pc.to_string()), "{log}");
        assert!(!log.contains("77000111"), "{log}");
        assert_eq!(
            why_other_layers(false, false),
            "layers moved between the GPU and the CPU"
        );
    }

    #[test]
    fn refusals_do_not_fill_the_log() {
        let mut sessions = Sessions::default();
        let (pc, start) = (PeerId::random(), Instant::now());
        assert_eq!(sessions.refusal_to_log(pc, start), Some(0));
        assert_eq!(sessions.refusal_to_log(pc, start), None);
        assert_eq!(sessions.refusal_to_log(pc, start), None);
        let later = start + REFUSAL_LOG_EVERY;
        assert_eq!(sessions.refusal_to_log(pc, later), Some(2));
        let logged = (0..1000)
            .filter(|_| sessions.refusal_to_log(PeerId::random(), later).is_some())
            .count();
        assert_eq!(logged, REFUSALS_LOGGED - 1);
        let after = later + REFUSAL_LOG_EVERY;
        assert_eq!(sessions.refusal_to_log(PeerId::random(), after), Some(0));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_that_lost_the_conversation_recomputes_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (a, b) = (whole_tiny(&path).await, whole_tiny(&path).await);
        // The network as the client sees it afterwards: only B.
        let mut table = PeerTable::new();
        announce(
            &mut table,
            b.peer,
            TINY,
            vec![tramo(0..TINY_LAYERS, true, 0..TINY_EXPERTS)],
        );
        let finder = ChainFinder {
            peers: Arc::new(Mutex::new(table)),
            model: TINY.into(),
            layers: TINY_LAYERS,
            experts: TINY_EXPERTS,
            dense_layers: 0,
            coordinator: 0,
            tail: None,
            scope: Scope::Everyone,
        };
        let mut c = tiny_conversation(&path, &a, &[&a, &b], Some(finder)).await;
        let prompt1 = [2u32, 6, 1, 8, 3];
        let first = say(&mut c, &prompt1).await;
        // The conversation's node is now B, which never had it: it answers cache-lost.
        c.target.inner.chain = vec![Hop {
            detached: false,
            peer: b.peer,
            layers: b.layers.clone(),
        }];
        let prompt2 = then(&prompt1, &first.tokens, &[4, 4, 9]);
        let heard = Arc::new(Mutex::new(Vec::new()));
        let notes = heard.clone();
        let restarts = crate::remote::Restarts::new(move |note| lock(&notes).push(note));
        c.target.inner.turn.tell_restarts(Some(restarts));
        let second = say(&mut c, &prompt2).await;
        assert_eq!(second.rebuilds, 1);
        let note = format!("{} (1 of 3)", iamule_control::STARTING_OVER);
        assert_eq!(*lock(&heard), [note]);
        // Computed again from the start: nothing came from a cache.
        assert_eq!(second.reused, 0);
        let mut fresh = tiny_conversation(&path, &a, &[&a], None).await;
        assert_eq!(second.tokens, say(&mut fresh, &prompt2).await.tokens);
    }

    /// A client that follows the network prepared a turn with the model the
    /// network served; before a word of the answer the network moved to another,
    /// and nothing covers the first any more. The turn goes again with the
    /// network's model, from the start, and says it answered with it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_turn_whose_model_left_goes_again_with_the_network_model() {
        use crate::client::{ChatClient, Message, tiny_tokenizer};
        use crate::ladder::{Ladder, Rung, Waits};
        use crate::models::ModelId;
        let dir = tempfile::tempdir().unwrap();
        let low = tiny_file(&dir);
        let top = dir.path().join("top.gguf");
        std::fs::write(&top, iamule_model::testing::tiny_mla_gguf()).unwrap();
        // A node serves the low model whole, offering nothing (a fixed model).
        let node = whole_tiny(&low).await;
        let rung = |id, name: &str| Rung {
            id,
            name: name.into(),
            need: 1 << 40,
            cache_reserve: 0,
            coordinator: 0,
        };
        let ladder = Ladder {
            rungs: vec![
                rung(ModelId::Glm47Flash, "top.gguf"),
                rung(ModelId::Qwen3_4b, TINY),
            ],
        };
        let waits = Waits {
            listen: Duration::from_secs(3600),
            ..Default::default()
        };
        let models = [
            (ModelId::Glm47Flash, top.as_path(), "top.gguf"),
            (ModelId::Qwen3_4b, low.as_path(), TINY),
        ];
        let config = loopback(vec![node.addr.clone()]);
        let tokenizer = tiny_tokenizer();
        let client = ChatClient::of_tiny_models(config, ladder, waits, &models, &tokenizer)
            .await
            .unwrap()
            .waiting(Duration::from_millis(300));
        timeout(Duration::from_secs(60), async {
            while !lock(client.peers()).peers().any(|(p, e)| {
                *p == node.peer && matches!(&e.holdings, Some(Some(h)) if h.model == TINY)
            }) {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            // Two nodes serve the top model and offer memory for it: the network's.
            let others = [PeerId::random(), PeerId::random()];
            for peer in others {
                lock(client.peers()).apply(&NetEvent::PeerInfo {
                    peer,
                    holdings: Some(Holdings {
                        model: "top.gguf".into(),
                        tramos: vec![tramo(0..TINY_LAYERS, true, 0..TINY_EXPERTS)],
                        offer: 10,
                        ..Default::default()
                    }),
                    addrs: Vec::new(),
                });
            }
            let question = vec![Message {
                role: "user".into(),
                content: "t1 t2 t3 t4".into(),
                reasoning_content: None,
                images: Vec::new(),
            }];
            let prepared = (client.prepare(Arc::new(move |_| question.clone()), Some(4), None))
                .await
                .unwrap();
            assert_eq!(prepared.model(), ModelId::Glm47Flash);
            let answering = prepared.answering();
            // They move to the low model, holding nothing of the top one.
            for peer in others {
                lock(client.peers()).apply(&NetEvent::PeerInfo {
                    peer,
                    holdings: Some(Holdings {
                        model: TINY.into(),
                        offer: 10,
                        ..Default::default()
                    }),
                    addrs: Vec::new(),
                });
            }
            let done = client.complete(prepared, |_| {}, None).await.unwrap();
            assert_eq!(done.model, ModelId::Qwen3_4b);
            assert_eq!(*lock(&answering), ModelId::Qwen3_4b);
            assert_eq!(done.chain.len(), 1);
        })
        .await
        .expect("the client answers");
        node.stop();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn two_models_ready_at_once_and_auto_splits() {
        use crate::ladder::{Ladder, offer_units};
        use crate::models::ModelId;
        use crate::peers::peer_key;
        use crate::router::pick;
        use iamule_net::OFFER_UNIT;

        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let ladder = Ladder::builtin();
        let asker = crate::asker::Asker::of_tiny_models(
            loopback(vec![]),
            &[ModelId::Qwen3_14b, ModelId::Qwen3_4b],
            &path,
            TINY,
        )
        .unwrap();

        let capable = PeerId::random();
        let capable2 = PeerId::random();
        let fast = PeerId::random();
        let peers = [(capable, 2, 80), (capable2, 2, 50), (fast, 4, 50)];
        {
            let mut table = lock(asker.peers().as_ref());
            for &(peer, rung, offer) in &peers {
                hear(
                    &mut table,
                    peer,
                    Some(Holdings {
                        model: ladder.rungs[rung].name.clone(),
                        tramos: vec![tramo(0..TINY_LAYERS, true, 0..TINY_EXPERTS)],
                        offer,
                        ram: offer_units(ladder.rungs[rung].coordinator + OFFER_UNIT - 1),
                        ..Default::default()
                    }),
                );
            }
        }

        let offers = lock(asker.peers().as_ref()).offers(ladder);
        let split = ladder.split(&offers);
        assert_eq!(split.capable, Some(2));
        assert_eq!(split.fast, Some(4));
        assert_eq!(split.fast_keys, vec![peer_key(&fast)]);

        {
            let mut table = lock(asker.peers().as_ref());
            for &(peer, rung, offer) in &peers {
                hear(
                    &mut table,
                    peer,
                    Some(Holdings {
                        model: TINY.into(),
                        tramos: vec![tramo(0..TINY_LAYERS, true, 0..TINY_EXPERTS)],
                        offer,
                        ram: offer_units(ladder.rungs[rung].coordinator + OFFER_UNIT - 1),
                        ..Default::default()
                    }),
                );
            }
        }

        let ready = asker.ready(&[ModelId::Qwen3_14b, ModelId::Qwen3_4b]);
        assert_eq!(ready, [ModelId::Qwen3_14b, ModelId::Qwen3_4b]);

        let best = pick(&ready, |_| false).unwrap();
        assert_eq!(best.model, ModelId::Qwen3_14b);

        let relief = pick(&ready, |model| model == ModelId::Qwen3_14b).unwrap();
        assert_eq!(relief.model, ModelId::Qwen3_4b);
    }

    /// A node that just failed as a coordinator is left out of the chains of
    /// the reserve, unless only it can run the model: then the reserve goes
    /// through it rather than refusing.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_reserve_goes_through_a_cooled_node_when_only_it_can() {
        use crate::client::{ChatClient, Message, tiny_tokenizer};
        use crate::ladder::{Ladder, Rung, Waits};
        use crate::models::ModelId;
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = whole_tiny(&path).await;
        let ladder = Ladder {
            rungs: vec![Rung {
                id: ModelId::Qwen3_4b,
                name: TINY.into(),
                need: 1 << 40,
                cache_reserve: 0,
                coordinator: 0,
            }],
        };
        let waits = Waits {
            listen: Duration::from_secs(3600),
            ..Default::default()
        };
        let models = [(ModelId::Qwen3_4b, path.as_path(), TINY)];
        let config = loopback(vec![node.addr.clone()]);
        let client = ChatClient::of_tiny_models(config, ladder, waits, &models, &tiny_tokenizer())
            .await
            .unwrap()
            .waiting(Duration::from_millis(300));
        client.cooling().cool(node.peer);
        timeout(Duration::from_secs(60), async {
            while !lock(client.peers()).peers().any(|(p, e)| {
                *p == node.peer && matches!(&e.holdings, Some(Some(h)) if h.model == TINY)
            }) {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            let question = vec![Message {
                role: "user".into(),
                content: "t1 t2 t3 t4".into(),
                reasoning_content: None,
                images: Vec::new(),
            }];
            let prepared = (client.prepare(Arc::new(move |_| question.clone()), Some(4), None))
                .await
                .unwrap();
            let done = client.complete(prepared, |_| {}, None).await.unwrap();
            assert_eq!(done.chain.len(), 1);
        })
        .await
        .expect("the reserve answers through the cooled node");
        node.stop();
    }

    // ---- A long prompt, in chunks along the chain ----

    /// A prompt of `n` tokens of the tiny model.
    fn long_prompt(n: usize) -> Vec<u32> {
        (0..n).map(|i| (i * 7 % TINY_VOCAB) as u32).collect()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_long_prompt_crosses_the_chain_in_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let half = |layers: Range<u32>| {
            Running::start(
                Held::trunk(stage(
                    &path,
                    layers.start as usize..layers.end as usize,
                    0..TINY_EXPERTS,
                    false,
                )),
                TINY,
                tramo(layers, true, 0..TINY_EXPERTS),
                vec![],
            )
        };
        let (first, second) = (half(0..1).await, half(1..TINY_LAYERS).await);
        // A client of the first node that reaches the second one too.
        let mut target = client(stage(&path, 0..0, 0..0, true), &first, 1).await;
        let (node, mut events) =
            iamule_net::spawn(loopback(vec![first.addr.clone(), second.addr.clone()])).unwrap();
        wait_connected(&mut events, &[first.peer, second.peer])
            .await
            .unwrap();
        tokio::spawn(async move { while events.recv().await.is_some() {} });
        target.stages = node.into();
        target.chain = vec![
            Hop {
                detached: false,
                peer: first.peer,
                layers: 0..1,
            },
            Hop {
                detached: false,
                peer: second.peer,
                layers: 1..TINY_LAYERS,
            },
        ];

        // The longest prompt the tiny model takes, but one.
        let prompt = long_prompt(4095);
        let got = target.argmax(&prompt, 0).await.unwrap();

        // The same chunks through the whole model on this machine.
        let mut whole = stage(&path, 0..TINY_LAYERS as usize, 0..TINY_EXPERTS, true);
        let want = whole.argmax(&prompt, 0).await.unwrap();
        // The predictions of the last chunk only (see `GreedyLm::argmax`).
        assert_eq!(got.len(), prompt.len() % iamule_model::CHUNK);
        assert_eq!(got, want);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_chain_that_breaks_in_a_long_prompt_repeats_it_whole() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let (a, b) = (whole_tiny(&path).await, whole_tiny(&path).await);
        let mut table = PeerTable::new();
        announce(
            &mut table,
            b.peer,
            TINY,
            vec![tramo(0..TINY_LAYERS, true, 0..TINY_EXPERTS)],
        );
        let finder = ChainFinder {
            peers: Arc::new(Mutex::new(table)),
            model: TINY.into(),
            layers: TINY_LAYERS,
            experts: TINY_EXPERTS,
            dense_layers: 0,
            coordinator: 0,
            tail: None,
            scope: Scope::Everyone,
        };
        let mut c = tiny_conversation(&path, &a, &[&a, &b], Some(finder)).await;
        let prompt1 = long_prompt(1300);
        let first = say(&mut c, &prompt1).await;
        c.target.inner.chain = vec![Hop {
            detached: false,
            peer: b.peer,
            layers: b.layers.clone(),
        }];
        let prompt2 = then(&prompt1, &first.tokens, &[4, 4, 9]);
        let second = say(&mut c, &prompt2).await;
        assert_eq!(second.rebuilds, 1);
        let mut fresh = tiny_conversation(&path, &a, &[&a], None).await;
        assert_eq!(second.tokens, say(&mut fresh, &prompt2).await.tokens);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_expert_call_counts_as_an_answer_under_way() {
        let dir = tempfile::tempdir().unwrap();
        let whole = stage(
            &tiny_file(&dir),
            0..TINY_LAYERS as usize,
            0..TINY_EXPERTS,
            false,
        );
        let worker = Worker::spawn(Held::trunk(whole));
        let drain: Arc<Drain> = Arc::default();
        let rtt = Arc::new(AtomicU64::new(0));
        let experts = ExpertLane::new(worker.shared.clone(), rtt, drain.clone());
        assert!(!drain.busy());
        let (reply, _answer) = oneshot::channel();
        let request = ExpertRequest {
            model: TINY.into(),
            layer: 0,
            work: Vec::new(),
        };
        experts.answer(PeerId::random(), request, reply);
        assert!(drain.busy());
    }
}
