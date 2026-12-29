//! The RAM and disk this machine has free, the memory this process takes, and the rule
//! that turns them into a budget, with its margin (design 5.6).
//!
//! **Budget.** `target = share × (free RAM + own memory)`: the node may take what it
//! already has plus a share of what is free (70 % unless the person sets another,
//! [`shares`]), and leaves the rest to the person using the PC. A GPU's target is
//! `free + own` less a headroom: by default 10 % of it, never under 1.5 × the valve. The node changes what it holds only when `|target − own|` is more than 10 %
//! of the target and more than one layer, for 3 minutes in a row to shrink or 2 to grow,
//! sampled every 5 s ([`Hysteresis`]), so a program opening and closing does not make it
//! drop and fetch pieces. Below 500 MB free it shrinks at once: the PC is about to page.
//!
//! **Own memory is real memory**: the working set on Windows, the resident set elsewhere.
//! It is not the bytes of the pieces: candle repacks every quantized weight on its first
//! use and keeps the repacked copy beside the original, the session caches are f32, and
//! the process itself takes some. [`Footprint`] turns a real-memory target into the
//! budget of piece bytes `choose` and `shed` work with:
//!
//! ```text
//! piece budget = (target − baseline − session caches) / factor
//! factor       = (own − baseline − session caches) / piece bytes held   (measured)
//! ```
//!
//! `baseline` is the process's own memory before it loads any piece; `factor` starts at
//! 2.5 for a model with experts and 2.4 for a dense one (measured: 2.44 and 2.38) and is
//! measured again after each load and warm-up. A load cancelled because memory ran
//! short raises it ([`Footprint::distrust`]), so a wrong factor cannot make the node
//! load and cancel the same thing forever.
//!
//! **Shares.** The person sets them, in percent: `--ram-share`/`--gpu-share` of
//! `iamule serve`, then `IAMULE_RAM_SHARE`/`IAMULE_GPU_SHARE`, then `memory-share.txt` in
//! the config directory (which the desktop app writes), then the defaults (RAM 70 %,
//! GPU 90 %). They are read once, when the node starts.
//!
//! `IAMULE_BUDGET_BYTES` (tests only): when set, [`target`] returns it, whatever the RAM.
//! It is a budget of real memory, in the same unit as own memory.

use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use iamule_control::{
    GPU_LIMITS, GPU_SHARE_VAR, MEMORY_SHARE_FILE, MemoryShares, RAM_LIMITS, RAM_SHARE_VAR,
    ShareFile, ShareLimits,
};

/// How often the node samples its memory.
pub const SAMPLE_EVERY: Duration = Duration::from_secs(5);
/// How long own memory must stay over the target before the node shrinks.
pub const SHRINK_AFTER: Duration = Duration::from_secs(180);
/// How long own memory must stay under the target before the node grows: shorter than
/// shrinking, since taking free memory hurts no one while it lasts.
pub const GROW_AFTER: Duration = Duration::from_secs(120);
/// Moving layers to the GPU drops every cache, so it waits until no conversation the
/// node caches was used for this long.
pub const IDLE_BEFORE_MOVE: Duration = Duration::from_secs(600);
/// The same for a move that gains a quarter of the trunk or more: worth more than the
/// caches of conversations idle this long.
pub const IDLE_BEFORE_BIG_MOVE: Duration = Duration::from_secs(60);
/// A move to the GPU waits no longer than this for conversations to be idle: then it
/// goes on as soon as no turn is in progress. Layers lent to a long turn too.
pub const MAX_MOVE_WAIT: Duration = Duration::from_secs(1800);
/// GPU memory a call works in, besides the weights, the caches and the coordinator.
pub const GPU_WORK: u64 = 256 << 20;
/// A conversation used this recently may be in the middle of an answer: under the
/// GPU's valve its cache goes after the others.
pub const RECENT_CACHE: Duration = Duration::from_secs(30);
/// Below this much free RAM the node shrinks at once (the PC is about to page).
pub const VALVE_FREE: u64 = 500 << 20;

/// Whether `need` bytes fit in what `meter` leaves past its valve. A meter that cannot
/// read says yes: a refusal would be worse than a try when the machine does not report
/// its memory.
pub fn fits(meter: &dyn Meter, need: u64) -> bool {
    meter
        .free_ram()
        .map_or(true, |free| free >= need + VALVE_FREE)
}
/// After the valve makes the node shrink, it waits this long before it may again: the
/// memory a shrink frees goes only once the turns still using it end, and until then
/// each sample would shed more.
pub const VALVE_PAUSE: Duration = Duration::from_secs(15);
/// The longest the GPU's valve waits for the call in progress to give memory back.
pub const VALVE_WAIT: Duration = Duration::from_secs(5);
/// Deviations up to this share of the target are ignored.
pub const MARGIN: f64 = 0.10;
/// Share of free disk (plus its own) a node may take, and the default share of RAM
/// (`RAM_LIMITS`; the person may set another, [`shares`]).
pub const SHARE: f64 = 0.7;
/// Share of the target an automatic node keeps for caches once the network covers
/// the model (design 5.2.1): pieces the network lacks may take it, duplicates may not.
pub const CACHE_RESERVE: f64 = 0.25;
/// Share of the total memory (of the PC, or of the GPU) a node of fixed layers leaves
/// free whatever its caches take (design 5.2.2).
pub const FIXED_MARGIN: f64 = 0.10;
/// Conversations the ladder reserves caches for, on top of a model's weights, before
/// it chooses the model (the clients that use the network at once).
pub const RESERVED_CONVERSATIONS: u64 = 2;
/// Tokens of context each reserved conversation is given.
pub const RESERVED_TOKENS: u64 = 8192;
/// Overrides [`target`] (tests only): a real-memory budget in bytes.
pub const BUDGET_VAR: &str = "IAMULE_BUDGET_BYTES";

/// Real bytes per piece byte assumed before any has been measured.
pub const DEFAULT_FACTOR_MOE: f64 = 2.5;
/// On a GPU the weights are not repacked: a little over their own size.
pub const DEFAULT_FACTOR_GPU: f64 = 1.2;
/// Dense weights are repacked too: 2.38 measured on Qwen3-4B Q4_K_M.
pub const DEFAULT_FACTOR_DENSE: f64 = 2.4;
/// A measurement over fewer piece bytes than this is mostly noise and is not kept.
const MIN_MEASURED: u64 = 64 << 20;
/// Measured factors are kept within these bounds.
const FACTOR_RANGE: (f64, f64) = (1.0, 5.0);

/// Physical memory free for programs to use, in bytes: `ullAvailPhys` of
/// `GlobalMemoryStatusEx` on Windows, `MemAvailable` of `/proc/meminfo` on Linux, the
/// free pages and those of files of `host_statistics64` on macOS.
pub fn free_ram() -> Result<u64> {
    sys::free_ram()
}

/// The memory this process really takes, in bytes: its working set on Windows
/// (`GetProcessMemoryInfo`), its resident set on Linux (`/proc/self/statm`), its
/// physical footprint on macOS (`proc_pid_rusage`).
pub fn own_ram() -> Result<u64> {
    sys::own_ram()
}

/// Bytes free for this user on the disk that holds `dir`.
pub fn free_disk(dir: &Path) -> Result<u64> {
    sys::free_disk(dir)
}

/// Total physical memory of the machine, in bytes: `ullTotalPhys` of
/// `GlobalMemoryStatusEx` on Windows, `MemTotal` of `/proc/meminfo` on Linux,
/// `hw.memsize` on macOS.
pub fn total_ram() -> Result<u64> {
    sys::total_ram()
}

/// The cache memory of a node of fixed layers (design 5.2.2): what is free plus what
/// its caches already take, less a margin of `FIXED_MARGIN` of the `total` memory.
pub fn fixed_cache_memory(free: u64, caches: u64, total: u64) -> u64 {
    let margin = (total as f64 * FIXED_MARGIN) as u64;
    free.saturating_add(caches).saturating_sub(margin)
}

/// The real memory the node may take: the RAM share of `free + own` ([`shares`]), or
/// `IAMULE_BUDGET_BYTES` when it is set (tests only).
pub fn target(free: u64, own: u64) -> u64 {
    budget_override().unwrap_or_else(|| share(free, own))
}

/// `IAMULE_BUDGET_BYTES`, if it is set to a number of bytes. Unit tests ignore it:
/// they set their own memory and must give the same result whatever the environment.
pub fn budget_override() -> Option<u64> {
    if cfg!(test) {
        return None;
    }
    parse_budget(std::env::var(BUDGET_VAR).ok().as_deref())
}

fn parse_budget(value: Option<&str>) -> Option<u64> {
    value.and_then(|v| v.trim().parse().ok())
}

/// The disk the node's pieces may take: `0.7 × (free + own)`.
pub fn disk_budget(free: u64, own: u64) -> u64 {
    share_of(free, own, SHARE)
}

fn share_of(free: u64, own: u64, fraction: f64) -> u64 {
    (free.saturating_add(own) as f64 * fraction) as u64
}

/// The RAM the node may take: its share of `free + own`.
fn share(free: u64, own: u64) -> u64 {
    share_of(free, own, shares().ram_fraction())
}

/// The part of a GPU's memory a node may take: its share of `free + own`, leaving
/// free no less than 1.5 × `valve_free` whatever the share.
fn gpu_share(free: u64, own: u64, valve_free: u64) -> u64 {
    gpu_share_of(free, own, valve_free, shares().gpu)
}

fn gpu_share_of(free: u64, own: u64, valve_free: u64, percent: u8) -> u64 {
    let total = free.saturating_add(own);
    let left = (u128::from(total) * u128::from(100 - percent.min(100)) / 100) as u64;
    total.saturating_sub(left.max(valve_free + valve_free / 2))
}

/// The shares the person set on the command line, if any (`iamule serve`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShareFlags {
    pub ram: Option<u8>,
    pub gpu: Option<u8>,
}

/// The shares in use and where each came from, with what could not be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChosenShares {
    pub shares: MemoryShares,
    /// Where the RAM share and the GPU share came from: a flag, a variable, the file
    /// or `default`.
    pub from: [&'static str; 2],
    pub warnings: Vec<String>,
}

/// The shares by precedence: the flags, then `IAMULE_RAM_SHARE`/`IAMULE_GPU_SHARE`
/// (read by `var`), then the text of `memory-share.txt`, then the defaults. A value
/// that is not a percent in range is warned about and the next source is used.
pub fn choose_shares(
    flags: ShareFlags,
    var: &dyn Fn(&str) -> Option<String>,
    file: Option<&str>,
) -> ChosenShares {
    let file = file.map(ShareFile::parse).unwrap_or_default();
    let mut warnings: Vec<String> = file
        .warnings
        .iter()
        .map(|why| format!("{MEMORY_SHARE_FILE}: {why}"))
        .collect();
    let mut pick = |flag: Option<(u8, &'static str)>,
                    name: &'static str,
                    limits: &ShareLimits,
                    in_file: Option<u8>| {
        if let Some(chosen) = flag {
            return chosen;
        }
        if let Some(value) = var(name).filter(|v| !v.trim().is_empty()) {
            match limits.parse(&value) {
                Ok(percent) => return (percent, name),
                Err(why) => warnings.push(format!("{name}: {why}")),
            }
        }
        match in_file {
            Some(percent) => (percent, MEMORY_SHARE_FILE),
            None => (limits.default, "default"),
        }
    };
    let (ram, ram_from) = pick(
        flags.ram.map(|percent| (percent, "--ram-share")),
        RAM_SHARE_VAR,
        &RAM_LIMITS,
        file.ram,
    );
    let (gpu, gpu_from) = pick(
        flags.gpu.map(|percent| (percent, "--gpu-share")),
        GPU_SHARE_VAR,
        &GPU_LIMITS,
        file.gpu,
    );
    ChosenShares {
        shares: MemoryShares { ram, gpu },
        from: [ram_from, gpu_from],
        warnings,
    }
}

static SHARES: OnceLock<MemoryShares> = OnceLock::new();

/// The shares in use, chosen once (with no flags unless [`init_shares`] came first).
/// Unit tests always get the defaults: their figures must not depend on the
/// environment or the person's config directory.
pub fn shares() -> MemoryShares {
    if cfg!(test) {
        return MemoryShares::default();
    }
    *SHARES.get_or_init(|| load_shares(ShareFlags::default()))
}

/// Chooses the shares with the command line's `flags`, before anything reads them.
pub fn init_shares(flags: ShareFlags) {
    SHARES.get_or_init(|| load_shares(flags));
}

/// Chooses the shares from the real environment and config file, and logs them.
fn load_shares(flags: ShareFlags) -> MemoryShares {
    let file = iamule_control::config_dir()
        .ok()
        .and_then(|dir| std::fs::read_to_string(dir.join(MEMORY_SHARE_FILE)).ok());
    let chosen = choose_shares(flags, &|name| std::env::var(name).ok(), file.as_deref());
    for why in &chosen.warnings {
        tracing::warn!("{why}; ignored");
    }
    tracing::info!(
        "memory shares: RAM {} % ({}), GPU {} % ({})",
        chosen.shares.ram,
        chosen.from[0],
        chosen.shares.gpu,
        chosen.from[1]
    );
    chosen.shares
}

/// What the node should do about its memory, with the target it aims at (real bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Adjust {
    Hold,
    Grow(u64),
    Shrink(u64),
}

/// Since when own memory has been off target, and which way.
#[derive(Debug, Clone)]
pub struct Hysteresis {
    grow: Duration,
    shrink: Duration,
    /// Under this much free RAM own memory over the target goes at once.
    valve_free: u64,
    /// When the current deviation started, and whether own memory is below target.
    since: Option<(Instant, bool)>,
    /// Free memory is under the valve: said once each time it happens.
    valve: bool,
    /// When the valve last made the node shrink.
    valve_at: Option<Instant>,
    /// The memory it follows: the RAM's, or a GPU's ([`Hysteresis::for_gpu`]).
    kind: MemoryKind,
    /// Whether `IAMULE_BUDGET_BYTES` applies. Tests turn it off with [`Self::sharing`]
    /// so their figures do not depend on an environment variable.
    fixed_budget: bool,
}

/// The memory a [`Hysteresis`] follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemoryKind {
    /// Its target follows `IAMULE_BUDGET_BYTES` when that is set.
    Ram,
    /// Its target is always its share of the GPU's memory.
    Gpu,
}

impl Default for Hysteresis {
    fn default() -> Self {
        Self::new()
    }
}

impl Hysteresis {
    pub fn new() -> Self {
        Self::with_waits(GROW_AFTER, SHRINK_AFTER, VALVE_FREE)
    }

    /// Grows after `grow` of room, shrinks after `shrink` of lack, and at once under
    /// `valve_free` bytes free (tests use short waits, and a valve of 0 where their
    /// memory is a few kilobytes).
    pub fn with_waits(grow: Duration, shrink: Duration, valve_free: u64) -> Self {
        Self {
            grow,
            shrink,
            valve_free,
            since: None,
            valve: false,
            valve_at: None,
            kind: MemoryKind::Ram,
            fixed_budget: true,
        }
    }

    /// The same waits and valve, but always following the RAM share of `free + own`,
    /// whatever `IAMULE_BUDGET_BYTES` says. Tests use it for figures that must
    /// not depend on that environment variable.
    #[cfg(test)]
    pub fn sharing(&self) -> Self {
        Self {
            fixed_budget: false,
            ..Self::with_waits(self.grow, self.shrink, self.valve_free)
        }
    }

    /// The same waits and valve, for the memory of a GPU (design 5.2): its target is
    /// what is free plus what the node takes there, less a headroom (`gpu_share`),
    /// whatever `IAMULE_BUDGET_BYTES` says of the RAM.
    pub fn for_gpu(&self) -> Self {
        Self {
            kind: MemoryKind::Gpu,
            ..Self::with_waits(self.grow, self.shrink, self.valve_free)
        }
    }

    /// The memory the node may take with `free` free and `own` its own: `target`, or
    /// for a GPU always `gpu_share`.
    pub fn target(&self, free: u64, own: u64) -> u64 {
        self.fixed().unwrap_or_else(|| self.share(free, own))
    }

    /// The share of `free + own` this memory may take, by its kind.
    fn share(&self, free: u64, own: u64) -> u64 {
        match self.kind {
            MemoryKind::Ram => share(free, own),
            MemoryKind::Gpu => gpu_share(free, own, self.valve_free),
        }
    }

    /// Which memory it follows, for the log: the RAM's, or a GPU's.
    fn memory(&self) -> &'static str {
        match self.kind {
            MemoryKind::Ram => "RAM",
            MemoryKind::Gpu => "GPU memory",
        }
    }

    /// `IAMULE_BUDGET_BYTES`, if it is set and this memory follows it.
    fn fixed(&self) -> Option<u64> {
        self.fixed_by(budget_override())
    }

    /// `fixed` for a given override, so tests can cover the fixed budget without
    /// setting an environment variable (which unit tests ignore).
    fn fixed_by(&self, over: Option<u64>) -> Option<u64> {
        over.filter(|_| self.kind == MemoryKind::Ram && self.fixed_budget)
    }

    /// Whether `free` is under the valve.
    pub fn short(&self, free: u64) -> bool {
        free < self.valve_free
    }

    /// Whether the last sample found free memory under the valve: a `Shrink` it answered
    /// cannot wait.
    pub fn under_valve(&self) -> bool {
        self.valve
    }

    /// What the sample at `now` called for was put off: the next one calls for it again,
    /// with the memory of then, if it is still off target that way.
    pub fn again(&mut self, now: Instant, adjust: Adjust) {
        let (below, wait) = match adjust {
            Adjust::Hold => return,
            Adjust::Grow(_) => (true, self.grow),
            Adjust::Shrink(_) => (false, self.shrink),
        };
        self.since = now.checked_sub(wait).map(|at| (at, below));
    }

    /// One sample. `Grow`/`Shrink` once own memory has been below/above the target by
    /// more than `MARGIN` of it and more than `band` real bytes (one layer: the largest
    /// trunk piece × factor; 0 before the layout is known) for `grow`/`shrink`; the
    /// deviation then has to last that long again. With less than the valve free
    /// and more held than the target, `Shrink` at once, then `Hold` for `VALVE_PAUSE`
    /// (not with a fixed budget, which does not follow the RAM).
    pub fn sample(&mut self, now: Instant, free: u64, own: u64, band: u64) -> Adjust {
        let fixed = self.fixed();
        let target = fixed.unwrap_or_else(|| self.share(free, own));
        if fixed.is_none() && free < self.valve_free && own > target {
            self.since = None;
            if self
                .valve_at
                .is_some_and(|at| now.saturating_duration_since(at) < VALVE_PAUSE)
            {
                return Adjust::Hold;
            }
            if !std::mem::replace(&mut self.valve, true) {
                tracing::warn!(
                    free_mb = free >> 20,
                    own_mb = own >> 20,
                    valve_mb = self.valve_free >> 20,
                    "free {} under 500 MB: shrinking now",
                    self.memory()
                );
            }
            self.valve_at = Some(now);
            return Adjust::Shrink(target);
        }
        self.valve = false;
        let dead = (target as f64 * MARGIN).max(band as f64);
        let below = if (own as f64) < target as f64 - dead {
            true
        } else if own as f64 > target as f64 + dead {
            false
        } else {
            self.since = None;
            return Adjust::Hold;
        };
        let wait = if below { self.grow } else { self.shrink };
        match self.since {
            Some((start, way)) if way == below => {
                if now.saturating_duration_since(start) < wait {
                    return Adjust::Hold;
                }
                self.since = None;
                if below {
                    Adjust::Grow(target)
                } else {
                    Adjust::Shrink(target)
                }
            }
            _ => {
                self.since = Some((now, below));
                Adjust::Hold
            }
        }
    }
}

/// How much real memory the pieces take: see the top of this file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Footprint {
    /// Own memory with no piece loaded.
    pub baseline: u64,
    /// Real bytes per piece byte.
    pub factor: f64,
    /// The factor is a guess raised by `distrust`, not yet measured again: it limits
    /// what the node takes, but is no reason to let go of what it holds.
    pub guessed: bool,
}

impl Footprint {
    /// Before anything is measured: `baseline` and the default factor for the model.
    pub fn new(baseline: u64, moe: bool) -> Self {
        Self {
            baseline,
            factor: if moe {
                DEFAULT_FACTOR_MOE
            } else {
                DEFAULT_FACTOR_DENSE
            },
            guessed: false,
        }
    }

    /// Before anything is measured, for layers that live on a GPU.
    pub fn on_gpu(baseline: u64) -> Self {
        Self {
            baseline,
            factor: DEFAULT_FACTOR_GPU,
            guessed: false,
        }
    }

    /// The piece bytes that fit in `target` real bytes next to `sessions` bytes of caches.
    pub fn piece_budget(&self, target: u64, sessions: u64) -> u64 {
        let room = target
            .saturating_sub(self.baseline)
            .saturating_sub(sessions);
        (room as f64 / self.factor) as u64
    }

    /// [`Footprint::piece_budget`] that leaves every piece byte its cache: each takes
    /// `cache_per_piece` real bytes of cache besides its `factor`, and the `sessions`
    /// bytes of caches alive count inside that reserve, not on top of it (the budget is
    /// the smaller of the two readings).
    pub fn piece_budget_reserving(&self, target: u64, sessions: u64, cache_per_piece: f64) -> u64 {
        let room = target.saturating_sub(self.baseline);
        let reserved = room as f64 / (self.factor + cache_per_piece);
        let next_to_sessions = room.saturating_sub(sessions) as f64 / self.factor;
        reserved.min(next_to_sessions) as u64
    }

    /// The piece bytes a node has room for: of `ram` real bytes less the `coordinator`'s,
    /// which are not for pieces ([`Footprint::piece_budget_reserving`]), plus the `gpu`
    /// bytes of its own GPU.
    pub fn node_room(
        &self,
        ram: u64,
        coordinator: u64,
        sessions: u64,
        cache_per_piece: f64,
        gpu: u64,
    ) -> u64 {
        let ram = ram.saturating_sub(coordinator);
        (self.piece_budget_reserving(ram, sessions, cache_per_piece)).saturating_add(gpu)
    }

    /// The piece bytes that fit in `target` real bytes, judged by what the node takes
    /// (`own`) with `held` piece bytes: what it holds and what the rest of the target
    /// holds at the factor, or less what own memory is over it. Unlike
    /// [`Footprint::piece_budget`] it needs no baseline nor a measured factor: whatever
    /// else the node takes is in `own` (a GPU's: its context, its libraries' scratch
    /// memory and the caches of the layers it runs).
    pub fn room(&self, target: u64, own: u64, held: u64) -> u64 {
        let rest = (target as f64 - own as f64) / self.factor;
        (held as f64 + rest).max(0.0) as u64
    }

    /// The real memory left for caches in `target` next to the process and `pieces`
    /// piece bytes: the cache memory of an automatic node.
    pub fn cache_memory(&self, target: u64, pieces: u64) -> u64 {
        target
            .saturating_sub(self.baseline)
            .saturating_sub(self.real(pieces))
    }

    /// The real memory `pieces` piece bytes are expected to take.
    pub fn real(&self, pieces: u64) -> u64 {
        (pieces as f64 * self.factor) as u64
    }

    /// A load was cancelled because memory ran short while it landed: the factor is
    /// taken to be half as much again (within bounds) until the next measurement.
    pub fn distrust(&mut self) {
        self.factor = (self.factor * 1.5).clamp(FACTOR_RANGE.0, FACTOR_RANGE.1);
        self.guessed = true;
    }

    /// Learns the factor from a measurement: own memory `own`, with `sessions` bytes of
    /// caches and `pieces` piece bytes loaded (and warmed up). Too small a load says
    /// little and is ignored; the factor stays within bounds.
    pub fn observe(&mut self, own: u64, sessions: u64, pieces: u64) {
        if pieces < MIN_MEASURED {
            return;
        }
        let real = own.saturating_sub(self.baseline).saturating_sub(sessions);
        self.factor = (real as f64 / pieces as f64).clamp(FACTOR_RANGE.0, FACTOR_RANGE.1);
        self.guessed = false;
    }
}

/// Where the node reads its memory and disk from (the system, or a test's numbers).
pub trait Meter: Send + Sync {
    fn free_ram(&self) -> Result<u64>;
    fn own_ram(&self) -> Result<u64>;
    fn free_disk(&self, dir: &Path) -> Result<u64>;
    /// All the memory there is, free or not.
    fn total_ram(&self) -> Result<u64>;
    /// Gives back what the node reserved of it and does not use.
    fn release(&self) {}
}

/// Whether the memory readings last failed, so that is said once, not at every
/// sample, and so is their coming back.
#[derive(Default)]
pub struct Unreadable(bool);

impl Unreadable {
    /// What `readings` read, or `None`; `meanwhile` says what the node does
    /// while they fail.
    pub fn check<T>(&mut self, readings: Result<T>, meanwhile: &str) -> Option<T> {
        match readings {
            Ok(read) => {
                if std::mem::take(&mut self.0) {
                    tracing::info!("the memory can be read again");
                }
                Some(read)
            }
            Err(e) => {
                if !std::mem::replace(&mut self.0, true) {
                    tracing::warn!("cannot read the memory, so {meanwhile}: {e:#}");
                }
                None
            }
        }
    }
}

/// The memory of the GPU a node's layers live on (all of them, or the first ones of a
/// mixed node). What the node takes is what has gone from the GPU since it started, so
/// memory another program takes there counts against the node, which then lets go: the
/// PC comes first.
pub struct Gpu {
    device: GpuDevice,
    /// Free memory of the GPU when the node started, before it loaded anything.
    free_at_start: u64,
}

/// Where a [`Gpu`] reads its memory: candle's CUDA device, or the ggml device (Vulkan
/// or CUDA) the dense trunk runs on while candle computes on the CPU.
enum GpuDevice {
    Candle(candle_core::Device),
    Ggml(&'static iamule_model::ggml::Gpu),
}

impl Gpu {
    /// `None` if `device` is not a GPU.
    pub fn new(device: &candle_core::Device) -> Result<Option<Self>> {
        Ok(iamule_model::gpu_memory(device)?.map(|(free, _)| Self {
            device: GpuDevice::Candle(device.clone()),
            free_at_start: free,
        }))
    }

    /// The ggml device this process loaded, if it has its own memory: an integrated
    /// GPU shares the RAM, which the node follows already.
    pub fn ggml() -> Option<Self> {
        let gpu = iamule_model::ggml::get().filter(|gpu| !gpu.is_integrated())?;
        Some(Self {
            device: GpuDevice::Ggml(gpu),
            free_at_start: gpu.memory().0,
        })
    }

    /// Free and total memory of the GPU.
    fn memory(&self) -> Result<(u64, u64)> {
        match &self.device {
            GpuDevice::Candle(device) => {
                iamule_model::gpu_memory(device)?.context("the device is not a GPU")
            }
            GpuDevice::Ggml(gpu) => Ok(gpu.memory()),
        }
    }

    fn free(&self) -> Result<u64> {
        Ok(self.memory()?.0)
    }
}

impl Meter for Gpu {
    /// The pool keeps what a call freed (candle's; ggml's buffers are its own).
    fn release(&self) {
        if matches!(self.device, GpuDevice::Candle(_)) {
            iamule_model::cuda::trim_memory_pool();
        }
    }
    fn free_ram(&self) -> Result<u64> {
        self.free()
    }
    fn own_ram(&self) -> Result<u64> {
        Ok(self.free_at_start.saturating_sub(self.free()?))
    }
    fn free_disk(&self, dir: &Path) -> Result<u64> {
        free_disk(dir)
    }
    fn total_ram(&self) -> Result<u64> {
        Ok(self.memory()?.1)
    }
}

/// The meter of a node of fixed layers, whose caches live where its layers do: the
/// GPU's memory if `gpu` (`Gpu::new` of their device) is one, the PC's otherwise. A
/// GPU whose memory cannot be read falls back to the PC's, with a warning: the node
/// starts all the same, as it did before it measured its memory.
pub fn fixed_meter(gpu: Result<Option<Gpu>>) -> Arc<dyn Meter> {
    match gpu {
        Ok(Some(gpu)) => Arc::new(gpu),
        Ok(None) => Arc::new(System),
        Err(e) => {
            tracing::warn!(
                "cannot read the GPU's memory, so the caches follow the PC's instead: {e:#}"
            );
            Arc::new(System)
        }
    }
}

/// The machine this runs on.
pub struct System;

impl Meter for System {
    fn free_ram(&self) -> Result<u64> {
        free_ram()
    }
    fn own_ram(&self) -> Result<u64> {
        own_ram()
    }
    fn free_disk(&self, dir: &Path) -> Result<u64> {
        free_disk(dir)
    }
    fn total_ram(&self) -> Result<u64> {
        total_ram()
    }
}

/// The machine this runs on, as if all its memory were free: the nodes `bench`
/// starts measure speed, in the same process as the client, so they keep every
/// cache instead of leaving the PC its margin (with the 4B, the client and the
/// draft in one process on a 16 GB PC, that margin left no room for caches and
/// broke the measurement).
pub struct Roomy;

impl Meter for Roomy {
    fn free_ram(&self) -> Result<u64> {
        total_ram()
    }
    fn own_ram(&self) -> Result<u64> {
        own_ram()
    }
    fn free_disk(&self, dir: &Path) -> Result<u64> {
        free_disk(dir)
    }
    fn total_ram(&self) -> Result<u64> {
        total_ram()
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    use anyhow::{Result, bail};

    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        // `GetProcessMemoryInfo` of psapi, exported by kernel32 since Windows 7.
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            size: u32,
        ) -> i32;
        fn GetDiskFreeSpaceExW(
            directory: *const u16,
            free_to_caller: *mut u64,
            total: *mut u64,
            total_free: *mut u64,
        ) -> i32;
    }

    pub fn free_ram() -> Result<u64> {
        Ok(status()?.avail_phys)
    }

    pub fn total_ram() -> Result<u64> {
        Ok(status()?.total_phys)
    }

    fn status() -> Result<MemoryStatusEx> {
        let mut status = MemoryStatusEx {
            length: size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        // SAFETY: `status` is a MEMORYSTATUSEX with its length set, alive for the call.
        if unsafe { GlobalMemoryStatusEx(&raw mut status) } == 0 {
            bail!(
                "GlobalMemoryStatusEx failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(status)
    }

    pub fn own_ram() -> Result<u64> {
        let mut counters = ProcessMemoryCounters {
            cb: size_of::<ProcessMemoryCounters>() as u32,
            ..Default::default()
        };
        // SAFETY: the pseudo handle is always valid; `counters` is a
        // PROCESS_MEMORY_COUNTERS of the size passed, alive for the call.
        let ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &raw mut counters, counters.cb) };
        if ok == 0 {
            bail!(
                "GetProcessMemoryInfo failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(counters.working_set_size as u64)
    }

    pub fn free_disk(dir: &Path) -> Result<u64> {
        let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
        let mut free = 0u64;
        // SAFETY: `wide` is NUL-terminated and outlives the call; the null
        // pointers are optional outputs.
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &raw mut free,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            bail!(
                "GetDiskFreeSpaceExW({}) failed: {}",
                dir.display(),
                std::io::Error::last_os_error()
            );
        }
        Ok(free)
    }
}

/// Free disk space on Linux and macOS (`statvfs`).
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod disk {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    use anyhow::{Result, bail};

    /// Bytes free for this user on the disk that holds `dir`.
    pub fn free(dir: &Path) -> Result<u64> {
        let path = CString::new(dir.as_os_str().as_bytes())?;
        // SAFETY: an all-zero statvfs is a valid value to be overwritten.
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: `path` is NUL-terminated and `stat` is writable, both alive for the call.
        if unsafe { libc::statvfs(path.as_ptr(), &mut stat) } != 0 {
            bail!(
                "statvfs({}) failed: {}",
                dir.display(),
                std::io::Error::last_os_error()
            );
        }
        Ok(stat.f_bavail as u64 * stat.f_frsize as u64)
    }
}

#[cfg(target_os = "linux")]
mod sys {
    use std::path::Path;

    use anyhow::{Context, Result, bail};

    pub fn free_ram() -> Result<u64> {
        meminfo("MemAvailable")
    }

    pub fn total_ram() -> Result<u64> {
        meminfo("MemTotal")
    }

    /// The line `key` of `/proc/meminfo`, in bytes.
    fn meminfo(key: &str) -> Result<u64> {
        let text = std::fs::read_to_string("/proc/meminfo").context("reading /proc/meminfo")?;
        let kib: u64 = text
            .lines()
            .find_map(|line| line.strip_prefix(key)?.strip_prefix(':'))
            .and_then(|rest| rest.trim().trim_end_matches("kB").trim().parse().ok())
            .with_context(|| format!("no {key} in /proc/meminfo"))?;
        Ok(kib * 1024)
    }

    pub fn own_ram() -> Result<u64> {
        let text =
            std::fs::read_to_string("/proc/self/statm").context("reading /proc/self/statm")?;
        let pages: u64 = text
            .split_whitespace()
            .nth(1)
            .and_then(|n| n.parse().ok())
            .context("no resident size in /proc/self/statm")?;
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 {
            bail!("the page size is unknown");
        }
        Ok(pages * page as u64)
    }

    pub fn free_disk(dir: &Path) -> Result<u64> {
        super::disk::free(dir)
    }
}

#[cfg(target_os = "macos")]
mod sys {
    use std::ffi::CStr;
    use std::path::Path;
    use std::sync::OnceLock;

    use anyhow::{Result, bail};

    /// What the system can give without compressing or swapping: the free pages, those
    /// of files and the purgeable ones. The inactive pages are no measure of it: macOS
    /// keeps about half of the memory in use there, much of it of running programs.
    pub fn free_ram() -> Result<u64> {
        // SAFETY: an all-zero vm_statistics64 is a valid value to be overwritten.
        let mut stats: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
        let mut count = libc::HOST_VM_INFO64_COUNT;
        // SAFETY: `stats` is writable and `count` is its size in `integer_t`s.
        let status = unsafe {
            libc::host_statistics64(
                host(),
                libc::HOST_VM_INFO64,
                (&raw mut stats).cast(),
                &mut count,
            )
        };
        if status != libc::KERN_SUCCESS {
            bail!("host_statistics64 failed: {status}");
        }
        // The speculative pages are counted both as free and as pages of files.
        let free = u64::from(stats.free_count).saturating_sub(stats.speculative_count.into());
        let pages = free + u64::from(stats.external_page_count) + u64::from(stats.purgeable_count);
        // Not sysconf: under Rosetta it gives the 4 KiB pages of Intel, and these are
        // the system's.
        Ok(pages * sysctl(c"vm.pagesize")?)
    }

    /// The port of this machine, asked for once: each call to `mach_host_self` takes
    /// one more reference to it.
    fn host() -> libc::mach_port_t {
        static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
        // SAFETY: mach_host_self has no preconditions.
        #[allow(deprecated)] // libc points to the mach2 crate.
        *HOST.get_or_init(|| unsafe { libc::mach_host_self() })
    }

    pub fn total_ram() -> Result<u64> {
        sysctl(c"hw.memsize")
    }

    /// The number `name` of the system, of 4 or 8 bytes (every Mac is little-endian).
    fn sysctl(name: &CStr) -> Result<u64> {
        let mut value = 0u64;
        let mut size = size_of::<u64>();
        // SAFETY: `name` is NUL-terminated, and `value` is writable and `size` long.
        let status = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&raw mut value).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if status != 0 {
            bail!(
                "sysctl {name:?} failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(value)
    }

    /// The physical footprint: unlike the resident size, it still counts the pages of
    /// this process that the system compressed.
    pub fn own_ram() -> Result<u64> {
        // SAFETY: an all-zero rusage_info_v2 is a valid value to be overwritten.
        let mut usage: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
        // SAFETY: `usage` is writable and of the version asked for.
        let status = unsafe {
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V2,
                (&raw mut usage).cast(),
            )
        };
        if status != 0 {
            bail!(
                "proc_pid_rusage failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(usage.ri_phys_footprint)
    }

    pub fn free_disk(dir: &Path) -> Result<u64> {
        super::disk::free(dir)
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
mod sys {
    use std::path::Path;

    use anyhow::{Result, bail};

    pub fn free_ram() -> Result<u64> {
        bail!("free memory is not known on this system")
    }

    pub fn total_ram() -> Result<u64> {
        bail!("total memory is not known on this system")
    }

    pub fn own_ram() -> Result<u64> {
        bail!("own memory is not known on this system")
    }

    pub fn free_disk(_: &Path) -> Result<u64> {
        bail!("free disk is not known on this system")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gpu_keeps_only_a_headroom_free() {
        const GB: u64 = 1 << 30;
        let gpu = Hysteresis::new().for_gpu();
        // An 8 GB card with 2.8 GB free and 3.8 GB the node's: 750 MB stay free,
        // not the RAM's 30 % (2 GB).
        let (free, own) = (2_800 << 20, 3_800 << 20);
        assert_eq!(gpu.target(free, own), free + own - VALVE_FREE * 3 / 2);
        assert!(gpu.target(free, own) > share(free, own) + GB);
        // A large card keeps 10 % of it.
        assert_eq!(gpu.target(20 * GB, 4 * GB), 24 * GB - 24 * GB / 10);
        // The RAM keeps its rule.
        assert_eq!(
            Hysteresis::new().sharing().target(free, own),
            share(free, own)
        );
    }

    const GB: u64 = 1 << 30;

    fn vars(pairs: &[(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        let pairs = pairs.to_vec();
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn unit_tests_use_the_default_shares() {
        assert_eq!(shares(), MemoryShares::default());
        assert_eq!(shares(), MemoryShares { ram: 70, gpu: 90 });
    }

    #[test]
    fn shares_come_from_flags_then_variables_then_the_file() {
        let file = Some("ram=40\ngpu=60\n");
        let none = vars(&[]);
        let chosen = choose_shares(ShareFlags::default(), &none, file);
        assert_eq!(chosen.shares, MemoryShares { ram: 40, gpu: 60 });
        assert_eq!(chosen.from, [MEMORY_SHARE_FILE; 2]);

        let env = vars(&[(RAM_SHARE_VAR, "80"), (GPU_SHARE_VAR, " 95 ")]);
        let chosen = choose_shares(ShareFlags::default(), &env, file);
        assert_eq!(chosen.shares, MemoryShares { ram: 80, gpu: 95 });
        assert_eq!(chosen.from, [RAM_SHARE_VAR, GPU_SHARE_VAR]);

        let flags = ShareFlags {
            ram: Some(50),
            gpu: None,
        };
        let chosen = choose_shares(flags, &env, file);
        assert_eq!(chosen.shares, MemoryShares { ram: 50, gpu: 95 });
        assert_eq!(chosen.from, ["--ram-share", GPU_SHARE_VAR]);
        assert!(chosen.warnings.is_empty(), "{:?}", chosen.warnings);

        let chosen = choose_shares(ShareFlags::default(), &none, None);
        assert_eq!(chosen.shares, MemoryShares::default());
        assert_eq!(chosen.from, ["default"; 2]);
    }

    #[test]
    fn a_bad_variable_or_line_is_warned_about_and_the_next_source_used() {
        let env = vars(&[(RAM_SHARE_VAR, "99"), (GPU_SHARE_VAR, "much")]);
        let chosen = choose_shares(ShareFlags::default(), &env, Some("ram=45\ngpu=10\n"));
        assert_eq!(chosen.shares, MemoryShares { ram: 45, gpu: 90 });
        assert_eq!(chosen.from, [MEMORY_SHARE_FILE, "default"]);
        assert_eq!(chosen.warnings.len(), 3, "{:?}", chosen.warnings);
        assert!(chosen.warnings.iter().any(|w| w.starts_with(RAM_SHARE_VAR)));
        assert!(
            chosen
                .warnings
                .iter()
                .any(|w| w.starts_with(MEMORY_SHARE_FILE))
        );
        // An empty variable counts as unset, without a warning.
        let env = vars(&[(RAM_SHARE_VAR, "")]);
        let chosen = choose_shares(ShareFlags::default(), &env, None);
        assert_eq!(chosen.shares.ram, 70);
        assert!(chosen.warnings.is_empty());
    }

    #[test]
    fn the_shares_set_the_targets() {
        assert_eq!(share_of(10 * GB, 0, 0.4), 4 * GB);
        // A GPU at 50 % keeps half of it free; at 95 % the valve floor still holds.
        assert_eq!(gpu_share_of(6 * GB, 2 * GB, VALVE_FREE, 50), 4 * GB);
        let small = gpu_share_of(4 * GB, 0, VALVE_FREE, 95);
        assert_eq!(small, 4 * GB - VALVE_FREE * 3 / 2);
        let large = gpu_share_of(40 * GB, 0, VALVE_FREE, 95);
        assert_eq!(large, 38 * GB);
    }

    #[test]
    fn share_leaves_30_percent_of_free_plus_own() {
        assert_eq!(share(10 * GB, 0), 7 * GB);
        assert_eq!(share(6 * GB, 4 * GB), 7 * GB);
        assert_eq!(share(0, 0), 0);
        assert_eq!(disk_budget(80 * GB, 20 * GB), 70 * GB);
    }

    #[test]
    fn a_reserving_budget_leaves_each_piece_its_cache() {
        let footprint = Footprint {
            baseline: 0,
            factor: 2.0,
            guessed: false,
        };
        // Each piece byte takes 2 real bytes and 1 more of cache: 12 GB hold 4 GB.
        assert_eq!(footprint.piece_budget_reserving(12 * GB, 0, 1.0), 4 * GB);
        // Caches alive count inside the reserve: 10 GB of them leave 2 GB for pieces.
        assert_eq!(footprint.piece_budget_reserving(12 * GB, 10 * GB, 1.0), GB);
        // No reserve, no caches: as the plain budget.
        assert_eq!(
            footprint.piece_budget_reserving(12 * GB, 0, 0.0),
            footprint.piece_budget(12 * GB, 0)
        );
        assert_eq!(footprint.piece_budget_reserving(GB, 2 * GB, 1.0), 0);
    }

    /// Samples every 5 s from `start`, with `free` and `own` given per sample and no
    /// band; what each sample answered.
    fn run(h: &mut Hysteresis, start: Instant, samples: &[(u64, u64)]) -> Vec<Adjust> {
        run_with_band(h, start, samples, 0)
    }

    fn run_with_band(
        h: &mut Hysteresis,
        start: Instant,
        samples: &[(u64, u64)],
        band: u64,
    ) -> Vec<Adjust> {
        samples
            .iter()
            .enumerate()
            .map(|(i, &(free, own))| h.sample(start + SAMPLE_EVERY * i as u32, free, own, band))
            .collect()
    }

    /// The sample that falls `after` the first one.
    fn at(after: Duration) -> usize {
        (after.as_secs() / SAMPLE_EVERY.as_secs()) as usize
    }

    /// Too much held: 1 GB free (above the valve) and 7 GB own, a target of 5.6 GB.
    const LACK: (u64, u64) = (GB, 7 * GB);
    /// Room: 10 GB free and 1 GB own, a target of 7.7 GB.
    const ROOM: (u64, u64) = (10 * GB, GB);

    #[test]
    fn small_wobbles_do_not_trigger() {
        let start = Instant::now();
        // own = 7 GB against a target of 0.7 × (free + 7): within 10 % while free
        // stays between about 2.1 GB and 4.1 GB, however long it wobbles.
        let wobble: Vec<(u64, u64)> = (0..100)
            .map(|i| ([2560, 4096, 3072, 3584, 2200][i % 5] << 20, 7 * GB))
            .collect();
        let mut h = Hysteresis::new().sharing();
        assert!(
            run(&mut h, start, &wobble)
                .iter()
                .all(|a| *a == Adjust::Hold)
        );

        // Big swings that never last the wait do not trigger either: a program opened
        // and closed again, or freed and taken back.
        let mut swings = Vec::new();
        for _ in 0..6 {
            swings.extend([LACK; 20]); // 100 s too high
            swings.extend([(3 * GB, 7 * GB); 2]); // back
            swings.extend([ROOM; 20]); // 100 s too low
            swings.extend([(3 * GB, 7 * GB); 2]);
        }
        let mut h = Hysteresis::new().sharing();
        assert!(
            run(&mut h, start, &swings)
                .iter()
                .all(|a| *a == Adjust::Hold)
        );
    }

    #[test]
    fn a_lack_of_memory_shrinks_only_after_three_minutes() {
        let start = Instant::now();
        let mut h = Hysteresis::new().sharing();
        let due = at(SHRINK_AFTER);
        let got = run(&mut h, start, &vec![LACK; due + 2]);
        assert!(got[..due].iter().all(|a| *a == Adjust::Hold), "{got:?}");
        assert_eq!(got[due], Adjust::Shrink(share(LACK.0, LACK.1)));
        // Having acted, it waits the whole time again.
        assert_eq!(got[due + 1], Adjust::Hold);
        // A short return to target restarts the count.
        let mut h = Hysteresis::new().sharing();
        let mut samples = vec![LACK; due - 1];
        samples.push((3 * GB, 7 * GB));
        samples.extend(vec![LACK; due + 1]);
        let got = run(&mut h, start, &samples);
        assert!(got[..2 * due].iter().all(|a| *a == Adjust::Hold), "{got:?}");
        assert_eq!(got[2 * due], Adjust::Shrink(share(LACK.0, LACK.1)));
    }

    #[test]
    fn room_grows_only_after_two_minutes() {
        let start = Instant::now();
        let mut h = Hysteresis::new().sharing();
        let due = at(GROW_AFTER);
        let got = run(&mut h, start, &vec![ROOM; due + 2]);
        assert!(got[..due].iter().all(|a| *a == Adjust::Hold), "{got:?}");
        assert_eq!(got[due], Adjust::Grow(share(ROOM.0, ROOM.1)));
        assert_eq!(got[due + 1], Adjust::Hold);
    }

    #[test]
    fn under_500_mb_free_the_node_shrinks_at_once() {
        let start = Instant::now();
        let mut h = Hysteresis::new().sharing();
        let (free, own) = (VALVE_FREE - (100 << 20), 7 * GB);
        let got = run(&mut h, start, &[(free, own); 3]);
        assert_eq!(got[0], Adjust::Shrink(share(free, own)));
        // Little free but less held than the target: nothing to give back.
        let mut h = Hysteresis::new().sharing();
        let got = run(&mut h, start, &[(free, 100 << 20); 3]);
        assert_eq!(got, vec![Adjust::Hold; 3]);
        // Even inside the band.
        let mut h = Hysteresis::new().sharing();
        let got = run_with_band(&mut h, start, &[(free, own)], 10 * GB);
        assert_eq!(got, vec![Adjust::Shrink(share(free, own))]);
    }

    /// What a shrink frees goes only once the turns using it end: meanwhile own memory
    /// stays the same, and the valve waits before it sheds more.
    #[test]
    fn the_valve_pauses_between_shrinks() {
        let start = Instant::now();
        let (free, own) = (VALVE_FREE - (100 << 20), 7 * GB);
        let pause = at(VALVE_PAUSE);
        let mut h = Hysteresis::new().sharing();
        let got = run(&mut h, start, &vec![(free, own); 2 * pause + 1]);
        let shrink = Adjust::Shrink(share(free, own));
        let shrinks: Vec<usize> = (0..got.len()).filter(|&i| got[i] == shrink).collect();
        assert_eq!(shrinks, vec![0, pause, 2 * pause], "{got:?}");
        assert!(got.iter().all(|a| *a == shrink || *a == Adjust::Hold));
    }

    #[test]
    fn leaving_the_valve_starts_the_shrink_wait_from_zero() {
        let start = Instant::now();
        let mut h = Hysteresis::new().sharing();
        let mut samples = vec![(VALVE_FREE - (100 << 20), 7 * GB); 3];
        samples.extend(vec![LACK; at(SHRINK_AFTER) + 1]);
        let got = run(&mut h, start, &samples);
        let due = 3 + at(SHRINK_AFTER);
        assert!(got[1..due].iter().all(|a| *a == Adjust::Hold), "{got:?}");
        assert_eq!(got[due], Adjust::Shrink(share(LACK.0, LACK.1)));
    }

    #[test]
    fn a_deviation_within_one_layer_holds() {
        let start = Instant::now();
        // 1.5 GB free and 7 GB own: a target of 5.95 GB, 1.05 GB under own (more
        // than 10 %), but less than a layer of 1.2 GB.
        let (free, own) = (1536 << 20, 7 * GB);
        let samples = vec![(free, own); at(SHRINK_AFTER) * 3];
        let mut h = Hysteresis::new().sharing();
        let got = run_with_band(&mut h, start, &samples, 1200 << 20);
        assert!(got.iter().all(|a| *a == Adjust::Hold), "{got:?}");
        // Without the band the same deviation shrinks.
        let mut h = Hysteresis::new().sharing();
        let got = run(&mut h, start, &samples);
        assert!(got.contains(&Adjust::Shrink(share(free, own))), "{got:?}");
    }

    #[test]
    fn a_deviation_that_flips_restarts_the_wait() {
        let start = Instant::now();
        let ninety = at(Duration::from_secs(90));
        let mut samples = vec![ROOM; ninety];
        samples.extend(vec![LACK; ninety]);
        let due = 2 * ninety + at(GROW_AFTER);
        samples.extend(vec![ROOM; due + 1 - 2 * ninety]);
        let mut h = Hysteresis::new().sharing();
        let got = run(&mut h, start, &samples);
        assert!(got[..due].iter().all(|a| *a == Adjust::Hold), "{got:?}");
        assert_eq!(got[due], Adjust::Grow(share(ROOM.0, ROOM.1)));
    }

    #[test]
    fn the_footprint_turns_real_memory_into_piece_bytes() {
        let mut f = Footprint::new(100 << 20, true);
        assert_eq!(f.factor, DEFAULT_FACTOR_MOE);
        assert_eq!(Footprint::new(0, false).factor, DEFAULT_FACTOR_DENSE);
        // (3 GB − 100 MB − 400 MB) / 2.5
        let budget = f.piece_budget(3 * GB, 400 << 20);
        assert_eq!(budget, ((3 * GB - (500 << 20)) as f64 / 2.5) as u64);
        // Less than the baseline and the caches: nothing fits.
        assert_eq!(f.piece_budget(300 << 20, 400 << 20), 0);
        assert_eq!(f.real(GB), (2.5 * GB as f64) as u64);

        // 2 GB of pieces seen taking 4.6 GB besides the baseline and the caches.
        f.observe(
            (100 << 20) + (200 << 20) + 4600 * (1 << 20),
            200 << 20,
            2000 << 20,
        );
        assert!((f.factor - 2.3).abs() < 1e-9, "{}", f.factor);
        // A tiny load is noise and is not kept.
        f.observe(10 * GB, 0, 1 << 20);
        assert!((f.factor - 2.3).abs() < 1e-9, "{}", f.factor);
        // Nonsense (the OS trimmed the working set to nothing) stays within bounds.
        f.observe(100 << 20, 0, GB);
        assert_eq!(f.factor, 1.0);
        f.observe(100 * GB, 0, GB);
        assert_eq!(f.factor, 5.0);
    }

    /// The room is what is held and what the rest of the target holds at the factor:
    /// less by what own memory is over the target, and never below nothing.
    #[test]
    fn the_room_follows_what_the_node_takes() {
        let gpu = Footprint::on_gpu(0);
        let near = |got: u64, want: u64| assert!(got.abs_diff(want) <= 1, "{got} for {want}");
        near(gpu.room(12_000, 0, 0), 10_000);
        // Its context and scratch memory take 600 besides 1000 piece bytes at 1.2.
        near(gpu.room(24_000, 1_800, 1_000), 19_500);
        near(gpu.room(12_000, 18_000, 10_000), 5_000);
        assert_eq!(gpu.room(12_000, 36_000, 10_000), 0);
    }

    #[test]
    fn a_cancelled_load_raises_the_factor_within_bounds() {
        let mut f = Footprint::new(0, false);
        f.distrust();
        assert!((f.factor - 3.6).abs() < 1e-9, "{}", f.factor);
        f.distrust();
        assert_eq!(f.factor, 5.0);
    }

    #[test]
    fn a_fixed_node_keeps_a_margin_of_the_total_memory() {
        // 16 GB in all: 1.6 GB stay free whatever the caches take.
        let total = 16 * GB;
        let margin = (total as f64 * FIXED_MARGIN) as u64;
        assert_eq!(fixed_cache_memory(4 * GB, GB, total), 5 * GB - margin);
        assert_eq!(fixed_cache_memory(GB, 0, total), 0);
        assert_eq!(fixed_cache_memory(GB, GB, total), 2 * GB - margin);
        assert_eq!(fixed_cache_memory(u64::MAX, GB, total), u64::MAX - margin);
    }

    /// Layers on the CPU, or on a GPU whose memory cannot be read, follow the PC's
    /// memory: the node starts all the same.
    #[test]
    fn a_fixed_node_without_gpu_readings_follows_the_pc() {
        let pc = total_ram().unwrap();
        let unreadable = fixed_meter(Err(anyhow::anyhow!("mem_get_info failed")));
        assert_eq!(unreadable.total_ram().unwrap(), pc);
        assert_eq!(fixed_meter(Ok(None)).total_ram().unwrap(), pc);
    }

    #[test]
    fn the_budget_override_is_a_number_of_bytes() {
        assert_eq!(parse_budget(None), None);
        assert_eq!(parse_budget(Some(" 3000000000 ")), Some(3_000_000_000));
        assert_eq!(parse_budget(Some("3 GB")), None);
        // The hysteresis the tests use does not read it, whatever is set outside.
        let h = Hysteresis::new().sharing();
        assert_eq!(h.fixed(), None);
        assert_eq!(h.target(10 * GB, 0), share(10 * GB, 0));
    }

    /// With an override, only a RAM hysteresis that follows it takes the fixed
    /// budget; a GPU's and a sharing one keep their share.
    #[test]
    fn a_fixed_budget_applies_to_a_ram_hysteresis_only() {
        let ram = Hysteresis::new();
        assert_eq!(ram.fixed_by(Some(5 * GB)), Some(5 * GB));
        assert_eq!(ram.fixed_by(None), None);
        assert_eq!(ram.for_gpu().fixed_by(Some(5 * GB)), None);
        assert_eq!(ram.sharing().fixed_by(Some(5 * GB)), None);
    }

    #[test]
    fn the_machine_reports_its_memory_and_disk() {
        let free = free_ram().unwrap();
        let own = own_ram().unwrap();
        assert!(free > 0 && own > 0, "free {free}, own {own}");
        let total = total_ram().unwrap();
        assert!(total > free && total > own, "total {total}");
        // This test process takes more than a megabyte and less than the machine.
        assert!(own > 1 << 20 && own < 1 << 40, "own {own}");
        // A few megabytes allocated and touched show up in the working set. It is the
        // working set of the whole process, where the tests running beside this one
        // may free memory meanwhile: one of a few tries has to see all the growth.
        let mut seen = Vec::new();
        let grew = (0..5).any(|_| {
            let before = own_ram().unwrap();
            let block = vec![1u8; 256 << 20];
            std::hint::black_box(&block);
            let after = own_ram().unwrap();
            seen.push((before, after));
            after >= before + (200 << 20)
        });
        assert!(grew, "(before, after) of each try: {seen:?}");
        let disk = free_disk(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
        assert!(disk > 0);
    }
}
