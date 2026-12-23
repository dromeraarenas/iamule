//! The model ladder: which model the network serves.
//!
//! The ladder runs from the most capable model to the least (rung 0 first). Every
//! node and every client applies the same rule to the same announcements: the
//! network serves the most capable rung whose memory, offered by the nodes that
//! accept it, covers what the rung needs with a margin: a wider one to choose a
//! rung ([`LADDER_UP_MARGIN`]) than to keep the rung served ([`LADDER_MARGIN`]),
//! so offers near a threshold do not move it up and down. A [`Choice`] adds the
//! waits that keep the network from changing models on noise, and makes a node
//! that arrives join the model most nodes serve rather than split the network.
//!
//! Everything is in piece bytes, the one unit in which the memories of a node add
//! up whatever factor each takes: a node offers the piece bytes its memory lets it
//! hold (caches in use not taken off), and a model needs the bytes of the pieces
//! nodes serve. Pure: the clock is passed in.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use clap::ValueEnum;
use iamule_net::OFFER_UNIT;

use iamule_model::PieceId;

use crate::manifest::Manifest;
use crate::memory::{Footprint, RESERVED_CONVERSATIONS, RESERVED_TOKENS};
use crate::models::ModelId;

/// The rung served is kept while its acceptors offer this many times what it
/// needs: the margin covers the caches.
pub const LADDER_MARGIN: f64 = 1.15;
/// Any other rung is chosen only when its acceptors offer this many times what it
/// needs: offers just over [`LADDER_MARGIN`] may not cover a model once nodes
/// take it, and the gap keeps the network from moving up and straight down.
pub const LADDER_UP_MARGIN: f64 = 1.30;
/// The current rung must not fit this long before a node moves down.
pub const DOWN_AFTER: Duration = Duration::from_secs(300);
/// A more capable rung must fit this long before a node moves up.
pub const UP_AFTER: Duration = Duration::from_secs(600);
/// A rung just chosen is kept this long, unless its offers fall under half its need.
pub const SETTLE: Duration = Duration::from_secs(600);
/// How long a node or client listens to the network before it chooses at all.
pub const LISTEN: Duration = Duration::from_secs(30);

/// How long a [`Choice`] waits ([`LISTEN`], [`DOWN_AFTER`], [`UP_AFTER`] and
/// [`SETTLE`] by default; tests make them quick).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Waits {
    pub listen: Duration,
    pub down_after: Duration,
    pub up_after: Duration,
    pub settle: Duration,
}

impl Default for Waits {
    fn default() -> Self {
        Self {
            listen: LISTEN,
            down_after: DOWN_AFTER,
            up_after: UP_AFTER,
            settle: SETTLE,
        }
    }
}

/// An offer of `bytes` piece bytes, in units of `OFFER_UNIT` (the nearest).
pub fn offer_units(bytes: u64) -> u32 {
    u32::try_from((bytes + OFFER_UNIT / 2) / OFFER_UNIT).unwrap_or(u32::MAX)
}

/// The piece bytes an offer of `units` stands for.
pub fn offer_bytes(units: u32) -> u64 {
    u64::from(units) * OFFER_UNIT
}

/// Whether an offer of `now` units is news against the `announced` one: it moved by
/// more than a tenth (so the noise of the memory is never announced).
pub fn offer_moved(announced: u32, now: u32) -> bool {
    moved_by(announced, now, 10)
}

/// Whether `now` moved from `announced` by more than `announced / denominator`.
pub fn moved_by(announced: u32, now: u32, denominator: u64) -> bool {
    u64::from(announced.abs_diff(now)) * denominator > u64::from(announced)
}

/// One model of the ladder.
#[derive(Debug, Clone, PartialEq)]
pub struct Rung {
    pub id: ModelId,
    /// The name nodes announce it by (`Manifest::model`).
    pub name: String,
    /// The piece bytes the nodes serve of it.
    pub need: u64,
    /// The real bytes of cache the network keeps for the conversations it reserves
    /// ([`RESERVED_CONVERSATIONS`] of [`RESERVED_TOKENS`] tokens).
    pub cache_reserve: u64,
    /// The real bytes of RAM a client that coordinates the model takes
    /// ([`coordinator_bytes`]).
    pub coordinator: u64,
}

impl Rung {
    /// The rung of a built-in model, from its built-in manifest.
    pub fn of(id: ModelId) -> Self {
        let manifest = Manifest::builtin(id);
        Self {
            id,
            name: manifest.model.clone(),
            need: Ladder::need(manifest),
            cache_reserve: RESERVED_CONVERSATIONS
                * (RESERVED_TOKENS * id.kv_bytes_per_position() + id.fixed_state_bytes()),
            coordinator: coordinator_bytes(id, manifest),
        }
    }

    /// Every built-in model as a rung, built once.
    fn builtins() -> &'static [Rung] {
        static ALL: OnceLock<Vec<Rung>> = OnceLock::new();
        ALL.get_or_init(|| {
            ModelId::value_variants()
                .iter()
                .map(|&id| Rung::of(id))
                .collect()
        })
    }

    /// The rung of the built-in model `id`, built once.
    pub fn builtin(id: ModelId) -> &'static Rung {
        Self::builtins()
            .iter()
            .find(|r| r.id == id)
            .expect("every built-in model has a rung")
    }

    /// The built-in model called `name`, as a rung, built once; `None` if it is not
    /// one of them (a node of a fixed model reserves what a rung says all the same).
    pub fn builtin_named(name: &str) -> Option<&'static Rung> {
        Self::builtins().iter().find(|r| r.name == name)
    }
}

/// The real bytes a client of `id` holds to coordinate it: its tokenizer, the ends
/// of the model, its draft (a small model, or the MTP piece), the head cut to the
/// draft's vocabulary and the draft's caches for the reserved conversations. The
/// files are what `client::needed` counts; the head is made after loading.
pub fn coordinator_bytes(id: ModelId, manifest: &Manifest) -> u64 {
    let piece = |id: PieceId| manifest.piece(&id).map_or(0, |p| p.bytes());
    let draft = id.draft().map_or_else(|| piece(PieceId::Mtp), |d| d.size);
    id.tokenizer().size
        + piece(PieceId::Ends)
        + draft
        + crate::client::builtin_cut_head_bytes(id)
        + RESERVED_CONVERSATIONS * RESERVED_TOKENS * id.draft_kv_bytes_per_position()
}

/// The models the network may serve, most capable first.
#[derive(Debug, Clone, PartialEq)]
pub struct Ladder {
    pub rungs: Vec<Rung>,
}

/// What one node offers the network.
///
/// A node still listening, before its [`Choice`] has chosen a rung, offers under
/// no rung: it would otherwise vote for whatever model it started with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Offer {
    /// The rung of the model it announces, if that model is on the ladder.
    pub rung: Option<usize>,
    /// The piece bytes it offers to hold.
    pub bytes: u64,
    /// A stable local key that breaks ties when nodes offer the same bytes.
    pub key: u64,
    /// The rungs it accepts (bit i = rung i); 0 = only `rung`.
    pub accepts: u8,
    /// The real bytes of RAM it can give to coordinate a model; 0 = none.
    pub ram: u64,
}

impl Offer {
    /// Whether this offer counts for rung `i`.
    pub fn counts_for(&self, i: usize) -> bool {
        match self.accepts {
            0 => self.rung == Some(i),
            mask => in_mask(mask, i),
        }
    }
}

/// The mask of every rung, as a client accepts them.
pub const ALL_RUNGS: u8 = u8::MAX;

/// Which rung the whole network keeps and which nodes may move to the fastest
/// rung without lowering it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Split {
    pub capable: Option<usize>,
    pub fast: Option<usize>,
    pub fast_keys: Vec<u64>,
}

/// Whether rung `i` is in `mask` (bit i = rung i).
pub fn in_mask(mask: u8, i: usize) -> bool {
    i < 8 && mask & (1 << i) != 0
}

impl Ladder {
    /// The built-in rungs, with the needs of their manifests; built once. Every
    /// rung has a tool format (agents get whatever rung is served) and an open
    /// license, and the rungs step down in memory (about 20, 17, 7, 4 and 2 GiB of
    /// pieces); `docs/2026-12-21-issue-223-escalera.md` says why these.
    pub fn builtin() -> &'static Self {
        static LADDER: OnceLock<Ladder> = OnceLock::new();
        LADDER.get_or_init(|| {
            let rungs = [
                ModelId::Qwen36_35bA3b,
                ModelId::Glm47Flash,
                ModelId::Qwen3_14b,
                ModelId::Qwen35_9b,
                ModelId::Qwen3_4b,
            ]
            .into_iter()
            .map(Rung::of)
            .collect();
            Self { rungs }
        })
    }

    /// What the nodes need for `manifest`: the bytes of the pieces they serve.
    pub fn need(manifest: &Manifest) -> u64 {
        manifest.node_pieces().map(|(_, p)| p.bytes()).sum()
    }

    /// The models of the ladder, most capable first.
    pub fn ids(&self) -> Vec<ModelId> {
        self.rungs.iter().map(|r| r.id).collect()
    }

    /// The models of the ladder as a person reads them, by their files:
    /// `Qwen3.6-35B-A3B, GLM-4.7-Flash, Qwen3-14B, Qwen3.5-9B and Qwen3-4B`.
    pub fn names(&self) -> String {
        let names: Vec<&str> = (self.rungs.iter())
            .map(|r| {
                let file = r.id.file().name.trim_end_matches(".gguf");
                let (name, _quant) = file.rsplit_once('-').unwrap_or((file, ""));
                name.trim_end_matches("-UD")
            })
            .collect();
        match names.split_last() {
            Some((last, [])) => last.to_string(),
            Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
            None => String::new(),
        }
    }

    /// The rung of `id`, if it is on the ladder.
    pub fn rung_of_id(&self, id: ModelId) -> Option<usize> {
        self.rungs.iter().position(|r| r.id == id)
    }

    /// The rung announced by the model `name`, if it is on the ladder.
    pub fn rung_of(&self, name: &str) -> Option<usize> {
        self.rungs.iter().position(|r| r.name == name)
    }

    /// The most capable rung the offers afford to choose: its acceptors offer at
    /// least its need × [`LADDER_UP_MARGIN`] plus its reserve, and one of them has the
    /// RAM to coordinate it.
    pub fn affordable(&self, offers: &[Offer]) -> Option<usize> {
        self.affordable_in(offers, ALL_RUNGS, None)
    }

    /// The capable rung the whole network keeps, and the last rung the smallest
    /// acceptors can serve without lowering it.
    pub fn split(&self, offers: &[Offer]) -> Split {
        let capable = self
            .most_announced(offers, None, ALL_RUNGS)
            .map(|(i, _)| i)
            .or_else(|| self.affordable(offers));
        let Some(capable) = capable else {
            return Split::default();
        };
        let only = Split {
            capable: Some(capable),
            ..Default::default()
        };
        let fast = self.rungs.len() - 1;
        if capable >= fast {
            return only.clone();
        }
        let mut fast_offers: Vec<Offer> = offers
            .iter()
            .copied()
            .filter(|o| o.bytes > 0 && o.counts_for(fast))
            .collect();
        if fast_offers.is_empty() {
            return only.clone();
        }
        fast_offers.sort_by_key(|o| (o.bytes, o.key));

        let keeps = |fast_len: usize| {
            let fast_keys = &fast_offers[..fast_len];
            let rest: Vec<Offer> = offers
                .iter()
                .copied()
                .filter(|offer| !fast_keys.iter().any(|fast| fast.key == offer.key))
                .collect();
            self.fits_with(&rest, capable, LADDER_MARGIN)
        };

        let Some(fast_len) = (1..=fast_offers.len()).rev().find(|&n| keeps(n)) else {
            return only;
        };
        let fast_keys = fast_offers[..fast_len]
            .iter()
            .map(|offer| offer.key)
            .collect();
        Split {
            fast: Some(fast),
            fast_keys,
            ..only
        }
    }

    /// The rung most offers announce (ties: the more capable); `None` if none
    /// announces a rung of the ladder.
    pub fn network_rung(&self, offers: &[Offer]) -> Option<usize> {
        self.most_announced(offers, None, ALL_RUNGS).map(|(i, _)| i)
    }

    /// The most capable rung in `mask` the offers afford: one more capable than
    /// `current` (any, with none) to choose it, `current` or a lesser one to keep it.
    /// Moving down needs only the keep margin: with the wider one a node could skip a
    /// rung it would then keep, and not come back to it.
    fn affordable_in(&self, offers: &[Offer], mask: u8, current: Option<usize>) -> Option<usize> {
        (0..self.rungs.len()).find(|&i| {
            let margin = match current.is_some_and(|current| i >= current) {
                true => LADDER_MARGIN,
                false => LADDER_UP_MARGIN,
            };
            in_mask(mask, i) && self.fits_with(offers, i, margin)
        })
    }

    /// What a node that accepts `mask` and serves `current` aims at: the most
    /// capable rung in `mask` the offers afford, or else the least capable in
    /// `mask`, with the disk bridging what the memory lacks.
    fn target(&self, offers: &[Offer], mask: u8, current: Option<usize>) -> Option<usize> {
        self.affordable_in(offers, mask, current)
            .or_else(|| (0..self.rungs.len()).rev().find(|&i| in_mask(mask, i)))
    }

    /// The piece bytes offered for rung `i` by the nodes that accept it.
    pub fn offered(&self, offers: &[Offer], i: usize) -> u64 {
        offers
            .iter()
            .filter(|o| o.counts_for(i))
            .map(|o| o.bytes)
            .sum()
    }

    /// Whether the acceptors of rung `i` offer its need × `margin` plus its reserve,
    /// and one of them has the RAM to coordinate it.
    fn fits_with(&self, offers: &[Offer], i: usize, margin: f64) -> bool {
        self.pieces_fit(offers, i, margin) && self.has_coordinator(offers, i)
    }

    /// Whether the acceptors of rung `i` offer its need × `margin` plus its reserve.
    fn pieces_fit(&self, offers: &[Offer], i: usize, margin: f64) -> bool {
        self.offered(offers, i) as f64 >= self.needed(i, margin)
    }

    /// Whether one of the acceptors of rung `i` has the RAM to coordinate it.
    fn has_coordinator(&self, offers: &[Offer], i: usize) -> bool {
        (offers.iter()).any(|o| o.counts_for(i) && o.ram >= self.rungs[i].coordinator)
    }

    /// Whether rung `i` fails to fit with `margin` for lack of RAM alone: the pieces
    /// are offered, but no acceptor can coordinate it.
    pub fn lacks_coordinator(&self, offers: &[Offer], i: usize, margin: f64) -> bool {
        self.pieces_fit(offers, i, margin) && !self.has_coordinator(offers, i)
    }

    /// The piece bytes rung `i` needs offered with `margin`: its pieces × `margin`
    /// and its reserve.
    pub fn needed(&self, i: usize, margin: f64) -> f64 {
        self.rungs[i].need as f64 * margin + self.reserve_pieces(i)
    }

    /// The reserve of rung `i` ([`Rung::cache_reserve`] and [`Rung::coordinator`],
    /// real bytes) in the piece bytes an offer counts memory in, at the factor of
    /// the model.
    pub fn reserve_pieces(&self, i: usize) -> f64 {
        let rung = &self.rungs[i];
        let factor = Footprint::new(0, rung.id.is_moe()).factor;
        (rung.cache_reserve + rung.coordinator) as f64 / factor
    }

    /// The rung in `mask` other than `except` that most offers announce (ties: the
    /// more capable), and how many announce it.
    fn most_announced(
        &self,
        offers: &[Offer],
        except: Option<usize>,
        mask: u8,
    ) -> Option<(usize, usize)> {
        (0..self.rungs.len())
            .filter(|&i| Some(i) != except && in_mask(mask, i))
            .map(|i| (i, offers.iter().filter(|o| o.rung == Some(i)).count()))
            .filter(|&(_, n)| n > 0)
            // `max_by_key` keeps the last of equals: go from the least capable up.
            .rev()
            .max_by_key(|&(_, n)| n)
    }

    /// The nodes that have a say on rung `i`: those that announce a rung and accept `i`.
    fn known_for(&self, offers: &[Offer], i: usize) -> usize {
        offers
            .iter()
            .filter(|o| o.rung.is_some() && o.counts_for(i))
            .count()
    }
}

/// One node's (or client's) view of the network's rung over time.
///
/// The rule decides when the network *changes* model, each node on its own clock,
/// towards its target (the most capable rung it accepts that the offers afford: a
/// more capable one than the current with [`LADDER_UP_MARGIN`], the current or a
/// lesser one with [`LADDER_MARGIN`]):
/// down once the current rung has not fitted for [`DOWN_AFTER`], up once a more
/// capable one has fitted for [`UP_AFTER`], never within [`SETTLE`] of choosing
/// a rung unless its offers fall under half its need.
///
/// A node off its target also follows the others at once, even within
/// [`SETTLE`]: to a rung it accepts that more than half the nodes it knows
/// announce, or exactly half when that rung is its target. The nodes it knows
/// are the offers that announce a rung and accept the one followed, its own
/// included for a node. A node at its target never follows: the first to move
/// is not dragged back by those still behind, and two halves that see the same
/// offers break the tie the same way instead of crossing. What the rule says to
/// one node it says to all, and the first to move pull the rest.
#[derive(Debug, Clone)]
pub struct Choice {
    started: Instant,
    waits: Waits,
    /// The rungs this node may serve (bit i = rung i); [`ALL_RUNGS`] for a client.
    accepts: u8,
    current: Option<usize>,
    /// When `current` was chosen.
    since: Instant,
    /// Since when the current rung has not fitted while a lesser one is the target.
    short_since: Option<Instant>,
    /// Since when a more capable rung has fitted.
    roomy_since: Option<Instant>,
    /// The move the rule waits for: the rung, and when it is due.
    pending: Option<(usize, Instant)>,
}

impl Choice {
    /// A choice from `started` on, among the rungs in `accepts`.
    pub fn new(started: Instant, accepts: u8) -> Self {
        Self::with_waits(started, accepts, Waits::default())
    }

    /// [`Choice::new`], waiting as `waits` says.
    pub fn with_waits(started: Instant, accepts: u8, waits: Waits) -> Self {
        Self {
            started,
            waits,
            accepts,
            current: None,
            since: started,
            short_since: None,
            roomy_since: None,
            pending: None,
        }
    }

    /// The rung to serve at `now` given the offers seen (own included for a node).
    ///
    /// Nothing for [`LISTEN`] after the start. Then, with no rung yet, the rung it
    /// accepts that most nodes announce, or else its target. After that it changes
    /// only as the rule and its waits say, or at once to follow the others (see
    /// [`Choice`]).
    pub fn step(&mut self, ladder: &Ladder, offers: &[Offer], now: Instant) -> Option<usize> {
        self.step_within(ladder, offers, ALL_RUNGS, now)
    }

    /// The rung to serve at `now` within `mask`, given the offers seen (own
    /// included for a node).
    pub fn step_within(
        &mut self,
        ladder: &Ladder,
        offers: &[Offer],
        mask: u8,
        now: Instant,
    ) -> Option<usize> {
        if now < self.started + self.waits.listen {
            return None;
        }
        let accepts = self.accepts & mask;
        let target = ladder.target(offers, accepts, self.current);
        let Some(current) = self.current else {
            let pick = ladder
                .most_announced(offers, None, accepts)
                .map(|(rung, _)| rung)
                .or(target);
            if let Some(pick) = pick {
                self.settle(pick, now);
            }
            return pick;
        };
        let Some(target) = target else {
            return Some(current);
        };
        if target != current
            && let Some((rung, n)) = ladder.most_announced(offers, Some(current), accepts)
            && (n * 2 > ladder.known_for(offers, rung)
                || (n * 2 == ladder.known_for(offers, rung) && rung == target))
        {
            self.settle(rung, now);
            return Some(rung);
        }

        let offered = ladder.offered(offers, current);
        let short = target > current && (offered as f64) < ladder.needed(current, LADDER_MARGIN);
        self.short_since = short.then(|| self.short_since.unwrap_or(now));
        self.roomy_since = (target < current).then(|| self.roomy_since.unwrap_or(now));
        let under_half = offered * 2 < ladder.rungs[current].need;
        let not_before = if under_half {
            now
        } else {
            self.since + self.waits.settle
        };
        self.pending = match (self.short_since, self.roomy_since) {
            (Some(at), _) => Some((target, (at + self.waits.down_after).max(not_before))),
            (_, Some(at)) => Some((target, (at + self.waits.up_after).max(not_before))),
            _ => None,
        };
        match self.pending {
            Some((rung, due)) if due <= now => {
                self.settle(rung, now);
                Some(rung)
            }
            _ => Some(current),
        }
    }

    /// The rung chosen, if any yet.
    pub fn current(&self) -> Option<usize> {
        self.current
    }

    /// The rung the rule is waiting to move to, and how long until it does if the
    /// offers stay as they were at the last step. For `status`.
    pub fn pending(&self, now: Instant) -> Option<(usize, Duration)> {
        self.pending
            .map(|(rung, due)| (rung, due.saturating_duration_since(now)))
    }

    fn settle(&mut self, rung: usize, now: Instant) {
        self.current = Some(rung);
        self.since = now;
        self.short_since = None;
        self.roomy_since = None;
        self.pending = None;
    }
}

#[cfg(test)]
mod tests {
    use iamule_model::PieceId;

    use super::*;
    use crate::memory::{DEFAULT_FACTOR_DENSE, DEFAULT_FACTOR_MOE};

    const MIN: Duration = Duration::from_secs(60);

    /// Three rungs that need 100, 30 and 10 bytes.
    fn ladder() -> Ladder {
        let rung = |id, need| Rung {
            id,
            name: format!("{id:?}"),
            need,
            cache_reserve: 0,
            coordinator: 0,
        };
        Ladder {
            rungs: vec![
                rung(ModelId::Glm47Flash, 100),
                rung(ModelId::Qwen3_14b, 30),
                rung(ModelId::Qwen3_4b, 10),
            ],
        }
    }

    /// A node announcing `rung` that offers `bytes` and accepts every rung.
    fn offer(rung: Option<usize>, bytes: u64) -> Offer {
        Offer {
            rung,
            bytes,
            key: 0,
            accepts: 0b111,
            ram: u64::MAX,
        }
    }

    /// A node announcing `rung` that offers `bytes` with a stable local key.
    fn offer_key(rung: Option<usize>, bytes: u64, key: u64) -> Offer {
        Offer {
            key,
            ..offer(rung, bytes)
        }
    }

    /// `n` nodes on `rung` offering `total` bytes between them.
    fn offers(n: usize, rung: Option<usize>, total: u64) -> Vec<Offer> {
        (0..n).map(|_| offer(rung, total / n as u64)).collect()
    }

    /// A choice that settled on `rung` with `offers`, and the instant it did.
    fn settled_on(rung: usize, offers: &[Offer]) -> (Choice, Instant) {
        let t0 = Instant::now();
        let mut choice = Choice::new(t0, ALL_RUNGS);
        let at = t0 + LISTEN;
        assert_eq!(choice.step(&ladder(), offers, at), Some(rung));
        (choice, at)
    }

    #[test]
    fn the_same_offers_give_the_same_rung() {
        let mut seen = offers(4, Some(1), 120);
        let a = ladder().affordable(&seen);
        seen.reverse();
        assert_eq!(ladder().affordable(&seen), a);
        let t0 = Instant::now();
        let (mut x, mut y) = (Choice::new(t0, ALL_RUNGS), Choice::new(t0, ALL_RUNGS));
        for minute in 0..30 {
            let now = t0 + LISTEN + MIN * minute;
            let seen = offers(4, Some(1), if minute % 7 < 4 { 120 } else { 40 });
            assert_eq!(x.step(&ladder(), &seen, now), y.step(&ladder(), &seen, now));
        }
    }

    #[test]
    fn split_keeps_the_capable_rung_and_adds_the_fast_one() {
        let ladder = ladder();
        let offers = vec![
            offer_key(None, 10, 11),
            offer_key(None, 10, 22),
            offer_key(None, 60, 33),
        ];
        let split = ladder.split(&offers);
        assert_eq!(split.capable, Some(1));
        assert_eq!(split.fast, Some(2));
        assert_eq!(split.fast_keys, vec![11, 22]);
    }

    #[test]
    fn split_ignores_zero_byte_offers() {
        let ladder = ladder();
        let offers = vec![
            offer_key(None, 0, 11),
            offer_key(None, 10, 22),
            offer_key(None, 60, 33),
        ];
        let split = ladder.split(&offers);
        assert_eq!(split.capable, Some(1));
        assert_eq!(split.fast, Some(2));
        assert_eq!(split.fast_keys, vec![22]);
    }

    #[test]
    fn split_keeps_the_same_group_after_a_small_drop_on_the_fast_rung() {
        let ladder = ladder();
        let base = vec![offer_key(Some(2), 13, 11), offer_key(Some(1), 35, 22)];
        let dropped = vec![offer_key(Some(2), 12, 11), offer_key(Some(1), 35, 22)];
        let split = ladder.split(&base);
        assert_eq!(split.capable, Some(1));
        assert_eq!(split.fast, Some(2));
        assert_eq!(split.fast_keys, vec![11]);
        assert_eq!(ladder.split(&dropped), split);
        let (mut choice, at) = settled_on(1, &base);
        let rest: Vec<Offer> = base
            .iter()
            .copied()
            .filter(|offer| !split.fast_keys.contains(&offer.key))
            .collect();
        assert_eq!(choice.step_within(&ladder, &rest, ALL_RUNGS, at), Some(1));
    }

    #[test]
    fn split_never_lowers_the_capable_rung() {
        let ladder = ladder();
        let offers = vec![
            offer_key(None, 20, 11),
            offer_key(None, 20, 22),
            offer_key(None, 90, 33),
        ];
        let split = ladder.split(&offers);
        assert_eq!(split.capable, Some(0));
        assert_eq!(split.fast, None);
        assert!(split.fast_keys.is_empty());
    }

    #[test]
    fn split_is_none_when_the_fast_rung_is_the_only_affordable() {
        let ladder = ladder();
        let offers = vec![
            offer_key(None, 5, 11),
            offer_key(None, 5, 22),
            offer_key(None, 5, 33),
        ];
        let split = ladder.split(&offers);
        assert_eq!(split.capable, Some(2));
        assert_eq!(split.fast, None);
        assert!(split.fast_keys.is_empty());
    }

    #[test]
    fn split_picks_the_smallest_offers_ties_by_key() {
        let ladder = ladder();
        let offers = vec![
            offer_key(None, 10, 9),
            offer_key(None, 10, 2),
            offer_key(None, 60, 5),
        ];
        let split = ladder.split(&offers);
        assert_eq!(split.capable, Some(1));
        assert_eq!(split.fast, Some(2));
        assert_eq!(split.fast_keys, vec![2, 9]);
    }

    #[test]
    fn split_is_the_same_on_every_node() {
        let ladder = ladder();
        let offers = vec![
            offer_key(None, 10, 9),
            offer_key(None, 10, 2),
            offer_key(None, 60, 5),
        ];
        let split = ladder.split(&offers);
        let mut seen = offers.clone();
        seen.reverse();
        assert_eq!(ladder.split(&seen), split);
    }

    #[test]
    fn the_rung_is_the_most_capable_that_fits_with_its_margin() {
        let ladder = ladder();
        // To choose a rung: its need × 1.30.
        assert_eq!(ladder.affordable(&offers(5, None, 130)), Some(0));
        assert_eq!(ladder.affordable(&offers(2, None, 128)), Some(1));
        assert_eq!(ladder.affordable(&offers(1, None, 39)), Some(1));
        assert_eq!(ladder.affordable(&offers(1, None, 38)), Some(2));
        assert_eq!(ladder.affordable(&offers(1, None, 12)), None);
        assert_eq!(ladder.affordable(&[]), None);
        // To keep the rung served: its need × 1.15.
        assert!(ladder.fits_with(&offers(5, None, 115), 0, LADDER_MARGIN));
        assert!(!ladder.fits_with(&offers(2, None, 114), 0, LADDER_MARGIN));
    }

    #[test]
    fn only_nodes_that_accept_a_rung_count_for_it() {
        let ladder = ladder();
        // Plenty of memory, but only for the least capable rung.
        let only_last = Offer {
            rung: None,
            bytes: 1000,
            key: 0,
            accepts: 0b100,
            ram: u64::MAX,
        };
        assert_eq!(ladder.affordable(&[only_last]), Some(2));
        // No mask: only the rung of the model it announces.
        let on_middle = Offer {
            rung: Some(1),
            bytes: 1000,
            key: 0,
            accepts: 0,
            ram: u64::MAX,
        };
        assert_eq!(ladder.affordable(&[on_middle]), Some(1));
        assert_eq!(
            ladder.affordable(&[
                on_middle,
                Offer {
                    rung: Some(0),
                    bytes: 70,
                    key: 0,
                    accepts: 0,
                    ram: u64::MAX
                },
                offer(None, 70)
            ]),
            Some(0)
        );
        let unknown = Offer {
            rung: None,
            bytes: 1000,
            key: 0,
            accepts: 0,
            ram: u64::MAX,
        };
        assert_eq!(ladder.affordable(&[unknown]), None);
    }

    #[test]
    fn a_node_alone_listens_then_chooses_with_its_own_memory() {
        let t0 = Instant::now();
        let mut choice = Choice::new(t0, ALL_RUNGS);
        let own = [offer(None, 40)];
        assert_eq!(choice.step(&ladder(), &own, t0), None);
        assert_eq!(choice.step(&ladder(), &own, t0 + LISTEN / 2), None);
        assert_eq!(choice.current(), None);
        assert_eq!(choice.step(&ladder(), &own, t0 + LISTEN), Some(1));
        assert_eq!(choice.current(), Some(1));
        // Too little for any rung: the least capable, with the disk.
        let mut poor = Choice::new(t0, ALL_RUNGS);
        assert_eq!(
            poor.step(&ladder(), &[offer(None, 5)], t0 + LISTEN),
            Some(2)
        );
    }

    /// Four nodes start together, with different memories. Listening, each offers
    /// under no rung: all choose on the same offers, and on the same rung.
    #[test]
    fn nodes_started_together_choose_the_same_rung() {
        let t0 = Instant::now();
        let listening: Vec<Offer> = [50, 40, 6, 4].map(|bytes| offer(None, bytes)).to_vec();
        let rungs: Vec<Option<usize>> = (0..listening.len())
            .map(|_| {
                let mut choice = Choice::new(t0, ALL_RUNGS);
                assert_eq!(choice.step(&ladder(), &listening, t0), None);
                choice.step(&ladder(), &listening, t0 + LISTEN)
            })
            .collect();
        // Each alone would choose rung 1 (50 and 40) or 2 (6 and 4).
        assert_eq!(rungs, [Some(1); 4]);
    }

    #[test]
    fn a_newcomer_adopts_what_most_nodes_serve() {
        // Its own rule would say rung 0; three nodes serve rung 1, one rung 2.
        let mut seen = offers(3, Some(1), 300);
        seen.push(offer(Some(2), 100));
        seen.push(offer(None, 100));
        assert_eq!(ladder().affordable(&seen), Some(0));
        assert_eq!(ladder().network_rung(&seen), Some(1));
        let (choice, _) = settled_on(1, &seen);
        assert_eq!(choice.current(), Some(1));
        // A tie goes to the more capable.
        let tie = [offer(Some(2), 1), offer(Some(1), 1)];
        assert_eq!(ladder().network_rung(&tie), Some(1));
        assert_eq!(ladder().network_rung(&offers(2, None, 500)), None);
    }

    #[test]
    fn going_down_waits_five_minutes() {
        let (mut choice, t1) = settled_on(0, &offers(4, Some(0), 200));
        let short = offers(4, Some(0), 80);
        let t = t1 + SETTLE;
        assert_eq!(choice.step(&ladder(), &short, t), Some(0));
        assert_eq!(choice.pending(t + MIN), Some((1, DOWN_AFTER - MIN)));
        assert_eq!(
            choice.step(&ladder(), &short, t + DOWN_AFTER - Duration::from_secs(1)),
            Some(0)
        );
        assert_eq!(choice.step(&ladder(), &short, t + DOWN_AFTER), Some(1));
        assert_eq!(choice.pending(t + DOWN_AFTER), None);
    }

    #[test]
    fn going_up_waits_ten_minutes() {
        let (mut choice, t1) = settled_on(1, &offers(4, Some(1), 80));
        let roomy = offers(4, Some(1), 200);
        let t = t1 + SETTLE;
        assert_eq!(choice.step(&ladder(), &roomy, t), Some(1));
        assert_eq!(choice.pending(t), Some((0, UP_AFTER)));
        assert_eq!(
            choice.step(&ladder(), &roomy, t + UP_AFTER - Duration::from_secs(1)),
            Some(1)
        );
        assert_eq!(choice.step(&ladder(), &roomy, t + UP_AFTER), Some(0));
    }

    #[test]
    fn a_fresh_rung_is_kept_ten_minutes_unless_under_half() {
        // Short, but over half: kept until SETTLE ends, then down at once.
        let (mut choice, t1) = settled_on(0, &offers(4, Some(0), 200));
        let short = offers(4, Some(0), 80);
        for minute in 1..10 {
            assert_eq!(choice.step(&ladder(), &short, t1 + MIN * minute), Some(0));
        }
        assert_eq!(choice.pending(t1 + MIN * 9), Some((1, MIN)));
        assert_eq!(choice.step(&ladder(), &short, t1 + SETTLE), Some(1));

        // Under half: down after the usual wait, fresh or not.
        let (mut choice, t1) = settled_on(0, &offers(4, Some(0), 200));
        let poor = offers(4, Some(0), 40);
        let t = t1 + MIN;
        assert_eq!(choice.step(&ladder(), &poor, t), Some(0));
        assert_eq!(
            choice.step(&ladder(), &poor, t + DOWN_AFTER - Duration::from_secs(1)),
            Some(0)
        );
        assert_eq!(choice.step(&ladder(), &poor, t + DOWN_AFTER), Some(1));
    }

    /// The offers of four nodes, 20 bytes each (80: rung 0 does not fit), with this
    /// node's own on `own` and `moved` of the other three on rung 1, the rest on 0.
    fn short_network(own: usize, moved: usize) -> Vec<Offer> {
        let mut seen = vec![offer(Some(own), 20)];
        seen.extend(offers(moved, Some(1), moved as u64 * 20));
        seen.extend(offers(3 - moved, Some(0), (3 - moved) as u64 * 20));
        seen
    }

    #[test]
    fn a_node_follows_once_half_the_nodes_changed() {
        // Rung 0 no longer fits; the node, fresh, would wait for SETTLE.
        let (mut choice, t1) = settled_on(0, &offers(4, Some(0), 200));
        assert_eq!(
            choice.step(&ladder(), &short_network(0, 1), t1 + MIN),
            Some(0)
        );
        assert_eq!(
            choice.step(&ladder(), &short_network(0, 2), t1 + MIN * 2),
            Some(1)
        );

        // A newcomer that adopted rung 0 follows the network as it moves.
        let mut seen = offers(3, Some(0), 180);
        seen.push(offer(None, 20));
        let (mut newcomer, t1) = settled_on(0, &seen);
        assert_eq!(
            newcomer.step(&ladder(), &short_network(0, 2), t1 + MIN),
            Some(1)
        );

        // Never to a rung it does not accept.
        let t0 = Instant::now();
        let mut picky = Choice::new(t0, 0b101);
        assert_eq!(
            picky.step(&ladder(), &short_network(0, 0), t0 + LISTEN),
            Some(0)
        );
        assert_eq!(
            picky.step(&ladder(), &short_network(0, 3), t0 + LISTEN + MIN),
            Some(0)
        );
    }

    #[test]
    fn the_first_to_move_is_not_dragged_back() {
        // It moved to rung 1, its target; three of four nodes are still on rung 0.
        let (mut choice, t1) = settled_on(1, &offers(4, Some(1), 80));
        for minute in 1..=30 {
            let now = t1 + MIN * minute;
            assert_eq!(choice.step(&ladder(), &short_network(1, 0), now), Some(1));
        }
    }

    #[test]
    fn two_halves_that_see_the_same_offers_meet_and_never_cross() {
        for total in [100, 200] {
            let (mut a, t1) = settled_on(0, &offers(2, Some(0), total));
            let (mut b, _) = settled_on(1, &offers(2, Some(1), total));
            let mut rungs = (0, 1);
            for minute in 1..=40 {
                let now = t1 + MIN * minute;
                // Both step on the same offers, in the same tick.
                let seen = [
                    offer(Some(rungs.0), total / 2),
                    offer(Some(rungs.1), total / 2),
                ];
                let next = (
                    a.step(&ladder(), &seen, now).unwrap(),
                    b.step(&ladder(), &seen, now).unwrap(),
                );
                assert_ne!(next, (1, 0), "crossed with {total} bytes");
                rungs = next;
            }
            // The target of 100 bytes is rung 1, of 200 rung 0.
            let target = if total == 100 { 1 } else { 0 };
            assert_eq!(rungs, (target, target));
        }
    }

    #[test]
    fn a_choice_keeps_to_the_rungs_it_accepts() {
        let t0 = Instant::now();
        // The network serves rung 0, which this node does not accept.
        let mut choice = Choice::new(t0, 0b110);
        assert_eq!(
            choice.step(&ladder(), &offers(4, Some(0), 200), t0 + LISTEN),
            Some(1)
        );
        // Too little even for rung 2: the least capable it accepts.
        let mut poor = Choice::new(t0, 0b011);
        assert_eq!(
            poor.step(&ladder(), &[offer(None, 5)], t0 + LISTEN),
            Some(1)
        );
    }

    #[test]
    fn a_flapping_offer_never_changes_the_rung() {
        // The sum crosses the threshold of rung 0 every minute, for an hour.
        for start in [0, 1] {
            let flap = |minute: u32| {
                offers(
                    4,
                    Some(start),
                    if minute.is_multiple_of(2) { 200 } else { 80 },
                )
            };
            let (mut choice, t1) =
                settled_on(start, &offers(4, Some(start), 200 - 120 * start as u64));
            for minute in 1..=60 {
                let now = t1 + SETTLE + MIN * minute;
                assert_eq!(choice.step(&ladder(), &flap(minute), now), Some(start));
            }
        }
    }

    #[test]
    fn offers_under_the_up_margin_never_move_up() {
        // 120 bytes: rung 0 with 1.20 of its need, between the two margins.
        let between = offers(4, None, 120);
        let t0 = Instant::now();
        let mut fresh = Choice::new(t0, ALL_RUNGS);
        assert_eq!(fresh.step(&ladder(), &between, t0 + LISTEN), Some(1));
        let (mut choice, t1) = settled_on(1, &offers(4, Some(1), 80));
        for minute in 1..=60 {
            let now = t1 + MIN * minute;
            assert_eq!(
                choice.step(&ladder(), &offers(4, Some(1), 120), now),
                Some(1)
            );
            assert_eq!(choice.pending(now), None);
        }
    }

    #[test]
    fn a_rung_served_is_kept_under_the_up_margin() {
        let (mut choice, t1) = settled_on(0, &offers(4, Some(0), 200));
        for minute in 1..=60 {
            let now = t1 + MIN * minute;
            assert_eq!(
                choice.step(&ladder(), &offers(4, Some(0), 120), now),
                Some(0)
            );
            assert_eq!(choice.pending(now), None);
        }
    }

    /// Moving down, the next rung with the keep margin is enough: 36 bytes are 1.20
    /// of rung 1's need, under its up margin.
    #[test]
    fn going_down_stops_at_the_first_rung_that_keeps() {
        let (mut choice, t1) = settled_on(0, &offers(4, Some(0), 200));
        let short = offers(4, Some(0), 36);
        let t = t1 + MIN;
        assert_eq!(choice.step(&ladder(), &short, t), Some(0));
        assert_eq!(choice.pending(t), Some((1, DOWN_AFTER)));
        assert_eq!(choice.step(&ladder(), &short, t + DOWN_AFTER), Some(1));
        for minute in 1..=60 {
            let now = t + DOWN_AFTER + MIN * minute;
            let kept = offers(4, Some(1), 36);
            assert_eq!(choice.step(&ladder(), &kept, now), Some(1));
            assert_eq!(choice.pending(now), None);
        }
    }

    #[test]
    fn flapping_around_the_keep_margin_goes_down_only_after_five_minutes() {
        // 120 and 110 bytes: over and under rung 0's need × 1.15, every minute.
        let (mut choice, t1) = settled_on(0, &offers(4, Some(0), 200));
        let flap =
            |minute: u32| offers(4, Some(0), if minute.is_multiple_of(2) { 120 } else { 110 });
        for minute in 1..=60 {
            let now = t1 + SETTLE + MIN * minute;
            assert_eq!(choice.step(&ladder(), &flap(minute), now), Some(0));
        }
        // Under it for good: down after the usual wait.
        let t = t1 + SETTLE + MIN * 61;
        let short = offers(4, Some(0), 110);
        assert_eq!(choice.step(&ladder(), &short, t), Some(0));
        assert_eq!(
            choice.step(&ladder(), &short, t + DOWN_AFTER - Duration::from_secs(1)),
            Some(0)
        );
        assert_eq!(choice.step(&ladder(), &short, t + DOWN_AFTER), Some(1));
    }

    #[test]
    fn flapping_around_the_up_margin_neither_goes_up_nor_comes_back() {
        // 135 and 125 bytes: over and under rung 0's need × 1.30, every minute.
        let flap = |rung, minute: u32| {
            offers(
                4,
                Some(rung),
                if minute.is_multiple_of(2) { 135 } else { 125 },
            )
        };
        let (mut choice, t1) = settled_on(1, &offers(4, Some(1), 80));
        for minute in 1..=60 {
            let now = t1 + SETTLE + MIN * minute;
            assert_eq!(choice.step(&ladder(), &flap(1, minute), now), Some(1));
        }
        // Over it for long enough: up, and then kept while it flaps.
        let t = t1 + SETTLE + MIN * 61;
        let roomy = offers(4, Some(1), 135);
        assert_eq!(choice.step(&ladder(), &roomy, t), Some(1));
        assert_eq!(choice.step(&ladder(), &roomy, t + UP_AFTER), Some(0));
        for minute in 1..=60 {
            let now = t + UP_AFTER + SETTLE + MIN * minute;
            assert_eq!(choice.step(&ladder(), &flap(0, minute), now), Some(0));
            assert_eq!(choice.pending(now), None);
        }
    }

    #[test]
    fn the_builtin_ladder_goes_from_qwen36_to_the_4b() {
        let ladder = Ladder::builtin();
        assert_eq!(
            ladder.ids(),
            [
                ModelId::Qwen36_35bA3b,
                ModelId::Glm47Flash,
                ModelId::Qwen3_14b,
                ModelId::Qwen35_9b,
                ModelId::Qwen3_4b
            ]
        );
        assert!(ladder.rungs.windows(2).all(|w| w[0].need > w[1].need));
        for (i, r) in ladder.rungs.iter().enumerate() {
            assert_eq!(ladder.rung_of(&r.name), Some(i));
        }
        assert!(ladder.rungs.len() <= 8, "a node's accepts mask has 8 bits");
        assert_eq!(
            ladder.names(),
            "Qwen3.6-35B-A3B, GLM-4.7-Flash, Qwen3-14B, Qwen3.5-9B and Qwen3-4B"
        );
    }

    /// Agents get whatever rung is served, so every rung writes and reads tool
    /// calls, and the base of the ladder stays small enough for one modest PC.
    #[test]
    fn every_builtin_rung_has_a_tool_format_and_the_base_is_small() {
        let ladder = Ladder::builtin();
        for r in &ladder.rungs {
            assert!(crate::tools::dialect(r.id).is_some(), "{}", r.name);
            assert!(!r.id.pieces_only(), "{}", r.name);
        }
        let base = ladder.rungs.last().unwrap();
        assert!(base.need < 3 << 30, "{}", base.name);
    }

    /// What the network serves with `gib` GiB of pieces offered by one node of 16 GiB
    /// of RAM that accepts every rung.
    fn served_with(gib: f64) -> Option<ModelId> {
        let ladder = Ladder::builtin();
        let bytes = (gib * (1u64 << 30) as f64) as u64;
        let offers = [Offer {
            ram: 8 * GB,
            accepts: ALL_RUNGS,
            ..offer(None, bytes)
        }];
        ladder.affordable(&offers).map(|i| ladder.rungs[i].id)
    }

    /// The step of each rung of the ladder, by what the nodes offer in total.
    #[test]
    fn the_offered_memory_picks_the_rung() {
        assert_eq!(served_with(3.0), None);
        assert_eq!(served_with(5.0), Some(ModelId::Qwen3_4b));
        assert_eq!(served_with(7.0), Some(ModelId::Qwen35_9b));
        assert_eq!(served_with(13.0), Some(ModelId::Qwen3_14b));
        assert_eq!(served_with(24.0), Some(ModelId::Glm47Flash));
        assert_eq!(served_with(30.0), Some(ModelId::Qwen36_35bA3b));
        assert_eq!(served_with(200.0), Some(ModelId::Qwen36_35bA3b));
    }

    /// Qwen3.5-35B-A3B stays off the ladder (`docs/2026-12-04-issue-66-qwen35.md`: it
    /// needs more bytes than GLM-4.7-Flash, has no draft and cannot speculate), but it
    /// has a rung of its own for the nodes that serve it with `--model-id`, and its
    /// reserve counts the fixed state of its linear blocks of every conversation.
    #[test]
    fn qwen35_is_off_the_ladder_and_reserves_its_fixed_state() {
        let id = ModelId::Qwen35_35bA3b;
        assert!(!Ladder::builtin().ids().contains(&id));
        let rung = Rung::builtin(id);
        assert!(rung.need > Rung::builtin(ModelId::Glm47Flash).need);
        let per_conversation = RESERVED_TOKENS * 20_480 + id.fixed_state_bytes();
        assert_eq!(
            rung.cache_reserve,
            RESERVED_CONVERSATIONS * per_conversation
        );
    }

    /// GLM-5.3-Flash (200 GB of shards) stays off the built-in ladder: a 15 GiB PC
    /// cannot coordinate it, and it is `pieces_only` (served by the network, never
    /// alone). It still has a rung of its own for `--model-id`.
    #[test]
    fn glm53_flash_is_not_a_local_rung() {
        let id = ModelId::Glm53Flash;
        assert!(!Ladder::builtin().ids().contains(&id));
        let rung = Rung::builtin(id);
        assert!(rung.need > Rung::builtin(ModelId::Glm47Flash).need);
        assert!(id.pieces_only());
    }

    /// MiniCPM5-15B-A2.5B stays off the default ladder until tok/s and VRAM
    /// justify placing it between Qwen3-4B and the 30B models (`--model-id` only).
    #[test]
    fn minicpm5_is_off_the_ladder_until_it_measures_in() {
        let id = ModelId::MiniCpm5_15bA2_5b;
        assert!(!Ladder::builtin().ids().contains(&id));
        let rung = Rung::builtin(id);
        assert!(rung.need > Rung::builtin(ModelId::Qwen3_4b).need);
        assert_eq!(id.fixed_state_bytes(), 0);
        assert_eq!(
            rung.cache_reserve,
            RESERVED_CONVERSATIONS * RESERVED_TOKENS * id.kv_bytes_per_position()
        );
    }

    /// The `gemma4` models stay off the built-in ladder (`--model-id` only, see the
    /// issue #106 report): each has a rung of its own whose reserve counts the rings
    /// of its sliding layers.
    #[test]
    fn gemma4_models_are_off_the_builtin_ladder() {
        for id in [
            ModelId::Gemma4_26bA4b,
            ModelId::NemotronBoltE4b,
            ModelId::NemotronBoltE2b,
        ] {
            assert!(!Ladder::builtin().ids().contains(&id));
            let rung = Rung::builtin(id);
            assert_eq!(
                rung.cache_reserve,
                RESERVED_CONVERSATIONS
                    * (RESERVED_TOKENS * id.kv_bytes_per_position() + id.fixed_state_bytes())
            );
        }
    }

    /// A rung needs the piece bytes of its nodes, whatever factor each node's memory
    /// takes to hold them: the ends and the MTP layer are the clients'.
    #[test]
    fn a_rung_needs_the_piece_bytes_of_its_nodes() {
        for rung in &Ladder::builtin().rungs {
            let manifest = Manifest::builtin(rung.id);
            let all: u64 = manifest.pieces.iter().map(|p| p.bytes()).sum();
            let nodes: u64 = manifest.node_pieces().map(|(_, p)| p.bytes()).sum();
            assert_eq!(rung.need, nodes, "{}", rung.name);
            assert!(nodes < all, "{}", rung.name);
        }
    }

    const GB: u64 = 1_000_000_000;

    /// The reserve and the margin are both asked for: offers of exactly the need ×
    /// the up margin do not afford a rung with caches to keep.
    #[test]
    fn a_rung_that_fits_only_its_weights_is_not_chosen() {
        let ladder = Ladder::builtin();
        for i in 0..ladder.rungs.len() {
            let weights = (ladder.rungs[i].need as f64 * LADDER_UP_MARGIN).ceil() as u64;
            let offers = [offer(None, weights)];
            assert!(ladder.rungs[i].cache_reserve > 0 && ladder.rungs[i].coordinator > 0);
            assert!(!ladder.fits_with(&offers, i, LADDER_UP_MARGIN), "rung {i}");
            assert_ne!(ladder.affordable(&offers), Some(i), "rung {i}");
        }
    }

    #[test]
    fn a_rung_nobody_can_coordinate_is_not_chosen() {
        let ladder = Ladder::builtin();
        let most = ladder.rungs.iter().map(|r| r.coordinator).max().unwrap();
        let plenty = Offer {
            ram: 0,
            ..offer(None, 1000 * GB)
        };
        assert_eq!(ladder.affordable(&[plenty]), None);
        // One that can coordinate is enough, whoever offers the memory.
        let can = Offer {
            ram: most,
            ..offer(None, 0)
        };
        assert_eq!(ladder.affordable(&[plenty, can]), Some(0));
    }

    /// The first test over the internet: five nodes offering 13.1 GB of pieces
    /// served the 14B, and still must. `status` shows GiB under the label GB, so the
    /// offers are in GiB: 14.07e9 bytes against the 12.9e9 the 14B needs (about 9 % to
    /// spare).
    #[test]
    fn the_14b_of_the_first_internet_test_still_fits() {
        const GIB: f64 = (1u64 << 30) as f64;
        let ladder = Ladder::builtin();
        let sizes = [4.0, 3.0, 2.5, 2.0, 1.6];
        let offers: Vec<Offer> = sizes
            .iter()
            .enumerate()
            .map(|(n, gib)| Offer {
                ram: if n == 0 { 8 * GB } else { 0 },
                ..offer(None, (gib * GIB) as u64)
            })
            .collect();
        assert_eq!(ladder.affordable(&offers), Some(2));
    }

    #[test]
    fn coordinator_bytes_of_the_14b() {
        let id = ModelId::Qwen3_14b;
        let ends = Manifest::builtin(id).piece(&PieceId::Ends).unwrap().bytes();
        assert_eq!(ends, 1_075_727_360);
        assert_eq!(
            coordinator_bytes(id, Manifest::builtin(id)),
            11_422_654 + 1_075_727_360 + 639_446_688 + 2 * 8_192 * 114_688
        );
    }

    #[test]
    fn coordinator_bytes_of_the_glm() {
        let id = ModelId::Glm47Flash;
        let manifest = Manifest::builtin(id);
        let ends = manifest.piece(&PieceId::Ends).unwrap().bytes();
        let mtp = manifest.piece(&PieceId::Mtp).unwrap().bytes();
        assert_eq!(ends, 438_628_352);
        assert_eq!(mtp, 1_287_412_480);
        assert_eq!(crate::client::builtin_cut_head_bytes(id), 98_304 * 1_152);
        assert_eq!(crate::client::builtin_cut_head_bytes(ModelId::Qwen3_4b), 0);
        assert_eq!(
            coordinator_bytes(id, manifest),
            20_217_442 + ends + mtp + 98_304 * 1_152 + 2 * 8_192 * 1_152
        );
    }

    #[test]
    fn the_reserve_is_in_the_piece_bytes_each_factor_stands_for() {
        let ladder = Ladder::builtin();
        for (i, factor) in [(1, DEFAULT_FACTOR_MOE), (2, DEFAULT_FACTOR_DENSE)] {
            let r = &ladder.rungs[i];
            let want = (r.cache_reserve + r.coordinator) as f64 / factor;
            assert_eq!(ladder.reserve_pieces(i), want);
            assert_eq!(ladder.needed(i, 1.0), r.need as f64 + want, "{}", r.name);
        }
    }
}
