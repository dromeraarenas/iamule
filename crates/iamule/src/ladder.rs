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

use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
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
/// A rung just chosen is kept this long, unless its offers fall under its need.
pub const SETTLE: Duration = Duration::from_secs(600);
/// How long a node or client listens to the network before it chooses at all.
pub const LISTEN: Duration = Duration::from_secs(30);
/// Each time a choice goes to a rung and comes straight back, its waits to move up,
/// to follow the others and to move again double, up to this; the wait to move
/// down does not.
const LONGEST_WAIT: Duration = Duration::from_secs(2 * 3600);
/// A rung kept this long, and twice its stretched wait, forgets the round trips
/// made before.
const CALM: Duration = Duration::from_secs(3600);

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

/// How far up a node that asks before moving up may go without a yes: the best rung
/// the person has or said yes to and those below it and, while the review goes on,
/// each one a local copy may yet bring. With none it chooses freely.
#[derive(Debug)]
pub struct Ceiling(Mutex<Reach>);

/// Two masks of rungs behind one lock, so that the review, the loads and the
/// person's yes never see half of a change.
#[derive(Debug)]
struct Reach {
    /// Verified on disk, accepted by the person or fetched: only grows.
    held: u8,
    /// With a local copy not read yet: only shrinks.
    pending: u8,
}

impl Reach {
    /// The most capable rung of the two masks, if any.
    fn best(&self) -> Option<u32> {
        let both = self.held | self.pending;
        (both != 0).then(|| both.trailing_zeros())
    }

    /// The rungs of `rungs` that may be chosen: from the best one held down, and
    /// each one pending alone, for what lies under it may not be fetched.
    fn below(&self, rungs: u8) -> u8 {
        let from_held = match self.held {
            0 => 0,
            held => ALL_RUNGS << held.trailing_zeros(),
        };
        match from_held | self.pending {
            0 => rungs,
            open => rungs & open,
        }
    }
}

fn rung_bit(rung: usize) -> u8 {
    if rung < 8 { 1 << rung } else { 0 }
}

impl Ceiling {
    /// `held` is the best rung the person has or accepted (`usize::MAX`: none),
    /// `pending` the mask of those with a local copy to be read.
    pub fn new(held: usize, pending: u8) -> Self {
        let held = rung_bit(held);
        Self(Mutex::new(Reach { held, pending }))
    }

    fn reach(&self) -> MutexGuard<'_, Reach> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The most capable rung allowed, `usize::MAX` while any is.
    #[cfg(test)]
    pub fn get(&self) -> usize {
        self.reach().best().map_or(usize::MAX, |best| best as usize)
    }

    /// `rungs` less those the ceiling keeps out.
    pub fn below(&self, rungs: u8) -> u8 {
        self.reach().below(rungs)
    }

    /// The person has `rung`, or said yes to it (`usize::MAX`: nothing).
    pub fn hold(&self, rung: usize) {
        self.reach().held |= rung_bit(rung);
    }

    /// Whether the local copy of `rung` is still to be read.
    pub fn is_pending(&self, rung: usize) -> bool {
        self.reach().pending & rung_bit(rung) != 0
    }

    /// The local copy of `rung` was read, or there is none: it is held if `found`.
    pub fn reviewed(&self, rung: usize, found: bool) {
        let mut reach = self.reach();
        reach.pending &= !rung_bit(rung);
        if found {
            reach.held |= rung_bit(rung);
        }
    }

    /// Whether nothing limits it yet: the first choice is made freely.
    pub fn is_free(&self) -> bool {
        self.reach().best().is_none()
    }

    /// Whether the pieces of `rung` may be fetched; if so the person has it from now.
    /// A copy not read yet is not something the person has: above the best rung
    /// held, or with none held, the fetch waits for the review.
    pub fn admit(&self, rung: usize) -> bool {
        let mut reach = self.reach();
        let allowed = match reach.held {
            0 => reach.pending == 0,
            held => rung >= held.trailing_zeros() as usize,
        };
        if allowed {
            reach.held |= rung_bit(rung);
        }
        allowed
    }
}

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
    ///
    /// The votes for the last rung do not count while another one announced is kept:
    /// a node sent to it would otherwise change with its own vote which rung is the
    /// capable one, and go back and forth. Nor do votes hold back a better rung that
    /// all the offers together afford: the split leaves what choosing it asks for
    /// ([`LADDER_UP_MARGIN`]), or the rest could never move up to it. Where all serve
    /// the last rung there is nothing to split: they move up together, and a newcomer
    /// joins them.
    ///
    /// The fast group is formed or enlarged while the rest keeps the capable rung
    /// with [`LADDER_UP_MARGIN`], and kept, once its members all announce the fast
    /// rung, while the rest does with [`LADDER_MARGIN`]. A node that serves a rung it
    /// holds whole by itself ([`Ladder::held_alone`]) never goes to it.
    pub fn split(&self, offers: &[Offer]) -> Split {
        let last = self.rungs.len().checked_sub(1);
        let served = self
            .most_announced(offers, last, ALL_RUNGS)
            .filter(|&(i, _)| self.fits_with(offers, i, LADDER_MARGIN))
            .or_else(|| self.most_announced(offers, None, ALL_RUNGS))
            .map(|(i, _)| i);
        let capable = match served {
            served if served == last => served,
            served => served.into_iter().chain(self.affordable(offers)).min(),
        };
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
            .filter(|o| o.bytes > 0 && o.counts_for(fast) && self.held_alone(o).is_none())
            .collect();
        if fast_offers.is_empty() {
            return only.clone();
        }
        fast_offers.sort_by_key(|o| (o.bytes, o.key));

        let keeps = |fast_len: usize| {
            let fast_keys = &fast_offers[..fast_len];
            let margin = match fast_keys.iter().all(|o| o.rung == Some(fast)) {
                true => LADDER_MARGIN,
                false => LADDER_UP_MARGIN,
            };
            let rest: Vec<Offer> = offers
                .iter()
                .copied()
                .filter(|offer| !fast_keys.iter().any(|fast| fast.key == offer.key))
                .collect();
            self.fits_with(&rest, capable, margin)
        };

        // Nobody is sent to a smaller model those sent cannot serve whole in
        // memory: they would run it from disk, and they stay as spare copies.
        let Some(fast_len) = (1..=fast_offers.len())
            .rev()
            .find(|&n| keeps(n))
            .filter(|&n| self.fits_with(&fast_offers[..n], fast, LADDER_MARGIN))
        else {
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

    /// What the node of `key` chooses on: the offers of its side of the [`Split`] and
    /// the rungs that side may serve.
    pub fn group_of(&self, offers: &[Offer], key: u64) -> (Vec<Offer>, u8) {
        let split = self.split(offers);
        let in_fast = split.fast_keys.contains(&key);
        let seen = (offers.iter().copied())
            .filter(|offer| split.fast_keys.contains(&offer.key) == in_fast)
            .collect();
        let mask = match split.fast {
            Some(rung) if in_fast => 1 << rung,
            fast => {
                // Its own rung held alone. With no fast group, a node is not left on a
                // rung that one which holds a better one alone no longer serves.
                let floor = (offers.iter().find(|o| o.key == key)).and_then(|own| {
                    self.held_alone(own).or_else(|| {
                        (offers.iter().filter_map(|o| self.held_alone(o)).min())
                            .filter(|&i| fast.is_none() && own.counts_for(i))
                    })
                });
                floor.map_or(ALL_RUNGS, |floor| ALL_RUNGS >> (7 - floor))
            }
        };
        (seen, mask)
    }

    /// The rung above the last that the node of `offer` serves, or a lesser one, and
    /// holds whole by itself with [`LADDER_MARGIN`]: it stays on it whatever most
    /// nodes serve, so it goes to no fast group and follows nobody below it. Once its
    /// memory no longer holds it, it is one more node: it comes back by the usual
    /// rules, with their wider margin, so memory near the limit does not swing it.
    fn held_alone(&self, offer: &Offer) -> Option<usize> {
        let serving = offer.rung?;
        (serving..self.rungs.len().saturating_sub(1))
            .find(|&i| self.fits_with(std::slice::from_ref(offer), i, LADDER_MARGIN))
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
            // Each is as large as its node says it is.
            .fold(0, u64::saturating_add)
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
    pub(crate) fn most_announced(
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
/// a rung unless its offers fall under its need: then it no longer fits.
///
/// A node off its target also follows the others at once, even within
/// [`SETTLE`]: to a rung it accepts that more than half the nodes it knows
/// announce, or exactly half when that rung is its target. The nodes it knows
/// are the offers that announce a rung and accept the one followed, its own
/// included for a node. A node at its target never follows: the first to move
/// is not dragged back by those still behind, and two halves that see the same
/// offers break the tie the same way instead of crossing. What the rule says to
/// one node it says to all, and the first to move pull the rest. Having followed
/// once, a node does not follow again within [`SETTLE`]: whatever the network
/// says, it gets to load what it chose.
#[derive(Debug, Clone)]
pub struct Choice {
    started: Instant,
    waits: Waits,
    /// The rungs this node may serve (bit i = rung i); [`ALL_RUNGS`] for a client.
    accepts: u8,
    current: Option<usize>,
    /// When `current` was chosen.
    since: Instant,
    /// When it last followed the others.
    followed: Option<Instant>,
    /// Since when the current rung has not fitted while a lesser one is the target.
    short_since: Option<Instant>,
    /// Since when a more capable rung has fitted.
    roomy_since: Option<Instant>,
    /// The move the rule waits for: the rung, and when it is due.
    pending: Option<(usize, Instant)>,
    /// The rung served before `current`.
    previous: Option<usize>,
    /// Times it came straight back to it: a memory that goes up and down would
    /// have it change models for ever.
    round_trips: u32,
    /// Until when a choice made with the listening cut short is provisional: the end
    /// of the listening it would have had.
    early: Option<Instant>,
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
            followed: None,
            short_since: None,
            roomy_since: None,
            pending: None,
            previous: None,
            round_trips: 0,
            early: None,
        }
    }

    /// `wait` after the round trips made.
    fn stretched(&self, wait: Duration) -> Duration {
        (wait.saturating_mul(1 << self.round_trips)).min(wait.max(LONGEST_WAIT))
    }

    /// How long after the start it chooses nothing.
    pub fn listen(&self) -> Duration {
        self.waits.listen
    }

    /// Little is left to listen for: it chooses from `listen` after the start on.
    /// A choice made before the listening it cuts short is over is provisional.
    pub fn listen_at_most(&mut self, listen: Duration) {
        if listen < self.waits.listen {
            self.early = Some(self.started + self.waits.listen);
            self.waits.listen = listen;
        }
    }

    /// Whether the choice may still move at once to a better rung.
    pub fn provisional(&self, now: Instant) -> bool {
        self.early.is_some_and(|until| now < until)
    }

    /// Moves at once to `rung`, more capable than the one chosen early: once, and
    /// only while provisional. Whether it moved.
    pub fn upgrade_early(&mut self, rung: usize, now: Instant) -> bool {
        // The most capable rung is the first.
        let better = self.current.is_some_and(|current| rung < current);
        if !better || !self.provisional(now) {
            return false;
        }
        self.go_back(rung, now);
        self.early = None;
        true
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
        // Calm for long enough, it forgets how it went to and fro.
        let calm = CALM.max(self.stretched(self.waits.settle).saturating_mul(2));
        if now.saturating_duration_since(self.since) >= calm {
            self.previous = None;
            self.round_trips = 0;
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
        // Chosen early, only `upgrade_early` moves it until the listening is over.
        if self.provisional(now) {
            return Some(current);
        }
        let Some(target) = target else {
            return Some(current);
        };
        let settle = self.stretched(self.waits.settle);
        let may_follow = (self.followed).is_none_or(|at| now >= at + settle);
        if may_follow
            && target != current
            && let Some((rung, n)) = ladder.most_announced(offers, Some(current), accepts)
            && (n * 2 > ladder.known_for(offers, rung)
                || (n * 2 == ladder.known_for(offers, rung) && rung == target))
        {
            self.settle(rung, now);
            self.followed = Some(now);
            return Some(rung);
        }

        let offered = ladder.offered(offers, current);
        let short = target > current && (offered as f64) < ladder.needed(current, LADDER_MARGIN);
        self.short_since = short.then(|| self.short_since.unwrap_or(now));
        self.roomy_since = (target < current).then(|| self.roomy_since.unwrap_or(now));
        // What is served no longer fits: nobody answers meanwhile, so leaving it is
        // never held back, however often the choice went to and fro.
        let gone = offered < ladder.rungs[current].need;
        let not_before = if gone { now } else { self.since + settle };
        let up_after = self.stretched(self.waits.up_after);
        self.pending = match (self.short_since, self.roomy_since) {
            (Some(at), _) => Some((target, (at + self.waits.down_after).max(not_before))),
            (_, Some(at)) => Some((target, (at + up_after).max(not_before))),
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

    /// The offers were not looked at for a while (the PC slept): what was being
    /// waited for is counted again.
    pub fn interrupted(&mut self) {
        self.short_since = None;
        self.roomy_since = None;
        self.pending = None;
    }

    /// Goes back to `rung`, left for one that did not run: from there it follows
    /// the others no sooner than after having followed them.
    pub fn go_back(&mut self, rung: usize, now: Instant) {
        self.settle(rung, now);
        self.followed = Some(now);
    }

    /// Drops the choice made: the next step chooses afresh.
    pub fn forget(&mut self) {
        self.current = None;
        self.short_since = None;
        self.roomy_since = None;
        self.pending = None;
    }

    fn settle(&mut self, rung: usize, now: Instant) {
        if let Some(current) = self.current
            && current != rung
        {
            if self.previous == Some(rung) {
                self.round_trips = (self.round_trips + 1).min(8);
            }
            self.previous = Some(current);
        }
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
    fn a_ceiling_is_the_best_of_what_is_held_and_what_may_yet_be() {
        assert_eq!(Ceiling::new(usize::MAX, 0).get(), usize::MAX);
        // Only copies to be read: the best of them for the time being.
        let pending = Ceiling::new(usize::MAX, 0b110);
        assert_eq!(pending.get(), 1);
        assert_eq!(pending.below(0b111), 0b110);
        pending.reviewed(1, false);
        assert_eq!(pending.get(), 2);
        pending.reviewed(2, false);
        assert_eq!(pending.get(), usize::MAX);
        assert_eq!(Ceiling::new(0, 0).below(0b111), 0b111);
    }

    /// What lies between the rung held and a copy not read yet could not be fetched.
    #[test]
    fn a_copy_not_read_opens_only_its_own_rung() {
        assert_eq!(Ceiling::new(2, 0b1).below(0b111), 0b101);
        assert_eq!(Ceiling::new(usize::MAX, 0b1).below(0b111), 0b001);
    }

    #[test]
    fn the_person_s_yes_outlives_what_the_review_finds() {
        let ceiling = Ceiling::new(2, 0b11);
        ceiling.hold(1);
        ceiling.reviewed(0, false);
        ceiling.reviewed(1, false);
        assert_eq!(ceiling.get(), 1);
        ceiling.hold(usize::MAX);
        assert_eq!(ceiling.get(), 1);
    }

    #[test]
    fn what_is_admitted_is_held_and_what_is_above_is_not_admitted() {
        let ceiling = Ceiling::new(2, 0b1);
        assert!(!ceiling.admit(1), "the copy above is not read yet");
        assert!(ceiling.admit(2));
        ceiling.reviewed(0, false);
        assert_eq!(ceiling.get(), 2);
        assert!(!ceiling.admit(1));
        // Nothing held and a copy to be read: the fetch waits for it.
        let waiting = Ceiling::new(usize::MAX, 0b1);
        assert!(!waiting.admit(1));
        waiting.reviewed(0, false);
        assert!(waiting.admit(1));
        assert_eq!(waiting.get(), 1, "fetched, so held");
        // Free: the one held first becomes the ceiling.
        let free = Ceiling::new(usize::MAX, 0);
        free.hold(1);
        assert_eq!(free.get(), 1);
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
            offer_key(None, 12, 22),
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
        let base = vec![offer_key(Some(2), 13, 11), offer_key(Some(1), 40, 22)];
        let dropped = vec![offer_key(Some(2), 12, 11), offer_key(Some(1), 40, 22)];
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

    /// Steps every node of `nodes` (its offer, with the rung it starts on) every five
    /// seconds for half an hour; the rungs they end on and how many times each moved.
    fn half_an_hour(nodes: Vec<Offer>) -> (Vec<Option<usize>>, Vec<usize>) {
        half_an_hour_late(nodes, 0)
    }

    /// `half_an_hour` where each node hears of the others' rungs `late` steps after
    /// they changed.
    fn half_an_hour_late(mut nodes: Vec<Offer>, late: usize) -> (Vec<Option<usize>>, Vec<usize>) {
        let ladder = ladder();
        let t0 = Instant::now();
        let mut choices: Vec<Choice> = (nodes.iter())
            .map(|node| {
                let mut choice = Choice::new(t0, node.accepts);
                if let Some(rung) = node.rung {
                    choice.settle(rung, t0);
                }
                choice
            })
            .collect();
        let mut moves = vec![0; nodes.len()];
        let mut said = std::collections::VecDeque::from([nodes.clone()]);
        for tick in 0..360 {
            let now = t0 + LISTEN + Duration::from_secs(5 * tick);
            said.truncate(late + 1);
            let heard = said.back().expect("something was said").clone();
            for (i, node) in nodes.iter_mut().enumerate() {
                let mut offers = heard.clone();
                offers[i] = *node;
                let (seen, mask) = ladder.group_of(&offers, node.key);
                let rung = choices[i].step_within(&ladder, &seen, mask, now);
                if rung != node.rung {
                    node.rung = rung;
                    moves[i] += 1;
                }
            }
            said.push_front(nodes.clone());
        }
        (nodes.iter().map(|node| node.rung).collect(), moves)
    }

    /// Seen on a real network: one node held the capable rung alone, another could only
    /// serve the fast one, and the third went from one to the other every five seconds,
    /// because its own vote changed which rung the split kept.
    #[test]
    fn a_third_node_does_not_swing_between_the_capable_rung_and_the_fast_one() {
        let small = Offer {
            accepts: 0b100,
            ..offer_key(Some(2), 12, 2)
        };
        let nodes = vec![offer_key(Some(1), 60, 1), small, offer_key(None, 15, 3)];
        let (rungs, moves) = half_an_hour(nodes);
        assert_eq!(moves, [0, 0, 1], "ended on {rungs:?}");
        assert_eq!(rungs, [Some(1), Some(2), Some(2)]);
    }

    /// Nodes that could serve a better rung together are not split so that they never
    /// reach it: nobody is sent to the fast one while the rest could not move up.
    #[test]
    fn the_split_leaves_the_nodes_room_to_move_up_together() {
        let nodes = vec![
            offer_key(Some(1), 45, 1),
            offer_key(Some(1), 45, 2),
            offer_key(Some(1), 45, 3),
        ];
        let (rungs, moves) = half_an_hour(nodes);
        assert_eq!(rungs, [Some(0); 3]);
        assert_eq!(moves, [1, 1, 1]);
    }

    /// An automatic node finishes the answers under way before it changes rung,
    /// announcing the old one meanwhile: the others hear of a change up to 120 s
    /// late. That makes no node change back and forth.
    #[test]
    fn late_announcements_do_not_make_the_nodes_swing() {
        let small = Offer {
            accepts: 0b100,
            ..offer_key(Some(2), 12, 2)
        };
        let networks = [
            vec![offer_key(Some(1), 60, 1), small, offer_key(None, 15, 3)],
            vec![
                offer_key(Some(1), 45, 1),
                offer_key(Some(1), 45, 2),
                offer_key(Some(1), 45, 3),
            ],
            vec![
                offer_key(None, 60, 1),
                offer_key(None, 15, 2),
                offer_key(None, 15, 3),
                offer_key(None, 10, 4),
                offer_key(None, 6, 5),
            ],
            vec![
                offer_key(Some(2), 45, 1),
                offer_key(Some(2), 30, 2),
                offer_key(Some(1), 20, 3),
                offer_key(None, 10, 4),
                offer_key(Some(2), 6, 5),
                offer_key(None, 45, 6),
            ],
        ];
        for (n, nodes) in networks.into_iter().enumerate() {
            // Steps of 5 s.
            for late in 1..=24 {
                let (_, late_moves) = half_an_hour_late(nodes.clone(), late);
                assert!(
                    late_moves.iter().all(|&m| m <= 2),
                    "network {n}, {late} steps late: {late_moves:?}"
                );
            }
        }
    }

    /// A PC that holds the capable rung alone and a small one left over: the small
    /// one stays, as it cannot serve the fast rung whole. Once alone, it takes the
    /// only thing it can, disk and all.
    #[test]
    fn a_small_node_left_over_keeps_the_capable_rung() {
        let small = offer_key(Some(1), 3, 2);
        let nodes = vec![offer_key(Some(1), 40, 1), small];
        assert_eq!(ladder().split(&nodes).fast, None);
        let (rungs, moves) = half_an_hour(nodes);
        assert_eq!((rungs, moves), (vec![Some(1); 2], vec![0, 0]));
        let (rungs, _) = half_an_hour(vec![small]);
        assert_eq!(rungs, [Some(2)]);
    }

    /// Offers as large as they can be said add up without wrapping around.
    #[test]
    fn offers_too_large_to_add_up_saturate() {
        let offers = vec![offer(Some(0), offer_bytes(u32::MAX)); 41];
        assert_eq!(ladder().offered(&offers, 0), u64::MAX);
    }

    /// Whatever the network says, a node that has just followed the others stays where
    /// it went: a person who opens the app sees one model load, not a dance.
    #[test]
    fn a_node_follows_the_others_once_and_then_stays() {
        let mine = |rung| offer_key(rung, 15, 3);
        let up = |rung| [mine(rung), offer(Some(1), 60), offer(Some(1), 60)];
        let down = |rung| [mine(rung), offer(Some(2), 6), offer(Some(2), 6)];
        let (mut choice, at) = settled_on(2, &down(None));
        let mut moves = vec![];
        for tick in 1..120 {
            let before = choice.current();
            let offers = if tick % 2 == 1 {
                up(before)
            } else {
                down(before)
            };
            let rung = choice.step(&ladder(), &offers, at + Duration::from_secs(5 * tick));
            if rung != before {
                moves.push((tick, rung));
            }
        }
        assert_eq!(moves, [(1, Some(1))]);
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
    fn a_listen_cut_short_chooses_from_then_on() {
        let t0 = Instant::now();
        let mut choice = Choice::new(t0, ALL_RUNGS);
        let own = [offer(None, 40)];
        assert_eq!(choice.step(&ladder(), &own, t0), None);
        let short = LISTEN / 10;
        choice.listen_at_most(short);
        // Never longer than it was.
        choice.listen_at_most(LISTEN);
        assert_eq!(choice.step(&ladder(), &own, t0 + short / 2), None);
        assert_eq!(choice.step(&ladder(), &own, t0 + short), Some(1));
    }

    /// A choice that chose rung 2 at 3 seconds, its listening cut short.
    fn chosen_early(t0: Instant) -> Choice {
        let mut choice = Choice::new(t0, ALL_RUNGS);
        choice.listen_at_most(Duration::from_secs(3));
        assert!(!choice.upgrade_early(0, t0), "nothing chosen yet");
        choice.current = Some(2);
        choice
    }

    #[test]
    fn an_early_choice_moves_once_to_a_better_rung_heard_while_it_would_have_listened() {
        let t0 = Instant::now();
        let mut choice = chosen_early(t0);
        let at = t0 + Duration::from_secs(10);
        assert!(!choice.upgrade_early(3, at), "never to a lesser one");
        assert!(!choice.upgrade_early(2, at));
        assert!(choice.upgrade_early(1, at));
        assert_eq!(choice.current(), Some(1));
        assert!(!choice.upgrade_early(0, at), "not twice");
    }

    #[test]
    fn an_early_choice_does_not_follow_the_others() {
        let t0 = Instant::now();
        let mut choice = chosen_early(t0);
        let others = [offer(Some(0), 40), offer(Some(0), 40), offer(Some(2), 40)];
        let at = t0 + Duration::from_secs(10);
        assert_eq!(choice.step(&ladder(), &others, at), Some(2));
    }

    #[test]
    fn an_early_choice_keeps_to_the_usual_waits_once_the_listening_is_over() {
        let t0 = Instant::now();
        let mut choice = chosen_early(t0);
        assert!(!choice.upgrade_early(1, t0 + LISTEN + Duration::from_secs(10)));
        assert_eq!(choice.current(), Some(2));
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

    /// Steps `choice` every second from `t` with `seen` until it moves to `to`:
    /// how long that took.
    fn takes(choice: &mut Choice, t: &mut Instant, seen: &[Offer], to: usize) -> Duration {
        let from = *t;
        while choice.step(&ladder(), seen, *t) != Some(to) {
            *t += Duration::from_secs(1);
            assert!(*t - from < Duration::from_secs(24 * 3600), "it never moves");
        }
        *t - from
    }

    #[test]
    fn each_round_trip_doubles_the_wait() {
        let (mut choice, mut t) = settled_on(0, &offers(4, Some(0), 200));
        let (poor, roomy) = (offers(4, None, 40), offers(4, None, 200));
        assert_eq!(takes(&mut choice, &mut t, &poor, 1), DOWN_AFTER);
        // Once there was no round trip yet: the usual wait.
        assert_eq!(takes(&mut choice, &mut t, &roomy, 0), UP_AFTER);
        assert_eq!(takes(&mut choice, &mut t, &poor, 1), DOWN_AFTER);
        assert_eq!(takes(&mut choice, &mut t, &roomy, 0), UP_AFTER * 4);
        for _ in 0..4 {
            takes(&mut choice, &mut t, &poor, 1);
            takes(&mut choice, &mut t, &roomy, 0);
        }
        // Never more than the longest wait.
        takes(&mut choice, &mut t, &poor, 1);
        assert_eq!(takes(&mut choice, &mut t, &roomy, 0), LONGEST_WAIT);
        takes(&mut choice, &mut t, &poor, 1);
        // Calm for long enough, it starts afresh.
        let calm = offers(4, None, 40);
        for hour in 1..=5 {
            let later = t + Duration::from_secs(3600) * hour;
            assert_eq!(choice.step(&ladder(), &calm, later), Some(1));
        }
        t += Duration::from_secs(5 * 3600);
        assert_eq!(takes(&mut choice, &mut t, &roomy, 0), UP_AFTER);
    }

    #[test]
    fn a_model_that_no_longer_fits_is_left_at_the_usual_pace_after_many_round_trips() {
        let (mut choice, mut t) = settled_on(0, &offers(4, Some(0), 200));
        let (poor, roomy) = (offers(4, None, 40), offers(4, None, 200));
        for _ in 0..5 {
            takes(&mut choice, &mut t, &poor, 1);
            takes(&mut choice, &mut t, &roomy, 0);
        }
        assert_eq!(takes(&mut choice, &mut t, &poor, 1), DOWN_AFTER);
    }

    #[test]
    fn going_back_stays_there_though_others_serve_another() {
        let (mut choice, t1) = settled_on(0, &offers(4, Some(0), 200));
        choice.forget();
        choice.go_back(1, t1);
        // Most announce the smallest, and it would follow them on a fresh choice.
        let others = offers(4, Some(2), 200);
        assert_eq!(choice.step(&ladder(), &others, t1 + MIN), Some(1));
    }

    #[test]
    fn a_gap_between_samples_starts_the_waits_again() {
        let (mut choice, t1) = settled_on(0, &offers(4, Some(0), 200));
        let poor = offers(4, Some(0), 40);
        assert_eq!(choice.step(&ladder(), &poor, t1 + MIN), Some(0));
        choice.interrupted();
        let later = t1 + MIN * 60;
        assert_eq!(choice.step(&ladder(), &poor, later), Some(0));
        assert_eq!(choice.step(&ladder(), &poor, later + DOWN_AFTER), Some(1));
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
    fn a_fresh_rung_is_kept_ten_minutes_unless_it_no_longer_fits() {
        // Under the keep margin, but it fits: kept until SETTLE ends, then down at
        // once.
        let (mut choice, t1) = settled_on(0, &offers(4, Some(0), 200));
        let short = offers(4, Some(0), 110);
        for minute in 1..10 {
            assert_eq!(choice.step(&ladder(), &short, t1 + MIN * minute), Some(0));
        }
        assert_eq!(choice.pending(t1 + MIN * 9), Some((1, MIN)));
        assert_eq!(choice.step(&ladder(), &short, t1 + SETTLE), Some(1));

        // Under its need: down after the usual wait, fresh or not.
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

    #[test]
    fn a_node_near_the_threshold_keeps_its_side_of_the_split() {
        // The rest offers 36 of the 30 the capable rung needs: between the margins.
        let on = |rung| vec![offer_key(Some(rung), 12, 1), offer_key(Some(1), 36, 2)];
        let split = ladder().split(&on(2));
        assert_eq!((split.fast, split.fast_keys), (Some(2), vec![1]));
        assert_eq!(ladder().split(&on(1)).fast, None);
    }

    #[test]
    fn entering_the_fast_group_still_asks_for_the_wider_margin() {
        // The second small node would leave 36 for the capable rung: not enough to
        // join, though the group is kept with that.
        let nodes = |second, rest| {
            vec![
                offer_key(Some(2), 12, 1),
                offer_key(Some(second), 13, 2),
                offer_key(Some(1), rest, 3),
            ]
        };
        assert_eq!(ladder().split(&nodes(1, 36)).fast_keys, vec![1]);
        assert_eq!(ladder().split(&nodes(2, 36)).fast_keys, vec![1, 2]);
        assert_eq!(ladder().split(&nodes(1, 40)).fast_keys, vec![1, 2]);
    }

    /// A node that holds the capable rung alone, and two small ones on the last
    /// rung, the majority, that can serve it between them.
    fn holder_and_smalls() -> Vec<Offer> {
        vec![
            offer_key(Some(1), 40, 1),
            offer_key(Some(2), 6, 2),
            offer_key(Some(2), 7, 3),
        ]
    }

    #[test]
    fn a_node_that_holds_the_capable_model_alone_stays_on_it() {
        let nodes = holder_and_smalls();
        let split = ladder().split(&nodes);
        assert_eq!((split.capable, split.fast), (Some(1), Some(2)));
        assert_eq!(split.fast_keys, vec![2, 3]);
        assert_eq!(ladder().group_of(&nodes, 1).1, 0b11);
        let (rungs, moves) = half_an_hour(nodes);
        assert_eq!(
            (rungs, moves),
            (vec![Some(1), Some(2), Some(2)], vec![0; 3])
        );
    }

    /// The small ones cannot serve the last rung without it: they join it instead of
    /// staying on a model that does not run.
    #[test]
    fn small_nodes_that_cannot_run_the_last_rung_join_the_one_held_alone() {
        let nodes = vec![
            offer_key(Some(1), 40, 1),
            offer_key(Some(2), 3, 2),
            offer_key(Some(2), 3, 3),
        ];
        let (rungs, moves) = half_an_hour(nodes);
        assert_eq!((rungs, moves), (vec![Some(1); 3], vec![0, 1, 1]));
    }

    #[test]
    fn it_still_climbs_to_a_better_model_the_network_can_hold() {
        let nodes = vec![
            offer_key(Some(1), 40, 1),
            offer_key(Some(1), 50, 2),
            offer_key(Some(1), 50, 3),
        ];
        let (rungs, moves) = half_an_hour(nodes);
        assert_eq!((rungs, moves), (vec![Some(0); 3], vec![1; 3]));
    }

    #[test]
    fn memory_near_the_limit_does_not_swing_it() {
        // Kept from 34.5 once served.
        let mask = |rung, bytes| {
            let mut nodes = holder_and_smalls();
            nodes[0] = offer_key(Some(rung), bytes, 1);
            ladder().group_of(&nodes, 1).1
        };
        for bytes in [35, 38, 39, 45] {
            assert_eq!(mask(1, bytes), 0b11, "{bytes}");
        }
        assert_eq!(mask(1, 34), ALL_RUNGS);
        // Once off it, it is not held: it comes back as any node does.
        assert_eq!(mask(2, 45), ALL_RUNGS);
        // A tenth up and down, for three hours.
        for period in [1, 12, 61, 121] {
            let wave = |i: usize, tick: usize, bytes: u64| match (i, (tick / period) % 2) {
                (0, 1) => bytes - bytes / 10,
                _ => bytes,
            };
            let ran = simulate(&holder_and_smalls(), &[0; 3], 0, wave);
            assert_eq!(ran.moves, [0; 3], "period {period}");
        }
    }

    /// Where the nodes of a simulation end and what it took them.
    #[derive(Debug)]
    struct Ran {
        /// How many times each changed what it serves.
        moves: Vec<usize>,
    }

    /// Three hours of five-second steps of `nodes`, each announcing what it has
    /// chosen and serving it once it has fetched it: `takes[i]` steps the download
    /// of a rung takes node `i` (`usize::MAX`: it never ends). `bytes` is what node
    /// `i` offers at each step, and the others hear of rungs and offers `late` steps
    /// after they changed.
    fn simulate(
        nodes: &[Offer],
        takes: &[usize],
        late: usize,
        bytes: impl Fn(usize, usize, u64) -> u64,
    ) -> Ran {
        let ladder = ladder();
        let t0 = Instant::now();
        let mut nodes = nodes.to_vec();
        let base: Vec<u64> = nodes.iter().map(|node| node.bytes).collect();
        let mut choices: Vec<Choice> = (nodes.iter())
            .map(|node| {
                let mut choice = Choice::new(t0, node.accepts);
                if let Some(rung) = node.rung {
                    choice.settle(rung, t0);
                }
                choice
            })
            .collect();
        let mut served: Vec<Option<usize>> = nodes.iter().map(|node| node.rung).collect();
        let mut fetched = vec![[0; 3]; nodes.len()];
        let mut moves = vec![0; nodes.len()];
        let mut said = std::collections::VecDeque::from([nodes.clone()]);
        for tick in 0..2160 {
            let now = t0 + LISTEN + Duration::from_secs(5) * tick as u32;
            said.truncate(late + 1);
            let heard = said.back().expect("something was said").clone();
            for (i, node) in nodes.iter_mut().enumerate() {
                node.bytes = bytes(i, tick, base[i]);
                let mut offers = heard.clone();
                offers[i] = *node;
                let (seen, mask) = ladder.group_of(&offers, node.key);
                let Some(rung) = choices[i].step_within(&ladder, &seen, mask, now) else {
                    continue;
                };
                node.rung = Some(rung);
                if served[i] == Some(rung) {
                    continue;
                }
                if served[i].is_none() || fetched[i][rung] >= takes[i] {
                    served[i] = Some(rung);
                    moves[i] += 1;
                } else {
                    fetched[i][rung] += 1;
                }
            }
            said.push_front(nodes.clone());
        }
        Ran { moves }
    }

    /// Networks of two to six nodes, near the thresholds of the ladder.
    fn networks() -> Vec<Vec<Offer>> {
        let small = Offer {
            accepts: 0b100,
            ..offer_key(Some(2), 12, 2)
        };
        vec![
            vec![offer_key(Some(1), 60, 1), small, offer_key(None, 15, 3)],
            vec![
                offer_key(Some(1), 45, 1),
                offer_key(Some(1), 45, 2),
                offer_key(Some(1), 45, 3),
            ],
            vec![
                offer_key(None, 60, 1),
                offer_key(None, 15, 2),
                offer_key(None, 15, 3),
                offer_key(None, 10, 4),
                offer_key(None, 6, 5),
            ],
            vec![
                offer_key(Some(2), 45, 1),
                offer_key(Some(2), 30, 2),
                offer_key(Some(1), 20, 3),
                offer_key(None, 10, 4),
                offer_key(Some(2), 6, 5),
                offer_key(None, 45, 6),
            ],
            vec![offer_key(Some(1), 70, 1), offer_key(Some(1), 70, 2)],
            vec![offer_key(Some(0), 50, 1), offer_key(Some(0), 50, 2)],
            vec![
                offer_key(Some(0), 60, 1),
                offer_key(Some(0), 20, 2),
                offer_key(Some(0), 12, 3),
            ],
            vec![offer_key(Some(1), 66, 1), offer_key(Some(1), 66, 2)],
            vec![offer_key(Some(0), 58, 1), offer_key(Some(0), 58, 2)],
            vec![
                offer_key(Some(1), 45, 1),
                offer_key(Some(1), 45, 2),
                offer_key(Some(1), 42, 3),
            ],
            vec![offer_key(Some(2), 20, 1), offer_key(Some(2), 20, 2)],
            vec![offer_key(Some(1), 40, 1), offer_key(Some(1), 3, 2)],
            vec![offer_key(Some(2), 13, 11), offer_key(Some(1), 40, 22)],
        ]
    }

    /// Three moves at most: one network climbs rung by rung. Without the narrower
    /// margin for the fast group, some nodes move over thirty times. A fifth up and
    /// down still swings some networks: it crosses both margins.
    /// Every network, its offers waving down by a `nth` of them, with each period
    /// and each set of nodes against the rest: no node moves more than `most` times
    /// in three hours.
    fn waving(nth: u64, most: usize) {
        for (n, nodes) in networks().into_iter().enumerate() {
            for period in [1, 12, 59, 61, 119, 121, 240] {
                // Which nodes wave against which.
                for phase in [0_usize, 1, 2, 0b10_1010, 0b01_0101] {
                    let wave = |i: usize, tick: usize, bytes: u64| match (tick / period
                        + ((phase >> i) & 1))
                        % 2
                    {
                        1 => bytes - bytes / nth,
                        _ => bytes,
                    };
                    for late in [0, 24] {
                        let ran = simulate(&nodes, &vec![0; nodes.len()], late, wave);
                        assert!(
                            ran.moves.iter().all(|&m| m <= most),
                            "network {n}, period {period}, phase {phase}, {late} late: {ran:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn offers_that_wave_a_tenth_do_not_swing_the_split() {
        waving(10, 3);
    }

    /// A fifth up and down crosses both margins: only the doubled waits hold it
    /// (without them a node moved over thirty times). Nine is the worst found over
    /// more periods (1 to 360 steps) and phases than these; answering comes first,
    /// so leaving a model that no longer fits is not held back to lower it.
    #[test]
    fn offers_that_wave_a_fifth_move_a_node_only_a_few_times() {
        waving(5, 9);
    }

    /// A node that announces what it chose, and not what it still serves, does not
    /// drag the others back while its download does not end.
    #[test]
    fn a_stuck_download_does_not_swing_the_others_when_choices_are_announced() {
        for (n, nodes) in networks().into_iter().enumerate() {
            for stuck in 0..nodes.len() {
                for steps in [0, 200, 1440] {
                    let mut takes = vec![steps; nodes.len()];
                    takes[stuck] = usize::MAX;
                    let ran = simulate(&nodes, &takes, 0, |_, _, bytes| bytes);
                    let others = (ran.moves.iter().enumerate()).filter(|&(i, _)| i != stuck);
                    assert!(
                        others.map(|(_, &m)| m).all(|m| m <= 2),
                        "network {n}, node {stuck} stuck, {steps}: {ran:?}"
                    );
                }
            }
        }
    }
}
