//! The cache admission policy: which sessions' caches go when a node runs out
//! of cache memory, and when a call is refused instead.
//!
//! A PC that has done work for this node weighs more here (`weight`): a larger
//! share of the cache memory, its idle caches go after those of lighter PCs, and
//! its calls are served first (`backlog::Fair`, which keeps a floor for
//! everyone). A PC with no history weighs 1 and has half of the memory. The extra
//! weight counts over free memory and over what others hold above a half: what a
//! PC holds within a half goes last, and never so that another passes its own.
//!
//! Pure on purpose: the node describes its sessions as `Cached` and applies
//! the answer; nothing here reads a clock, the network or a model.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::time::Duration;

use iamule_net::{NO_ROOM_MEMORY, NO_ROOM_QUOTA, PeerId};

/// How long a turn's announced reservation stays valid without being used.
pub const COMMIT_IDLE: Duration = Duration::from_secs(60);

/// A session on a node: the PC (the user of the quota), the conversation's
/// session id, and which visit of its chain to the node it is (a chain visits a
/// node twice for a detached disk tramo: each visit keeps its own caches).
pub type Key = (PeerId, u64, u8);

/// The conversation a session is a visit of: its PC and session id.
fn conversation(key: &Key) -> (PeerId, u64) {
    (key.0, key.1)
}

/// The most a PC can weigh.
pub const MAX_WEIGHT: u32 = 4;
/// Credits from which a PC weighs 2; each further step is ten times the last.
pub const FIRST_STEP: u64 = 100_000;

/// How much a PC weighs for the credits it has on this node.
pub fn weight(credits: u64) -> u32 {
    let steps = std::iter::successors(Some(FIRST_STEP), |step| Some(step * 10))
        .take(MAX_WEIGHT as usize - 1)
        .take_while(|&step| credits >= step);
    1 + steps.count() as u32
}

/// One session as the policy sees it.
#[derive(Clone, Debug)]
pub struct Cached {
    /// The PC (the user of the quota) and the session id.
    pub key: Key,
    pub bytes: u64,
    /// A use counter that only grows: the lower, the idler. Never ties.
    pub last_use: u64,
    /// Bytes reserved for the turn in progress, if there is one.
    pub committed: Option<u64>,
    /// How much its PC weighs (`weight`).
    pub weight: u32,
}

impl Cached {
    /// What this session takes from the memory: its cache or its reservation,
    /// whichever is bigger.
    fn taken(&self) -> u64 {
        self.bytes.max(self.committed.unwrap_or(0))
    }

    /// What it takes while `asker` asks: the asking session only its cache,
    /// since its announcement replaces its old reservation.
    fn taken_while(&self, asker: Option<&Key>) -> u64 {
        if Some(&self.key) == asker {
            self.bytes
        } else {
            self.taken()
        }
    }
}

/// What each PC takes from the memory while `asker` asks (`Cached::taken_while`).
fn usage(held: &[Cached], asker: Option<&Key>) -> HashMap<PeerId, u64> {
    let mut usage = HashMap::new();
    for c in held {
        *usage.entry(c.key.0).or_default() += c.taken_while(asker);
    }
    usage
}

/// What all of `held` takes from the memory (`Cached::taken`): what `trim`
/// measures against the cache memory.
pub fn taken(held: &[Cached]) -> u64 {
    held.iter().map(Cached::taken).sum()
}

/// What a call needs.
#[derive(Clone, Debug)]
pub struct Ask {
    pub key: Key,
    /// Bytes beyond what the session holds now.
    pub extra: u64,
    /// Whether the caller announced the turn beforehand (only those can be
    /// refused for quota).
    pub announced: bool,
    /// How much the asking PC weighs (`weight`).
    pub weight: u32,
}

/// Why a call does not fit. `Display` starts with the wire code the caller
/// recognizes (`NO_ROOM_MEMORY` / `NO_ROOM_QUOTA`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refused {
    /// Not even dropping every cache that may be dropped makes room.
    Memory { needed: u64, room: u64 },
    /// Fitting would take a cache from a PC within its share, and the asking
    /// PC would end above its own; or from one within a half, and the asking PC
    /// would end above the other half. `share` is the limit it would pass.
    Quota { needed: u64, share: u64 },
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refused::Memory { needed, room } => write!(
                f,
                "{NO_ROOM_MEMORY}: the turn needs {needed} bytes of cache and this node can free {room}; \
                 ask for fewer response tokens (max_tokens) or a shorter prompt"
            ),
            Refused::Quota { needed, share } => write!(
                f,
                "{NO_ROOM_QUOTA}: the turn needs {needed} bytes more, which would take the PC past \
                 its share of {share} bytes while others are within theirs"
            ),
        }
    }
}

/// The quota: bytes of this node's cache a PC of `weight` may hold before its
/// caches go first: half of it, and an eighth more for each step above 1.
pub fn share(weight: u32, cache_memory: u64) -> u64 {
    let steps = u64::from(weight.clamp(1, MAX_WEIGHT) - 1);
    cache_memory / 2 + cache_memory / 8 * steps
}

/// What a plan of drops came to.
struct Drops {
    keys: Vec<Key>,
    /// Whether some dropped cache belonged to a PC other than the asker's that
    /// was within its share at that moment.
    hit_other_within_share: bool,
    /// Whether one of those was holding no more than a half: a PC with no
    /// history's share, which every PC keeps whatever the others weigh.
    hit_other_within_half: bool,
    /// What the node holds once they are dropped.
    busy: u64,
    /// What each PC takes once they are dropped.
    usage: HashMap<PeerId, u64>,
}

/// Drops the fewest caches, in order, until what is held plus `extra` fits in
/// `cache_memory` or no candidate is left. Candidates are every session but
/// `asker`, the other visits of its conversation to this node (dropping one would
/// only break the conversation) and those of a conversation with a turn in progress
/// (in any of its visits). The order: caches of PCs above their share (recomputed
/// after each drop), then the asker's PC's own other caches, then those of PCs
/// holding more than a half (only a weight allows it), then the rest; within
/// each group those of the lightest PC first, the idlest among equals. A
/// conversation's visits go together: the other visits of a dropped one go with
/// it.
fn plan_drops(held: &[Cached], asker: Option<&Key>, extra: u64, cache_memory: u64) -> Drops {
    let asker_pc = asker.map(|key| key.0);
    let mut usage = usage(held, asker);
    let mut busy: u64 = usage.values().sum();
    let in_progress: HashSet<_> = (held.iter())
        .filter(|c| c.committed.is_some())
        .map(|c| conversation(&c.key))
        .collect();
    let asking = asker.map(conversation);
    let mut candidates: Vec<&Cached> = held
        .iter()
        .filter(|c| {
            let of = conversation(&c.key);
            !in_progress.contains(&of) && Some(of) != asking
        })
        .collect();
    let mut keys = Vec::new();
    let mut hit_other_within_share = false;
    let mut hit_other_within_half = false;
    let half = share(1, cache_memory);
    while busy.saturating_add(extra) > cache_memory {
        let over = |c: &Cached| usage[&c.key.0] > share(c.weight, cache_memory);
        let group = |c: &Cached| {
            if over(c) {
                0
            } else if Some(c.key.0) == asker_pc {
                1
            } else if usage[&c.key.0] > half {
                2
            } else {
                3
            }
        };
        let order = |&i: &usize| {
            let c = candidates[i];
            (group(c), c.weight, c.last_use)
        };
        let Some(next) = (0..candidates.len()).min_by_key(order) else {
            break;
        };
        let dropped = candidates.swap_remove(next);
        let spared = !over(dropped) && Some(dropped.key.0) != asker_pc;
        hit_other_within_share |= spared;
        hit_other_within_half |= spared && usage[&dropped.key.0] <= half;
        // Its conversation's other visits go with it: alone, their caches serve nothing.
        let of = conversation(&dropped.key);
        let siblings = candidates.extract_if(.., |c| conversation(&c.key) == of);
        for c in std::iter::once(dropped).chain(siblings) {
            busy -= c.bytes;
            *usage.get_mut(&c.key.0).expect("counted above") -= c.bytes;
            keys.push(c.key);
        }
    }
    Drops {
        keys,
        hit_other_within_share,
        hit_other_within_half,
        busy,
        usage,
    }
}

/// Sessions to drop (in order) so `ask` fits in `cache_memory`, or why it cannot.
/// Order: caches of PCs above their share, then the asker's own other caches,
/// then those of PCs above a half, then the rest; lighter PCs' before heavier
/// ones', the idlest among equals. Turns in progress are never dropped. A PC is
/// refused for quota only when fitting takes a cache from another PC within its
/// share and the asker would end above its own, or from one within a half and
/// the asker would end above the other half.
pub fn make_room(held: &[Cached], ask: &Ask, cache_memory: u64) -> Result<Vec<Key>, Refused> {
    let asker = Some(&ask.key);
    let busy: u64 = held.iter().map(|c| c.taken_while(asker)).sum();
    // Nothing to make room for (shrinking a full node is `trim`'s job), or it
    // fits as it is: the common case, answered without planning.
    if ask.extra == 0 || busy.saturating_add(ask.extra) <= cache_memory {
        return Ok(Vec::new());
    }
    let drops = plan_drops(held, asker, ask.extra, cache_memory);
    if drops.busy.saturating_add(ask.extra) > cache_memory {
        return Err(Refused::Memory {
            needed: ask.extra,
            room: cache_memory.saturating_sub(drops.busy),
        });
    }
    let pc = ask.key.0;
    let mine = drops.usage.get(&pc).copied().unwrap_or(0) + ask.extra;
    // Taking from another's half, the asker's weight does not count.
    let limit = if drops.hit_other_within_half {
        cache_memory - share(1, cache_memory)
    } else {
        share(ask.weight, cache_memory)
    };
    if ask.announced && drops.hit_other_within_share && mine > limit {
        return Err(Refused::Quota {
            needed: ask.extra,
            share: limit,
        });
    }
    Ok(drops.keys)
}

/// Sessions to drop (in order) so what is held fits in `cache_memory` again.
/// Same order and exceptions as `make_room` (no asker); turns in progress are
/// spared, so it may not be enough.
pub fn trim(held: &[Cached], cache_memory: u64) -> Vec<Key> {
    plan_drops(held, None, 0, cache_memory).keys
}

/// How many PCs take more than their share of `cache_memory`: those whose
/// caches go first.
pub fn over_share(held: &[Cached], cache_memory: u64) -> usize {
    let weights: HashMap<PeerId, u32> = held.iter().map(|c| (c.key.0, c.weight)).collect();
    usage(held, None)
        .into_iter()
        .filter(|&(pc, taken)| taken > share(weights[&pc], cache_memory))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;
    const MEMORY: u64 = 10 * GB;

    fn cached(pc: PeerId, id: u64, gb: f64, last_use: u64) -> Cached {
        Cached {
            key: (pc, id, 0),
            bytes: (gb * GB as f64) as u64,
            last_use,
            committed: None,
            weight: 1,
        }
    }

    fn committed(mut c: Cached, gb: f64) -> Cached {
        c.committed = Some((gb * GB as f64) as u64);
        c
    }

    fn ask(pc: PeerId, id: u64, gb: f64, announced: bool) -> Ask {
        Ask {
            key: (pc, id, 0),
            extra: (gb * GB as f64) as u64,
            announced,
            weight: 1,
        }
    }

    fn weighing(mut c: Cached, weight: u32) -> Cached {
        c.weight = weight;
        c
    }

    #[test]
    fn weight_grows_by_decades_and_is_capped() {
        let cases = [
            (0, 1),
            (FIRST_STEP - 1, 1),
            (FIRST_STEP, 2),
            (10 * FIRST_STEP - 1, 2),
            (10 * FIRST_STEP, 3),
            (100 * FIRST_STEP, 4),
            (u64::MAX, MAX_WEIGHT),
        ];
        for (credits, expected) in cases {
            assert_eq!(weight(credits), expected, "{credits} credits");
        }
    }

    #[test]
    fn a_pc_with_credits_has_a_larger_share_and_a_new_one_keeps_half() {
        assert_eq!(share(1, MEMORY), MEMORY / 2);
        assert_eq!(share(2, MEMORY), MEMORY / 8 * 5);
        assert_eq!(share(3, MEMORY), MEMORY / 4 * 3);
        assert_eq!(share(4, MEMORY), MEMORY / 8 * 7);
        assert_eq!(share(0, MEMORY), MEMORY / 2);
        assert_eq!(share(9, MEMORY), share(MAX_WEIGHT, MEMORY));
    }

    #[test]
    fn the_cache_of_a_pc_without_credits_goes_before_an_idler_one_with_credits() {
        let (a, b, c) = (PeerId::random(), PeerId::random(), PeerId::random());
        let held = [weighing(cached(a, 1, 4.5, 1), 2), cached(b, 1, 4.5, 2)];
        assert_eq!(
            make_room(&held, &ask(c, 1, 2.0, true), MEMORY),
            Ok(vec![(b, 1, 0)])
        );
    }

    #[test]
    fn a_new_pc_still_gets_room_on_a_node_full_of_pcs_with_credits() {
        let (a, b, c) = (PeerId::random(), PeerId::random(), PeerId::random());
        let held = [
            weighing(cached(a, 1, 5.0, 1), 4),
            weighing(cached(b, 1, 5.0, 2), 4),
        ];
        assert_eq!(
            make_room(&held, &ask(c, 1, 4.0, true), MEMORY),
            Ok(vec![(a, 1, 0)])
        );
    }

    fn heavy(asked: Ask) -> Ask {
        Ask { weight: 4, ..asked }
    }

    #[test]
    fn a_pc_with_credits_takes_what_others_hold_above_their_half_where_a_new_one_cannot() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [weighing(cached(b, 1, 6.0, 1), 4)];
        let refused = make_room(&held, &ask(a, 1, 7.0, true), MEMORY).unwrap_err();
        assert!(matches!(refused, Refused::Quota { .. }), "{refused}");
        assert_eq!(
            make_room(&held, &heavy(ask(a, 1, 7.0, true)), MEMORY),
            Ok(vec![(b, 1, 0)])
        );
    }

    #[test]
    fn a_pc_with_credits_never_takes_the_half_of_another() {
        let (a, b) = (PeerId::random(), PeerId::random());
        for held in [4.0, 5.0] {
            let held = [cached(b, 1, held, 1)];
            assert_eq!(
                make_room(&held, &heavy(ask(a, 1, 7.0, true)), MEMORY),
                Err(Refused::Quota {
                    needed: 7 * GB,
                    share: MEMORY / 2
                })
            );
        }
    }

    /// The turn in progress of the PC with credits counts as its own: what it
    /// asks beyond its half does not come out of another PC's.
    #[test]
    fn a_turn_in_progress_of_a_pc_with_credits_does_not_cost_another_its_half() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [
            weighing(committed(cached(a, 1, 1.0, 1), 4.0), 4),
            cached(b, 1, 4.0, 2),
        ];
        // Another conversation of A.
        let other = make_room(&held, &heavy(ask(a, 2, 4.0, true)), MEMORY);
        assert!(matches!(other, Err(Refused::Quota { .. })), "{other:?}");
        // The same one, announcing a longer turn: 1 held plus 7 more.
        let longer = make_room(&held, &heavy(ask(a, 1, 7.0, true)), MEMORY);
        assert!(matches!(longer, Err(Refused::Quota { .. })), "{longer:?}");
    }

    /// Whatever its weight, what a PC holds above a half goes before the cache
    /// of one within it, however idle that one is.
    #[test]
    fn what_is_above_a_half_goes_before_a_pc_within_its_own() {
        let (a, b, c) = (PeerId::random(), PeerId::random(), PeerId::random());
        let held = [cached(b, 1, 3.0, 1), weighing(cached(a, 1, 6.0, 2), 4)];
        assert_eq!(
            make_room(&held, &ask(c, 1, 2.0, true), MEMORY),
            Ok(vec![(a, 1, 0)])
        );
        // A heavier asker takes it too, and needing more than that, not B's.
        assert_eq!(
            make_room(&held, &heavy(ask(c, 1, 7.0, true)), MEMORY),
            Ok(vec![(a, 1, 0)])
        );
        assert_eq!(
            make_room(&held, &heavy(ask(c, 1, 8.0, true)), MEMORY),
            Err(Refused::Quota {
                needed: 8 * GB,
                share: MEMORY / 2
            })
        );
        assert_eq!(trim(&held, 8 * GB), vec![(a, 1, 0)]);
    }

    #[test]
    fn a_pc_with_credits_counts_as_over_share_only_past_its_own() {
        let a = PeerId::random();
        let held = [weighing(cached(a, 1, 6.0, 1), 4)];
        assert_eq!(over_share(&held, MEMORY), 0);
    }

    #[test]
    fn fits_without_dropping() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [cached(a, 1, 2.0, 1)];
        assert_eq!(make_room(&held, &ask(b, 1, 3.0, true), MEMORY), Ok(vec![]));
    }

    #[test]
    fn a_lone_pc_may_use_all_the_memory() {
        let a = PeerId::random();
        let held = [cached(a, 1, 4.5, 1), cached(a, 2, 4.5, 2)];
        assert_eq!(make_room(&held, &ask(a, 1, 0.5, true), MEMORY), Ok(vec![]));
    }

    #[test]
    fn over_quota_caches_go_first() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [
            cached(b, 1, 2.0, 1),
            cached(a, 1, 3.0, 2),
            cached(a, 2, 4.0, 3),
        ];
        // 9 held + 2 asked > 10: one cache of A goes, the idlest, B's is older but spared.
        assert_eq!(
            make_room(&held, &ask(b, 1, 2.0, true), MEMORY),
            Ok(vec![(a, 1, 0)])
        );
    }

    #[test]
    fn a_pc_back_within_its_share_is_protected() {
        let (a, b, c) = (PeerId::random(), PeerId::random(), PeerId::random());
        let held = [
            cached(b, 1, 3.0, 1), // the idlest of all, but B is within its share
            cached(a, 1, 3.0, 2),
            cached(a, 2, 3.0, 3),
        ];
        // 9 held + 5 asked: A (6) is over, its idlest goes; then A is at 3, within
        // its share, so the next is the idlest of anyone: B's.
        assert_eq!(
            make_room(&held, &ask(c, 1, 5.0, true), MEMORY),
            Ok(vec![(a, 1, 0), (b, 1, 0)])
        );
    }

    #[test]
    fn growing_past_the_share_never_evicts_a_pc_within_its_own() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [cached(b, 1, 4.0, 1)];
        let refused = make_room(&held, &ask(a, 1, 7.0, true), MEMORY).unwrap_err();
        assert!(matches!(refused, Refused::Quota { .. }), "{refused}");
        assert!(refused.to_string().starts_with(NO_ROOM_QUOTA));
    }

    #[test]
    fn turns_in_progress_are_never_dropped() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [committed(cached(b, 1, 6.0, 1), 6.0)];
        let refused = make_room(&held, &ask(a, 1, 5.0, true), MEMORY).unwrap_err();
        assert!(matches!(refused, Refused::Memory { .. }), "{refused}");
        assert!(refused.to_string().starts_with(NO_ROOM_MEMORY));
    }

    #[test]
    fn the_memory_refusal_hints_at_asking_for_fewer_tokens() {
        let text = Refused::Memory { needed: 9, room: 4 }.to_string();
        assert!(text.contains("fewer response tokens"), "{text}");
    }

    #[test]
    fn committed_room_counts_as_taken() {
        let (b, c) = (PeerId::random(), PeerId::random());
        let held = [committed(cached(b, 1, 1.0, 1), 6.0)];
        let refused = make_room(&held, &ask(c, 1, 5.0, true), MEMORY).unwrap_err();
        assert!(matches!(refused, Refused::Memory { .. }), "{refused}");
    }

    #[test]
    fn a_new_announcement_replaces_the_commitment() {
        let a = PeerId::random();
        let held = [committed(cached(a, 1, 1.0, 1), 6.0)];
        assert_eq!(make_room(&held, &ask(a, 1, 8.0, true), MEMORY), Ok(vec![]));
    }

    #[test]
    fn an_announcement_below_what_is_held_needs_nothing() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [cached(a, 1, 5.0, 1), cached(b, 1, 5.0, 2)];
        assert_eq!(make_room(&held, &ask(a, 1, 0.0, true), MEMORY), Ok(vec![]));
    }

    #[test]
    fn unannounced_calls_are_never_refused_for_quota() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [cached(b, 1, 4.0, 1)];
        let outcome = make_room(&held, &ask(a, 1, 7.0, false), MEMORY);
        assert!(
            !matches!(outcome, Err(Refused::Quota { .. })),
            "{outcome:?}"
        );
    }

    #[test]
    fn trimming_spares_turns_in_progress() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [
            cached(a, 1, 1.0, 1),
            committed(cached(a, 2, 1.0, 2), 2.0),
            cached(b, 1, 1.0, 3),
        ];
        assert_eq!(trim(&held, 0), vec![(a, 1, 0), (b, 1, 0)]);
    }

    /// Two PCs may ask through one coordinator with the same conversation id:
    /// the asking PC's own idle cache goes first, and the other PC's cache with
    /// the same id is not touched (nor mistaken for the asker's).
    #[test]
    fn two_pcs_behind_one_coordinator_keep_their_own_quota() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [
            cached(a, 7, 4.0, 1),
            cached(a, 8, 4.0, 2),
            cached(b, 7, 1.0, 3),
        ];
        assert_eq!(
            make_room(&held, &ask(a, 7, 3.0, true), MEMORY),
            Ok(vec![(a, 8, 0)])
        );
        assert_eq!(over_share(&held, MEMORY), 1);
    }

    #[test]
    fn a_pc_may_drop_its_own_idle_conversation_to_grow() {
        let a = PeerId::random();
        let held = [cached(a, 1, 3.0, 1), cached(a, 2, 1.0, 2)];
        assert_eq!(
            make_room(&held, &ask(a, 2, 7.0, true), MEMORY),
            Ok(vec![(a, 1, 0)])
        );
    }

    /// A conversation visits the node twice (its trunk, then a detached disk tramo):
    /// the visit that asks for room never drops the other, idle as it may be.
    #[test]
    fn the_visits_of_one_conversation_never_drop_each_other() {
        let a = PeerId::random();
        let detached = |gb, last_use| Cached {
            key: (a, 7, 1),
            ..cached(a, 7, gb, last_use)
        };
        let held = [detached(1.0, 1), cached(a, 9, 3.0, 2), cached(a, 7, 1.0, 3)];
        assert_eq!(
            make_room(&held, &ask(a, 7, 7.0, true), MEMORY),
            Ok(vec![(a, 9, 0)])
        );
        // Nothing else to drop: refused, the sibling stays.
        let held = [detached(3.0, 1), cached(a, 7, 1.0, 3)];
        assert!(make_room(&held, &ask(a, 7, 7.0, true), MEMORY).is_err());
        // Another conversation's visit is no sibling.
        assert_ne!(conversation(&(a, 8, 1)), conversation(&(a, 7, 0)));
    }

    /// Trimming drops both visits of a conversation or neither: the one left would hold
    /// a cache nothing reaches any more.
    #[test]
    fn trimming_drops_the_visits_of_one_conversation_together() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let detached = Cached {
            key: (a, 7, 1),
            ..cached(a, 7, 1.0, 4)
        };
        let held = [cached(a, 7, 1.0, 1), cached(b, 1, 1.0, 2), detached];
        // The idlest is the trunk visit of 7: its detached visit, the busiest, goes too.
        assert_eq!(trim(&held, 2 * GB), vec![(a, 7, 0), (a, 7, 1)]);
    }

    /// A turn in progress in one visit of a conversation spares the other, idle as it
    /// may be: the turn reaches it later.
    #[test]
    fn a_turn_in_progress_spares_every_visit_of_its_conversation() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let detached = Cached {
            key: (a, 7, 1),
            ..cached(a, 7, 1.0, 1)
        };
        let held = [
            detached,
            committed(cached(a, 7, 1.0, 3), 2.0),
            cached(b, 1, 1.0, 2),
        ];
        assert_eq!(trim(&held, 0), vec![(b, 1, 0)]);
    }

    #[test]
    fn a_call_needing_nothing_is_admitted_on_a_full_node() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [cached(a, 1, 6.0, 1), cached(b, 1, 6.0, 2)];
        assert_eq!(make_room(&held, &ask(a, 1, 0.0, true), MEMORY), Ok(vec![]));
    }

    #[test]
    fn committed_room_counts_toward_the_share() {
        let (b, c, d) = (PeerId::random(), PeerId::random(), PeerId::random());
        let held = [
            cached(c, 1, 1.0, 1),
            committed(cached(b, 1, 1.0, 4), 6.0),
            cached(b, 2, 1.0, 5),
        ];
        // B takes 7 with its reservation: above its share, so its idle cache goes
        // before C's older one.
        assert_eq!(
            make_room(&held, &ask(d, 1, 3.0, true), MEMORY),
            Ok(vec![(b, 2, 0)])
        );
    }

    #[test]
    fn pcs_over_their_share_are_counted_with_their_reservations() {
        let (a, b, c) = (PeerId::random(), PeerId::random(), PeerId::random());
        let held = [
            cached(a, 1, 3.0, 1),
            cached(a, 2, 3.0, 2),
            committed(cached(b, 1, 1.0, 3), 6.0),
            cached(c, 1, 5.0, 4),
        ];
        // A takes 6 and B 6 with its reservation; C, at exactly half, is within.
        assert_eq!(over_share(&held, MEMORY), 2);
        assert_eq!(over_share(&held, u64::MAX), 0);
    }

    #[test]
    fn the_askers_own_caches_go_before_another_pcs_within_its_share() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let held = [
            cached(b, 1, 1.0, 1),
            cached(a, 1, 3.0, 3),
            cached(a, 2, 1.0, 5),
        ];
        assert_eq!(
            make_room(&held, &ask(a, 2, 7.0, true), MEMORY),
            Ok(vec![(a, 1, 0)])
        );
    }
}
