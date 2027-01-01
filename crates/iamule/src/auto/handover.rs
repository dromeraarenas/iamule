//! When a node that has the next model of the ladder ready lets go of the one it
//! serves, so that questions still find the old one until the next one can answer.

use std::time::Duration;

use iamule_net::PeerId;

use crate::peers::peer_key;

/// How long a node has announced the next model ready before it trusts that the old
/// one runs without it: two nodes ready at once hear of each other meanwhile.
pub(crate) const READY_WAIT: Duration = Duration::from_secs(10);
/// How long no question has come before a node leaves an old model that does not run
/// without it. There is no limit: while questions come, it stays.
pub(crate) const QUIET: Duration = Duration::from_secs(300);
/// How long an old model has not run before a node gives up getting the next one
/// ready and changes at once, and how long a next model that does not run, with the
/// old one gone too, is given before the node goes back.
pub(crate) const BROKEN_WAIT: Duration = Duration::from_secs(90);

/// Whether a model runs on a set of nodes, this one among them, less those given.
pub(crate) type RunsWithout<'a> = &'a dyn Fn(&[PeerId]) -> bool;

/// What a node knows when its next model is ready to be loaded.
#[derive(Clone, Copy)]
pub(crate) struct Handover<'a> {
    pub(crate) me: PeerId,
    /// The other nodes that announce the next model ready.
    pub(crate) ready: &'a [PeerId],
    /// Whether the next model is covered by what is served, what is ready and what
    /// this node has ready.
    pub(crate) next_covered: bool,
    /// Whether the others serve the whole next model already.
    pub(crate) next_served: bool,
    /// Whether the next model is covered within the owner's level, if the old one
    /// runs within it.
    pub(crate) next_in_level: bool,
    /// The old model on the whole network.
    pub(crate) old: RunsWithout<'a>,
    /// The old model on the owner's own computers alone; `None` if none is noted.
    pub(crate) old_on_own: Option<RunsWithout<'a>>,
    /// [`READY_WAIT`] and [`QUIET`] (tests make them quick).
    pub(crate) ready_wait: Duration,
    pub(crate) quiet_wait: Duration,
    /// Since this node announced the next model ready.
    pub(crate) ready_for: Duration,
    /// Since the last question through this node ([`crate::drain::Drain::quiet_for`]).
    pub(crate) quiet_for: Duration,
}

impl Handover<'_> {
    /// Whether the node lets go of the old model now.
    pub(crate) fn releases(&self) -> bool {
        // Nothing to keep: a model that does not run anyway.
        if !(self.old)(&[]) {
            return true;
        }
        if !self.next_covered || !self.next_in_level {
            return false;
        }
        // Those ready with a lower key leave first: they are not counted on.
        let gone: Vec<PeerId> = (self.ready.iter().copied())
            .filter(|peer| peer_key(peer) < peer_key(&self.me))
            .chain([self.me])
            .collect();
        // Strangers' copies do not stand in for the owner's computers.
        let own_spared = (self.old_on_own).is_none_or(|own| !own(&[]) || own(&gone));
        if own_spared && (self.old)(&gone) {
            return self.next_served || self.ready_for >= self.ready_wait;
        }
        // Letting go leaves it, or the owner's computers, without the old model while
        // the next one loads: never in the middle of a conversation.
        self.ready_for >= self.ready_wait && self.quiet_for >= self.quiet_wait
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LONG: Duration = Duration::from_secs(3600);

    /// Two PCs, the one that leaves first first.
    fn pair() -> [PeerId; 2] {
        let mut pair = [PeerId::random(), PeerId::random()];
        pair.sort_by_key(peer_key);
        pair
    }

    /// Runs while one of `holders`, each with a whole copy, is left.
    fn copies(holders: &[PeerId]) -> impl Fn(&[PeerId]) -> bool {
        move |gone| holders.iter().any(|holder| !gone.contains(holder))
    }

    /// A node with the next model ready for a while, which others need to run too,
    /// and a question just asked.
    fn handover(me: PeerId, old: RunsWithout<'_>) -> Handover<'_> {
        Handover {
            me,
            ready: &[],
            next_covered: true,
            next_served: false,
            next_in_level: true,
            old,
            old_on_own: None,
            ready_wait: READY_WAIT,
            quiet_wait: QUIET,
            ready_for: READY_WAIT,
            quiet_for: Duration::ZERO,
        }
    }

    #[test]
    fn two_ready_nodes_do_not_leave_together() {
        let [first, second] = pair();
        let holders = [first, second];
        let old = copies(&holders);
        let ready = [second];
        let one = Handover {
            ready: &ready,
            ..handover(first, &old)
        };
        assert!(one.releases());
        let ready = [first];
        let two = Handover {
            ready: &ready,
            ..handover(second, &old)
        };
        assert!(!two.releases());
        // Just ready, it may not have heard of the other yet.
        let early = Handover {
            ready_for: READY_WAIT - Duration::from_secs(1),
            ..handover(first, &old)
        };
        assert!(!early.releases());
    }

    #[test]
    fn nobody_leaves_the_only_copy_while_questions_come() {
        let [me, _] = pair();
        let holders = [me];
        let old = copies(&holders);
        let asked = Handover {
            ready_for: LONG,
            quiet_for: QUIET - Duration::from_secs(1),
            ..handover(me, &old)
        };
        assert!(!asked.releases());
    }

    #[test]
    fn the_only_copy_leaves_after_five_quiet_minutes() {
        let [me, _] = pair();
        let holders = [me];
        let old = copies(&holders);
        let quiet = Handover {
            quiet_for: QUIET,
            ..handover(me, &old)
        };
        assert!(quiet.releases());
    }

    #[test]
    fn a_broken_model_is_left_at_once() {
        let [me, _] = pair();
        let broken = copies(&[]);
        let out = Handover {
            next_covered: false,
            ready_for: Duration::ZERO,
            ..handover(me, &broken)
        };
        assert!(out.releases());
    }

    #[test]
    fn nobody_leaves_before_the_next_model_is_covered() {
        let [me, other] = pair();
        let holders = [me, other];
        let old = copies(&holders);
        let early = Handover {
            next_covered: false,
            ready_for: LONG,
            quiet_for: LONG,
            ..handover(me, &old)
        };
        assert!(!early.releases());
    }

    #[test]
    fn a_next_model_others_serve_frees_an_old_one_they_keep() {
        let [me, other] = pair();
        let holders = [me, other];
        let old = copies(&holders);
        let served = Handover {
            next_served: true,
            ready_for: Duration::ZERO,
            ..handover(me, &old)
        };
        assert!(served.releases());
    }

    #[test]
    fn a_false_ready_does_not_make_the_only_copy_leave() {
        let [me, liar] = pair();
        let holders = [me];
        let old = copies(&holders);
        let ready = [liar];
        let told = Handover {
            ready: &ready,
            next_served: true,
            ready_for: LONG,
            ..handover(me, &old)
        };
        assert!(!told.releases());
        let quiet = Handover {
            quiet_for: QUIET,
            ..told
        };
        assert!(quiet.releases());
        let early = Handover {
            ready_for: READY_WAIT - Duration::from_secs(1),
            ..quiet
        };
        assert!(!early.releases());
    }

    #[test]
    fn nobody_leaves_for_a_model_the_owners_level_would_not_reach() {
        let [me, other] = pair();
        let holders = [me, other];
        let old = copies(&holders);
        let beyond = Handover {
            next_in_level: false,
            next_served: true,
            ready_for: LONG,
            quiet_for: LONG,
            ..handover(me, &old)
        };
        assert!(!beyond.releases());
    }

    #[test]
    fn the_own_computers_keep_the_old_model_among_themselves() {
        let [me, stranger] = pair();
        let everyone = [me, stranger];
        let mine = [me];
        let old = copies(&everyone);
        let own = copies(&mine);
        let needed = Handover {
            old_on_own: Some(&own),
            next_served: true,
            ready_for: LONG,
            ..handover(me, &old)
        };
        assert!(!needed.releases());
        let quiet = Handover {
            quiet_for: QUIET,
            ..needed
        };
        assert!(quiet.releases());
        // Own computers that never ran it ask for nothing.
        let none = copies(&[]);
        let without = Handover {
            old_on_own: Some(&none),
            ..handover(me, &old)
        };
        assert!(without.releases());
    }
}
