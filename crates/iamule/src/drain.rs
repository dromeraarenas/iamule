//! What a node is answering, and whether it takes new turns. Before it starts over with
//! another model it takes no more and lets the ones under way finish, whoever coordinates
//! them: its own questions and the turns that run through its layers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use tokio::time::Instant;

use crate::admission::{COMMIT_IDLE, Key};

/// Expert calls carry no turn: the node is taken to be helping one while they come this close.
/// Nor can they be refused for being new: a closed node goes on answering them, so a PC that
/// keeps asking this one for experts holds its change until the limit, and the turn it has
/// under way then is cut.
const EXPERTS_IDLE: Duration = Duration::from_secs(10);

/// How long the turns under way are waited for before the node starts over anyway.
pub(crate) const DRAIN_PATIENCE: Duration = Duration::from_secs(120);

#[derive(Debug, Default)]
pub(crate) struct Drain {
    closed: AtomicBool,
    /// Closed by the automatic node about to change rung. Apart from `closed`, the
    /// owner's choice of model: neither opens what the other closed.
    switching: AtomicBool,
    /// Closed by the automatic node to change its layers, after waiting long enough for a
    /// moment without answers. Apart from the other two, as they are from each other.
    adjusting: AtomicBool,
    /// The questions it coordinates now.
    questions: AtomicUsize,
    /// The turns through its layers, each with when it lapses: one that fails or whose
    /// client goes without saying so is over as its reserved room is ([`COMMIT_IDLE`]).
    turns: Mutex<HashMap<Key, Instant>>,
    experts: Mutex<Option<Instant>>,
    /// When a question last came, went on or ended.
    asked: Mutex<Option<Instant>>,
}

/// A question being coordinated: over when dropped, however it ended.
pub(crate) struct Question {
    drain: Arc<Drain>,
}

impl Drop for Question {
    fn drop(&mut self) {
        self.drain.questions.fetch_sub(1, Ordering::SeqCst);
        self.drain.asked_now();
    }
}

impl Drain {
    /// Takes no new turns from now on.
    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }

    /// Takes new turns again: there is nothing to start over for after all.
    pub(crate) fn open(&self) {
        self.closed.store(false, Ordering::SeqCst);
    }

    /// `close`, for a change of rung of the ladder.
    pub(crate) fn close_to_switch(&self) {
        self.switching.store(true, Ordering::SeqCst);
    }

    /// `open`, for a change of rung of the ladder.
    pub(crate) fn open_after_switch(&self) {
        self.switching.store(false, Ordering::SeqCst);
    }

    /// `close`, for a change of layers of the same model.
    pub(crate) fn close_to_adjust(&self) {
        self.adjusting.store(true, Ordering::SeqCst);
    }

    /// `open`, for a change of layers of the same model.
    pub(crate) fn open_after_adjust(&self) {
        self.adjusting.store(false, Ordering::SeqCst);
    }

    pub(crate) fn closed(&self) -> bool {
        self.changing_model() || self.adjusting.load(Ordering::SeqCst)
    }

    /// Whether it is closed to serve another model.
    pub(crate) fn changing_model(&self) -> bool {
        self.closed.load(Ordering::SeqCst) || self.switching.load(Ordering::SeqCst)
    }

    /// A question to coordinate; `None` if no more are taken.
    pub(crate) fn question(self: &Arc<Self>) -> Option<Question> {
        // Counted before looking, so that whoever closes meanwhile waits for it.
        self.questions.fetch_add(1, Ordering::SeqCst);
        let question = Question {
            drain: self.clone(),
        };
        (!self.closed()).then_some(question)
    }

    /// A stage call of session `key`, `announced` if it starts a turn. `false` if it
    /// is a new turn and no more are taken: the ones under way go on, in any of their
    /// visits.
    pub(crate) fn stage(&self, key: Key, announced: bool) -> bool {
        let now = Instant::now();
        let mut turns = self.turns();
        let of = (key.0, key.1);
        let under_way =
            (turns.iter()).any(|(turn, lapses)| (turn.0, turn.1) == of && *lapses > now);
        if announced && !under_way && self.closed() {
            return false;
        }
        if announced || under_way {
            turns.insert(key, now + COMMIT_IDLE);
            self.asked_now();
        }
        true
    }

    /// After a call of session `key`: whether its turn goes on.
    pub(crate) fn after(&self, key: Key, in_turn: bool) {
        self.asked_now();
        if in_turn {
            self.turns().insert(key, Instant::now() + COMMIT_IDLE);
        } else {
            self.turns().remove(&key);
        }
    }

    /// The node dropped every session.
    pub(crate) fn forget_turns(&self) {
        self.turns().clear();
    }

    pub(crate) fn experts_asked(&self) {
        *self.experts.lock().unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
        self.asked_now();
    }

    fn asked_now(&self) {
        *self.asked.lock().unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
    }

    /// How long no question has come through this node: none while one is under way,
    /// [`Duration::MAX`] if none ever did.
    pub(crate) fn quiet_for(&self) -> Duration {
        if self.busy() {
            return Duration::ZERO;
        }
        let asked = *self.asked.lock().unwrap_or_else(PoisonError::into_inner);
        asked.map_or(Duration::MAX, |at| at.elapsed())
    }

    /// Whether some answer is under way through this node.
    pub(crate) fn busy(&self) -> bool {
        let now = Instant::now();
        let mut turns = self.turns();
        turns.retain(|_, lapses| *lapses > now);
        let experts = *self.experts.lock().unwrap_or_else(PoisonError::into_inner);
        self.questions.load(Ordering::SeqCst) > 0
            || !turns.is_empty()
            || experts.is_some_and(|at| at.elapsed() < EXPERTS_IDLE)
    }

    fn turns(&self) -> std::sync::MutexGuard<'_, HashMap<Key, Instant>> {
        self.turns.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use iamule_net::PeerId;

    use super::*;

    #[test]
    fn what_one_closes_the_other_does_not_open() {
        let drain = Drain::default();
        drain.close();
        drain.close_to_switch();
        drain.open();
        assert!(drain.closed());
        drain.close();
        drain.open_after_switch();
        assert!(drain.closed());
        drain.open();
        assert!(!drain.closed());
        drain.close_to_adjust();
        drain.close_to_switch();
        assert!(drain.changing_model());
        drain.open_after_adjust();
        assert!(drain.closed(), "the change of rung goes on");
        drain.close_to_adjust();
        drain.open_after_switch();
        assert!(drain.closed() && !drain.changing_model());
        drain.open_after_adjust();
        assert!(!drain.closed());
    }

    #[tokio::test(start_paused = true)]
    async fn a_closed_node_takes_no_new_turns_and_knows_when_the_others_end() {
        let drain = Arc::new(Drain::default());
        let pc = PeerId::random();
        assert!(!drain.busy());
        assert!(drain.stage((pc, 1, 0), true));
        let question = drain.question().expect("open");
        drain.close();
        assert!(drain.question().is_none());
        assert!(!drain.stage((pc, 2, 0), true), "a new turn");
        assert!(drain.stage((pc, 1, 0), false), "the turn under way goes on");
        assert!(
            drain.stage((pc, 1, 0), true),
            "also on a chain chosen again"
        );
        drain.after((pc, 1, 0), false);
        assert!(drain.busy(), "the question");
        drop(question);
        assert!(!drain.busy());
        // A turn whose client went without saying so lapses.
        drain.open();
        assert!(drain.stage((pc, 3, 0), true));
        assert!(drain.busy());
        tokio::time::advance(COMMIT_IDLE + Duration::from_secs(1)).await;
        assert!(!drain.busy());
        drain.experts_asked();
        assert!(drain.busy());
        tokio::time::advance(EXPERTS_IDLE).await;
        assert!(!drain.busy());
    }

    #[tokio::test(start_paused = true)]
    async fn quiet_counts_from_the_last_question() {
        let drain = Arc::new(Drain::default());
        let minute = Duration::from_secs(60);
        assert_eq!(drain.quiet_for(), Duration::MAX);
        let question = drain.question().expect("open");
        tokio::time::advance(minute).await;
        assert_eq!(drain.quiet_for(), Duration::ZERO, "under way");
        drop(question);
        tokio::time::advance(minute).await;
        assert_eq!(drain.quiet_for(), minute, "since it ended");
        // A turn another PC coordinates counts too.
        let turn = (PeerId::random(), 1, 0);
        assert!(drain.stage(turn, true));
        assert_eq!(drain.quiet_for(), Duration::ZERO);
        drain.after(turn, false);
        tokio::time::advance(minute).await;
        assert_eq!(drain.quiet_for(), minute);
    }
}
