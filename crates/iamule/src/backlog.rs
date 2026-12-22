//! What peers have waiting on a node, and in which order it is served.
//!
//! A node answers stage and expert calls one at a time. Without limits one peer
//! could fill the node's memory with calls waiting their turn, each with its
//! hidden states, or keep every other peer waiting behind its own. `Backlog`
//! caps what each peer, and all of them, may have waiting; `Fair` serves the
//! waiting stage calls one peer at a time, the heavier peers first.

use std::cmp::Reverse;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

use iamule_net::PeerId;
use tokio::sync::Semaphore;

/// Calls one peer may have waiting or running on a node, per kind of work.
pub(crate) const PEER_CALLS: usize = 8;
/// Bytes of hidden states one peer may have waiting or running, per kind of work.
pub(crate) const PEER_BYTES: u64 = 128 << 20;
/// Bytes of hidden states all peers together may have waiting or running, per
/// kind of work.
pub(crate) const TOTAL_BYTES: u64 = 512 << 20;

/// Prefix of the error a call gets when its peer, or the node, has too much
/// waiting: the caller may try another node or later.
pub(crate) const BUSY: &str = "busy";

/// One of every this many calls is served in turn order, whatever the peers
/// weigh: the floor everyone shares, so that no peer waits forever.
const FLOOR_EVERY: u64 = 4;

struct Waiting {
    calls: usize,
    bytes: u64,
    /// One turn at a time: a peer's next call queues for the node only once its
    /// last one is served (`Ticket::turn`).
    turn: Arc<Semaphore>,
}

#[derive(Default)]
struct State {
    peers: HashMap<PeerId, Waiting>,
    bytes: u64,
}

/// What each peer has waiting or running of one kind of work, within
/// `PEER_CALLS`, `PEER_BYTES` and `TOTAL_BYTES`.
#[derive(Clone, Default)]
pub(crate) struct Backlog(Arc<Mutex<State>>);

impl Backlog {
    /// Lets in a call of `peer` carrying `bytes`, or says why not. What it
    /// takes is given back when the ticket is dropped.
    pub(crate) fn enter(&self, peer: PeerId, bytes: u64) -> Result<Ticket, String> {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let total = state.bytes;
        let waiting = state.peers.entry(peer).or_insert_with(|| Waiting {
            calls: 0,
            bytes: 0,
            turn: Arc::new(Semaphore::new(1)),
        });
        let refused = if waiting.calls >= PEER_CALLS {
            Some(format!(
                "{BUSY}: {} calls of this peer are waiting",
                waiting.calls
            ))
        } else if waiting.bytes + bytes > PEER_BYTES {
            Some(format!(
                "{BUSY}: this peer has {} bytes waiting",
                waiting.bytes
            ))
        } else if total + bytes > TOTAL_BYTES {
            Some(format!("{BUSY}: the node has {total} bytes waiting"))
        } else {
            None
        };
        if let Some(why) = refused {
            if waiting.calls == 0 {
                state.peers.remove(&peer);
            }
            return Err(why);
        }
        waiting.calls += 1;
        waiting.bytes += bytes;
        let turn = waiting.turn.clone();
        state.bytes += bytes;
        Ok(Ticket {
            backlog: self.clone(),
            peer,
            bytes,
            turn,
        })
    }

    #[cfg(test)]
    fn peers(&self) -> usize {
        self.0.lock().unwrap().peers.len()
    }
}

/// A call let in by a `Backlog`: what it takes there until dropped.
pub(crate) struct Ticket {
    backlog: Backlog,
    peer: PeerId,
    bytes: u64,
    turn: Arc<Semaphore>,
}

impl Ticket {
    /// Its peer's turn: held while the call waits for the node and runs, so a
    /// peer has at most one call in the node's queue and peers take turns.
    pub(crate) fn turn(&self) -> Arc<Semaphore> {
        self.turn.clone()
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut state = (self.backlog.0.lock()).unwrap_or_else(PoisonError::into_inner);
        state.bytes -= self.bytes;
        if let Some(waiting) = state.peers.get_mut(&self.peer) {
            waiting.calls -= 1;
            waiting.bytes -= self.bytes;
            if waiting.calls == 0 {
                state.peers.remove(&self.peer);
            }
        }
    }
}

/// A queue that serves its items one peer at a time, in turns, while keeping
/// the place of the items of no peer: those are barriers, served once every
/// item that came before them is.
pub(crate) struct Fair<T> {
    /// Items of each peer, with their arrival numbers, in order.
    peers: HashMap<PeerId, VecDeque<(u64, T)>>,
    /// Peers with items, in the order of their turns.
    turns: VecDeque<PeerId>,
    /// Items of no peer, with their arrival numbers, in order.
    barriers: VecDeque<(u64, T)>,
    arrived: u64,
    /// Items of peers served so far.
    served: u64,
}

impl<T> Default for Fair<T> {
    fn default() -> Self {
        Self {
            peers: HashMap::new(),
            turns: VecDeque::new(),
            barriers: VecDeque::new(),
            arrived: 0,
            served: 0,
        }
    }
}

impl<T> Fair<T> {
    pub(crate) fn push(&mut self, peer: Option<PeerId>, item: T) {
        let n = self.arrived;
        self.arrived += 1;
        match peer {
            None => self.barriers.push_back((n, item)),
            Some(peer) => {
                let items = self.peers.entry(peer).or_default();
                if items.is_empty() {
                    self.turns.push_back(peer);
                }
                items.push_back((n, item));
            }
        }
    }

    /// The next item: among the peers whose oldest came before the first
    /// barrier, that of the heaviest (by `weight`; the next in turn among
    /// equals), except one time in `FLOOR_EVERY`, when it is that of the next in
    /// turn. With no such peer, that barrier.
    pub(crate) fn pop(&mut self, weight: impl Fn(&PeerId) -> u32) -> Option<T> {
        let barrier = self.barriers.front().map_or(u64::MAX, |(n, _)| *n);
        let mut eligible = self.turns.iter().enumerate().filter(|(_, peer)| {
            let oldest = self.peers.get(peer).and_then(VecDeque::front);
            oldest.is_some_and(|(n, _)| *n < barrier)
        });
        let chosen = if self.served % FLOOR_EVERY == FLOOR_EVERY - 1 {
            eligible.next()
        } else {
            eligible.min_by_key(|(_, peer)| Reverse(weight(peer)))
        };
        let Some((at, _)) = chosen else {
            return self.barriers.pop_front().map(|(_, item)| item);
        };
        let peer = self.turns.remove(at)?;
        let items = self.peers.get_mut(&peer)?;
        let (_, item) = items.pop_front()?;
        if items.is_empty() {
            self.peers.remove(&peer);
        } else {
            self.turns.push_back(peer);
        }
        self.served += 1;
        Some(item)
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.turns.is_empty() && self.barriers.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_peer_has_only_so_much_waiting_and_gets_it_back() {
        let backlog = Backlog::default();
        let (flood, other) = (PeerId::random(), PeerId::random());
        let tickets: Vec<_> = (0..PEER_CALLS)
            .map(|_| backlog.enter(flood, 1).unwrap())
            .collect();
        let refused = backlog.enter(flood, 1).err().unwrap();
        assert!(refused.starts_with(BUSY), "{refused}");
        // Another peer is not held back by it.
        let theirs = backlog.enter(other, 1).unwrap();
        drop(tickets);
        assert!(backlog.enter(flood, 1).is_ok(), "the calls it gave back");
        drop(theirs);
        assert_eq!(
            backlog.peers(),
            0,
            "nothing is kept for peers with nothing waiting"
        );
    }

    #[test]
    fn bytes_are_capped_per_peer_and_in_all() {
        let backlog = Backlog::default();
        let peer = PeerId::random();
        let big = backlog.enter(peer, PEER_BYTES).unwrap();
        assert!(backlog.enter(peer, 1).is_err());
        drop(big);
        let mut held = Vec::new();
        for _ in 0..TOTAL_BYTES / PEER_BYTES {
            held.push(backlog.enter(PeerId::random(), PEER_BYTES).unwrap());
        }
        let refused = backlog.enter(PeerId::random(), 1).err().unwrap();
        assert!(refused.contains("the node"), "{refused}");
        assert_eq!(
            backlog.peers(),
            held.len(),
            "a refused peer is not remembered"
        );
    }

    /// A `Fair` weight under which `heavy` has credits and nobody else does.
    fn favouring(heavy: PeerId) -> impl Fn(&PeerId) -> u32 {
        move |peer| if *peer == heavy { 2 } else { 1 }
    }

    #[test]
    fn a_peer_with_credits_is_served_before_those_without() {
        let (new, known) = (PeerId::random(), PeerId::random());
        let mut fair = Fair::default();
        fair.push(Some(new), "new");
        fair.push(Some(known), "known");
        assert_eq!(fair.pop(favouring(known)), Some("known"));
        assert_eq!(fair.pop(favouring(known)), Some("new"));
        assert!(fair.is_empty());
    }

    #[test]
    fn a_peer_without_credits_is_served_one_time_in_four() {
        let (new, known) = (PeerId::random(), PeerId::random());
        let mut fair = Fair::default();
        for _ in 0..2 {
            fair.push(Some(new), "new");
        }
        for _ in 0..8 {
            fair.push(Some(known), "known");
        }
        let order: Vec<_> = std::iter::from_fn(|| fair.pop(favouring(known))).collect();
        let (k, n) = ("known", "new");
        assert_eq!(order, [k, k, k, n, k, k, k, n, k, k]);
    }

    #[test]
    fn credits_never_jump_a_barrier() {
        let (new, known) = (PeerId::random(), PeerId::random());
        let mut fair = Fair::default();
        fair.push(Some(new), "new");
        fair.push(None, "swap");
        fair.push(Some(known), "known");
        let order: Vec<_> = std::iter::from_fn(|| fair.pop(favouring(known))).collect();
        assert_eq!(order, ["new", "swap", "known"]);
    }

    #[test]
    fn many_peers_without_credits_share_the_floor() {
        let known = PeerId::random();
        let mut fair = Fair::default();
        for i in 0..20 {
            fair.push(Some(PeerId::random()), i);
        }
        for _ in 0..30 {
            fair.push(Some(known), -1);
        }
        let order: Vec<i32> = (0..40).filter_map(|_| fair.pop(favouring(known))).collect();
        for (at, four) in order.chunks(4).enumerate() {
            assert_eq!(four, [-1, -1, -1, at as i32]);
        }
    }

    #[test]
    fn peers_take_turns_and_barriers_keep_their_place() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let mut fair = Fair::default();
        for item in ["a1", "a2", "a3"] {
            fair.push(Some(a), item);
        }
        fair.push(Some(b), "b1");
        fair.push(None, "swap");
        fair.push(Some(b), "b2");
        fair.push(Some(a), "a4");
        let order: Vec<_> = std::iter::from_fn(|| fair.pop(|_| 1)).collect();
        assert_eq!(order, ["a1", "b1", "a2", "a3", "swap", "b2", "a4"]);
        assert!(fair.is_empty());
    }
}
