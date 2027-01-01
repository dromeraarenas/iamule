//! Which model a client answers with when it follows the network (red estable
//! 5.2 and 5.3): the model the network serves, and a conversation's own while
//! some chain still covers it.
//!
//! A client that asks a coordinator (cliente ligero) holds no conversation: it
//! asks for the network's model each turn ([`NetworkModel`]), and the
//! coordinator goes on from what it holds of the conversation if it can.
//! [`turn_model`] is for the client that generates (`--local`, or when no node
//! can coordinate), which holds its conversations.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::ladder::{ALL_RUNGS, Choice, Ladder};
use crate::models::ModelId;
use crate::node::lock;
use crate::peers::PeerTable;

/// How often a client looks at the network again while it waits for it.
const POLL: Duration = Duration::from_millis(100);

/// Which model the network serves, as a client sees it: the rung of the ladder
/// most nodes announce, counting those that offer memory and those that serve
/// something of it whatever they offer (nodes of a fixed model, or on a GPU,
/// offer nothing), one vote each. Without any, what the ladder's rule chooses
/// from the offers once it has listened for [`LISTEN`](crate::ladder::LISTEN).
pub struct NetworkModel {
    pub ladder: Ladder,
    choice: Mutex<Choice>,
}

impl NetworkModel {
    pub fn new(ladder: Ladder) -> Self {
        Self {
            ladder,
            choice: Mutex::new(Choice::new(Instant::now(), ALL_RUNGS)),
        }
    }

    /// [`NetworkModel::new`], its choice waiting as `waits` says.
    #[cfg(test)]
    pub fn with_waits(ladder: Ladder, waits: crate::ladder::Waits) -> Self {
        Self {
            ladder,
            choice: Mutex::new(Choice::with_waits(Instant::now(), ALL_RUNGS, waits)),
        }
    }

    /// The model the network serves now, as `peers` announce it; `None` while
    /// it cannot tell yet.
    pub fn now(&self, peers: &Mutex<PeerTable>) -> Option<ModelId> {
        let rung = lock(peers).network_rung(&self.ladder, |offers| {
            lock(&self.choice).step(&self.ladder, offers, Instant::now())
        })?;
        Some(self.ladder.rungs[rung].id)
    }

    /// [`NetworkModel::now`] without taking a step: it reads the choice made so
    /// far and starts or moves no wait, for read-only callers.
    pub fn peek(&self, peers: &Mutex<PeerTable>) -> Option<ModelId> {
        let rung = lock(peers).network_rung(&self.ladder, |_| lock(&self.choice).current())?;
        Some(self.ladder.rungs[rung].id)
    }

    /// The model the network serves, waiting until it can tell.
    pub async fn wait(&self, peers: &Mutex<PeerTable>) -> ModelId {
        loop {
            if let Some(model) = self.now(peers) {
                return model;
            }
            tokio::time::sleep(POLL).await;
        }
    }
}

/// The model a turn goes on with (red estable 5.3): the conversation's own
/// (`own`, if the client holds it) while it is the network's or some chain
/// covers it; otherwise, or for a new conversation, the network's.
///
/// A conversation the client no longer holds (forgotten as the least recent,
/// or too short to be worth going on) is a new one: it goes with the network's
/// model, from the start, and nobody is told.
pub fn turn_model(
    own: Option<ModelId>,
    covered: impl FnOnce(ModelId) -> bool,
    network: ModelId,
) -> ModelId {
    match own {
        Some(own) if own == network || covered(own) => own,
        _ => network,
    }
}

#[cfg(test)]
mod tests {
    use iamule_net::{Holdings, PeerId};

    use super::*;
    use crate::ladder::Waits;
    use crate::node::tests::hear;

    #[test]
    fn a_conversation_keeps_its_model_while_it_is_covered() {
        let (glm, middle) = (ModelId::Glm47Flash, ModelId::Qwen3_14b);
        // The network moved to the 14B, but some chain still covers GLM.
        assert_eq!(turn_model(Some(glm), |_| true, middle), glm);
        // Its model is the network's: it stays, covered or not (the nodes may be
        // taking it again).
        assert_eq!(turn_model(Some(glm), |_| false, glm), glm);
    }

    #[test]
    fn a_conversation_moves_when_its_model_is_gone() {
        let (glm, middle) = (ModelId::Glm47Flash, ModelId::Qwen3_14b);
        assert_eq!(turn_model(Some(glm), |_| false, middle), middle);
        // A new conversation goes with the network's model.
        assert_eq!(
            turn_model(None, |_| unreachable!("nothing to keep"), middle),
            middle
        );
    }

    /// A node announcing `model`, serving something of it if `serves`, offering
    /// `units` of memory.
    fn announcing(table: &mut PeerTable, model: &str, serves: bool, units: u32) {
        let tramos = match serves {
            true => vec![iamule_net::Tramo {
                layers: 0..1,
                trunk: true,
                experts: 0..0,
            }],
            false => Vec::new(),
        };
        hear(
            table,
            PeerId::random(),
            Some(Holdings {
                model: model.into(),
                tramos,
                offer: units,
                accepts: if units > 0 { 0b111 } else { 0 },
                ..Default::default()
            }),
        );
    }

    /// The network as a client that listens for an hour sees it.
    fn listening() -> (NetworkModel, Mutex<PeerTable>) {
        let waits = Waits {
            listen: Duration::from_secs(3600),
            ..Default::default()
        };
        let network = NetworkModel::with_waits(Ladder::builtin().clone(), waits);
        (network, Mutex::new(PeerTable::new()))
    }

    #[test]
    fn a_client_adopts_the_model_most_nodes_serve_or_listens_first() {
        let (network, peers) = listening();
        let name = |i: usize| network.ladder.rungs[i].name.clone();
        // Nobody announces a model: it cannot tell while it listens.
        assert_eq!(network.now(&peers), None);
        // Two nodes are on the 14B, one on GLM, though between them they could
        // afford GLM.
        announcing(&mut lock(&peers), &name(2), false, 2000);
        announcing(&mut lock(&peers), &name(2), false, 2000);
        announcing(&mut lock(&peers), &name(1), false, 2000);
        assert_eq!(network.now(&peers), Some(ModelId::Qwen3_14b));
    }

    #[test]
    fn a_client_asks_for_the_model_served_while_the_next_is_got_ready() {
        let (network, peers) = listening();
        let name = |i: usize| network.ladder.rungs[i].name.clone();
        // Both serve the 14B and get GLM ready: nobody serves GLM yet.
        for _ in 0..2 {
            let next = iamule_net::Next {
                rung: 1,
                ..Default::default()
            };
            let holdings = Holdings {
                model: name(2),
                offer: 2000,
                accepts: 0b111,
                next: Some(next),
                ..Default::default()
            };
            hear(&mut lock(&peers), PeerId::random(), Some(holdings));
        }
        assert_eq!(network.now(&peers), Some(ModelId::Qwen3_14b));
    }

    #[test]
    fn peeking_does_not_settle_the_choice() {
        let waits = Waits {
            listen: Duration::ZERO,
            ..Default::default()
        };
        let peeked = NetworkModel::with_waits(Ladder::builtin().clone(), waits);
        let fresh = NetworkModel::with_waits(Ladder::builtin().clone(), waits);
        let (a, b) = (Mutex::new(PeerTable::new()), Mutex::new(PeerTable::new()));
        // Offers of memory but no votes: a peek settles nothing.
        announcing(&mut lock(&a), "", false, 10);
        announcing(&mut lock(&b), "", false, 10);
        assert_eq!(peeked.peek(&a), None);
        assert_eq!(peeked.peek(&a), None);
        // The peeked one decides as the one never peeked.
        announcing(&mut lock(&a), "", false, 100_000);
        announcing(&mut lock(&b), "", false, 100_000);
        assert_eq!(peeked.now(&a), fresh.now(&b));
    }

    #[test]
    fn nodes_that_offer_nothing_still_say_the_model_they_serve() {
        let (network, peers) = listening();
        let glm = network.ladder.rungs[1].name.clone();
        // Two nodes of a fixed GLM (`serve --model-id`, or on a GPU): no offer.
        announcing(&mut lock(&peers), &glm, true, 0);
        announcing(&mut lock(&peers), &glm, true, 0);
        assert_eq!(network.now(&peers), Some(ModelId::Glm47Flash));
        // One vote each, those that offer and those that serve alike.
        let small = network.ladder.rungs[4].name.clone();
        for _ in 0..2 {
            announcing(&mut lock(&peers), &small, false, 10);
        }
        assert_eq!(network.now(&peers), Some(ModelId::Glm47Flash), "a tie");
        announcing(&mut lock(&peers), &small, false, 10);
        assert_eq!(network.now(&peers), Some(ModelId::Qwen3_4b));
    }
}
