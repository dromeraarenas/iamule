use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use anyhow::{Result, bail};
use iamule_net::{Activations, Ledger, PeerId, StageRequest};
use tracing::warn;

use crate::chain::{Cooling, LeftOut, UNKNOWN_RTT};
use crate::choose;
use crate::node::lock;
use crate::peers::PeerTable;
use crate::remote::Hop;

/// The largest difference between two answers, relative to the largest
/// activation of either, that still counts as the same answer.
const RELATIVE_GAP: f32 = 0.12;

/// How much slower than the hop a verifier may be.
const VERIFIER_SLACK: Duration = Duration::from_millis(20);

/// The sample check of one hop of a conversation: each call to it is also
/// sent to a verifier, in a session of its own, and the answers compared.
#[derive(Clone)]
pub struct Audit {
    /// Position of the audited hop in the chain.
    index: usize,
    hop: PeerId,
    verifier: PeerId,
    session: u64,
    cooling: Cooling,
    /// Where the hop and the verifier lose credit on a mismatch.
    ledger: Ledger,
    on: bool,
    /// Whether a mismatch was already reported and the hop cooled.
    caught: bool,
}

impl Audit {
    /// Picks at random a hop of `chain` and a verifier for it: a connected
    /// node, not cooling, that serves the same layers of `model` as trunk and
    /// is not much farther than the hop. `None` if no hop has one.
    pub fn maybe_new(
        chain: &[Hop],
        model: &str,
        peers: &Arc<Mutex<PeerTable>>,
        cooling: Cooling,
        session: u64,
        ledger: Ledger,
    ) -> Option<Self> {
        let candidates = auditable_hops(chain, model, peers, &cooling);
        let (index, verifiers) = &candidates[random_index(candidates.len())?];
        let verifier = verifiers[random_index(verifiers.len())?];
        Some(Self {
            index: *index,
            hop: chain[*index].peer,
            verifier,
            session,
            cooling,
            ledger,
            on: true,
            caught: false,
        })
    }

    /// The audited hop's position in the chain.
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn is_on(&self) -> bool {
        self.on
    }

    /// Makes the audited hop's `request` through `send`, and the same one to
    /// the verifier. If the answers differ, the hop is cooled, the
    /// verifier's answer is used and, once, both lose credit alike
    /// ([`Ledger::forfeit`]). A verifier that fails or answers nonsense
    /// turns the audit off, without blame.
    pub async fn check<F, Fut>(&mut self, request: StageRequest, mut send: F) -> Result<Activations>
    where
        F: FnMut(PeerId, StageRequest) -> Fut,
        Fut: std::future::Future<Output = Result<Activations>>,
    {
        let mut verifier_req = request.clone();
        verifier_req.session = self.session;
        // The verifier holds these layers as its trunk, whatever the hop's visit.
        verifier_req.visit = 0;
        let mut main = std::pin::pin!(send(self.hop, request));
        let mut other = std::pin::pin!(send(self.verifier, verifier_req));
        // A failed hop is told at once, without waiting for the verifier.
        let (answer, verified) = tokio::select! {
            biased;
            main_done = &mut main => (main_done?, other.await),
            other_done = &mut other => (main.await?, other_done),
        };
        let (hop, verifier) = (self.hop, self.verifier);
        let verified = match verified {
            Ok(a) => a,
            Err(e) => {
                warn!(%hop, %verifier, "audit disabled for this conversation: verifier failed: {e:#}");
                self.on = false;
                return Ok(answer);
            }
        };
        if let Err(reason) = malformed(&verified) {
            warn!(%hop, %verifier, "audit disabled for this conversation: verifier answer malformed: {reason}");
            self.on = false;
            return Ok(answer);
        }
        match compare(&answer, &verified) {
            Ok(()) => Ok(answer),
            Err(reason) => {
                if !self.caught {
                    self.caught = true;
                    warn!(%hop, %verifier, "audit found a mismatch: {reason}; cooling the hop and using the verifier");
                    self.cooling.cool(hop);
                    self.ledger.forfeit(hop, verifier);
                }
                Ok(verified)
            }
        }
    }
}

/// Fails if the data is not the shape it says or has a non-finite value.
fn malformed(a: &Activations) -> Result<()> {
    let expected = a.rows as usize * a.cols as usize;
    if a.data.len() != expected {
        bail!(
            "shape data length {} does not match {}x{}",
            a.data.len(),
            a.rows,
            a.cols
        );
    }
    if a.data.iter().any(|v| !v.is_finite()) {
        bail!("non-finite activation");
    }
    Ok(())
}

/// Fails if `a` is malformed or differs from the (already checked) `b`.
fn compare(a: &Activations, b: &Activations) -> Result<()> {
    if a.rows != b.rows || a.cols != b.cols {
        bail!(
            "shape differs: {}x{} vs {}x{}",
            a.rows,
            a.cols,
            b.rows,
            b.cols
        );
    }
    malformed(a)?;
    let gap = gap_vec(&a.data, &b.data);
    if gap < RELATIVE_GAP {
        Ok(())
    } else {
        bail!("relative gap {gap:.4} >= {RELATIVE_GAP:.2}")
    }
}

/// The largest difference over the largest absolute value of either side.
fn gap_vec(a: &[f32], b: &[f32]) -> f32 {
    let mut max_diff: f32 = 0.0;
    let mut max_abs: f32 = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        max_diff = max_diff.max((x - y).abs());
        max_abs = max_abs.max(x.abs()).max(y.abs());
    }
    if max_abs == 0.0 {
        0.0
    } else {
        max_diff / max_abs
    }
}

/// The hops of `chain` that have a verifier, as `(position, verifiers)`. A hop
/// whose latency is not measured counts as the chain takes it.
fn auditable_hops(
    chain: &[Hop],
    model: &str,
    peers: &Arc<Mutex<PeerTable>>,
    cooling: &Cooling,
) -> Vec<(usize, Vec<PeerId>)> {
    let cold = cooling.without();
    let table = lock(peers);
    let mut out = Vec::new();
    for (index, hop) in chain.iter().enumerate() {
        let known = table.peers().any(|(peer, _)| *peer == hop.peer);
        if !known || cold.contains(&LeftOut::Node(hop.peer)) {
            continue;
        }
        let limit = table.rtt(&hop.peer).unwrap_or(UNKNOWN_RTT) + VERIFIER_SLACK;
        let serves = |entry: &crate::peers::PeerEntry| {
            matches!(&entry.holdings, Some(Some(h)) if h.model == model
                && choose::trunks(h)
                    .any(|t| t.start <= hop.layers.start && t.end >= hop.layers.end))
        };
        let verifiers: Vec<PeerId> = (table.peers())
            .filter(|(peer, entry)| {
                **peer != hop.peer
                    && !cold.contains(&LeftOut::Node(**peer))
                    && entry.rtt.is_some_and(|rtt| rtt <= limit)
                    && serves(entry)
            })
            .map(|(peer, _)| *peer)
            .collect();
        if !verifiers.is_empty() {
            out.push((index, verifiers));
        }
    }
    out
}

/// A random position below `len`; `None` if `len` is 0.
fn random_index(len: usize) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    Some(mix(nanos) as usize % len)
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^= x >> 33;
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Range;
    use std::sync::{Arc, Mutex};

    use iamule_net::{Holdings, NetEvent, Tramo};

    fn act(data: &[f32]) -> Activations {
        Activations {
            rows: 1,
            cols: data.len() as u32,
            data: data.to_vec(),
            compute_micros: 0,
        }
    }

    fn req() -> StageRequest {
        StageRequest {
            asker: PeerId::random(),
            model: "m.gguf".into(),
            layers: 0..4,
            session: 1,
            visit: 1,
            offset: 0,
            until: 8,
            hidden: act(&[1.0, 2.0, 3.0, 4.0]),
        }
    }

    fn served(model: &str, layers: Range<u32>, trunk: bool) -> Holdings {
        Holdings {
            model: model.to_string(),
            tramos: vec![Tramo {
                layers,
                trunk,
                experts: 0..0,
            }],
            ..Holdings::default()
        }
    }

    fn connect(table: &Mutex<PeerTable>, peer: PeerId, rtt: Option<Duration>, h: Holdings) {
        let mut table = table.lock().unwrap();
        table.apply(&NetEvent::PeerConnected(peer));
        if let Some(rtt) = rtt {
            table.apply(&NetEvent::Rtt { peer, rtt });
        }
        table.apply(&NetEvent::PeerInfo {
            peer,
            holdings: Some(h),
            addrs: Vec::new(),
        });
    }

    fn hop(peer: PeerId, layers: Range<u32>, detached: bool) -> Hop {
        Hop {
            peer,
            layers,
            detached,
        }
    }

    fn audit(hop: PeerId, verifier: PeerId, cooling: Cooling) -> Audit {
        Audit {
            index: 0,
            hop,
            verifier,
            session: 99,
            cooling,
            ledger: Ledger::default(),
            on: true,
            caught: false,
        }
    }

    /// What `check` answers when the hop says `hop_says` and the verifier
    /// `verifier_says`, and whether the audit is still on.
    async fn check_with(
        audit: &mut Audit,
        hop_says: Result<Activations, &'static str>,
        verifier_says: Result<Activations, &'static str>,
    ) -> Activations {
        let (hop, ok) = (audit.hop, hop_says);
        audit
            .check(req(), move |peer, _| {
                let says = if peer == hop {
                    ok.clone()
                } else {
                    verifier_says.clone()
                };
                async move { says.map_err(|e| anyhow::anyhow!(e)) }
            })
            .await
            .unwrap()
    }

    const MS: fn(u64) -> Option<Duration> = |n| Some(Duration::from_millis(n));

    #[test]
    fn verifier_selection_keeps_only_eligible_peers() {
        let [hop_id, eligible, slow, other_model, helper, cold] = [(); 6].map(|_| PeerId::random());
        let chain = [hop(hop_id, 0..4, false)];
        let table = Arc::new(Mutex::new(PeerTable::new()));
        connect(&table, hop_id, MS(20), served("m", 0..4, true));
        connect(&table, eligible, MS(39), served("m", 0..4, true));
        connect(&table, slow, MS(41), served("m", 0..4, true));
        connect(&table, other_model, MS(20), served("other", 0..4, true));
        connect(&table, helper, MS(20), served("m", 0..4, false));
        connect(&table, cold, MS(20), served("m", 0..4, true));
        let cooling = Cooling::default();
        cooling.cool(cold);

        let audit = Audit::maybe_new(&chain, "m", &table, cooling, 7, Ledger::default()).unwrap();
        assert_eq!(audit.index(), 0);
        assert_eq!(audit.hop, hop_id);
        assert_eq!(audit.verifier, eligible);
    }

    #[test]
    fn no_verifier_or_cooled_hop_disables_audit() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let chain = [hop(hop_id, 0..4, false)];
        let table = Arc::new(Mutex::new(PeerTable::new()));
        connect(&table, hop_id, MS(20), served("m", 0..4, true));
        let audit = |cooling| Audit::maybe_new(&chain, "m", &table, cooling, 7, Ledger::default());
        assert!(audit(Cooling::default()).is_none());

        connect(&table, verifier, MS(20), served("m", 0..4, true));
        let cooling = Cooling::default();
        cooling.cool(hop_id);
        assert!(audit(cooling).is_none());
    }

    #[test]
    fn a_hop_without_measured_latency_is_audited() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let chain = [hop(hop_id, 0..4, false)];
        let table = Arc::new(Mutex::new(PeerTable::new()));
        connect(&table, hop_id, None, served("m", 0..4, true));
        connect(&table, verifier, MS(30), served("m", 0..4, true));
        let audit = Audit::maybe_new(
            &chain,
            "m",
            &table,
            Cooling::default(),
            7,
            Ledger::default(),
        )
        .unwrap();
        assert_eq!(audit.verifier, verifier);
    }

    #[test]
    fn a_node_visited_twice_is_audited_in_the_visit_that_was_covered() {
        let [twice, verifier] = [(); 2].map(|_| PeerId::random());
        // The verifier covers the second visit's layers only.
        let chain = [hop(twice, 0..2, false), hop(twice, 2..4, true)];
        let table = Arc::new(Mutex::new(PeerTable::new()));
        connect(&table, twice, MS(20), served("m", 0..4, true));
        connect(&table, verifier, MS(20), served("m", 2..4, true));
        let audit = Audit::maybe_new(
            &chain,
            "m",
            &table,
            Cooling::default(),
            7,
            Ledger::default(),
        )
        .unwrap();
        assert_eq!(audit.index(), 1);
        assert_eq!(audit.verifier, verifier);
    }

    #[tokio::test]
    async fn honest_pair_passes() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let cooling = Cooling::default();
        let mut audit = audit(hop_id, verifier, cooling.clone());
        let calls = Arc::new(Mutex::new(Vec::new()));
        let calls2 = calls.clone();
        let answer = act(&[1.0, 2.0, 3.0, 4.0]);
        let got = audit
            .check(req(), move |peer, r| {
                let calls = calls2.clone();
                let a = answer.clone();
                async move {
                    calls.lock().unwrap().push((peer, r.session, r.visit));
                    Ok(a)
                }
            })
            .await
            .unwrap();
        assert_eq!(got.data, vec![1.0, 2.0, 3.0, 4.0]);
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0], (hop_id, 1, 1));
        // The verifier holds the layers as trunk: visit 0, whatever the hop's.
        assert_eq!(calls[1], (verifier, 99, 0));
        assert!(!cooling.contains(&hop_id));
    }

    #[tokio::test]
    async fn lying_hop_is_detected_and_cooled() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let cooling = Cooling::default();
        let mut audit = audit(hop_id, verifier, cooling.clone());
        let got = check_with(
            &mut audit,
            Ok(act(&[1.0, 2.0, 3.0, 9.0])),
            Ok(act(&[1.0, 2.0, 3.0, 4.0])),
        )
        .await;
        assert_eq!(got.data, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(cooling.contains(&hop_id));
        assert!(!cooling.contains(&verifier));
        assert!(audit.caught);
    }

    #[tokio::test]
    async fn a_mismatch_is_reported_once_but_keeps_using_the_verifier() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let cooling = Cooling::default();
        let mut audit = audit(hop_id, verifier, cooling.clone());
        for _ in 0..2 {
            let got = check_with(
                &mut audit,
                Ok(act(&[1.0, 2.0, 3.0, 9.0])),
                Ok(act(&[1.0, 2.0, 3.0, 4.0])),
            )
            .await;
            assert_eq!(got.data, vec![1.0, 2.0, 3.0, 4.0]);
        }
        assert!(audit.caught);
        assert!(audit.is_on());
    }

    #[tokio::test]
    async fn the_gap_threshold_is_relative_to_the_largest_value() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let cooling = Cooling::default();
        let mut audit = audit(hop_id, verifier, cooling.clone());
        // 0.1 of 10 is 1%: below the threshold.
        let close = act(&[1.0, 2.0, 3.0, 9.9]);
        let got = check_with(
            &mut audit,
            Ok(close.clone()),
            Ok(act(&[1.0, 2.0, 3.0, 10.0])),
        )
        .await;
        assert_eq!(got.data, close.data);
        assert!(!cooling.contains(&hop_id));
        // 2 of 10 is 20%: above it.
        let got = check_with(
            &mut audit,
            Ok(act(&[1.0, 2.0, 3.0, 8.0])),
            Ok(act(&[1.0, 2.0, 3.0, 10.0])),
        )
        .await;
        assert_eq!(got.data, vec![1.0, 2.0, 3.0, 10.0]);
        assert!(cooling.contains(&hop_id));
    }

    #[tokio::test]
    async fn a_malformed_verifier_answer_disables_audit_without_cooling() {
        for bad in [
            act(&[1.0, 2.0, 3.0, f32::NAN]),
            Activations {
                rows: 1,
                cols: 4,
                data: vec![1.0, 2.0],
                compute_micros: 0,
            },
        ] {
            let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
            let cooling = Cooling::default();
            let mut audit = audit(hop_id, verifier, cooling.clone());
            let got = check_with(&mut audit, Ok(act(&[1.0, 2.0, 3.0, 4.0])), Ok(bad)).await;
            assert_eq!(got.data, vec![1.0, 2.0, 3.0, 4.0]);
            assert!(!cooling.contains(&hop_id));
            assert!(!audit.is_on());
        }
    }

    #[tokio::test]
    async fn verifier_no_room_disables_audit_without_cooling() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let cooling = Cooling::default();
        let mut audit = audit(hop_id, verifier, cooling.clone());
        let got = check_with(
            &mut audit,
            Ok(act(&[1.0, 2.0, 3.0, 4.0])),
            Err("no-room-memory: full"),
        )
        .await;
        assert_eq!(got.data, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(!cooling.contains(&hop_id));
        assert!(!audit.is_on());
    }

    #[tokio::test]
    async fn verifier_network_error_disables_audit_without_cooling() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let cooling = Cooling::default();
        let mut audit = audit(hop_id, verifier, cooling.clone());
        let got = check_with(
            &mut audit,
            Ok(act(&[1.0, 2.0, 3.0, 4.0])),
            Err("connection closed"),
        )
        .await;
        assert_eq!(got.data, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(!cooling.contains(&hop_id));
        assert!(!audit.is_on());
    }

    /// A ledger where each of `peers` has run 100 layer-tokens for this node, all signed.
    fn credited(peers: [PeerId; 2]) -> Ledger {
        let ledger = Ledger::default();
        for peer in peers {
            ledger.receive(peer, 100);
            ledger.receipted(peer, 100);
        }
        ledger
    }

    #[tokio::test]
    async fn a_mismatch_halves_the_credit_of_hop_and_verifier() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let ledger = credited([hop_id, verifier]);
        let mut audit = audit(hop_id, verifier, Cooling::default());
        audit.ledger = ledger.clone();
        // The mismatch is paid for once, however many calls repeat it.
        for _ in 0..2 {
            check_with(
                &mut audit,
                Ok(act(&[1.0, 2.0, 3.0, 9.0])),
                Ok(act(&[1.0, 2.0, 3.0, 4.0])),
            )
            .await;
        }
        for peer in [hop_id, verifier] {
            assert_eq!(ledger.account(&peer).receipted, 50);
        }
    }

    #[tokio::test]
    async fn a_verifier_without_credit_cannot_take_the_hops() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let ledger = Ledger::default();
        ledger.receive(hop_id, 100);
        ledger.receipted(hop_id, 100);
        let mut audit = audit(hop_id, verifier, Cooling::default());
        audit.ledger = ledger.clone();
        check_with(
            &mut audit,
            Ok(act(&[1.0, 2.0, 3.0, 4.0])),
            Ok(act(&[1.0, 2.0, 3.0, 9.0])),
        )
        .await;
        assert_eq!(ledger.account(&hop_id).receipted, 100);
    }

    #[tokio::test]
    async fn a_failed_verifier_costs_nobody_credit() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let ledger = credited([hop_id, verifier]);
        let mut audit = audit(hop_id, verifier, Cooling::default());
        audit.ledger = ledger.clone();
        let says = act(&[1.0, 2.0, 3.0, 4.0]);
        check_with(&mut audit, Ok(says), Err("connection closed")).await;
        for peer in [hop_id, verifier] {
            assert_eq!(ledger.account(&peer).receipted, 100);
        }
    }

    #[tokio::test]
    async fn a_failed_hop_fails_without_waiting_for_the_verifier() {
        let [hop_id, verifier] = [(); 2].map(|_| PeerId::random());
        let mut audit = audit(hop_id, verifier, Cooling::default());
        let failed = audit
            .check(req(), move |peer, _| async move {
                if peer == hop_id {
                    Err(anyhow::anyhow!("connection closed"))
                } else {
                    std::future::pending().await
                }
            })
            .await;
        assert!(failed.is_err());
    }
}
