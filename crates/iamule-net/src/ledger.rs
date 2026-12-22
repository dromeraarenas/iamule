//! What each peer has done for this node and this node for it, in *layer-tokens*:
//! one layer run over one position of a call (`layers × rows`).
//!
//! The ledger is this node's own measurement, kept per peer id: the stage calls
//! it answered for a peer (`served`) and those a peer answered for it
//! (`received`). A peer can sign a receipt ([`crate::receipt`]) for what it
//! received; the node keeps in `confirmed` how much of its `served` a peer has
//! signed for, which can never exceed what the node measured itself.
//!
//! A second ledger of the same shape counts the bytes of model pieces
//! (`NodeConfig::piece_ledger`), sent (`served`) and verified (`received`).
//!
//! Nothing here is redeemable or an economy: it is accounting, and the limits of
//! what it proves are in `docs/2026-12-21-issue-197-creditos.md`.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use libp2p::PeerId;

/// What one peer and this node have exchanged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Account {
    /// Layer-tokens this node ran for the peer.
    pub served: u64,
    /// Of `served`, how much the peer has signed a receipt for.
    pub confirmed: u64,
    /// Layer-tokens the peer ran for this node.
    pub received: u64,
    /// Of `received`, how much this node has already sent a receipt for.
    pub receipted: u64,
}

impl Account {
    fn add(&mut self, other: &Account) {
        self.served = self.served.saturating_add(other.served);
        self.confirmed = self.confirmed.saturating_add(other.confirmed);
        self.received = self.received.saturating_add(other.received);
        self.receipted = self.receipted.saturating_add(other.receipted);
    }
}

/// Why a receipt does not change the ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// It claims more than this node ever measured serving the peer.
    MoreThanServed,
    /// It does not go beyond what the peer already confirmed: an old or repeated receipt.
    NotNew,
}

/// Peers the ledger keeps: beyond it the ones that gave the least give way, so
/// identities made up in bulk cannot make it grow without limit.
const MAX_PEERS: usize = 4096;

#[derive(Default)]
struct Inner {
    accounts: BTreeMap<PeerId, Account>,
    /// Changed since it was last saved.
    dirty: bool,
}

impl Inner {
    /// Drops the peer that gave this node the least and, among those that gave
    /// the same, took the least: one that only takes never pushes out one that
    /// gave.
    fn evict_quietest(&mut self) {
        let quietest = (self.accounts.iter())
            .min_by_key(|(_, a)| (a.received, a.served))
            .map(|(peer, _)| *peer);
        if let Some(peer) = quietest {
            self.accounts.remove(&peer);
            self.dirty = true;
        }
    }
}

/// Cheap to clone: every clone is the same ledger.
#[derive(Clone, Default)]
pub struct Ledger(Arc<Mutex<Inner>>);

fn lock(inner: &Mutex<Inner>) -> MutexGuard<'_, Inner> {
    inner.lock().unwrap_or_else(|e| e.into_inner())
}

impl Ledger {
    /// Notes `units` layer-tokens this node ran for `peer`.
    pub fn serve(&self, peer: PeerId, units: u64) {
        self.change(peer, units, |a, n| a.served = a.served.saturating_add(n));
    }

    /// Notes `units` layer-tokens `peer` ran for this node.
    pub fn receive(&self, peer: PeerId, units: u64) {
        self.change(peer, units, |a, n| {
            a.received = a.received.saturating_add(n)
        });
    }

    fn change(&self, peer: PeerId, units: u64, apply: impl FnOnce(&mut Account, u64)) {
        if units == 0 {
            return;
        }
        let mut inner = lock(&self.0);
        if !inner.accounts.contains_key(&peer) && inner.accounts.len() >= MAX_PEERS {
            inner.evict_quietest();
        }
        apply(inner.accounts.entry(peer).or_default(), units);
        inner.dirty = true;
    }

    /// Halves what `peer` has earned here, for an answer of its that did not
    /// stand up to another node's: both what it ran for this node and what this
    /// node signed for, which is what its priority comes from. A peer with no
    /// account gets none.
    pub fn forfeit(&self, peer: PeerId) {
        let mut inner = lock(&self.0);
        if let Some(account) = inner.accounts.get_mut(&peer) {
            account.received /= 2;
            account.receipted /= 2;
            inner.dirty = true;
        }
    }

    /// Takes the receipt of `peer`, which says it received `total` layer-tokens
    /// from this node in all: the new total it confirms. A peer this node never
    /// served has no account, and a refused receipt never opens one.
    pub fn confirm(&self, peer: PeerId, total: u64) -> Result<(), Refused> {
        let mut inner = lock(&self.0);
        let account = inner
            .accounts
            .get_mut(&peer)
            .ok_or(Refused::MoreThanServed)?;
        if total > account.served {
            return Err(Refused::MoreThanServed);
        }
        if total <= account.confirmed {
            return Err(Refused::NotNew);
        }
        account.confirmed = total;
        inner.dirty = true;
        Ok(())
    }

    /// What `peer` ran for this node in all, if that is more than the last
    /// receipt sent to it covered. Tell [`Ledger::receipted`] once it is sent.
    pub fn unreceipted(&self, peer: PeerId) -> Option<u64> {
        let account = lock(&self.0).accounts.get(&peer).copied()?;
        (account.received > account.receipted).then_some(account.received)
    }

    /// Notes that a receipt for `total` layer-tokens of `peer` was sent.
    pub fn receipted(&self, peer: PeerId, total: u64) {
        let mut inner = lock(&self.0);
        if let Some(account) = inner.accounts.get_mut(&peer) {
            account.receipted = account.receipted.max(total.min(account.received));
            inner.dirty = true;
        }
    }

    pub fn account(&self, peer: &PeerId) -> Account {
        lock(&self.0)
            .accounts
            .get(peer)
            .copied()
            .unwrap_or_default()
    }

    /// Every peer with its account, in peer id order.
    pub fn accounts(&self) -> Vec<(PeerId, Account)> {
        lock(&self.0)
            .accounts
            .iter()
            .map(|(peer, account)| (*peer, *account))
            .collect()
    }

    /// The sum over all peers.
    pub fn total(&self) -> Account {
        let mut sum = Account::default();
        lock(&self.0).accounts.values().for_each(|a| sum.add(a));
        sum
    }

    /// The ledger `path` holds: one line per peer, `peer served confirmed received
    /// receipted`. A missing file is an empty ledger. A file with a line that is
    /// not one is kept apart as `.bad` (with a warning) before the good lines are
    /// taken, so the next save does not overwrite it.
    pub fn load(path: &Path) -> Self {
        let text = fs::read_to_string(path).unwrap_or_default();
        let mut accounts = BTreeMap::new();
        let mut broken = false;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            match parse_line(line) {
                Some((peer, account)) => {
                    accounts.insert(peer, account);
                }
                None => broken = true,
            }
        }
        if broken {
            let bad = path.with_extension("ledger.bad");
            match fs::rename(path, &bad) {
                Ok(()) => tracing::warn!(
                    "the ledger {} has lines that are not accounts: kept as {}",
                    path.display(),
                    bad.display()
                ),
                Err(e) => tracing::warn!("the ledger {} is broken: {e}", path.display()),
            }
        }
        let mut inner = Inner {
            accounts,
            dirty: broken,
        };
        while inner.accounts.len() > MAX_PEERS {
            inner.evict_quietest();
        }
        Self(Arc::new(Mutex::new(inner)))
    }

    /// Writes the ledger to `path` if it changed since it was last saved. The
    /// lock is held only to write the text down; the file is written without it.
    pub fn save_if_changed(&self, path: &Path) -> io::Result<()> {
        let text = {
            let mut inner = lock(&self.0);
            if !inner.dirty {
                return Ok(());
            }
            inner.dirty = false;
            inner
                .accounts
                .iter()
                .map(|(peer, a)| {
                    format!(
                        "{peer} {} {} {} {}\n",
                        a.served, a.confirmed, a.received, a.receipted
                    )
                })
                .collect::<String>()
        };
        let written = (|| {
            let partial = path.with_extension("ledger.part");
            let mut file = fs::File::create(&partial)?;
            io::Write::write_all(&mut file, text.as_bytes())?;
            file.sync_all()?;
            fs::rename(&partial, path)
        })();
        if written.is_err() {
            lock(&self.0).dirty = true;
        }
        written
    }
}

/// One line of the file, with figures that cannot be true cut down.
fn parse_line(line: &str) -> Option<(PeerId, Account)> {
    let mut fields = line.split_whitespace();
    let peer = fields.next()?.parse::<PeerId>().ok()?;
    let numbers: Vec<u64> = fields.filter_map(|n| n.parse().ok()).collect();
    let [served, confirmed, received, receipted] = numbers[..] else {
        return None;
    };
    let account = Account {
        served,
        confirmed: confirmed.min(served),
        received,
        receipted: receipted.min(received),
    };
    Some((peer, account))
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::identity::Keypair;

    fn peer() -> PeerId {
        Keypair::generate_ed25519().public().to_peer_id()
    }

    #[test]
    fn serving_and_receiving_add_up_per_peer() {
        let (ledger, a, b) = (Ledger::default(), peer(), peer());
        ledger.serve(a, 10);
        ledger.serve(a, 5);
        ledger.receive(b, 7);
        ledger.serve(b, 0);
        assert_eq!(ledger.account(&a).served, 15);
        assert_eq!(ledger.account(&b).received, 7);
        let total = ledger.total();
        assert_eq!((total.served, total.received), (15, 7));
        assert_eq!(ledger.accounts().len(), 2, "zero units open no account");
    }

    #[test]
    fn a_receipt_confirms_up_to_what_was_served_and_only_forward() {
        let (ledger, a) = (Ledger::default(), peer());
        ledger.serve(a, 100);
        assert_eq!(ledger.confirm(a, 101), Err(Refused::MoreThanServed));
        assert_eq!(ledger.confirm(a, 60), Ok(()));
        assert_eq!(ledger.confirm(a, 60), Err(Refused::NotNew), "replayed");
        assert_eq!(ledger.confirm(a, 30), Err(Refused::NotNew), "stale");
        assert_eq!(ledger.confirm(a, 100), Ok(()));
        assert_eq!(ledger.account(&a).confirmed, 100);
    }

    #[test]
    fn a_receipt_for_a_peer_never_served_is_refused() {
        let ledger = Ledger::default();
        assert_eq!(ledger.confirm(peer(), 1), Err(Refused::MoreThanServed));
    }

    #[test]
    fn receipts_to_send_carry_the_running_total_until_they_are_sent() {
        let (ledger, a) = (Ledger::default(), peer());
        assert_eq!(ledger.unreceipted(a), None);
        ledger.receive(a, 40);
        assert_eq!(ledger.unreceipted(a), Some(40));
        assert_eq!(ledger.unreceipted(a), Some(40), "still owed until sent");
        ledger.receipted(a, 40);
        assert_eq!(ledger.unreceipted(a), None, "nothing new since");
        ledger.receive(a, 2);
        assert_eq!(ledger.unreceipted(a), Some(42));
    }

    #[test]
    fn a_refused_receipt_opens_no_account() {
        let ledger = Ledger::default();
        for _ in 0..10 {
            assert!(ledger.confirm(peer(), 1).is_err());
        }
        assert!(ledger.accounts().is_empty());
    }

    #[test]
    fn the_ledger_keeps_a_bounded_number_of_peers_and_drops_the_quietest() {
        let ledger = Ledger::default();
        let busy = peer();
        ledger.serve(busy, 1_000_000);
        for _ in 0..MAX_PEERS + 10 {
            ledger.serve(peer(), 1);
        }
        assert_eq!(ledger.accounts().len(), MAX_PEERS);
        assert_eq!(ledger.account(&busy).served, 1_000_000);
    }

    #[test]
    fn forfeiting_halves_what_a_peer_earned_here() {
        let (ledger, a) = (Ledger::default(), peer());
        ledger.receive(a, 200);
        ledger.receipted(a, 100);
        ledger.serve(a, 40);
        ledger.forfeit(a);
        let account = ledger.account(&a);
        assert_eq!((account.received, account.receipted), (100, 50));
        assert_eq!(account.served, 40, "what this node did is not touched");
        ledger.forfeit(peer());
        assert_eq!(ledger.accounts().len(), 1, "no account is opened");
    }

    #[test]
    fn a_forfeit_never_leaves_more_receipted_than_received() {
        let (ledger, a) = (Ledger::default(), peer());
        ledger.receive(a, 3);
        ledger.receipted(a, 3);
        for _ in 0..3 {
            ledger.forfeit(a);
            let account = ledger.account(&a);
            assert!(account.receipted <= account.received, "{account:?}");
        }
    }

    #[test]
    fn a_peer_that_gave_work_outlives_those_that_only_took() {
        let ledger = Ledger::default();
        let gave = peer();
        ledger.receive(gave, 1);
        for _ in 0..MAX_PEERS + 10 {
            ledger.serve(peer(), 1_000);
        }
        assert_eq!(ledger.accounts().len(), MAX_PEERS);
        assert_eq!(ledger.account(&gave).received, 1);
    }

    #[test]
    fn signing_for_what_it_took_gives_a_peer_no_credit_here() {
        let (ledger, a) = (Ledger::default(), peer());
        ledger.serve(a, 1_000_000);
        ledger.confirm(a, 1_000_000).unwrap();
        assert_eq!(ledger.account(&a).receipted, 0);
    }

    #[test]
    fn the_ledger_survives_a_restart() {
        let dir = std::env::temp_dir().join(format!("iamule-ledger-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("node.ledger");
        let (ledger, a) = (Ledger::default(), peer());
        ledger.serve(a, 9);
        ledger.confirm(a, 4).unwrap();
        ledger.receive(a, 3);
        ledger.save_if_changed(&path).unwrap();
        let again = Ledger::load(&path);
        assert_eq!(again.account(&a), ledger.account(&a));
        // Unchanged since: nothing is written.
        fs::remove_file(&path).unwrap();
        again.save_if_changed(&path).unwrap();
        assert!(!path.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_file_is_empty_and_a_broken_one_is_kept_apart() {
        let dir = std::env::temp_dir().join(format!("iamule-ledger-bad-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("node.ledger");
        assert!(Ledger::load(&path).accounts().is_empty());
        let a = peer();
        fs::write(&path, format!("garbage\n{a} 1 2\n{a} 5 9 4 7\n")).unwrap();
        let ledger = Ledger::load(&path);
        // The consistent line is read, with the figures that cannot be true cut down.
        assert_eq!(
            ledger.account(&a),
            Account {
                served: 5,
                confirmed: 5,
                received: 4,
                receipted: 4
            }
        );
        // The broken file is kept apart, not overwritten by the next save.
        assert!(!path.exists());
        assert!(dir.join("node.ledger.bad").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
