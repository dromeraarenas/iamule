//! `/iamule/receipt/0.1.0`: a node signs that a peer ran stage calls for it.
//!
//! When a turn ends, the node that asked sends each node that served it one
//! stream carrying one frame, the receipt, and closes it; there is no answer.
//! A node that does not know the protocol refuses the stream and the receipt is
//! dropped: the work was done and counted all the same, only not signed for.
//!
//! ```text
//! frame:   key_len u16 | key (protobuf public key) | payload_len u32 | payload
//!          | sig_len u16 | sig
//! payload: tag "iamule-receipt/1\0" | server (u16 len + peer id bytes) | session u64
//!          | model (u16 len + utf-8) | total u64 | issued_at u64
//! ```
//!
//! `total` is cumulative: every layer-token (`layers × rows` of the calls that
//! were answered) the signer has received from `server` since it began counting.
//! A receipt that repeats or goes back is thus harmless, and one that is lost
//! is made up for by the next. The receipt says nothing about the content of
//! the turn. The signer is whoever the key says, and a node only takes a
//! receipt whose key is that of the peer that opened the stream.

use std::collections::HashSet;
use std::io;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures::StreamExt;
use libp2p::identity::{Keypair, PublicKey};
use libp2p::{PeerId, StreamProtocol};
use tokio::sync::Semaphore;
use tokio::time::timeout;

use crate::ledger::Ledger;
use crate::protocol::{Reader, invalid, put_model, put_peer, read_frame};

pub const RECEIPT_PROTOCOL: StreamProtocol = StreamProtocol::new("/iamule/receipt/0.1.0");

/// A receipt is a few hundred bytes.
const MAX_RECEIPT_BYTES: usize = 4096;
/// How long a node waits for a receipt once its stream opens.
const READ_TIMEOUT: Duration = Duration::from_secs(10);
/// Receipts being read at once: more streams are dropped.
const MAX_READING: usize = 32;
/// Tells what the signature is of, so it cannot be taken for one of another message.
const TAG: &[u8] = b"iamule-receipt/1\0";

/// What a node says it received from `server`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Receipt {
    pub server: PeerId,
    pub session: u64,
    pub model: String,
    /// Layer-tokens received from `server` in all (see the module docs).
    pub total: u64,
    /// Unix seconds when it was signed.
    pub issued_at: u64,
}

/// A receipt whose signature is valid: `signer` is the peer it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signed {
    pub signer: PeerId,
    pub receipt: Receipt,
}

fn payload(receipt: &Receipt) -> io::Result<Vec<u8>> {
    let mut buf = TAG.to_vec();
    put_peer(&mut buf, &receipt.server)?;
    buf.extend_from_slice(&receipt.session.to_le_bytes());
    put_model(&mut buf, &receipt.model)?;
    buf.extend_from_slice(&receipt.total.to_le_bytes());
    buf.extend_from_slice(&receipt.issued_at.to_le_bytes());
    Ok(buf)
}

/// The frame that carries `receipt` signed with `keypair`.
pub fn sign(keypair: &Keypair, receipt: &Receipt) -> io::Result<Vec<u8>> {
    let payload = payload(receipt)?;
    let signature = keypair.sign(&payload).map_err(io::Error::other)?;
    let key = keypair.public().encode_protobuf();
    let mut frame = Vec::with_capacity(key.len() + payload.len() + signature.len() + 8);
    frame.extend_from_slice(&(key.len() as u16).to_le_bytes());
    frame.extend_from_slice(&key);
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(&payload);
    frame.extend_from_slice(&(signature.len() as u16).to_le_bytes());
    frame.extend_from_slice(&signature);
    Ok(frame)
}

/// The receipt in `frame`, if its signature is valid for the key it carries.
#[cfg(test)]
fn open(frame: &[u8]) -> io::Result<Signed> {
    open_from(frame, None)
}

/// As [`open`], but with `from` the key must be that of this peer, which is
/// checked before the signature, the dearer part.
fn open_from(frame: &[u8], from: Option<PeerId>) -> io::Result<Signed> {
    let mut frame = Reader(frame);
    let key_len = frame.u16()? as usize;
    let key = PublicKey::try_decode_protobuf(frame.take(key_len)?)
        .map_err(|e| invalid(format!("receipt key: {e}")))?;
    if from.is_some_and(|from| key.to_peer_id() != from) {
        return Err(invalid("signed by a key that is not the sender's".into()));
    }
    let payload_len = frame.u32()? as usize;
    let payload = frame.take(payload_len)?;
    let signature_len = frame.u16()? as usize;
    let signature = frame.take(signature_len)?;
    if !key.verify(payload, signature) {
        return Err(invalid("the receipt's signature is not valid".into()));
    }
    let mut body = Reader(payload);
    if body.take(TAG.len())? != TAG {
        return Err(invalid("not a receipt".into()));
    }
    let peer_len = body.u16()? as usize;
    let server = PeerId::from_bytes(body.take(peer_len)?)
        .map_err(|e| invalid(format!("receipt server: {e}")))?;
    let receipt = Receipt {
        server,
        session: body.u64()?,
        model: body.model()?,
        total: body.u64()?,
        issued_at: body.u64()?,
    };
    Ok(Signed {
        signer: key.to_peer_id(),
        receipt,
    })
}

/// Why a receipt that arrived is not taken.
fn judge(from: PeerId, me: PeerId, frame: &[u8], ledger: &Ledger) -> Result<(), String> {
    let signed = open_from(frame, Some(from)).map_err(|e| e.to_string())?;
    if signed.receipt.server != me {
        return Err(format!(
            "made out to {}, not to this node",
            signed.receipt.server
        ));
    }
    ledger
        .confirm(from, signed.receipt.total)
        .map_err(|why| format!("{why:?}"))
}

/// The place of a peer whose receipt is being read, given back when dropped.
struct OnePerPeer {
    reading: Arc<Mutex<HashSet<PeerId>>>,
    peer: PeerId,
}

impl OnePerPeer {
    fn take(reading: &Arc<Mutex<HashSet<PeerId>>>, peer: PeerId) -> Option<Self> {
        let first = reading
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(peer);
        first.then(|| Self {
            reading: reading.clone(),
            peer,
        })
    }
}

impl Drop for OnePerPeer {
    fn drop(&mut self) {
        let mut reading = self.reading.lock().unwrap_or_else(PoisonError::into_inner);
        reading.remove(&self.peer);
    }
}

/// Takes the receipts peers send to the node `me` into `ledger`.
pub(crate) async fn accept(
    mut incoming: libp2p_stream::IncomingStreams,
    me: PeerId,
    ledger: Ledger,
) {
    let reading = Arc::new(Semaphore::new(MAX_READING));
    let by_peer = Arc::new(Mutex::new(HashSet::new()));
    while let Some((peer, mut stream)) = incoming.next().await {
        // One at a time per peer, so that one cannot take every place: the next
        // receipt of a peer carries the same total and more.
        let Some(own) = OnePerPeer::take(&by_peer, peer) else {
            tracing::debug!(%peer, "receipt dropped: another of its own is arriving");
            continue;
        };
        let Ok(place) = reading.clone().try_acquire_owned() else {
            tracing::debug!(%peer, "receipt dropped: too many arriving");
            continue;
        };
        let ledger = ledger.clone();
        tokio::spawn(async move {
            let frame = timeout(READ_TIMEOUT, read_frame(&mut stream, MAX_RECEIPT_BYTES)).await;
            drop((place, own));
            match frame {
                Ok(Ok(frame)) => match judge(peer, me, &frame, &ledger) {
                    Ok(()) => tracing::debug!(%peer, "receipt taken"),
                    Err(why) => tracing::debug!(%peer, "receipt refused: {why}"),
                },
                Ok(Err(e)) => tracing::debug!(%peer, "receipt not read: {e}"),
                Err(_) => tracing::debug!(%peer, "receipt not read: timed out"),
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receipt(server: PeerId, total: u64) -> Receipt {
        Receipt {
            server,
            session: 7,
            model: "qwen3-4b".into(),
            total,
            issued_at: 1_800_000_000,
        }
    }

    fn key() -> Keypair {
        Keypair::generate_ed25519()
    }

    #[test]
    fn a_signed_receipt_opens_with_its_signer() {
        let (asker, server) = (key(), key().public().to_peer_id());
        let frame = sign(&asker, &receipt(server, 123)).unwrap();
        let signed = open(&frame).unwrap();
        assert_eq!(signed.signer, asker.public().to_peer_id());
        assert_eq!(signed.receipt, receipt(server, 123));
    }

    #[test]
    fn a_tampered_receipt_is_refused() {
        let (asker, server) = (key(), key().public().to_peer_id());
        let mut frame = sign(&asker, &receipt(server, 123)).unwrap();
        // The end of the payload, before the signature: flip a bit of it.
        let at = frame.len() - 70;
        frame[at] ^= 1;
        assert!(open(&frame).is_err());
        assert!(open(&frame[..frame.len() / 2]).is_err(), "truncated");
        assert!(open(&[]).is_err());
    }

    #[test]
    fn only_one_receipt_per_peer_is_read_at_a_time() {
        let reading = Arc::new(Mutex::new(HashSet::new()));
        let (a, b) = (key().public().to_peer_id(), key().public().to_peer_id());
        let first = OnePerPeer::take(&reading, a).unwrap();
        assert!(OnePerPeer::take(&reading, a).is_none());
        assert!(OnePerPeer::take(&reading, b).is_some());
        drop(first);
        assert!(OnePerPeer::take(&reading, a).is_some());
    }

    #[test]
    fn receipts_between_other_peers_change_nothing_here() {
        let (asker, me, other) = (key(), key().public().to_peer_id(), key());
        let from = asker.public().to_peer_id();
        let ledger = Ledger::default();
        let frame = |to, total| sign(&asker, &receipt(to, total)).unwrap();
        // One made out to another peer, and one to this node without work before it.
        let theirs = frame(other.public().to_peer_id(), 1_000_000);
        assert!(judge(from, me, &theirs, &ledger).is_err());
        assert!(judge(from, me, &frame(me, 1_000_000), &ledger).is_err());
        assert!(ledger.accounts().is_empty());
    }

    #[test]
    fn the_server_only_takes_receipts_signed_by_the_sender_and_made_out_to_it() {
        let (asker, me, other) = (key(), key().public().to_peer_id(), key());
        let from = asker.public().to_peer_id();
        let ledger = Ledger::default();
        ledger.serve(from, 100);
        let frame = |to, total| sign(&asker, &receipt(to, total)).unwrap();
        // Signed by the sender and made out to this node: taken.
        assert_eq!(judge(from, me, &frame(me, 40), &ledger), Ok(()));
        assert_eq!(ledger.account(&from).confirmed, 40);
        // The same receipt again, or an older one: nothing changes.
        assert!(judge(from, me, &frame(me, 40), &ledger).is_err());
        // Made out to someone else: a receipt cannot be passed on.
        assert!(judge(from, me, &frame(other.public().to_peer_id(), 90), &ledger).is_err());
        // More than this node served: refused, so receipts cannot mint credit.
        assert!(judge(from, me, &frame(me, 101), &ledger).is_err());
        // Sent by a peer other than the signer: refused.
        let thief = key().public().to_peer_id();
        assert!(judge(thief, me, &frame(me, 90), &ledger).is_err());
        assert_eq!(ledger.account(&from).confirmed, 40);
    }
}
