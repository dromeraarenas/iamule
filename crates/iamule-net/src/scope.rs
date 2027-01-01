//! Who a question, and everything derived from it, may reach. It travels in the
//! chat and stage requests, so that the PC that takes one keeps to it too:
//!
//! ```text
//! 0u8                                                  (the whole network)
//! 1u8 | n u8 (1..=32) | n × ( len u16 | peer id bytes )  (these PCs only)
//! 2u8 | n u8 (1..=32) | n × ( len u16 | peer id bytes )  (everyone but these)
//! ```
//!
//! Anything else is refused: a scope is never read as a wider one. A chat
//! refuses the last form: only stage requests carry it.

use std::collections::BTreeSet;
use std::io;
use std::sync::Arc;

use libp2p::PeerId;

use crate::protocol::{Reader, invalid, put_peer};

/// The most PCs a scope names.
pub const MAX_SCOPE_PEERS: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Scope {
    /// The whole network.
    Everyone,
    /// These PCs and no other. Empty it allows no one, and such a list, or one of
    /// more than [`MAX_SCOPE_PEERS`], cannot be sent.
    Only(Arc<BTreeSet<PeerId>>),
    /// Every PC but these, with the same limits. It is not a closed scope.
    Except(Arc<BTreeSet<PeerId>>),
}

impl Scope {
    /// The scope of `peers` and no other.
    pub fn only(peers: impl IntoIterator<Item = PeerId>) -> Self {
        Self::Only(Arc::new(peers.into_iter().collect()))
    }

    /// The scope of everyone but `peers`.
    pub fn except(peers: impl IntoIterator<Item = PeerId>) -> Self {
        Self::Except(Arc::new(peers.into_iter().collect()))
    }

    pub fn allows(&self, peer: &PeerId) -> bool {
        match self {
            Self::Everyone => true,
            Self::Only(peers) => peers.contains(peer),
            Self::Except(peers) => !peers.contains(peer),
        }
    }

    /// Whether it names the only PCs that may be reached: a closed question.
    pub fn is_closed(&self) -> bool {
        matches!(self, Self::Only(_))
    }

    /// What both this and `other` allow.
    #[must_use]
    pub fn narrowed(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Everyone, scope) | (scope, Self::Everyone) => scope.clone(),
            (Self::Only(a), Self::Only(b)) if a == b => Self::Only(a.clone()),
            (Self::Only(a), Self::Only(b)) => Self::Only(Arc::new(&**a & &**b)),
            (Self::Only(a), Self::Except(out)) | (Self::Except(out), Self::Only(a)) => {
                Self::Only(Arc::new(&**a - &**out))
            }
            (Self::Except(a), Self::Except(b)) if a == b => Self::Except(a.clone()),
            // Past the limit it cannot be sent, so it never reaches anyone wider.
            (Self::Except(a), Self::Except(b)) => Self::Except(Arc::new(&**a | &**b)),
        }
    }
}

fn check_count(n: usize) -> io::Result<()> {
    if n == 0 || n > MAX_SCOPE_PEERS {
        return Err(invalid(format!("a scope of {n} PCs is refused")));
    }
    Ok(())
}

pub(crate) fn put_scope(buf: &mut Vec<u8>, scope: &Scope) -> io::Result<()> {
    match scope {
        Scope::Everyone => buf.push(0),
        Scope::Only(peers) => put_peers(buf, 1, peers)?,
        Scope::Except(peers) => put_peers(buf, 2, peers)?,
    }
    Ok(())
}

fn put_peers(buf: &mut Vec<u8>, tag: u8, peers: &BTreeSet<PeerId>) -> io::Result<()> {
    check_count(peers.len())?;
    buf.push(tag);
    buf.push(peers.len() as u8);
    for peer in peers {
        put_peer(buf, peer)?;
    }
    Ok(())
}

/// What [`put_scope`] wrote.
pub(crate) fn read_scope(r: &mut Reader) -> io::Result<Scope> {
    match r.u8()? {
        0 => Ok(Scope::Everyone),
        1 => Ok(Scope::Only(read_peers(r)?)),
        2 => Ok(Scope::Except(read_peers(r)?)),
        tag => Err(invalid(format!("unknown scope tag {tag}"))),
    }
}

fn read_peers(r: &mut Reader) -> io::Result<Arc<BTreeSet<PeerId>>> {
    let n = usize::from(r.u8()?);
    check_count(n)?;
    let mut peers = BTreeSet::new();
    for _ in 0..n {
        if !peers.insert(r.peer()?) {
            return Err(invalid("a PC is twice in a scope".into()));
        }
    }
    Ok(Arc::new(peers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{ChatRequest, decode_request, encode_request};
    use crate::protocol::{StagePositions, StageRequest, put_stage_request, whole};

    fn chat(scope: Scope) -> ChatRequest {
        ChatRequest {
            model: "m".into(),
            messages: Vec::new(),
            max_tokens: None,
            stop: Vec::new(),
            conversation: None,
            scope,
            to: None,
        }
    }

    fn stage(scope: Scope) -> StageRequest {
        StageRequest {
            asker: PeerId::random(),
            model: "m.gguf".into(),
            layers: 0..1,
            session: 1,
            visit: 0,
            offset: 0,
            until: 0,
            hidden: Default::default(),
            positions: StagePositions::Run(0),
            scope,
        }
    }

    fn encoded_stage(scope: Scope) -> io::Result<Vec<u8>> {
        let mut buf = Vec::new();
        put_stage_request(&mut buf, &stage(scope))?;
        Ok(buf)
    }

    fn decoded_stage(buf: &[u8]) -> io::Result<StageRequest> {
        let mut r = Reader(buf);
        let request = r.stage_request()?;
        whole(&r)?;
        Ok(request)
    }

    fn peers(n: usize) -> Scope {
        Scope::only((0..n).map(|_| PeerId::random()))
    }

    #[test]
    fn a_scope_survives_the_wire_in_chat_and_stage() {
        for scope in [Scope::Everyone, peers(1), peers(MAX_SCOPE_PEERS)] {
            let request = chat(scope.clone());
            let back = decode_request(&encode_request(&request).unwrap()).unwrap();
            assert_eq!(back, request);
            let buf = encoded_stage(scope.clone()).unwrap();
            assert_eq!(decoded_stage(&buf).unwrap().scope, scope);
        }
    }

    /// The scope ends both messages: `tail` replaces that of an open one.
    fn refused_both_ways(tail: &[u8]) {
        let mut asked = encode_request(&chat(Scope::Everyone)).unwrap();
        let mut staged = encoded_stage(Scope::Everyone).unwrap();
        // The chat's scope is followed by `to`, none here.
        assert_eq!(asked.pop(), Some(0));
        assert_eq!(asked.pop(), Some(0));
        asked.extend_from_slice(tail);
        asked.push(0);
        assert_eq!(staged.pop(), Some(0));
        staged.extend_from_slice(tail);
        assert!(decode_request(&asked).is_err(), "chat took {tail:?}");
        assert!(decoded_stage(&staged).is_err(), "stage took {tail:?}");
    }

    #[test]
    fn an_unknown_scope_is_refused() {
        refused_both_ways(&[3]);
        refused_both_ways(&[255]);
        // None at all, and an open one with bytes left over.
        refused_both_ways(&[]);
        refused_both_ways(&[0, 0]);
    }

    #[test]
    fn an_empty_or_huge_scope_is_refused() {
        for scope in [peers(0), peers(MAX_SCOPE_PEERS + 1)] {
            assert!(encode_request(&chat(scope.clone())).is_err());
            assert!(encoded_stage(scope).is_err());
        }
        refused_both_ways(&[1, 0]);
        refused_both_ways(&[1, MAX_SCOPE_PEERS as u8 + 1]);
        // Cut short, not a peer id, and the same one twice.
        refused_both_ways(&[1, 1]);
        refused_both_ways(&[1, 1, 1, 0, 0xff]);
        let mut twice = vec![1, 2];
        for _ in 0..2 {
            put_peer(&mut twice, &PeerId::from_bytes(&[0, 2, 1, 1]).unwrap()).unwrap();
        }
        refused_both_ways(&twice);
    }

    #[test]
    fn an_except_scope_survives_the_wire() {
        let out = |n| Scope::except((0..n).map(|_| PeerId::random()));
        for scope in [out(1), out(MAX_SCOPE_PEERS)] {
            let buf = encoded_stage(scope.clone()).unwrap();
            assert_eq!(decoded_stage(&buf).unwrap().scope, scope);
        }
        for scope in [out(0), out(MAX_SCOPE_PEERS + 1)] {
            assert!(encoded_stage(scope).is_err());
        }
        refused_both_ways(&[2, 0]);
        refused_both_ways(&[2, MAX_SCOPE_PEERS as u8 + 1]);
        let mut twice = vec![2, 2];
        for _ in 0..2 {
            put_peer(&mut twice, &PeerId::from_bytes(&[0, 2, 1, 1]).unwrap()).unwrap();
        }
        refused_both_ways(&twice);
    }

    #[test]
    fn a_chat_with_an_except_scope_is_refused() {
        let peer = PeerId::random();
        assert!(encode_request(&chat(Scope::except([peer]))).is_err());
        // Nor is one taken that another program wrote.
        let mut asked = encode_request(&chat(Scope::only([peer]))).unwrap();
        assert!(decode_request(&asked).is_ok());
        let mut tail = Vec::new();
        put_scope(&mut tail, &Scope::only([peer])).unwrap();
        tail.push(0); // to: none
        let tag = asked.len() - tail.len();
        assert_eq!(asked[tag], 1);
        asked[tag] = 2;
        assert!(decode_request(&asked).is_err());
    }

    #[test]
    fn narrowing_never_widens() {
        let (a, b, c) = (PeerId::random(), PeerId::random(), PeerId::random());
        let scopes = [
            Scope::Everyone,
            Scope::only([a]),
            Scope::only([a, b]),
            Scope::only([b, c]),
            Scope::except([a]),
            Scope::except([a, b]),
            Scope::except([c]),
        ];
        for x in &scopes {
            for y in &scopes {
                let both = x.narrowed(y);
                for peer in [a, b, c, PeerId::random()] {
                    let allowed = x.allows(&peer) && y.allows(&peer);
                    assert_eq!(both.allows(&peer), allowed, "{x:?} {y:?}");
                }
            }
        }
        let both = Scope::only([a, b]);
        assert_eq!(Scope::Everyone.narrowed(&both), both);
        assert_eq!(both.narrowed(&Scope::Everyone), both);
        assert_eq!(both.narrowed(&Scope::only([a])), Scope::only([a]));
        assert!(!Scope::only([a]).narrowed(&Scope::only([b])).allows(&a));
    }
}
