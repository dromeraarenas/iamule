//! Which connections to each peer are direct and which go through a relay.
//!
//! libp2p treats both alike, so request-response would spread IAMule traffic
//! over a relayed connection too. The network only counts a peer as connected
//! while it has a direct connection: [`Links`] keeps the count, and
//! [`DirectOnly`] hides relayed connections from the protocols that carry
//! IAMule traffic.

use std::collections::{HashMap, HashSet};
use std::task::{Context, Poll};

use either::Either;
use libp2p::core::{Endpoint, transport::PortUse};
use libp2p::swarm::behaviour::{ConnectionClosed, ConnectionEstablished};
use libp2p::swarm::{
    ConnectionDenied, ConnectionId, FromSwarm, NetworkBehaviour, THandler, THandlerInEvent,
    THandlerOutEvent, ToSwarm, dummy,
};
use libp2p::{Multiaddr, PeerId};

use crate::nat::is_circuit;

#[derive(Debug, Default)]
pub(crate) struct Links {
    direct: HashMap<PeerId, HashSet<ConnectionId>>,
    relayed: HashMap<ConnectionId, PeerId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Opened {
    /// The peer had no direct connection until now: it counts as connected.
    FirstDirect,
    /// One more direct connection to a peer that already had one.
    Direct,
    Relayed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Closed {
    /// The peer has no direct connection left: it no longer counts as connected.
    LastDirect,
    Other,
}

impl Links {
    pub(crate) fn established(&mut self, peer: PeerId, id: ConnectionId, relayed: bool) -> Opened {
        if relayed {
            self.relayed.insert(id, peer);
            return Opened::Relayed;
        }
        let direct = self.direct.entry(peer).or_default();
        direct.insert(id);
        if direct.len() == 1 {
            Opened::FirstDirect
        } else {
            Opened::Direct
        }
    }

    pub(crate) fn closed(&mut self, peer: PeerId, id: ConnectionId) -> Closed {
        if self.relayed.remove(&id).is_some() {
            return Closed::Other;
        }
        let Some(direct) = self.direct.get_mut(&peer) else {
            return Closed::Other;
        };
        if !direct.remove(&id) || !direct.is_empty() {
            return Closed::Other;
        }
        self.direct.remove(&peer);
        Closed::LastDirect
    }

    pub(crate) fn is_direct(&self, peer: &PeerId) -> bool {
        self.direct.contains_key(peer)
    }

    pub(crate) fn is_relayed(&self, id: &ConnectionId) -> bool {
        self.relayed.contains_key(id)
    }

    /// The relayed connections to `peer`, oldest first.
    pub(crate) fn relayed_of(&self, peer: &PeerId) -> Vec<ConnectionId> {
        let mut ids: Vec<ConnectionId> = self
            .relayed
            .iter()
            .filter(|(_, p)| *p == peer)
            .map(|(id, _)| *id)
            .collect();
        ids.sort();
        ids
    }

    /// One entry per connection to `peer`: whether it goes through a relay.
    pub(crate) fn connections_of(&self, peer: &PeerId) -> Vec<bool> {
        let direct = self.direct.get(peer).map_or(0, HashSet::len);
        let mut kinds = vec![false; direct];
        kinds.extend(self.relayed_of(peer).iter().map(|_| true));
        kinds
    }
}

/// A behaviour that never sees a connection through a relay.
///
/// Wrapped around the protocols that carry IAMule traffic (stages, experts,
/// announcements). They get no handler on a relayed connection, so they
/// cannot be asked anything over one, and never send anything over one: not
/// a request spread over every connection to a peer, nor one waiting for a
/// dial that a relayed connection happens to beat.
pub(crate) struct DirectOnly<B> {
    inner: B,
    /// The relayed connections, which `inner` never hears of.
    relayed: HashSet<ConnectionId>,
    /// How many direct connections each peer has, as `inner` sees it.
    direct: HashMap<PeerId, usize>,
}

impl<B> DirectOnly<B> {
    pub(crate) fn new(inner: B) -> Self {
        Self {
            inner,
            relayed: HashSet::new(),
            direct: HashMap::new(),
        }
    }
}

impl<B> std::ops::Deref for DirectOnly<B> {
    type Target = B;
    fn deref(&self) -> &B {
        &self.inner
    }
}

impl<B> std::ops::DerefMut for DirectOnly<B> {
    fn deref_mut(&mut self) -> &mut B {
        &mut self.inner
    }
}

impl<B: NetworkBehaviour> NetworkBehaviour for DirectOnly<B> {
    type ConnectionHandler = Either<THandler<B>, dummy::ConnectionHandler>;
    type ToSwarm = B::ToSwarm;

    fn handle_pending_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        local_addr: &Multiaddr,
        remote_addr: &Multiaddr,
    ) -> Result<(), ConnectionDenied> {
        self.inner
            .handle_pending_inbound_connection(connection_id, local_addr, remote_addr)
    }

    fn handle_established_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        local_addr: &Multiaddr,
        remote_addr: &Multiaddr,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        if is_circuit(local_addr) {
            self.relayed.insert(connection_id);
            return Ok(Either::Right(dummy::ConnectionHandler));
        }
        self.inner
            .handle_established_inbound_connection(connection_id, peer, local_addr, remote_addr)
            .map(Either::Left)
    }

    fn handle_pending_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        maybe_peer: Option<PeerId>,
        addresses: &[Multiaddr],
        effective_role: Endpoint,
    ) -> Result<Vec<Multiaddr>, ConnectionDenied> {
        self.inner.handle_pending_outbound_connection(
            connection_id,
            maybe_peer,
            addresses,
            effective_role,
        )
    }

    fn handle_established_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        addr: &Multiaddr,
        role_override: Endpoint,
        port_use: PortUse,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        if is_circuit(addr) {
            self.relayed.insert(connection_id);
            return Ok(Either::Right(dummy::ConnectionHandler));
        }
        self.inner
            .handle_established_outbound_connection(
                connection_id,
                peer,
                addr,
                role_override,
                port_use,
            )
            .map(Either::Left)
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        match event {
            FromSwarm::ConnectionEstablished(e) => {
                if self.relayed.contains(&e.connection_id) {
                    return;
                }
                let count = self.direct.entry(e.peer_id).or_default();
                let other_established = *count;
                *count += 1;
                self.inner.on_swarm_event(FromSwarm::ConnectionEstablished(
                    ConnectionEstablished {
                        other_established,
                        ..e
                    },
                ));
            }
            // Request-response checks that the count matches its own.
            FromSwarm::ConnectionClosed(e) => {
                if self.relayed.remove(&e.connection_id) {
                    return;
                }
                let remaining_established = match self.direct.get_mut(&e.peer_id) {
                    Some(count) => {
                        *count = count.saturating_sub(1);
                        *count
                    }
                    None => 0,
                };
                if remaining_established == 0 {
                    self.direct.remove(&e.peer_id);
                }
                self.inner
                    .on_swarm_event(FromSwarm::ConnectionClosed(ConnectionClosed {
                        remaining_established,
                        ..e
                    }));
            }
            FromSwarm::AddressChange(e) if self.relayed.contains(&e.connection_id) => {}
            // A connection handed a handler here and then refused by another
            // behaviour never opens.
            FromSwarm::DialFailure(e) => {
                self.relayed.remove(&e.connection_id);
                self.inner.on_swarm_event(event);
            }
            FromSwarm::ListenFailure(e) => {
                self.relayed.remove(&e.connection_id);
                self.inner.on_swarm_event(event);
            }
            event => self.inner.on_swarm_event(event),
        }
    }

    fn on_connection_handler_event(
        &mut self,
        peer_id: PeerId,
        connection_id: ConnectionId,
        event: THandlerOutEvent<Self>,
    ) {
        match event {
            Either::Left(event) => {
                self.inner
                    .on_connection_handler_event(peer_id, connection_id, event)
            }
            Either::Right(never) => match never {},
        }
    }

    fn poll(&mut self, cx: &mut Context<'_>) -> Poll<ToSwarm<B::ToSwarm, THandlerInEvent<Self>>> {
        self.inner.poll(cx).map(|event| event.map_in(Either::Left))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_relayed_connection_is_not_a_direct_one() {
        let mut l = Links::default();
        let (p, a, b) = (
            PeerId::random(),
            ConnectionId::new_unchecked(1),
            ConnectionId::new_unchecked(2),
        );
        assert_eq!(l.established(p, a, true), Opened::Relayed);
        assert!(!l.is_direct(&p));
        assert!(l.is_relayed(&a));
        assert_eq!(l.established(p, b, false), Opened::FirstDirect);
        assert!(l.is_direct(&p));
        assert_eq!(l.relayed_of(&p), vec![a]);
        assert_eq!(l.connections_of(&p), vec![false, true]);
        assert_eq!(l.closed(p, a), Closed::Other);
        assert_eq!(l.closed(p, b), Closed::LastDirect);
        assert!(!l.is_direct(&p));
    }
}
