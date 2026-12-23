//! Whether this node can be reached from outside, and which of its addresses
//! it tells other nodes about.

use std::collections::VecDeque;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use libp2p::core::{Endpoint, transport::PortUse};
use libp2p::swarm::behaviour::ExternalAddrConfirmed;
use libp2p::swarm::{
    ConnectionDenied, ConnectionId, ExternalAddrExpired, FromSwarm, NetworkBehaviour, THandler,
    THandlerInEvent, THandlerOutEvent, ToSwarm,
};
use libp2p::{Multiaddr, PeerId, autonat, identify, multiaddr::Protocol};

/// Why UPnP opened no port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpnpFailure {
    /// No router answered.
    NoRouter,
    /// The router is not on the internet itself (another one, or the provider's, is).
    NotOnInternet,
}

/// What this node knows of how others can reach it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reachability {
    /// Address the router opened through UPnP.
    pub upnp: Option<Multiaddr>,
    /// Why the router opened none, if it said or did not answer.
    pub upnp_failed: Option<UpnpFailure>,
    /// AutoNAT's verdict: `None` while there is none.
    pub public: Option<bool>,
    /// Confirmed external addresses.
    pub confirmed: Vec<Multiaddr>,
    /// Relays that accepted a reservation.
    pub relays: Vec<PeerId>,
    /// `None` if the node does not join Amino.
    pub amino: Option<AminoState>,
}

impl Reachability {
    /// Whether nodes that only have IPv4 can reach this node directly:
    /// AutoNAT says it is reachable, and an IPv4 address of it is confirmed
    /// or mapped by UPnP. A verdict reached over IPv6 alone does not count.
    pub fn reachable_over_ipv4(&self) -> bool {
        self.public == Some(true) && (self.upnp.is_some() || self.confirmed.iter().any(is_ip4))
    }

    /// AutoNAT says this node is reachable, but only at IPv6 addresses.
    pub fn reachable_over_ipv6_only(&self) -> bool {
        self.public == Some(true)
            && self.upnp.is_none()
            && !self.confirmed.is_empty()
            && !self.confirmed.iter().any(is_ip4)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AminoState {
    pub connected: bool,
    pub found: usize,
    /// Searches for IAMule nodes that have ended.
    pub searches: usize,
}

/// The addresses identify announces: the external ones, circuits through a
/// relay and those on a private network (so the local network keeps working).
/// Loopback ones only when there is nothing else.
pub(crate) fn shareable(listen: &[Multiaddr], external: &[Multiaddr]) -> Vec<Multiaddr> {
    let mut shared: Vec<Multiaddr> = Vec::new();
    let lan = listen.iter().filter(|a| is_circuit(a) || is_private(a));
    for addr in external.iter().chain(lan) {
        if !shared.contains(addr) {
            shared.push(addr.clone());
        }
    }
    if shared.is_empty() {
        shared = listen.iter().filter(|a| is_loopback(a)).cloned().collect();
    }
    shared
}

/// How many relays a node that cannot be reached from outside keeps a
/// reservation on: one more than needed, in case one goes away.
pub const MAX_RELAYS: usize = 2;

/// A node needs relays until nodes with IPv4 alone can reach it: reachable
/// over IPv6 only, most of the internet still cannot dial it.
pub(crate) fn wants_relays(r: &Reachability) -> bool {
    !r.reachable_over_ipv4()
}

/// The relays to add to `current` to have `want`: IAMule ones first, then the
/// others, each group in order of peer id so the choice is stable.
pub(crate) fn pick_relays(
    candidates: &[(PeerId, bool)],
    current: &[PeerId],
    want: usize,
) -> Vec<PeerId> {
    let mut fresh: Vec<(PeerId, bool)> = candidates
        .iter()
        .filter(|(peer, _)| !current.contains(peer))
        .copied()
        .collect();
    fresh.sort_by_key(|(peer, iamule)| (!iamule, *peer));
    fresh.dedup();
    fresh
        .into_iter()
        .map(|(peer, _)| peer)
        .take(want.saturating_sub(current.len()))
        .collect()
}

/// The addresses of a relay worth reserving on, best first, out of those it
/// `shared`: the circuit address a reservation gives is built on the one
/// used, and goes out to every node, so it must work from anywhere.
///
/// Kept: an IP (or DNS name) followed by plain TCP or QUIC, nothing else but
/// the relay's id; neither a circuit nor on a private network. A node behind
/// a router shares only private addresses and circuits, so it is never
/// chosen even though, holding a reservation, it serves as a relay too.
/// First come the ones this node itself dialed the relay at (`dialed`),
/// proven to work; then IPv4, DNS names and IPv6, in that order. Loopback
/// only when dialed (a relay on this very PC, as in tests).
pub(crate) fn relay_addrs(shared: &[Multiaddr], dialed: &[Multiaddr]) -> Vec<Multiaddr> {
    let dialed: Vec<Multiaddr> = dialed.iter().map(without_id).collect();
    let mut ranked: Vec<(u8, Multiaddr)> = Vec::new();
    for addr in shared.iter().map(without_id) {
        let proven = dialed.contains(&addr);
        let unfit = is_circuit(&addr)
            || is_private(&addr)
            || is_link_local(&addr)
            || is_unspecified(&addr)
            || (is_loopback(&addr) && !proven)
            || !plain_transport(&addr);
        if unfit || ranked.iter().any(|(_, a)| *a == addr) {
            continue;
        }
        let rank = match addr.iter().next() {
            _ if proven => 0,
            Some(Protocol::Ip4(_)) => 1,
            Some(Protocol::Dns(_) | Protocol::Dns4(_)) => 2,
            _ => 3,
        };
        ranked.push((rank, addr));
    }
    ranked.sort_by_key(|(rank, _)| *rank);
    ranked.into_iter().map(|(_, addr)| addr).collect()
}

/// `addr` without the peer id it may end in.
fn without_id(addr: &Multiaddr) -> Multiaddr {
    let mut addr = addr.clone();
    if matches!(addr.iter().last(), Some(Protocol::P2p(_))) {
        addr.pop();
    }
    addr
}

/// An IP or DNS name, then TCP or QUIC and nothing more: what every node
/// can dial. Not WebSocket, WebTransport, WebRTC or anything on top.
fn plain_transport(addr: &Multiaddr) -> bool {
    let mut parts = addr.iter();
    let host = matches!(
        parts.next(),
        Some(
            Protocol::Ip4(_)
                | Protocol::Ip6(_)
                | Protocol::Dns(_)
                | Protocol::Dns4(_)
                | Protocol::Dns6(_)
        )
    );
    let rest: Vec<Protocol> = parts.collect();
    host && matches!(
        rest.as_slice(),
        [Protocol::Tcp(_)] | [Protocol::Udp(_), Protocol::QuicV1]
    )
}

fn is_ip4(addr: &Multiaddr) -> bool {
    matches!(addr.iter().next(), Some(Protocol::Ip4(_)))
}

/// `169.254/16` or `fe80::/10`: such an address means nothing without the
/// interface it is on, which a multiaddr does not carry.
pub(crate) fn is_link_local(addr: &Multiaddr) -> bool {
    match addr.iter().next() {
        Some(Protocol::Ip4(ip)) => ip.is_link_local(),
        Some(Protocol::Ip6(ip)) => ip.is_unicast_link_local(),
        _ => false,
    }
}

fn is_unspecified(addr: &Multiaddr) -> bool {
    match addr.iter().next() {
        Some(Protocol::Ip4(ip)) => ip.is_unspecified(),
        Some(Protocol::Ip6(ip)) => ip.is_unspecified(),
        _ => false,
    }
}

pub(crate) fn is_circuit(addr: &Multiaddr) -> bool {
    addr.iter().any(|p| p == Protocol::P2pCircuit)
}

/// The address's IP is on a private network: `10/8`, `172.16/12`,
/// `192.168/16`, `100.64/10` (carrier NAT, and VPNs such as Tailscale) or
/// `fc00::/7`. Not `fe80::/10`: without its interface nobody can dial it
/// ([`is_link_local`]).
fn is_private(addr: &Multiaddr) -> bool {
    match addr.iter().next() {
        Some(Protocol::Ip4(ip)) => {
            let [a, b, ..] = ip.octets();
            ip.is_private() || (a == 100 && b & 0xc0 == 64)
        }
        Some(Protocol::Ip6(ip)) => ip.is_unique_local(),
        _ => false,
    }
}

fn is_loopback(addr: &Multiaddr) -> bool {
    match addr.iter().next() {
        Some(Protocol::Ip4(ip)) => ip.is_loopback(),
        Some(Protocol::Ip6(ip)) => ip.is_loopback(),
        _ => false,
    }
}

/// AutoNAT's settings. Its delays are shortened for tests (`cfg(test)` or
/// `IAMULE_FAST_AUTONAT=1`), which cannot wait minutes for a verdict.
pub(crate) fn autonat_config() -> autonat::v1::Config {
    let fast = cfg!(test) || std::env::var("IAMULE_FAST_AUTONAT").is_ok_and(|v| v == "1");
    let mut config = autonat::v1::Config {
        // Only a peer that sees this node at a public address can tell
        // whether it is reachable from the internet.
        only_global_ips: true,
        ..Default::default()
    };
    if fast {
        config.boot_delay = Duration::from_secs(1);
        config.retry_interval = Duration::from_secs(2);
    }
    config
}

/// Identify, announcing [`shareable`] addresses.
///
/// Identify announces the swarm's external addresses plus, unless told to
/// hide them, every listen address. Here it hides them and is shown, as its
/// external addresses, exactly `shareable(listen, external)`. Only identify
/// sees that list: making LAN or loopback addresses external for the whole
/// swarm would have the relay server advertise itself on a node nobody can
/// reach from outside.
///
/// Identify does not report an address a peer sees this node at as a
/// candidate (for AutoNAT and for `dcutr` to punch to) when it is already
/// external. Shown LAN or loopback addresses as external, it would hold those
/// back too, so they are reported here instead, as plain identify would.
pub(crate) struct Identify {
    inner: identify::Behaviour,
    listen: Vec<Multiaddr>,
    external: Vec<Multiaddr>,
    /// What `inner` has been shown as this node's addresses.
    shown: Vec<Multiaddr>,
    /// Observed addresses `inner` held back, to report as candidates.
    candidates: VecDeque<Multiaddr>,
    /// Whether what is shown changed since [`Identify::take_changed`] last said.
    changed: bool,
}

impl Identify {
    pub(crate) fn new(config: identify::Config) -> Self {
        Self {
            inner: identify::Behaviour::new(config.with_hide_listen_addrs(true)),
            listen: Vec::new(),
            external: Vec::new(),
            shown: Vec::new(),
            candidates: VecDeque::new(),
            changed: false,
        }
    }

    /// Whether the addresses identify shares changed since this was last
    /// asked. Identify only tells peers at its next periodic round
    /// otherwise: the caller pushes them with [`Identify::push`].
    pub(crate) fn take_changed(&mut self) -> bool {
        std::mem::take(&mut self.changed)
    }

    /// Sends this node's identify info to `peers` now.
    pub(crate) fn push(&mut self, peers: impl IntoIterator<Item = PeerId>) {
        self.inner.push(peers);
    }

    /// Shows `inner` what is shareable now, if that changed.
    fn show(&mut self) {
        let shareable = shareable(&self.listen, &self.external);
        for addr in self.shown.iter().filter(|a| !shareable.contains(a)) {
            self.inner
                .on_swarm_event(FromSwarm::ExternalAddrExpired(ExternalAddrExpired { addr }));
        }
        // In reverse: identify puts the address it is told last first.
        for addr in shareable.iter().rev().filter(|a| !self.shown.contains(a)) {
            self.inner
                .on_swarm_event(FromSwarm::ExternalAddrConfirmed(ExternalAddrConfirmed {
                    addr,
                }));
        }
        if self.shown != shareable {
            self.changed = true;
            self.shown = shareable;
        }
    }
}

fn add(list: &mut Vec<Multiaddr>, addr: &Multiaddr) {
    if !list.contains(addr) {
        list.push(addr.clone());
    }
}

impl NetworkBehaviour for Identify {
    type ConnectionHandler = THandler<identify::Behaviour>;
    type ToSwarm = identify::Event;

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
        self.inner.handle_established_inbound_connection(
            connection_id,
            peer,
            local_addr,
            remote_addr,
        )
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
        self.inner.handle_established_outbound_connection(
            connection_id,
            peer,
            addr,
            role_override,
            port_use,
        )
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        match event {
            // This node's own addresses reach identify only through `show`.
            FromSwarm::ExternalAddrConfirmed(e) => add(&mut self.external, e.addr),
            FromSwarm::ExternalAddrExpired(e) => self.external.retain(|a| a != e.addr),
            // Identify still needs the listen addresses, to make sense of the
            // address a peer observes this node at.
            FromSwarm::NewListenAddr(e) => {
                add(&mut self.listen, e.addr);
                self.inner.on_swarm_event(event);
            }
            FromSwarm::ExpiredListenAddr(e) => {
                self.listen.retain(|a| a != e.addr);
                self.inner.on_swarm_event(event);
            }
            event => return self.inner.on_swarm_event(event),
        }
        self.show();
    }

    fn on_connection_handler_event(
        &mut self,
        peer_id: PeerId,
        connection_id: ConnectionId,
        event: THandlerOutEvent<Self>,
    ) {
        self.inner
            .on_connection_handler_event(peer_id, connection_id, event)
    }

    fn poll(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<ToSwarm<identify::Event, THandlerInEvent<Self>>> {
        if let Some(addr) = self.candidates.pop_front() {
            return Poll::Ready(ToSwarm::NewExternalAddrCandidate(addr));
        }
        let event = ready!(self.inner.poll(cx));
        if let ToSwarm::GenerateEvent(identify::Event::Received { info, .. }) = &event {
            let observed = &info.observed_addr;
            if self.shown.contains(observed) && !self.external.contains(observed) {
                self.candidates.push_back(observed.clone());
            }
        }
        Poll::Ready(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn addrs(list: &[&str]) -> Vec<Multiaddr> {
        list.iter().map(|a| a.parse().unwrap()).collect()
    }

    #[test]
    fn shares_external_relay_and_lan_addresses_but_not_loopback() {
        let listen = addrs(&[
            "/ip4/127.0.0.1/udp/4664/quic-v1",
            "/ip4/192.168.1.20/udp/4664/quic-v1",
        ]);
        let external = addrs(&[
            "/ip4/81.2.3.4/udp/4664/quic-v1",
            "/ip4/5.6.7.8/udp/4001/quic-v1/p2p/12D3KooWDpJ7As7BWAwRMfu1VU2WCqNjvq387JEYKDBj4kx6nXTN/p2p-circuit",
        ]);
        assert_eq!(
            shareable(&listen, &external),
            [&external[..], &listen[1..]].concat()
        );
    }

    #[test]
    fn loopback_is_shared_only_when_there_is_nothing_else() {
        let listen = addrs(&["/ip4/127.0.0.1/tcp/1"]);
        assert_eq!(shareable(&listen, &[]), listen);
    }

    #[test]
    fn private_ranges_and_circuits_are_shared_public_listeners_wait_for_confirmation() {
        let lan = addrs(&[
            "/ip4/10.1.2.3/tcp/1",
            "/ip4/172.16.0.1/tcp/1",
            "/ip4/172.31.255.1/tcp/1",
            "/ip4/192.168.0.1/tcp/1",
            // Peers on the same VPN keep finding each other.
            "/ip4/100.64.0.1/tcp/1",
            "/ip4/100.127.255.254/tcp/1",
            "/ip6/fd00::1/tcp/1",
            // A circuit through a relay on this very machine is still a circuit.
            "/ip4/127.0.0.1/udp/9/quic-v1/p2p/12D3KooWDpJ7As7BWAwRMfu1VU2WCqNjvq387JEYKDBj4kx6nXTN/p2p-circuit",
        ]);
        let other = addrs(&[
            "/ip4/172.32.0.1/tcp/1",
            "/ip4/100.63.255.255/tcp/1",
            "/ip4/100.128.0.1/tcp/1",
            "/ip4/81.2.3.4/tcp/1",
            "/ip6/2001:db8::1/tcp/1",
            "/ip6/::1/tcp/1",
            "/ip4/127.0.0.1/tcp/1",
            // Link-local: undialable without the interface it is on.
            "/ip6/fe80::1/tcp/1",
            "/ip4/169.254.1.1/tcp/1",
        ]);
        let listen = [&lan[..], &other[..]].concat();
        assert_eq!(shareable(&listen, &[]), lan);
    }

    fn sorted_peers3() -> (PeerId, PeerId, PeerId) {
        let mut p = [PeerId::random(), PeerId::random(), PeerId::random()];
        p.sort();
        (p[0], p[1], p[2])
    }

    #[test]
    fn prefers_iamule_relays_and_tops_up_to_the_target() {
        let (i1, i2, x1) = sorted_peers3();
        let c = [(x1, false), (i2, true), (i1, true)];
        assert_eq!(pick_relays(&c, &[], 2), vec![i1, i2]);
        assert_eq!(pick_relays(&c, &[i1], 2), vec![i2]);
        assert_eq!(pick_relays(&[(x1, false)], &[], 2), vec![x1]);
        assert!(pick_relays(&c, &[i1, i2], 2).is_empty());
    }

    #[test]
    fn a_node_behind_a_router_is_no_relay_worth_reserving_on() {
        let behind = addrs(&[
            "/ip4/192.168.1.20/udp/4664/quic-v1",
            "/ip6/fe80::1/udp/4664/quic-v1",
            "/ip4/81.2.3.4/udp/4001/quic-v1/p2p/12D3KooWDpJ7As7BWAwRMfu1VU2WCqNjvq387JEYKDBj4kx6nXTN/p2p-circuit",
        ]);
        assert!(relay_addrs(&behind, &[]).is_empty());
        let public = addrs(&["/ip4/81.2.3.4/udp/4664/quic-v1"]);
        assert_eq!(
            relay_addrs(&[&behind[..], &public[..]].concat(), &[]),
            public
        );
    }

    #[test]
    fn a_relay_is_reserved_on_where_anyone_can_dial_it_ipv4_first() {
        let shared = addrs(&[
            "/ip6/2001:db8::1/udp/4001/quic-v1",
            "/ip4/127.0.0.1/tcp/4001",
            "/ip4/0.0.0.0/tcp/4001",
            "/ip4/81.2.3.4/tcp/4001/ws",
            "/ip4/81.2.3.4/udp/4001/quic-v1/webtransport",
            "/ip4/81.2.3.4/udp/4001/webrtc-direct",
            "/dns4/relay.example/tcp/4001",
            "/ip4/81.2.3.4/udp/4001/quic-v1",
            "/ip4/81.2.3.4/tcp/4001",
        ]);
        assert_eq!(
            relay_addrs(&shared, &[]),
            addrs(&[
                "/ip4/81.2.3.4/udp/4001/quic-v1",
                "/ip4/81.2.3.4/tcp/4001",
                "/dns4/relay.example/tcp/4001",
                "/ip6/2001:db8::1/udp/4001/quic-v1",
            ])
        );
    }

    #[test]
    fn the_address_this_node_dialed_the_relay_at_comes_first() {
        let relay = "12D3KooWDpJ7As7BWAwRMfu1VU2WCqNjvq387JEYKDBj4kx6nXTN";
        let shared = addrs(&[
            "/ip4/81.2.3.4/udp/4001/quic-v1",
            "/ip4/81.2.3.4/tcp/4001",
            "/ip4/127.0.0.1/udp/9/quic-v1",
        ]);
        // Dialed with the relay's id at the end: the same address.
        let dialed = addrs(&[&format!("/ip4/81.2.3.4/tcp/4001/p2p/{relay}")]);
        assert_eq!(
            relay_addrs(&shared, &dialed),
            addrs(&["/ip4/81.2.3.4/tcp/4001", "/ip4/81.2.3.4/udp/4001/quic-v1"])
        );
        // Loopback only when dialed: a relay on this very PC.
        let dialed = addrs(&["/ip4/127.0.0.1/udp/9/quic-v1"]);
        assert_eq!(relay_addrs(&shared, &dialed)[0], dialed[0]);
        // An address the relay does not share is not used, dialed or not:
        // it may be a router's mapping that only works for this node.
        let elsewhere = addrs(&["/ip4/9.9.9.9/udp/1/quic-v1"]);
        assert!(!relay_addrs(&shared, &elsewhere).contains(&elsewhere[0]));
    }

    #[test]
    fn a_public_node_wants_no_relay() {
        assert!(wants_relays(&Reachability::default()));
        let v4 = addrs(&["/ip4/81.2.3.4/udp/4664/quic-v1"]);
        assert!(!wants_relays(&Reachability {
            public: Some(true),
            confirmed: v4.clone(),
            ..Default::default()
        }));
        assert!(!wants_relays(&Reachability {
            public: Some(true),
            upnp: Some(v4[0].clone()),
            ..Default::default()
        }));
        // A UPnP mapping AutoNAT could not reach (a firewall) is no way in.
        assert!(wants_relays(&Reachability {
            public: Some(false),
            upnp: Some(v4[0].clone()),
            confirmed: v4,
            ..Default::default()
        }));
    }

    #[test]
    fn reachable_over_ipv6_only_keeps_the_relays() {
        let r = Reachability {
            public: Some(true),
            confirmed: addrs(&["/ip6/2001:db8::1/udp/4664/quic-v1"]),
            ..Default::default()
        };
        assert!(wants_relays(&r));
        assert!(r.reachable_over_ipv6_only());
        assert!(!r.reachable_over_ipv4());
        let both = Reachability {
            confirmed: [
                &r.confirmed[..],
                &addrs(&["/ip4/81.2.3.4/udp/4664/quic-v1"]),
            ]
            .concat(),
            ..r
        };
        assert!(!wants_relays(&both));
        assert!(!both.reachable_over_ipv6_only());
    }

    #[test]
    fn an_address_both_listened_on_and_external_is_shared_once() {
        let both = addrs(&["/ip4/192.168.1.20/tcp/1"]);
        assert_eq!(shareable(&both, &both), both);
    }
}
