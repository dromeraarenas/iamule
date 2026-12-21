//! The IPFS DHT ("Amino") as the place where IAMule nodes first meet: each
//! node announces itself as a provider of one fixed key and asks who else
//! provides it. Only as a client, so as not to load IPFS with anything else.

use std::collections::HashSet;
use std::ops::{Deref, DerefMut};
use std::task::{Context, Poll};
use std::time::Duration;

use libp2p::core::{Endpoint, transport::PortUse};
use libp2p::swarm::{
    ConnectionDenied, ConnectionId, FromSwarm, NetworkBehaviour, THandler, THandlerInEvent,
    THandlerOutEvent, ToSwarm,
};
use libp2p::{Multiaddr, PeerId, kad};
use sha2::{Digest, Sha256};

use crate::NETWORK_VERSION;

/// Kubo's entry nodes. Checked on 2026-11-16: kubo's
/// `config/bootstrap_peers.go` no longer lists them; since kubo 0.36 they
/// come from autoconf, whose fallback list is `FallbackBootstrapPeers` in
/// boxo's `autoconf/fallbacks.go`, copied here as it stood that day.
pub const BOOTSTRAP: &[&str] = &[
    "/dnsaddr/bootstrap.libp2p.io/p2p/QmNnooDu7bfjPFoTZYxMNLWUQJyrVwtbZg5gBMjTezGAJN",
    "/dnsaddr/bootstrap.libp2p.io/p2p/QmQCU2EcMqAqQPR2i9bChDtGNJchTbq5TbXJJ16u19uLTa",
    "/dnsaddr/bootstrap.libp2p.io/p2p/QmbLHAnMoJPWSCR5Zhtx6BHJX9KiKNN6tpvbUcqanj75Nb",
    "/dnsaddr/bootstrap.libp2p.io/p2p/QmcZf59bWwK5XFi76CZX8cbJ4BhTzzA3gU1ZjYZcYW3dwt",
    "/dnsaddr/va1.bootstrap.libp2p.io/p2p/12D3KooWKnDdG3iXw9eTFijk3EWSunZcFi54Zka4wmtqtt6rPxc8",
    "/ip4/104.131.131.82/tcp/4001/p2p/QmaCpDMGvV2BGHeYERUEnRQAwe3N8SzbUtfsmvsqQLuvuJ",
    "/ip4/104.131.131.82/udp/4001/quic-v1/p2p/QmaCpDMGvV2BGHeYERUEnRQAwe3N8SzbUtfsmvsqQLuvuJ",
];

/// [`BOOTSTRAP`], parsed: what `NodeConfig::amino` takes to join Amino.
pub fn bootstrap() -> Vec<Multiaddr> {
    BOOTSTRAP
        .iter()
        .map(|a| a.parse().expect("valid multiaddr"))
        .collect()
}

/// The key IAMule nodes of this network's version provide and look for: the
/// SHA-256 multihash of `"iamule/" + NETWORK_VERSION`, a key shaped like the
/// ones IPFS nodes store. Nodes of other versions never meet here.
pub(crate) fn rendezvous_key() -> kad::RecordKey {
    let digest = Sha256::digest(format!("iamule/{NETWORK_VERSION}").as_bytes());
    let mut key = vec![0x12, 0x20];
    key.extend_from_slice(digest.as_slice());
    kad::RecordKey::from(key)
}

/// How often the node looks for other IAMule nodes in Amino, and joins it
/// again if its table there is empty, while it has no IAMule node to ask.
pub(crate) const SEARCH_EVERY: Duration = Duration::from_secs(120);
/// How often it looks once Amino has led it to IAMule nodes and it has a
/// direct connection to one: from then on the network's own DHT tells it
/// of the rest, and every search opens connections to tens of IPFS nodes.
pub(crate) const SEARCH_SETTLED_EVERY: Duration = Duration::from_secs(10 * 60);
/// How often the node announces itself again. IPFS nodes keep a provider
/// record for 48 h; this is well inside it, and also covers a node that
/// stored it and went away.
pub(crate) const PROVIDE_EVERY: Duration = Duration::from_secs(20 * 60);
/// How long this node's external addresses must stay the same before it
/// announces them: at startup UPnP, AutoNAT and relays change them several
/// times within seconds.
pub(crate) const PROVIDE_SETTLE: Duration = Duration::from_secs(5);
/// The shortest time between two announcements made because the addresses
/// changed.
pub(crate) const PROVIDE_GAP: Duration = Duration::from_secs(60);
/// How often the node checks whether to announce its new addresses.
pub(crate) const PROVIDE_CHECK_EVERY: Duration = Duration::from_secs(1);

/// Whether to search Amino again, `since_last` after the last search.
/// `found`: Amino has turned up an IAMule node before. `peers`: this node
/// has a direct connection to an IAMule node on another machine.
pub(crate) fn search_due(since_last: Duration, found: bool, peers: bool) -> bool {
    let every = if found && peers {
        SEARCH_SETTLED_EVERY
    } else {
        SEARCH_EVERY
    };
    since_last >= every
}

/// Whether to announce this node's external addresses now, besides the
/// periodic announcement: they `changed` since the last one (and there are
/// some), have stayed the same for `stable_for`, and the last announcement
/// was `since_last` ago (`None`: never).
pub(crate) fn provide_due(
    changed: bool,
    stable_for: Duration,
    since_last: Option<Duration>,
) -> bool {
    changed && stable_for >= PROVIDE_SETTLE && since_last.is_none_or(|t| t >= PROVIDE_GAP)
}

/// About how many requests one lookup in Amino may send before it is cut
/// short ([`cut_short`]): three times the 20 closest peers it looks for.
/// Only about: kad picks several peers to ask at once before [`Amino`] gets
/// to look, up to 20 when no answer brought it closer, and the dials to
/// those still go out after the cut. The default only: see [`budget`].
///
/// A lookup reaches the neighbourhood of its key in a handful of requests;
/// kad then waits for each of the 20 closest to answer, and while one of
/// them has not (a dial that takes seconds to fail, which a fifth of
/// Amino's nodes do) it keeps asking ever farther nodes, up to 20 at a time.
/// Left alone, a lookup on Amino sent 350 to 420 requests, each a new
/// connection to an IPFS node.
pub(crate) const QUERY_BUDGET: u32 = 60;

/// The environment variable that sets the budget of a node without
/// rebuilding it, to tune it on the real network.
pub const BUDGET_VAR: &str = "IAMULE_AMINO_BUDGET";

/// The budget of a lookup: `configured` if given (tests), otherwise the one
/// in [`BUDGET_VAR`] if it holds a whole number above 0, otherwise
/// [`QUERY_BUDGET`].
pub(crate) fn budget(configured: Option<u32>) -> u32 {
    configured
        .or_else(|| parse_budget(std::env::var(BUDGET_VAR).ok().as_deref()))
        .unwrap_or(QUERY_BUDGET)
}

/// A budget written in [`BUDGET_VAR`]: a whole number above 0.
fn parse_budget(value: Option<&str>) -> Option<u32> {
    value?.trim().parse().ok().filter(|n| *n > 0)
}

/// How many peers an announcement told that this node provides the key,
/// out of the requests of both its phases that `succeeded`: kad counts each
/// ADD_PROVIDER as a success once sent, and sends one to each peer that
/// answered in the first phase, at most 20 (`kad::K_VALUE`). So the total is
/// the answers plus as many again, or plus 20.
pub(crate) fn told_of(succeeded: u32) -> u32 {
    let k = kad::K_VALUE.get() as u32;
    if succeeded <= 2 * k { succeeded / 2 } else { k }
}

/// Whether to end now a query in Amino that has sent `requests` requests in
/// its current phase, given the `budget` of a lookup. A bootstrap at once: Amino's table only ever holds its
/// entry nodes (see [`kad_config`]), so a bootstrap teaches this node
/// nothing it keeps, and kad starts one by itself when they are added.
/// Only because the table never grows is this safe: kad starts another
/// bootstrap when one ends if peers went into a table of fewer than 20
/// meanwhile, and cut short they would follow each other without end.
/// The second phase of an announcement never: it only tells the closest
/// peers found, at most 20, that this node provides the key.
pub(crate) fn cut_short(info: &kad::QueryInfo, requests: u32, budget: u32) -> bool {
    use kad::{AddProviderPhase, QueryInfo};
    match info {
        QueryInfo::Bootstrap { .. } => true,
        QueryInfo::AddProvider {
            phase: AddProviderPhase::AddProvider { .. },
            ..
        } => false,
        _ => requests >= budget,
    }
}

type Kad = kad::Behaviour<kad::store::MemoryStore>;

/// Amino's kad, whose queries are cut short ([`cut_short`]). kad sends a
/// query's requests from its own `poll`, as answers come in and without a
/// word to the swarm when the peer is already connected: so the queries are
/// checked right before each `poll` and right after each answer.
pub(crate) struct Amino {
    kad: Kad,
    budget: u32,
    /// The queries cut short, until [`Amino::was_cut`] is asked.
    cut: HashSet<kad::QueryId>,
}

impl Amino {
    /// Amino's kad as a client, with [`kad_config`], its lookups cut short
    /// at about `budget` requests.
    pub(crate) fn new(peer_id: PeerId, budget: u32) -> Self {
        let mut kad =
            Kad::with_config(peer_id, kad::store::MemoryStore::new(peer_id), kad_config());
        // Only asks and announces: it neither stores the records of others
        // nor answers their queries.
        kad.set_mode(Some(kad::Mode::Client));
        Self {
            kad,
            budget,
            cut: HashSet::new(),
        }
    }

    /// Whether query `id` was cut short; forgets it. Asked when it ends.
    pub(crate) fn was_cut(&mut self, id: kad::QueryId) -> bool {
        self.cut.remove(&id)
    }

    fn bound(&mut self) {
        for mut query in self.kad.iter_queries_mut() {
            let requests = query.stats().num_requests();
            if cut_short(query.info(), requests, self.budget) {
                tracing::debug!(query = ?query.id(), requests, "Amino query cut short");
                if !matches!(query.info(), kad::QueryInfo::Bootstrap { .. }) {
                    self.cut.insert(query.id());
                }
                query.finish();
            }
        }
    }
}

impl Deref for Amino {
    type Target = Kad;

    fn deref(&self) -> &Kad {
        &self.kad
    }
}

impl DerefMut for Amino {
    fn deref_mut(&mut self) -> &mut Kad {
        &mut self.kad
    }
}

impl NetworkBehaviour for Amino {
    type ConnectionHandler = THandler<Kad>;
    type ToSwarm = kad::Event;

    fn handle_pending_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        local_addr: &Multiaddr,
        remote_addr: &Multiaddr,
    ) -> Result<(), ConnectionDenied> {
        self.kad
            .handle_pending_inbound_connection(connection_id, local_addr, remote_addr)
    }

    fn handle_established_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        local_addr: &Multiaddr,
        remote_addr: &Multiaddr,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        self.kad
            .handle_established_inbound_connection(connection_id, peer, local_addr, remote_addr)
    }

    fn handle_pending_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        maybe_peer: Option<PeerId>,
        addresses: &[Multiaddr],
        effective_role: Endpoint,
    ) -> Result<Vec<Multiaddr>, ConnectionDenied> {
        self.kad.handle_pending_outbound_connection(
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
        self.kad.handle_established_outbound_connection(
            connection_id,
            peer,
            addr,
            role_override,
            port_use,
        )
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        self.kad.on_swarm_event(event)
    }

    fn on_connection_handler_event(
        &mut self,
        peer_id: PeerId,
        connection_id: ConnectionId,
        event: THandlerOutEvent<Self>,
    ) {
        self.kad
            .on_connection_handler_event(peer_id, connection_id, event);
        self.bound();
    }

    fn poll(&mut self, cx: &mut Context<'_>) -> Poll<ToSwarm<kad::Event, THandlerInEvent<Self>>> {
        self.bound();
        self.kad.poll(cx)
    }
}

/// Amino's settings: kad on IPFS's protocol, with a table that only holds
/// what this node puts in it, its entry nodes: every lookup starts from
/// them. Otherwise every IPFS node a lookup reaches goes into the table, kad
/// runs a bootstrap of a dozen lookups each time one goes in while the table
/// holds fewer than 20 (and once more after the first if that happened
/// meanwhile), and once a bucket is full it dials the oldest of its peers
/// for each newcomer, to see whether it is still there. Nor is it
/// bootstrapped every 5 minutes: this node keeps no table to refresh.
pub(crate) fn kad_config() -> kad::Config {
    let mut config = kad::Config::new(kad::PROTOCOL_NAME);
    config.set_periodic_bootstrap_interval(None);
    config.set_kbucket_inserts(kad::BucketInserts::Manual);
    config
}

/// The name of the kind of query `result` comes from, for the logs.
pub(crate) fn query_kind(result: &kad::QueryResult) -> &'static str {
    use kad::QueryResult as Q;
    match result {
        Q::Bootstrap(Ok(_)) => "bootstrap",
        Q::Bootstrap(Err(_)) => "bootstrap (timed out)",
        Q::GetClosestPeers(_) => "closest peers",
        Q::GetProviders(Ok(_)) => "providers",
        Q::GetProviders(Err(_)) => "providers (timed out)",
        Q::StartProviding(Ok(_)) => "announcement",
        Q::StartProviding(Err(_)) => "announcement (failed)",
        Q::RepublishProvider(_) => "announcement again",
        Q::GetRecord(_) => "get record",
        Q::PutRecord(_) => "put record",
        Q::RepublishRecord(_) => "record again",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::multiaddr::Protocol;

    #[test]
    fn the_key_is_a_sha256_multihash_of_the_network_version() {
        let key = rendezvous_key();
        let bytes = key.as_ref();
        assert_eq!(&bytes[..2], &[0x12, 0x20]);
        assert_eq!(&bytes[2..], Sha256::digest(b"iamule/0.12.2").as_slice());
    }

    #[test]
    fn amino_is_not_bootstrapped_on_a_timer() {
        // kad offers no getter: its `Debug` output is the only way to look.
        let config = format!("{:?}", kad_config());
        assert!(
            config.contains("periodic_bootstrap_interval: None"),
            "{config}"
        );
    }

    #[test]
    fn the_table_holds_only_the_entry_nodes() {
        let config = format!("{:?}", kad_config());
        assert!(config.contains("kbucket_inserts: Manual"), "{config}");
    }

    fn step() -> kad::ProgressStep {
        kad::ProgressStep {
            count: std::num::NonZeroUsize::MIN,
            last: false,
        }
    }

    #[test]
    fn lookups_are_cut_short_at_the_budget_and_bootstraps_at_once() {
        let providers = kad::QueryInfo::GetProviders {
            key: rendezvous_key(),
            providers_found: 0,
            step: step(),
        };
        assert!(!cut_short(&providers, QUERY_BUDGET - 1, QUERY_BUDGET));
        assert!(cut_short(&providers, QUERY_BUDGET, QUERY_BUDGET));
        assert!(cut_short(&providers, 8, 8));
        let closest = kad::QueryInfo::AddProvider {
            key: rendezvous_key(),
            phase: kad::AddProviderPhase::GetClosestPeers,
            context: kad::AddProviderContext::Publish,
        };
        assert!(!cut_short(&closest, QUERY_BUDGET - 1, QUERY_BUDGET));
        assert!(cut_short(&closest, QUERY_BUDGET, QUERY_BUDGET));
        let bootstrap = kad::QueryInfo::Bootstrap {
            peer: libp2p::PeerId::random(),
            remaining: None,
            step: step(),
        };
        assert!(cut_short(&bootstrap, 0, QUERY_BUDGET));
    }

    #[test]
    fn an_announcement_is_never_cut_once_it_tells_the_closest_peers() {
        let telling = kad::QueryInfo::AddProvider {
            key: rendezvous_key(),
            phase: kad::AddProviderPhase::AddProvider {
                provider_id: libp2p::PeerId::random(),
                external_addresses: Vec::new(),
                get_closest_peers_stats: kad::QueryStats::empty(),
            },
            context: kad::AddProviderContext::Publish,
        };
        assert!(!cut_short(&telling, u32::MAX, 1));
    }

    #[test]
    fn a_budget_is_a_whole_number_above_zero() {
        assert_eq!(parse_budget(Some("8")), Some(8));
        assert_eq!(parse_budget(Some(" 100 ")), Some(100));
        assert_eq!(parse_budget(Some("0")), None);
        assert_eq!(parse_budget(Some("-3")), None);
        assert_eq!(parse_budget(Some("lots")), None);
        assert_eq!(parse_budget(None), None);
        // One given in the configuration wins.
        assert_eq!(budget(Some(8)), 8);
    }

    #[test]
    fn an_announcement_tells_each_peer_that_answered_up_to_20() {
        assert_eq!(told_of(0), 0);
        // 8 answered, 8 told.
        assert_eq!(told_of(16), 8);
        assert_eq!(told_of(40), 20);
        // 55 answered, the closest 20 told.
        assert_eq!(told_of(75), 20);
    }

    #[test]
    fn searches_slow_down_once_amino_led_to_a_connected_iamule_node() {
        let s = Duration::from_secs;
        // Nothing found yet, or found but no IAMule node connected: every 2 min.
        assert!(!search_due(s(119), false, false));
        assert!(search_due(s(120), false, false));
        assert!(search_due(s(120), true, false));
        assert!(search_due(s(120), false, true));
        // Found and connected: every 10 min.
        assert!(!search_due(s(120), true, true));
        assert!(!search_due(s(599), true, true));
        assert!(search_due(s(600), true, true));
    }

    #[test]
    fn new_addresses_are_announced_once_settled_and_at_most_once_a_minute() {
        let s = Duration::from_secs;
        // Nothing new: nothing to announce.
        assert!(!provide_due(false, s(60), None));
        // Still changing.
        assert!(!provide_due(true, s(4), None));
        // Settled, never announced: now.
        assert!(provide_due(true, s(5), None));
        // Settled, but the last announcement was 30 s ago: not yet.
        assert!(!provide_due(true, s(5), Some(s(30))));
        assert!(provide_due(true, s(5), Some(s(60))));
    }

    #[test]
    fn every_bootstrap_address_parses_and_names_its_peer() {
        assert_eq!(bootstrap().len(), BOOTSTRAP.len());
        for a in bootstrap() {
            assert!(matches!(a.iter().last(), Some(Protocol::P2p(_))), "{a}");
        }
    }
}
