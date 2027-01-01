//! The step of the node's connection, deduced from its status file (`identity.status.json`)
//! and the time since the file was first seen. No window code here: the window only shows
//! the text.

use std::time::{Duration, Instant};

use crate::i18n::{fill, tr, tr_n};

/// How long the node is taken to look for nodes on the local network (mDNS announces no end).
pub const LAN_SEARCH: Duration = Duration::from_secs(8);

/// What asking the router to open the port came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Upnp {
    Opened,
    NoRouter,
    NotOnInternet,
    Refused,
}

/// What a PC has lost: its network, or only the internet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Offline {
    Network,
    Internet,
}

/// The warning that this PC is cut off; empty while it is not, and in Local
/// mode, which needs no internet.
pub fn offline_notice(internet: bool, node: Option<NodeFacts>) -> String {
    match node.and_then(|n| n.offline).filter(|_| internet) {
        Some(Offline::Network) => {
            tr("This PC has lost its network. IAMule will reconnect by itself when it is back")
        }
        Some(Offline::Internet) => {
            tr("This PC has lost the internet. IAMule will reconnect by itself when it is back")
        }
        None => String::new(),
    }
}

/// What the node's status file says about its links.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeFacts {
    /// Nodes connected.
    pub peers: usize,
    /// Of them, the ones that serve layers.
    pub serving: usize,
    /// Searches of the public DHT that ended; `None`: the node does not use it.
    pub dht_searches: Option<u64>,
    /// Whether others can connect to this node; `None`: not known (yet).
    pub reachable: Option<bool>,
    /// What the router said about opening the port; `None`: nothing yet.
    pub upnp: Option<Upnp>,
    /// Nodes seen that could not be connected to.
    pub unreached: u64,
    /// What this PC has lost, as the node sees it.
    pub offline: Option<Offline>,
    /// The port this node listens on.
    pub port: Option<u16>,
}

impl NodeFacts {
    /// A node that predates the `searches` counter reads as zero searches.
    pub fn from_json(status: &serde_json::Value) -> Self {
        let peers = status["peers"].as_array().map_or(0, Vec::len);
        Self {
            peers,
            // The file does not say who serves: until the API answers, all of them.
            serving: peers,
            dht_searches: status["public_dht"]
                .is_object()
                .then(|| status["public_dht"]["searches"].as_u64().unwrap_or(0)),
            reachable: status["reach"].as_bool(),
            upnp: match status["upnp"].as_str() {
                Some("opened") => Some(Upnp::Opened),
                Some("no_router") => Some(Upnp::NoRouter),
                Some("not_on_internet") => Some(Upnp::NotOnInternet),
                Some("refused") => Some(Upnp::Refused),
                _ => None,
            },
            unreached: status["unreached"].as_u64().unwrap_or(0),
            offline: match status["offline"].as_str() {
                Some("network") => Some(Offline::Network),
                Some("internet") => Some(Offline::Internet),
                _ => None,
            },
            port: status["port"].as_u64().and_then(|p| u16::try_from(p).ok()),
        }
    }

    /// The peers as the API counts them (the "Nodos" row of the Home card), when it has
    /// answered: `(connected, serving layers)`. The status file lists every link, this
    /// machine's other process too, so the figures can differ; the connection says what
    /// the row says.
    pub fn counting(self, api_peers: Option<(usize, usize)>) -> Self {
        let (peers, serving) = api_peers.unwrap_or((self.peers, self.serving));
        Self {
            peers,
            serving,
            ..self
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Connection {
    Stopped,
    Starting,
    SearchingLan,
    SearchingDht,
    Alone,
    Connected(usize),
    /// Connected nodes, none of which serves layers.
    ConnectedIdle(usize),
}

impl Connection {
    pub fn text(self) -> String {
        match self {
            Self::Stopped => tr("Node stopped"),
            Self::Starting => tr("Starting the node…"),
            Self::SearchingLan => tr("Looking for nodes on the local network…"),
            Self::SearchingDht => tr("Looking on the internet (DHT)…"),
            Self::Alone => tr("No peers connected"),
            Self::Connected(peers) => tr_n("{} peer connected", "{} peers connected", peers as u64),
            Self::ConnectedIdle(peers) => tr_n(
                "Connected to {} node (none serves layers)",
                "Connected to {} nodes (none serves layers)",
                peers as u64,
            ),
        }
    }

    pub fn in_progress(self) -> bool {
        matches!(
            self,
            Self::Starting | Self::SearchingLan | Self::SearchingDht
        )
    }
}

/// The banner of Home about connecting to this PC from the internet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reach {
    /// Nothing to say: Local mode, reachable, or not known yet.
    Quiet,
    /// The person asked to try again and there is no verdict yet.
    Checking,
    /// The try worked: said only with a verdict of reachable.
    Open,
    /// Nobody can connect, and why as far as it is known.
    Closed(String),
}

/// How long the banner says that the try worked.
pub const OPEN_SHOWN: Duration = Duration::from_secs(30);

impl Reach {
    /// `Open` goes `Quiet` once shown for [`OPEN_SHOWN`]; `since` remembers when it
    /// began to be shown, and anything else forgets it.
    pub fn fade(self, since: &mut Option<Instant>, now: Instant) -> Self {
        if self != Self::Open {
            *since = None;
        } else if now.duration_since(*since.get_or_insert(now)) >= OPEN_SHOWN {
            return Self::Quiet;
        }
        self
    }

    pub fn text(&self) -> String {
        match self {
            Self::Quiet => String::new(),
            Self::Checking => tr("Checking whether others can connect to you now…"),
            Self::Open => tr("Port open: others can connect to you now."),
            Self::Closed(why) => why.clone(),
        }
    }
}

/// `tried`: the person asked to try opening the port again.
pub fn reach_notice(internet: bool, node: Option<NodeFacts>, tried: bool) -> Reach {
    // With no connection at all, `offline_notice` says it.
    if !internet || node.is_some_and(|n| n.offline.is_some()) {
        return Reach::Quiet;
    }
    let verdict = node.and_then(|n| Some((n, n.reachable?)));
    match verdict {
        None if tried => Reach::Checking,
        Some((_, true)) if tried => Reach::Open,
        Some((node, false)) => Reach::Closed(closed_text(node, tried)),
        _ => Reach::Quiet,
    }
}

fn closed_text(node: NodeFacts, tried: bool) -> String {
    let why = match node.upnp {
        Some(Upnp::NoRouter) => tr(
            "The router did not answer. Turn on UPnP in your router's settings and IAMule will open the port by itself in a few minutes. If it is already on, the firewall may be blocking IAMule.",
        ),
        Some(Upnp::NotOnInternet) => tr(
            "The router is not on the internet itself (another router or your provider is in between), so it cannot open the port.",
        ),
        Some(Upnp::Refused) => tr(
            "The router answered but refused to open the port: another device or program may be using it.",
        ),
        Some(Upnp::Opened) => tr(
            "The router opened the port, but connections still do not get in: the firewall may be blocking IAMule.",
        ),
        None if cfg!(windows) => tr("Windows Firewall may be blocking IAMule."),
        None => tr("A firewall may be blocking IAMule."),
    };
    // With nodes connected this PC already takes part: say that before what is missing.
    let taking_part = node.peers > 0;
    let mut lines = Vec::new();
    if taking_part {
        lines.push(tr_n(
            "You are connected to {} node and can take part.",
            "You are connected to {} nodes and can take part.",
            node.peers as u64,
        ));
    }
    if tried {
        lines.push(tr("The port could not be opened."));
    }
    lines.push(if taking_part {
        tr("Others cannot connect to this PC from the internet yet.")
    } else {
        tr(
            "This PC does not accept connections from the internet: it only connects with nodes that do.",
        )
    });
    lines.push(why);
    if node.unreached > 0 {
        lines.push(tr_n(
            "There is {} IAMule node in sight that cannot be connected to.",
            "There are {} IAMule nodes in sight that cannot be connected to.",
            node.unreached,
        ));
    }
    // 4664 is the node's usual port; an older node does not say which one it got.
    let port = node.port.unwrap_or(4664).to_string();
    lines.push(fill(
        &tr("If it stays like this, open port {} (TCP and UDP) on your router to this PC."),
        &[&port],
    ));
    lines.join(" ")
}

/// `up_for`: time since the node's status was first seen.
pub fn connection(running: bool, node: Option<NodeFacts>, up_for: Duration) -> Connection {
    if !running {
        return Connection::Stopped;
    }
    let Some(node) = node else {
        return Connection::Starting;
    };
    if node.peers > 0 {
        if node.serving == 0 {
            Connection::ConnectedIdle(node.peers)
        } else {
            Connection::Connected(node.peers)
        }
    } else if up_for < LAN_SEARCH {
        Connection::SearchingLan
    } else if node.dht_searches == Some(0) {
        Connection::SearchingDht
    } else {
        Connection::Alone
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const LONG: Duration = Duration::from_secs(60);

    #[test]
    fn the_open_port_banner_goes_away() {
        let start = Instant::now();
        let mut since = None;
        assert_eq!(Reach::Open.fade(&mut since, start), Reach::Open);
        let almost = start + OPEN_SHOWN - Duration::from_secs(1);
        assert_eq!(Reach::Open.fade(&mut since, almost), Reach::Open);
        assert_eq!(
            Reach::Open.fade(&mut since, start + OPEN_SHOWN),
            Reach::Quiet
        );
        // Another try starts over.
        assert_eq!(
            Reach::Checking.fade(&mut since, start + LONG),
            Reach::Checking
        );
        assert_eq!(since, None);
    }

    fn facts(peers: usize, dht_searches: Option<u64>) -> Option<NodeFacts> {
        Some(NodeFacts {
            peers,
            serving: peers,
            dht_searches,
            ..NodeFacts::default()
        })
    }

    #[test]
    fn the_steps_follow_the_table() {
        assert_eq!(connection(false, facts(3, None), LONG), Connection::Stopped);
        assert_eq!(connection(true, None, LONG), Connection::Starting);
        assert_eq!(
            connection(true, facts(0, Some(0)), Duration::from_secs(2)),
            Connection::SearchingLan
        );
        assert_eq!(
            connection(true, facts(0, Some(0)), LONG),
            Connection::SearchingDht
        );
        assert_eq!(connection(true, facts(0, Some(1)), LONG), Connection::Alone);
        assert_eq!(connection(true, facts(0, None), LONG), Connection::Alone);
        assert_eq!(
            connection(true, facts(2, Some(0)), Duration::ZERO),
            Connection::Connected(2)
        );
    }

    #[test]
    fn losing_every_peer_reads_as_alone() {
        assert_eq!(connection(true, facts(0, Some(3)), LONG), Connection::Alone);
    }

    #[test]
    fn a_node_without_the_searches_field_reads_as_zero() {
        let old = json!({"public_dht": {"connected": true, "found": 0}, "peers": [{}]});
        assert_eq!(
            NodeFacts::from_json(&old),
            NodeFacts {
                peers: 1,
                serving: 1,
                dht_searches: Some(0),
                ..NodeFacts::default()
            }
        );
        let local = json!({"public_dht": null, "peers": []});
        assert_eq!(
            NodeFacts::from_json(&local),
            NodeFacts {
                peers: 0,
                serving: 0,
                dht_searches: None,
                ..NodeFacts::default()
            }
        );
        assert_eq!(NodeFacts::from_json(&json!({})), NodeFacts::default());
    }

    #[test]
    fn the_connection_counts_the_peers_the_api_counts() {
        // The file lists one link; the API sees none connected: "Nodos 0" and the
        // connection must agree.
        let file = NodeFacts::from_json(&json!({"public_dht": {"searches": 1}, "peers": [{}]}));
        assert_eq!(file.peers, 1);
        assert_eq!(
            connection(true, Some(file.counting(Some((0, 0)))), LONG),
            Connection::Alone
        );
        assert_eq!(
            connection(true, Some(file.counting(Some((2, 2)))), LONG),
            Connection::Connected(2)
        );
        // Before the API answers, the file is all there is.
        assert_eq!(
            connection(true, Some(file.counting(None)), LONG),
            Connection::Connected(1)
        );
    }

    #[test]
    fn connected_nodes_that_serve_nothing_are_not_alone() {
        let file = NodeFacts::from_json(&json!({"public_dht": {"searches": 1}, "peers": [{}]}));
        assert_eq!(
            connection(true, Some(file.counting(Some((3, 0)))), LONG),
            Connection::ConnectedIdle(3)
        );
        assert_eq!(
            connection(true, Some(file.counting(Some((3, 1)))), LONG),
            Connection::Connected(3)
        );
    }

    #[test]
    fn a_node_that_cannot_be_reached_says_so() {
        crate::i18n::select("es");
        let status = json!({"reach": false, "unreached": 1, "port": 4670, "peers": []});
        let facts = Some(NodeFacts::from_json(&status));
        let notice = reach_notice(true, facts, false).text();
        assert!(
            notice.contains("Firewall de Windows") || notice.contains("cortafuegos"),
            "{notice}"
        );
        assert!(notice.contains("4670"), "{notice}");
        assert!(notice.contains("1 nodo de IAMule a la vista"), "{notice}");
        assert_eq!(
            reach_notice(false, facts, false),
            Reach::Quiet,
            "Local mode"
        );
        for reach in [json!(true), json!(null)] {
            let facts = NodeFacts::from_json(&json!({ "reach": reach }));
            assert_eq!(reach_notice(true, Some(facts), false), Reach::Quiet);
        }
        assert_eq!(reach_notice(true, None, false), Reach::Quiet);
    }

    #[test]
    fn after_trying_again_it_waits_for_a_verdict_before_saying_anything_else() {
        crate::i18n::select("es");
        let of = |status| Some(NodeFacts::from_json(&status));
        // The node restarting, or no verdict yet, whatever the router did.
        for facts in [None, of(json!({})), of(json!({"upnp": "opened"}))] {
            assert_eq!(reach_notice(true, facts, true), Reach::Checking);
        }
        assert_eq!(
            reach_notice(true, of(json!({"reach": true})), true),
            Reach::Open
        );
        let failed = reach_notice(true, of(json!({"reach": false, "upnp": "no_router"})), true);
        let text = failed.text();
        assert!(
            text.starts_with("No se ha podido abrir el puerto."),
            "{text}"
        );
        assert!(text.contains("El router no ha contestado"), "{text}");
        let double = reach_notice(
            true,
            of(json!({"reach": false, "upnp": "not_on_internet"})),
            false,
        );
        assert!(double.text().contains("no está en internet"), "{double:?}");
        assert_eq!(reach_notice(false, None, true), Reach::Quiet);
    }

    #[test]
    fn a_router_that_refuses_is_not_said_to_be_silent() {
        crate::i18n::select("es");
        let status = json!({"reach": false, "upnp": "refused"});
        let text = reach_notice(true, Some(NodeFacts::from_json(&status)), false).text();
        assert!(text.contains("se ha negado a abrir el puerto"), "{text}");
        assert!(!text.contains("Activa UPnP"), "{text}");
    }

    #[test]
    fn with_nodes_connected_the_notice_says_so_first() {
        crate::i18n::select("es");
        let of = |status| Some(NodeFacts::from_json(&status));
        let status = json!({"reach": false, "upnp": "no_router", "peers": [{}, {}]});
        let two = reach_notice(true, of(status.clone()), false).text();
        assert!(
            two.starts_with("Estás conectado a 2 nodos y puedes participar."),
            "{two}"
        );
        assert!(
            two.contains("Otros todavía no pueden conectarse a este PC desde internet."),
            "{two}"
        );
        assert!(two.contains("El router no ha contestado"), "{two}");
        assert!(!two.contains("solo conecta con nodos"), "{two}");
        let tried = reach_notice(true, of(status), true).text();
        assert!(
            tried.starts_with(
                "Estás conectado a 2 nodos y puedes participar. No se ha podido abrir el puerto."
            ),
            "{tried}"
        );
        let one = reach_notice(true, of(json!({"reach": false, "peers": [{}]})), false).text();
        assert!(
            one.starts_with("Estás conectado a 1 nodo y puedes participar."),
            "{one}"
        );
        let alone = reach_notice(true, of(json!({"reach": false, "peers": []})), false).text();
        assert!(!alone.contains("Estás conectado"), "{alone}");
    }

    #[test]
    fn every_step_has_its_text() {
        let texts = [
            (Connection::Stopped, "Parado"),
            (Connection::Starting, "Arrancando…"),
            (
                Connection::SearchingLan,
                "Buscando otros PC en la red local…",
            ),
            (Connection::SearchingDht, "Buscando en internet (DHT)…"),
            (Connection::Alone, "Ningún PC conectado"),
            (Connection::Connected(1), "1 PC conectado"),
            (Connection::Connected(4), "4 PC conectados"),
            (Connection::ConnectedIdle(1), "1 PC conectado, sin modelos"),
            (Connection::ConnectedIdle(3), "3 PC conectados, sin modelos"),
        ];
        for (step, text) in texts {
            assert_eq!(step.text(), text);
        }
        let progress: Vec<_> = texts.iter().filter(|(s, _)| s.in_progress()).collect();
        assert_eq!(progress.len(), 3);
        assert!(!Connection::Connected(2).in_progress());
        assert!(!Connection::ConnectedIdle(2).in_progress());
    }

    #[test]
    fn a_pc_cut_off_says_so_only_in_internet_mode() {
        crate::i18n::select("es");
        let of = |offline: &str| {
            Some(NodeFacts::from_json(
                &json!({ "offline": offline, "reach": false }),
            ))
        };
        assert_eq!(
            offline_notice(true, of("internet")),
            "Este PC se ha quedado sin internet. IAMule volverá a conectarse solo cuando vuelva"
        );
        assert_eq!(
            offline_notice(true, of("network")),
            "Este PC se ha quedado sin red. IAMule volverá a conectarse solo cuando vuelva"
        );
        assert_eq!(offline_notice(false, of("internet")), "");
        assert_eq!(offline_notice(true, of("")), "");
        assert_eq!(offline_notice(true, None), "");
        // Not also told that others cannot connect.
        assert_eq!(reach_notice(true, of("internet"), false), Reach::Quiet);
    }
}
