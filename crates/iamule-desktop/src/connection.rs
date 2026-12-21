//! The step of the node's connection, deduced from its status file (`identity.status.json`)
//! and the time since the file was first seen. No window code here: the window only shows
//! the text.

use std::time::Duration;

use crate::i18n::{tr, tr_n};

/// How long the node is taken to look for nodes on the local network (mDNS announces no end).
pub const LAN_SEARCH: Duration = Duration::from_secs(8);

/// What the node's status file says about its links.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeFacts {
    /// Nodes connected.
    pub peers: usize,
    /// Of them, the ones that serve layers.
    pub serving: usize,
    /// Searches of the public DHT that ended; `None`: the node does not use it.
    pub dht_searches: Option<u64>,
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
        }
    }

    /// The peers as the API counts them (the "Pares" row of the Home card), when it has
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

    fn facts(peers: usize, dht_searches: Option<u64>) -> Option<NodeFacts> {
        Some(NodeFacts {
            peers,
            serving: peers,
            dht_searches,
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
                dht_searches: Some(0)
            }
        );
        let local = json!({"public_dht": null, "peers": []});
        assert_eq!(
            NodeFacts::from_json(&local),
            NodeFacts {
                peers: 0,
                serving: 0,
                dht_searches: None
            }
        );
        assert_eq!(NodeFacts::from_json(&json!({})), NodeFacts::default());
    }

    #[test]
    fn the_connection_counts_the_peers_the_api_counts() {
        // The file lists one link; the API sees none connected: "Pares 0" and the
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
    fn every_step_has_its_text() {
        let texts = [
            (Connection::Stopped, "Nodo parado"),
            (Connection::Starting, "Arrancando el nodo…"),
            (Connection::SearchingLan, "Buscando nodos en la red local…"),
            (Connection::SearchingDht, "Buscando en internet (DHT)…"),
            (Connection::Alone, "Sin pares conectados"),
            (Connection::Connected(1), "1 par conectado"),
            (Connection::Connected(4), "4 pares conectados"),
            (
                Connection::ConnectedIdle(1),
                "Conectado a 1 nodo (ninguno sirve capas)",
            ),
            (
                Connection::ConnectedIdle(3),
                "Conectado a 3 nodos (ninguno sirve capas)",
            ),
        ];
        for (step, text) in texts {
            assert_eq!(step.text(), text);
        }
        let progress: Vec<_> = texts.iter().filter(|(s, _)| s.in_progress()).collect();
        assert_eq!(progress.len(), 3);
        assert!(!Connection::Connected(2).in_progress());
        assert!(!Connection::ConnectedIdle(2).in_progress());
    }
}
