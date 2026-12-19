//! The step of the node's connection, deduced from its status file (`identity.status.json`)
//! and the time since the file was first seen. No window code here: the window only shows
//! the text.

use std::time::Duration;

/// How long the node is taken to look for nodes on the local network (mDNS announces no end).
pub const LAN_SEARCH: Duration = Duration::from_secs(8);

/// What the node's status file says about its links.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeFacts {
    pub peers: usize,
    /// Searches of the public DHT that ended; `None`: the node does not use it.
    pub dht_searches: Option<u64>,
}

impl NodeFacts {
    /// A node that predates the `searches` counter reads as zero searches.
    pub fn from_json(status: &serde_json::Value) -> Self {
        Self {
            peers: status["peers"].as_array().map_or(0, Vec::len),
            dht_searches: status["public_dht"]
                .is_object()
                .then(|| status["public_dht"]["searches"].as_u64().unwrap_or(0)),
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
}

impl Connection {
    pub fn text(self) -> String {
        match self {
            Self::Stopped => "Nodo parado".into(),
            Self::Starting => "Arrancando el nodo…".into(),
            Self::SearchingLan => "Buscando nodos en la red local…".into(),
            Self::SearchingDht => "Buscando en internet (DHT)…".into(),
            Self::Alone => "Solo este PC".into(),
            Self::Connected(1) => "Conectado a 1 nodo".into(),
            Self::Connected(peers) => format!("Conectado a {peers} nodos"),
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
        Connection::Connected(node.peers)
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
                dht_searches: Some(0)
            }
        );
        let local = json!({"public_dht": null, "peers": []});
        assert_eq!(
            NodeFacts::from_json(&local),
            NodeFacts {
                peers: 0,
                dht_searches: None
            }
        );
        assert_eq!(NodeFacts::from_json(&json!({})), NodeFacts::default());
    }

    #[test]
    fn every_step_has_its_text() {
        let texts = [
            (Connection::Stopped, "Nodo parado"),
            (Connection::Starting, "Arrancando el nodo…"),
            (Connection::SearchingLan, "Buscando nodos en la red local…"),
            (Connection::SearchingDht, "Buscando en internet (DHT)…"),
            (Connection::Alone, "Solo este PC"),
            (Connection::Connected(1), "Conectado a 1 nodo"),
            (Connection::Connected(4), "Conectado a 4 nodos"),
        ];
        for (step, text) in texts {
            assert_eq!(step.text(), text);
        }
        let progress: Vec<_> = texts.iter().filter(|(s, _)| s.in_progress()).collect();
        assert_eq!(progress.len(), 3);
        assert!(!Connection::Connected(2).in_progress());
    }
}
