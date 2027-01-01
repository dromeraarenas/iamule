//! What the app reads of `GET /api/status`. Only deserialization, and every field
//! is optional in practice: an older API that lacks some still parses, and a
//! newer one with more fields is read as far as this app knows.

use serde::Deserialize;

use crate::scope::OwnScope;

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(default)]
pub struct Memory {
    pub bytes: u64,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ModelsDirView {
    pub source: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Status {
    pub model: ModelState,
    pub nodes: Nodes,
    pub models: Vec<ModelPieces>,
    pub downloads: Downloads,
    pub contribution: Contribution,
    pub credits: Credits,
    pub network: Vec<NetworkModel>,
    pub votes: Vec<Vote>,
    pub models_dir: Option<ModelsDirView>,
    pub versions: Versions,
    /// The review of the models already on this PC, while there is one.
    pub reviewing: Option<Reviewing>,
    /// Who may receive a question; absent in an earlier API.
    pub own_scope: Option<OwnScope>,
    /// The model this PC gets ready while it goes on answering with another; absent in
    /// an earlier API.
    pub preparing: Option<Preparing>,
}

/// How far the next model is. Both sizes are 0 until its pieces are chosen.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Preparing {
    pub serving: String,
    pub model: String,
    /// The catalogue id of the one it gets ready; absent if it is not of the
    /// catalogue, or in an earlier API.
    pub id: Option<String>,
    pub done_bytes: u64,
    pub total_bytes: u64,
    /// It has everything and waits for its turn to change.
    pub ready: bool,
}

/// How far the review is, in bytes.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(default)]
pub struct Reviewing {
    pub done: u64,
    pub total: u64,
}

/// The node's versions: the network's, a newer network seen about, and a newer app
/// version a node about announces (a hint to look for an update sooner).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Versions {
    pub network: String,
    pub newer_network: Option<String>,
    pub newer_app: Option<String>,
}

impl Status {
    /// Whether this node is taking pieces or loading a model: a question now may be
    /// refused for lack of memory that the load is about to settle.
    pub fn loading(&self) -> bool {
        let taking = self.nodes.local.layers.iter().any(|l| !l.taking.is_empty());
        let loading = (self.network.iter())
            .filter(|m| m.state == NetworkState::Loading)
            .flat_map(|m| &m.nodes)
            .any(|n| n.local && !n.loading.is_empty());
        taking || loading
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ModelState {
    pub chosen: Option<String>,
    /// The model Auto would send a question with images to. Absent in an earlier API.
    pub chosen_images: Option<String>,
    /// A more capable model the network could serve, waiting for a yes.
    pub upgrade: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Nodes {
    pub local: NodeStatus,
    /// The nodes that serve layers.
    pub peers: Vec<NodeStatus>,
    /// Nodes connected, serving or not. Absent in a node of an earlier version.
    pub connected: u32,
    /// The connected nodes that serve no layers: with `peers`, all of `connected`.
    pub idle: Vec<IdlePeer>,
}

/// A node connected to this one that serves no layers.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct IdlePeer {
    pub peer: String,
    pub rtt_ms: Option<f64>,
    pub link: Option<String>,
}

impl Nodes {
    /// Connected nodes: never fewer than the ones listed as serving (an earlier node
    /// does not say how many are connected).
    pub fn connected_count(&self) -> usize {
        (self.connected as usize).max(self.peers.len())
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct NodeStatus {
    pub peer: String,
    pub device: String,
    pub ram: Ram,
    pub layers: Vec<LayerStatus>,
    /// Round trip to this node, in milliseconds; `None` for the local node.
    pub rtt_ms: Option<f64>,
    /// `direct`, `hole-punched` or `relay-only`; `None` for the local node.
    pub link: Option<String>,
    /// Microseconds this node takes per layer, as it measured; 0 if it has not.
    pub layer_micros: u32,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Ram {
    pub total: Memory,
    pub free: Memory,
    pub offered: Memory,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct LayerStatus {
    pub model: String,
    pub tramos: Vec<Tramo>,
    pub disk: Vec<String>,
    pub taking: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Tramo {
    /// `start..end`, the end excluded.
    pub tramo: String,
    pub trunk: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ModelPieces {
    pub id: String,
    pub pieces: Progress,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Progress {
    pub count: usize,
    pub total: usize,
    pub bytes: Memory,
    /// Size of everything the counter covers, on disk or not.
    pub total_bytes: Memory,
    pub percent: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Downloads {
    pub queued: Progress,
    pub done: Progress,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Contribution {
    pub requests_local: u64,
    pub turns_for_peers: Option<u64>,
    pub bytes_shared: Option<Memory>,
    pub layers: usize,
    pub pieces: usize,
    /// When the node file the status comes from was written, in Unix seconds.
    pub node_status_at: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Credits {
    /// Layer-tokens given to other peers.
    #[serde(deserialize_with = "count")]
    pub value: Option<u64>,
    /// Of those, what the peers signed receipts for.
    #[serde(deserialize_with = "count")]
    pub confirmed: Option<u64>,
    /// Layer-tokens other peers ran for this node.
    #[serde(deserialize_with = "count")]
    pub received: Option<u64>,
    pub peers: Vec<CreditPeer>,
    /// Model pieces, in bytes; `None` if the node does not count them.
    pub pieces: Option<PieceCredits>,
    pub formula: String,
}

/// Model pieces given and received, in bytes.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct PieceCredits {
    pub given: u64,
    pub confirmed: u64,
    pub received: u64,
}

/// A count that a node of an earlier version sent as a decimal number (its credits
/// were an estimate: `15.0`): taken rounded, so its status still reads.
fn count<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<u64>, D::Error> {
    let number = Option::<f64>::deserialize(deserializer)?;
    Ok(number
        .filter(|n| n.is_finite() && *n >= 0.0)
        .map(|n| n.round() as u64))
}

/// The weight of a peer the node says nothing about: one with no history.
fn no_priority() -> u32 {
    1
}

/// One peer's account.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct CreditPeer {
    pub peer: String,
    pub given: u64,
    pub confirmed: u64,
    pub received: u64,
    /// What it weighs on this node.
    #[serde(default = "no_priority")]
    pub priority_here: u32,
    /// What this node likely weighs on it.
    #[serde(default = "no_priority")]
    pub priority_there: u32,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct NetworkModel {
    pub name: String,
    pub id: Option<String>,
    pub layers: Option<u32>,
    pub covered: u32,
    pub state: NetworkState,
    pub tokens_per_second: Option<f64>,
    pub nodes: Vec<NodeShare>,
}

/// A state this app does not know is `Unknown`, not an error.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NetworkState {
    Ready,
    Loading,
    Missing,
    #[default]
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct NodeShare {
    pub peer: String,
    pub local: bool,
    pub serving: Vec<(u32, u32)>,
    pub disk: Vec<(u32, u32)>,
    pub loading: Vec<(u32, u32)>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Vote {
    pub peer: String,
    pub local: bool,
    pub model: String,
    pub offer: Memory,
    pub accepts: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> serde_json::Value {
        serde_json::from_str(include_str!("../tests/fixtures/status.json")).unwrap()
    }

    #[test]
    fn a_node_taking_pieces_or_a_loading_model_is_loading() {
        let status: Status = serde_json::from_value(fixture()).unwrap();
        assert!(!status.loading());

        let mut json = fixture();
        json["nodes"]["local"]["layers"] = serde_json::json!([{"model": "m", "taking": ["blk.0"]}]);
        assert!(serde_json::from_value::<Status>(json).unwrap().loading());

        let mut json = fixture();
        json["nodes"]["local"]["layers"] = serde_json::json!([]);
        json["network"] = serde_json::json!([{
            "name": "m", "state": "loading",
            "nodes": [{"local": true, "loading": [[0, 4]]}],
        }]);
        assert!(serde_json::from_value::<Status>(json).unwrap().loading());
    }

    #[test]
    fn a_status_without_piece_credits_still_reads() {
        let mut json = fixture();
        json["credits"] = serde_json::json!({ "value": 1 });
        let old: Status = serde_json::from_value(json).unwrap();
        assert!(old.credits.pieces.is_none());
        let mut json = fixture();
        json["credits"] = serde_json::json!({
            "pieces": { "given": 10, "confirmed": 4, "received": 7 },
        });
        let new: Status = serde_json::from_value(json).unwrap();
        let pieces = new.credits.pieces.expect("the node counts pieces");
        assert_eq!(
            (pieces.given, pieces.confirmed, pieces.received),
            (10, 4, 7)
        );
    }

    #[test]
    fn the_credits_of_a_node_of_an_earlier_version_still_read() {
        let mut json = fixture();
        json["credits"] = serde_json::json!({
            "value": 15.0, "formula": "2 por turno", "note": "estimación local",
        });
        let old: Status = serde_json::from_value(json).unwrap();
        assert_eq!(old.credits.value, Some(15));
        assert_eq!(old.credits.confirmed, None);
        assert!(old.credits.peers.is_empty());
        // Peers of a node without priorities read too.
        let mut json = fixture();
        json["credits"] = serde_json::json!({
            "peers": [{ "peer": "p", "given": 1, "confirmed": 0, "received": 2 }],
        });
        let unranked: Status = serde_json::from_value(json).unwrap();
        let peer = &unranked.credits.peers[0];
        assert_eq!((peer.priority_here, peer.priority_there), (1, 1));
        let mut json = fixture();
        json["credits"] = serde_json::json!({ "value": 7, "confirmed": 3, "received": null });
        let new: Status = serde_json::from_value(json).unwrap();
        assert_eq!(
            (
                new.credits.value,
                new.credits.confirmed,
                new.credits.received
            ),
            (Some(7), Some(3), None)
        );
    }
}
