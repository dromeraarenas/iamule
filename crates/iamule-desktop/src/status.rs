//! What the app reads of `GET /api/status`. Only deserialization, and every field
//! is optional in practice: an older API that lacks some still parses, and a
//! newer one with more fields is read as far as this app knows.

use serde::Deserialize;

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
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ModelState {
    pub chosen: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Nodes {
    pub local: NodeStatus,
    pub peers: Vec<NodeStatus>,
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
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Credits {
    pub value: Option<f64>,
    pub formula: String,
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
