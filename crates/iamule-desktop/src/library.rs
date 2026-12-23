//! What the app reads of `GET /api/models`: the catalogue, one row per model. As in
//! `status.rs`, every field has a default: an older API that lacks some still parses.

use serde::Deserialize;

use crate::status::Memory;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Library {
    pub models: Vec<LibraryModel>,
    /// The model chosen by hand; empty is Auto.
    pub selected: String,
    pub download: DownloadState,
}

/// The download the API runs, if any, and how the last one ended.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct DownloadState {
    pub running: bool,
    pub id: Option<String>,
    pub error: Option<String>,
}

/// What the network offers a model against what it needs (the node's own account).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct NetworkFit {
    pub offered: Memory,
    pub needed: Memory,
}

/// The orientative rating of a model, 1 to 4 stars; `None` is no data.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(default)]
pub struct Stars {
    pub reasoning: Option<u8>,
    pub code: Option<u8>,
    pub agents: Option<u8>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct LibraryModel {
    pub id: String,
    pub label: String,
    /// `ladder`, `draft` or `library`.
    pub role: String,
    /// `listo`, `en disco`, `cliente`, `parcial` or `no disponible`.
    pub status: String,
    pub selected: bool,
    pub selectable: bool,
    pub note: String,
    pub needs_network: bool,
    /// Whether the nodes of the network can run it.
    pub network_can: bool,
    /// Whether other nodes serve every layer now.
    pub network_covers: bool,
    pub layers: u32,
    /// The layers some node (this one included) serves now.
    pub layers_covered: u32,
    /// Where it is served from now.
    pub serving_here: bool,
    pub serving_net: bool,
    /// What deleting it from this PC would free.
    pub disk_bytes: Memory,
    /// The layers this PC's node serves of it.
    pub local_layers: Vec<String>,
    /// All its node pieces, and what of them is on disk.
    pub pieces_bytes: Memory,
    pub pieces_total_bytes: Memory,
    pub downloaded: Memory,
    pub total: Memory,
    pub percent: f64,
    /// How much of what this PC needs it has, as a percent (not of the whole model).
    pub have_percent: f64,
    /// The client files and pieces still missing.
    pub lacking: Vec<String>,
    /// What those occupy.
    pub lacking_bytes: Memory,
    /// Nodes that serve its layers now.
    pub nodes: usize,
    /// What the model keeps in memory to run whole.
    pub memory: Memory,
    pub downloading: bool,
    pub deletable: bool,
    /// What the nodes offer it against what it needs; `None` for the draft or an old API.
    pub network_fit: Option<NetworkFit>,
    pub stars: Stars,
}
