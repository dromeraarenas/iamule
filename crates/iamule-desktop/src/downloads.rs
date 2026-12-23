//! What the app reads of `GET /api/downloads`: every transfer of the node and of the
//! API, as the Downloads screen shows them. The enums arrive as strings and stay
//! strings, as in `status.rs`: a newer API may add values this app does not know.

use serde::Deserialize;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Downloads {
    /// Something is queued, downloading or verifying.
    pub active: bool,
    /// Newest first.
    pub rows: Vec<Row>,
    /// What this node sent to others.
    pub uploads: Uploads,
    /// How the last download ordered from the app ended.
    pub last: Last,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Row {
    /// `api` or `node`: the process that runs it.
    pub by: String,
    /// `file`, `pieces`, `import` or `library`.
    pub kind: String,
    /// `client`, `serving`, `draft` or `libraries`.
    pub purpose: String,
    pub model: String,
    pub name: String,
    pub detail: String,
    /// `hugging_face`, `mirror`, `peers` or `local_copy`.
    pub origin: String,
    pub host: String,
    /// `queued`, `downloading`, `verifying`, `done` or `stopped`.
    pub state: String,
    pub done: u64,
    pub total: u64,
    pub bytes_per_s: u64,
    pub eta_s: Option<u64>,
    pub attempt: u32,
    pub reason: Option<String>,
    pub http_status: Option<u16>,
    /// What went wrong, when the reason alone does not say.
    pub error: String,
    pub peers: Vec<PeerRow>,
    pub peer_fallbacks: u32,
    /// The id to order again to resume it; only the API gives it.
    pub resume: Option<String>,
    /// Unix seconds.
    pub started: u64,
    pub updated: u64,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct PeerRow {
    pub peer: String,
    pub pieces: u32,
    pub bytes: u64,
    pub bytes_per_s: u64,
    pub failed: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Uploads {
    pub total: u64,
    pub peers: Vec<UploadRow>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct UploadRow {
    pub peer: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Last {
    pub id: Option<String>,
    /// `none`, `running`, `ready` or `failed`.
    pub state: String,
    pub bytes: Option<u64>,
    pub whole: bool,
    pub reason: Option<String>,
}
