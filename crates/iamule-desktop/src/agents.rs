//! What the app reads of `GET /api/agents` and `GET /api/agents/activity`. As in
//! `status.rs`, every field has a default: an older API that lacks some still parses.

use serde::Deserialize;

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct AgentsReply {
    pub require_key: bool,
    pub agents: Vec<Agent>,
    pub unknown: Vec<Unknown>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Agent {
    pub id: String,
    pub name: String,
    pub key: String,
    /// Library id of the fixed model; `None` is Auto.
    pub model: Option<String>,
    pub created: u64,
    pub revoked: bool,
    /// Whether its dangerous calls are held for the person; `None` from an API
    /// that does not hold any.
    pub brake: Option<bool>,
    /// Folders it may change files in without being asked.
    pub folders: Vec<String>,
    pub requests: u64,
    pub last: Option<u64>,
    /// Requests in flight now; `None` when it has none (or the API is older).
    pub busy: Option<Busy>,
}

/// The requests of someone in flight now, as the API counts them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Busy {
    /// Unix seconds the oldest of them came in.
    pub since: u64,
    /// `true` once one has written text; before that it waits its turn.
    pub answering: bool,
}

/// Requests that came without a key, by kind of client.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Unknown {
    pub kind: String,
    pub requests: u64,
    pub last: u64,
    pub busy: Option<Busy>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct ActivityReply {
    pub entries: Vec<Entry>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Entry {
    pub at: u64,
    pub agent: Option<String>,
    pub kind: String,
    pub model: String,
    pub unavailable: Option<String>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub tokens_per_sec: f64,
    pub nodes: u64,
    /// How Auto chose the model; `None` when it did not.
    pub route: Option<Route>,
}

/// How Auto chose the model of a request.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Route {
    /// `light` or `heavy`; anything else comes from a newer API.
    pub weight: String,
    /// The model it would have gone to, had it not been saturated.
    pub skipped: Option<String>,
}
