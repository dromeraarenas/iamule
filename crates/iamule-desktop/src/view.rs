//! What the screens show, as plain data: no Slint types, so every text and every
//! number can be tested without a window.

use crate::agents::{Agent, AgentsReply, Busy, Entry};
use crate::chats::{Message, Search, Summary, Usage};
use crate::downloads::{self, Downloads};
use crate::i18n::{decimal, fill, tr, tr_n};
use crate::library::{Library, LibraryModel};
use crate::status::{
    Contribution, IdlePeer, Memory, NetworkModel, NetworkState, NodeShare, NodeStatus, Nodes,
    Progress, Status,
};

/// Whether Home and Downloads should nudge the person to point at an existing models folder.
pub fn needs_folder_hint(status: &Status) -> bool {
    status
        .models_dir
        .as_ref()
        .is_some_and(|dir| matches!(dir.source.as_str(), "default" | "legacy"))
        && status.downloads.done.count == 0
        && status.models.iter().all(|model| model.pieces.count == 0)
}

/// A row of the peers table.
#[derive(Debug, Clone, PartialEq)]
pub struct PeerRow {
    pub peer: String,
    pub short: String,
    pub local: bool,
    pub hardware: String,
    pub serving: String,
    pub latency: String,
    pub link: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NetworkView {
    pub peers: Vec<PeerRow>,
    pub summary: String,
    pub traffic: Vec<(String, String)>,
    pub credits: String,
    pub credits_note: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentKind {
    Serving,
    Disk,
    Loading,
}

/// A stretch of a model's layers, as fractions (0 to 1) of all of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    pub start: f32,
    pub len: f32,
    pub kind: SegmentKind,
}

/// What one node holds of a model.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeLayers {
    pub peer: String,
    pub short: String,
    pub local: bool,
    pub segments: Vec<Segment>,
    pub text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateKind {
    Ready,
    Loading,
    Missing,
    Unknown,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelRow {
    pub name: String,
    pub id: String,
    pub nodes: usize,
    pub covered: String,
    pub fraction: f32,
    pub state: String,
    pub state_kind: StateKind,
    pub speed: String,
    pub chosen: bool,
    pub detail: Vec<NodeLayers>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VoteRow {
    pub short: String,
    pub local: bool,
    pub offer: String,
    pub model: String,
    pub accepts: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelsView {
    pub models: Vec<ModelRow>,
    pub votes: Vec<VoteRow>,
}

const NONE: &str = "—";
/// What a summary row says when it does not know the value.
const UNKNOWN: &str = "—";

/// The last 8 characters of a peer id, with `…` in front; a shorter id as it is.
pub fn short_peer(peer: &str) -> String {
    let count = peer.chars().count();
    if count <= 8 {
        return peer.to_string();
    }
    let tail: String = peer.chars().skip(count - 8).collect();
    format!("…{tail}")
}

/// `5,3`: gibibytes with one digit, half rounded up.
fn gib_number(bytes: u64) -> String {
    let gib = bytes as f64 / (1u64 << 30) as f64;
    decimal((gib * 10.0).round() / 10.0, 1)
}

/// `5,3 GiB`.
pub fn gib(memory: &Memory) -> String {
    format!("{} GiB", gib_number(memory.bytes))
}

/// `1,2 GiB`, or `300,0 MiB` below a GiB, so a small file is not shown as `0,0 GiB`.
pub fn size(memory: &Memory) -> String {
    const GIB: u64 = 1 << 30;
    if memory.bytes >= GIB {
        gib(memory)
    } else {
        format!("{} MiB", decimal(memory.bytes as f64 / (1 << 20) as f64, 1))
    }
}

/// What a summary row says for a figure the node has not measured.
fn unmeasured() -> String {
    tr("not measured")
}

/// The model as a person reads it: without the `.gguf`.
fn model_name(announced: &str) -> &str {
    announced.strip_suffix(".gguf").unwrap_or(announced)
}

/// `0..18` is layers 0 to 17: `0–17`.
fn layers_text(start: u32, end: u32) -> String {
    format!("{start}–{}", end.saturating_sub(1).max(start))
}

/// Parses `start..end`, or `start..end (trunk)` as the node announces what it takes.
fn parse_range(text: &str) -> Option<(u32, u32)> {
    let (start, rest) = text.split_once("..")?;
    let end = rest.split_whitespace().next()?;
    Some((start.trim().parse().ok()?, end.parse().ok()?))
}

fn link_text(node: &NodeStatus, local: bool) -> String {
    if local {
        return tr("This PC");
    }
    match node.link.as_deref() {
        Some("direct") => tr("Direct"),
        Some("hole-punched") => tr("Direct (hole-punched)"),
        Some("relay-only") => tr("Via relay"),
        _ => NONE.into(),
    }
}

fn latency_text(node: &NodeStatus, local: bool) -> String {
    match node.rtt_ms {
        Some(rtt) if !local => format!("{rtt:.0} ms"),
        _ => NONE.into(),
    }
}

fn hardware_text(node: &NodeStatus, local: bool) -> String {
    let mut parts = Vec::new();
    if local {
        if !node.device.is_empty() && node.device != "unknown" {
            parts.push(node.device.clone());
        }
        if node.ram.total.bytes > 0 {
            parts.push(fill(
                &tr("RAM {} ({} free)"),
                &[&gib(&node.ram.total), &gib_number(node.ram.free.bytes)],
            ));
        }
    } else {
        if node.ram.offered.bytes > 0 {
            parts.push(fill(&tr("RAM offered {}"), &[&gib(&node.ram.offered)]));
        }
        if node.layer_micros > 0 {
            parts.push(fill(
                &tr("{} ms/layer"),
                &[&decimal(f64::from(node.layer_micros) / 1000.0, 1)],
            ));
        }
    }
    join_or(parts, NONE)
}

/// The parts joined with ` · `, or `empty` when there are none.
fn join_or(parts: Vec<String>, empty: &str) -> String {
    if parts.is_empty() {
        empty.into()
    } else {
        parts.join(" · ")
    }
}

/// The credits figure, or "not measured" while the API has none.
fn credits_text(status: &Status) -> String {
    count_text(status.credits.value)
}

/// A count of layer-tokens, or "not measured".
fn count_text(count: Option<u64>) -> String {
    count.map_or_else(unmeasured, |n| decimal(n as f64, 0))
}

/// What this node did for others, as `(name, value)` rows.
fn contribution_rows(c: &Contribution) -> Vec<(String, String)> {
    vec![
        (
            tr("Turns served to others"),
            c.turns_for_peers.map_or_else(unmeasured, |n| n.to_string()),
        ),
        (tr("Layers served"), c.layers.to_string()),
        (tr("Pieces stored"), c.pieces.to_string()),
    ]
}

fn disk_text(start: u32, end: u32) -> String {
    fill(&tr("disk {}"), &[&layers_text(start, end)])
}

fn loading_text(start: u32, end: u32) -> String {
    fill(&tr("loading {}"), &[&layers_text(start, end)])
}

/// What a node serves, as its layers say: `Qwen3-4B-Q4_K_M 0–17 · cargando 18–35`.
fn serving_text(node: &NodeStatus) -> String {
    let mut parts = Vec::new();
    for layers in &node.layers {
        let name = model_name(&layers.model);
        for tramo in layers.tramos.iter().filter(|t| t.trunk) {
            if let Some((start, end)) = parse_range(&tramo.tramo) {
                parts.push(format!("{name} {}", layers_text(start, end)));
            }
        }
        for (start, end) in layers.disk.iter().filter_map(|d| parse_range(d)) {
            parts.push(disk_text(start, end));
        }
        for (start, end) in layers.taking.iter().filter_map(|t| parse_range(t)) {
            parts.push(loading_text(start, end));
        }
    }
    join_or(parts, &tr("nothing"))
}

/// A connected node that serves no layers: what the API knows of it and "no layers".
fn idle_row(node: &IdlePeer) -> PeerRow {
    let known = NodeStatus {
        peer: node.peer.clone(),
        rtt_ms: node.rtt_ms,
        link: node.link.clone(),
        ..NodeStatus::default()
    };
    PeerRow {
        serving: tr("no layers"),
        ..peer_row(&known, false)
    }
}

fn peer_row(node: &NodeStatus, local: bool) -> PeerRow {
    PeerRow {
        peer: node.peer.clone(),
        short: short_peer(&node.peer),
        local,
        hardware: hardware_text(node, local),
        serving: serving_text(node),
        latency: latency_text(node, local),
        link: link_text(node, local),
    }
}

/// The Network screen: the local node first, then the peers that serve layers and, below
/// them, the connected ones that serve none (the count of the foot and the node button).
pub fn network_view(status: &Status) -> NetworkView {
    let peers: Vec<PeerRow> = std::iter::once(peer_row(&status.nodes.local, true))
        .chain(status.nodes.peers.iter().map(|node| peer_row(node, false)))
        .chain(status.nodes.idle.iter().map(idle_row))
        .collect();
    let model = status
        .model
        .chosen
        .as_deref()
        .map_or_else(|| tr("no model"), |id| fill(&tr("model {}"), &[&id]));
    let summary = format!(
        "{} · {model}",
        fill(
            &tr("{} connected, {} serve layers"),
            &[&status.nodes.connected_count(), &status.nodes.peers.len()],
        ),
    );
    let c = &status.contribution;
    let traffic = vec![
        (tr("Requests to this API"), c.requests_local.to_string()),
        (
            tr("Turns served to others"),
            c.turns_for_peers.map_or_else(unmeasured, |n| n.to_string()),
        ),
        (
            tr("Bytes shared"),
            c.bytes_shared.as_ref().map_or_else(unmeasured, gib),
        ),
        (tr("Layers served"), c.layers.to_string()),
        (tr("Pieces stored"), c.pieces.to_string()),
    ];
    NetworkView {
        peers,
        summary,
        traffic,
        credits: credits_text(status),
        credits_note: tr("given to others"),
    }
}

fn segments(share: &NodeShare, total: u32) -> Vec<Segment> {
    if total == 0 {
        return Vec::new();
    }
    let total = total as f32;
    let kinds = [
        (&share.serving, SegmentKind::Serving),
        (&share.disk, SegmentKind::Disk),
        (&share.loading, SegmentKind::Loading),
    ];
    kinds
        .into_iter()
        .flat_map(|(ranges, kind)| {
            ranges.iter().map(move |&(start, end)| Segment {
                start: start as f32 / total,
                len: end.saturating_sub(start) as f32 / total,
                kind,
            })
        })
        .collect()
}

fn share_text(share: &NodeShare) -> String {
    let parts: Vec<String> = share
        .serving
        .iter()
        .map(|&(s, e)| layers_text(s, e))
        .chain(share.disk.iter().map(|&(s, e)| disk_text(s, e)))
        .chain(share.loading.iter().map(|&(s, e)| loading_text(s, e)))
        .collect();
    join_or(parts, &tr("nothing"))
}

fn model_row(model: &NetworkModel, chosen: Option<&str>) -> ModelRow {
    let total = model.layers.unwrap_or_else(|| {
        model
            .nodes
            .iter()
            .flat_map(|n| n.serving.iter().chain(&n.disk).chain(&n.loading))
            .map(|&(_, end)| end)
            .max()
            .unwrap_or(0)
    });
    let (state, state_kind) = match model.state {
        NetworkState::Ready => (tr("Ready"), StateKind::Ready),
        NetworkState::Loading => (tr("Loading"), StateKind::Loading),
        NetworkState::Missing => (tr("Missing layers"), StateKind::Missing),
        NetworkState::Unknown => (tr("Unknown"), StateKind::Unknown),
    };
    ModelRow {
        name: model_name(&model.name).to_string(),
        id: model.id.clone().unwrap_or_default(),
        nodes: model.nodes.len(),
        covered: match model.layers {
            Some(layers) => fill(&tr("{}/{} layers"), &[&model.covered, &layers]),
            None => fill(&tr("{} layers"), &[&model.covered]),
        },
        fraction: match model.layers {
            Some(layers) if layers > 0 => (model.covered as f32 / layers as f32).min(1.0),
            _ => 0.0,
        },
        state,
        state_kind,
        speed: model.tokens_per_second.map_or(NONE.into(), |tps| {
            // A slow but measured speed must not read as zero.
            let digits = if tps < 1.0 { 3 } else { 1 };
            fill(&tr("≈ {} tok/s"), &[&decimal(tps, digits)])
        }),
        chosen: model.id.as_deref().is_some_and(|id| Some(id) == chosen),
        detail: model
            .nodes
            .iter()
            .map(|share| NodeLayers {
                peer: share.peer.clone(),
                short: short_peer(&share.peer),
                local: share.local,
                segments: segments(share, total),
                text: share_text(share),
            })
            .collect(),
    }
}

/// The Models in the network screen: what each model has and the votes.
pub fn models_view(status: &Status) -> ModelsView {
    let chosen = status.model.chosen.as_deref();
    ModelsView {
        models: status
            .network
            .iter()
            .map(|m| model_row(m, chosen))
            .collect(),
        votes: status
            .votes
            .iter()
            .map(|vote| VoteRow {
                short: short_peer(&vote.peer),
                local: vote.local,
                offer: gib(&vote.offer),
                model: if vote.model.is_empty() {
                    tr("none")
                } else {
                    model_name(&vote.model).to_string()
                },
                accepts: if vote.accepts.is_empty() {
                    tr("only its own")
                } else {
                    vote.accepts.join(", ")
                },
            })
            .collect(),
    }
}

/// A model of the catalogue, as the Models screen shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogueRow {
    pub id: String,
    pub name: String,
    pub size: String,
    pub memory: String,
    /// "Cabe en este PC" or "Necesita la red".
    pub place: String,
    /// "Completo en este equipo", "En disco, se importa al usarlo", "Listo como cliente",
    /// "Descargando 42 %", "Parcial 42 %: faltan 1,2 GiB" or "No descargado".
    pub state: String,
    pub state_kind: StateKind,
    pub chosen: bool,
    pub can_choose: bool,
    pub can_download: bool,
    pub can_delete: bool,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CatalogueView {
    pub rows: Vec<CatalogueRow>,
    /// Whether Auto is the choice (no model fixed by hand).
    pub auto: bool,
    /// What went wrong with the last download, or empty.
    pub notice: String,
}

/// The state of a model as the library reports it (`ui_status`): the one text and kind the
/// Models screen and the chat selector share.
fn model_state(model: &LibraryModel) -> (String, StateKind) {
    match (model.downloading, model.status.as_str()) {
        (true, _) => (
            fill(&tr("Downloading {} %"), &[&decimal(model.percent, 0)]),
            StateKind::Loading,
        ),
        (_, "listo") => (tr("Complete on this PC"), StateKind::Ready),
        (_, "en disco") => (tr("On disk, imported when used"), StateKind::Ready),
        (_, "cliente") if model.nodes > 0 => (
            tr_n(
                "Client ready: served by {} node",
                "Client ready: served by {} nodes",
                model.nodes as u64,
            ),
            StateKind::Ready,
        ),
        (_, "cliente") => (
            tr("Client ready: the network serves the layers"),
            StateKind::Ready,
        ),
        // Without a list of what is missing (an API that cannot tell) there is nothing
        // to say beyond "not downloaded".
        (_, "parcial") if !model.lacking.is_empty() => (
            fill(
                &tr("Partial {} %: {} missing"),
                &[&decimal(model.have_percent, 0), &size(&model.lacking_bytes)],
            ),
            StateKind::Missing,
        ),
        _ => (tr("Not downloaded"), StateKind::Missing),
    }
}

fn catalogue_row(model: &LibraryModel, download_running: bool) -> CatalogueRow {
    let (state, state_kind) = model_state(model);
    let note = match (model.role.as_str(), model.needs_network) {
        ("draft", _) => tr("draft only: it does not change the network's model"),
        ("library", false) => tr("outside the Auto ladder: pick it by hand"),
        _ => String::new(),
    };
    CatalogueRow {
        id: model.id.clone(),
        name: model.label.clone(),
        size: gib(&model.total),
        memory: gib(&model.memory),
        place: if model.needs_network {
            tr("Needs the network")
        } else {
            tr("Fits on this PC")
        },
        state,
        state_kind,
        chosen: model.selected,
        can_choose: model.selectable && !model.selected,
        // A GGUF on disk is usable, but its tokenizer or small draft are fetched only when
        // the person agrees to it (`client::load`), so what is missing stays downloadable.
        can_download: !download_running
            && (model.status != "listo"
                && (model.status != "en disco" || !model.lacking.is_empty())),
        can_delete: model.deletable && !model.selected && !download_running,
        note,
    }
}

/// The catalogue of the Models screen: a row per model, with what can be done to it.
pub fn catalogue_view(library: &Library) -> CatalogueView {
    let running = library.download.running;
    CatalogueView {
        rows: (library.models.iter())
            .map(|model| catalogue_row(model, running))
            .collect(),
        auto: library.selected.is_empty(),
        notice: if library.download.error.is_some() {
            tr("The last download failed.")
        } else {
            String::new()
        },
    }
}

/// The Downloads screen as `(name, value)`: the totals are the sum of the model rows, so the
/// figures add up; the download queue (files of the client, each counted once) has its own row.
/// With the catalogue, the models outside the ladder that have something on disk (or are
/// downloading) get a row too.
pub fn downloads_view(status: &Status, library: Option<&Library>) -> Vec<(String, String)> {
    let readable = || status.models.iter().filter(|model| model.error.is_none());
    let on_disk: u64 = readable().map(|model| model.pieces.bytes.bytes).sum();
    let pending: u64 = readable().map(|model| pending_bytes(&model.pieces)).sum();
    let mut rows = vec![
        (tr("Total on disk"), gib(&Memory { bytes: on_disk })),
        (tr("Left to download"), gib(&Memory { bytes: pending })),
    ];
    for model in &status.models {
        let value = match &model.error {
            Some(_) => tr("could not be read"),
            None => fill(
                &tr("{}/{} pieces · {} on disk · {} pending ({} %)"),
                &[
                    &model.pieces.count,
                    &model.pieces.total,
                    &gib(&model.pieces.bytes),
                    &gib(&Memory {
                        bytes: pending_bytes(&model.pieces),
                    }),
                    &decimal(model.pieces.percent, 0),
                ],
            ),
        };
        rows.push((model.id.clone(), value));
    }
    let outside = (library.into_iter().flat_map(|library| &library.models))
        .filter(|model| model.role != "ladder")
        .filter(|model| model.downloaded.bytes > 0 || model.downloading);
    for model in outside {
        rows.push((
            model.label.clone(),
            fill(
                &tr("{} of {} ({} %)"),
                &[
                    &gib(&model.downloaded),
                    &gib(&model.total),
                    &decimal(model.percent, 0),
                ],
            ),
        ));
    }
    let queue = &status.downloads;
    rows.push((
        tr("Download queue"),
        fill(
            &tr("{}/{} files · {} on disk · {} pending"),
            &[
                &queue.done.count,
                &queue.done.total,
                &gib(&queue.done.bytes),
                &gib(&queue.queued.bytes),
            ],
        ),
    ));
    rows
}

/// How a row of the Downloads screen is drawn: moving, waiting, finished or stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferKind {
    Active,
    Queued,
    Done,
    Stopped,
}

/// One transfer, in the words of the screen.
#[derive(Debug, Clone, PartialEq)]
pub struct TransferRow {
    /// `tokenizer.json · Qwen3 4B`.
    pub title: String,
    /// What it is for: as a client, layers this node serves, the draft, GPU libraries.
    pub purpose: String,
    /// Where it comes from.
    pub origin: String,
    /// `312 MiB of 1.0 GiB · 4 MiB/s · 3 min left`.
    pub progress: String,
    /// 0 to 1.
    pub fraction: f32,
    /// `Downloading`, `Queued`, `Verifying`, `Done` or `Stopped`.
    pub state: String,
    pub kind: TransferKind,
    /// Why it stopped; empty unless it did.
    pub reason: String,
    /// How to go on; empty unless it stopped.
    pub hint: String,
    /// The nodes that gave pieces and the pieces Hugging Face gave instead.
    pub peers: String,
    /// The id to order again to resume it, or empty.
    pub resume: String,
}

/// The Downloads screen.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TransfersView {
    pub rows: Vec<TransferRow>,
    /// What the last download ended as; empty if there is nothing to say.
    pub banner: String,
    /// The banner tells of a stop.
    pub banner_warn: bool,
    /// Something is queued, downloading or verifying.
    pub active: bool,
    /// What this node sent, per node: `(node, size)`.
    pub sent: Vec<(String, String)>,
    /// `Sent to other nodes since the node started: 4.0 KiB`.
    pub sent_total: String,
}

/// `312 MiB`, `1.4 GiB`: a size for a person.
fn size_text(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    let value = bytes as f64;
    if value >= KIB * KIB * KIB {
        format!("{} GiB", decimal(value / (KIB * KIB * KIB), 1))
    } else if value >= KIB * KIB {
        format!("{} MiB", decimal((value / (KIB * KIB)).round(), 0))
    } else if value >= KIB {
        format!("{} KiB", decimal((value / KIB).round(), 0))
    } else {
        format!("{bytes} B")
    }
}

/// `…abcd1234`: how a node is named on the screen.
fn node_name(peer: &str) -> String {
    if peer.chars().count() > 8 {
        short_peer(peer)
    } else {
        format!("…{peer}")
    }
}

fn purpose_text(row: &downloads::Row) -> String {
    match row.purpose.as_str() {
        "client" => tr("Use as a client"),
        "serving" if row.detail.is_empty() => tr("Layers this node serves"),
        "serving" => fill(&tr("Layers this node serves ({})"), &[&row.detail]),
        "draft" => tr("Draft model"),
        "libraries" => tr("GPU libraries"),
        "adopted" => tr("Already on this PC"),
        other => other.to_string(),
    }
}

fn origin_text(row: &downloads::Row) -> String {
    match row.origin.as_str() {
        "hugging_face" => tr("Hugging Face"),
        "mirror" => fill(&tr("Mirror ({})"), &[&row.host]),
        "peers" => tr("Other nodes of the network"),
        "local_copy" => tr("Local copy on this PC: it does not use the internet"),
        other => other.to_string(),
    }
}

fn state_text(row: &downloads::Row) -> String {
    match row.state.as_str() {
        "queued" => tr("Queued"),
        "downloading" if row.kind == "import" => tr("Importing"),
        "downloading" if row.attempt > 1 => fill(&tr("Downloading (attempt {})"), &[&row.attempt]),
        "downloading" => tr("Downloading"),
        "verifying" => tr("Verifying"),
        "done" => tr("Done"),
        "stopped" => tr("Stopped"),
        other => other.to_string(),
    }
}

/// Why something stopped, in a sentence; a reason this app does not know is the generic one.
/// `by` is the process that ran it: its log is the one with the details.
fn reason_text(reason: &str, http_status: Option<u16>, attempts: u32, by: &str) -> String {
    match (reason, http_status) {
        ("no_network", _) => tr("No connection: the server could not be reached."),
        ("server", Some(code)) => fill(&tr("The server answered {}."), &[&code]),
        ("retries_exhausted", _) => fill(&tr("It gave up after {} attempts."), &[&attempts.max(1)]),
        ("no_space", _) => tr("Not enough disk space."),
        ("cancelled", _) => tr("Cancelled: the node or the app was stopped."),
        ("checksum", _) => tr("The file did not pass its check and was discarded."),
        ("not_allowed", _) => tr("This node is set not to download."),
        ("restarted", _) => tr("Interrupted: IAMule was closed while it ran."),
        ("node_stopped", _) => tr("The node is not running."),
        _ if by == "api" => tr("It failed; the API's log has the details."),
        _ => tr("It failed; the node's log has the details."),
    }
}

fn stop_text(row: &downloads::Row) -> String {
    let reason = row.reason.as_deref().unwrap_or("other");
    if row.kind == "import" && reason == "restarted" {
        return tr("Interrupted: IAMule was closed while it imported.");
    }
    let mut text = reason_text(reason, row.http_status, row.attempt, &row.by);
    if !row.error.is_empty() {
        text = format!("{text} ({})", row.error);
    }
    // Only a network or server stop was retried until it gave up.
    if row.attempt > 1 && matches!(reason, "no_network" | "server") {
        text = format!(
            "{text} {}",
            fill(&tr("It gave up after {} attempts."), &[&row.attempt])
        );
    }
    text
}

/// How to go on after a stop.
fn hint_text(row: &downloads::Row) -> String {
    if row.resume.is_some() {
        return match row.reason.as_deref() {
            Some("no_space") => tr("Free some space, then press Resume."),
            _ => tr("Press Resume: it goes on from where it stopped."),
        };
    }
    if row.reason.as_deref() == Some("not_allowed") {
        String::new()
    } else if row.by == "node" {
        tr("The node tries again when it starts.")
    } else {
        tr("It tries again the next time IAMule needs it.")
    }
}

fn peers_text(row: &downloads::Row) -> String {
    let mut parts: Vec<String> = row
        .peers
        .iter()
        .map(|peer| {
            if peer.failed {
                fill(&tr("{} did not answer"), &[&node_name(&peer.peer)])
            } else {
                fill(
                    &tr("{} {}/s"),
                    &[&node_name(&peer.peer), &size_text(peer.bytes_per_s)],
                )
            }
        })
        .collect();
    if row.peer_fallbacks > 0 {
        parts.push(fill(
            &tr("{} pieces came from Hugging Face instead"),
            &[&row.peer_fallbacks],
        ));
    }
    parts.join(" · ")
}

fn transfer_title(row: &downloads::Row, library: Option<&Library>) -> String {
    let name = match row
        .name
        .strip_suffix(" pieces")
        .and_then(|n| n.parse::<u64>().ok())
    {
        Some(n) => tr_n("{} piece", "{} pieces", n),
        None => row.name.clone(),
    };
    let model = (library.into_iter().flat_map(|l| &l.models))
        .find(|m| m.id == row.model)
        .map_or(row.model.as_str(), |m| m.label.as_str());
    if model.is_empty() {
        name
    } else {
        format!("{name} · {model}")
    }
}

fn progress_text(row: &downloads::Row) -> String {
    let sizes = [
        &size_text(row.done) as &dyn std::fmt::Display,
        &size_text(row.total),
    ];
    match (row.bytes_per_s, row.eta_s) {
        (speed, Some(eta)) if speed > 0 => fill(
            &tr("{} of {} · {}/s · {} left"),
            &[
                sizes[0],
                sizes[1],
                &size_text(speed),
                &iamule_control::human_age(std::time::Duration::from_secs(eta)),
            ],
        ),
        _ => fill(&tr("{} of {}"), &sizes),
    }
}

fn transfer_row(row: &downloads::Row, library: Option<&Library>) -> TransferRow {
    let kind = match row.state.as_str() {
        "queued" => TransferKind::Queued,
        "done" => TransferKind::Done,
        "stopped" => TransferKind::Stopped,
        _ => TransferKind::Active,
    };
    let fraction = match (row.total, kind) {
        (0, TransferKind::Done) => 1.0,
        (0, _) => 0.0,
        (total, _) => (row.done as f64 / total as f64).clamp(0.0, 1.0) as f32,
    };
    let stopped = kind == TransferKind::Stopped;
    TransferRow {
        title: transfer_title(row, library),
        purpose: purpose_text(row),
        origin: origin_text(row),
        progress: progress_text(row),
        fraction,
        state: state_text(row),
        kind,
        reason: if stopped {
            stop_text(row)
        } else {
            String::new()
        },
        hint: if stopped {
            hint_text(row)
        } else {
            String::new()
        },
        peers: peers_text(row),
        resume: row.resume.clone().filter(|_| stopped).unwrap_or_default(),
    }
}

/// How the last download ended, as one line; empty if there is nothing to say.
fn banner_text(last: &downloads::Last) -> String {
    match last.state.as_str() {
        "ready" if last.whole => tr("The whole model is on this PC."),
        "ready" => fill(
            &tr("Ready to use as a client ({}). The network serves the layers."),
            &[&size_text(last.bytes.unwrap_or(0))],
        ),
        "failed" => fill(
            &tr("The last download stopped: {}"),
            &[&reason_text(
                last.reason.as_deref().unwrap_or("other"),
                None,
                0,
                "api",
            )],
        ),
        _ => String::new(),
    }
}

/// The Downloads screen: one row per transfer, what the last download ended as, and what
/// this node sent to others. `library` gives the models their names.
pub fn transfers_view(downloads: &Downloads, library: Option<&Library>) -> TransfersView {
    TransfersView {
        rows: downloads
            .rows
            .iter()
            .map(|row| transfer_row(row, library))
            .collect(),
        banner: banner_text(&downloads.last),
        banner_warn: downloads.last.state == "failed",
        active: downloads.active,
        sent: downloads
            .uploads
            .peers
            .iter()
            .map(|peer| (node_name(&peer.peer), size_text(peer.bytes)))
            .collect(),
        sent_total: format!(
            "{}: {}",
            tr("Sent to other nodes since the node started"),
            size_text(downloads.uploads.total)
        ),
    }
}

fn pending_bytes(progress: &Progress) -> u64 {
    progress
        .total_bytes
        .bytes
        .saturating_sub(progress.bytes.bytes)
}

/// The most peers the Credits screen lists, the busiest first (as the node sends them).
const PEERS_SHOWN: usize = 12;

/// The Credits screen, as `(name, value)`.
pub fn credits_view(status: &Status) -> Vec<(String, String)> {
    let credits = &status.credits;
    let mut rows = vec![
        (tr("Credits given"), credits_text(status)),
        (
            tr("Credits confirmed by receipts"),
            count_text(credits.confirmed),
        ),
        (tr("Credits received"), count_text(credits.received)),
        (tr("Formula"), credits.formula.clone()),
        (
            tr("Priority"),
            tr(
                "Who has done more work for this node goes first here: ×2 from 100,000 layer-tokens, ×3 from 1,000,000, ×4 from 10,000,000. One call in four still goes in turn, and the extra weight never takes from another PC what it holds within half of the cache memory. Credits count only at the node that signed them.",
            ),
        ),
    ];
    let pieces = credits.pieces.as_ref();
    let size = |bytes: Option<u64>| bytes.map_or_else(unmeasured, size_text);
    rows.extend([
        (tr("Model pieces given"), size(pieces.map(|p| p.given))),
        (
            tr("Model pieces given, confirmed by receipts"),
            size(pieces.map(|p| p.confirmed)),
        ),
        (
            tr("Model pieces received"),
            size(pieces.map(|p| p.received)),
        ),
        (
            tr("Clients of this PC"),
            tr("Credits received include what the clients on this PC asked for through this node."),
        ),
    ]);
    rows.extend(contribution_rows(&status.contribution));
    rows.extend(credits.peers.iter().take(PEERS_SHOWN).map(|p| {
        let figures = [p.given, p.received, p.confirmed].map(|n| decimal(n as f64, 0));
        (
            short_peer(&p.peer),
            fill(
                &tr("given {} · received {} · confirmed {} · priority here ×{} · there ×{}"),
                &[
                    &figures[0],
                    &figures[1],
                    &figures[2],
                    &p.priority_here,
                    &p.priority_there,
                ],
            ),
        )
    }));
    rows
}

/// What an agent is doing now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusyKind {
    Idle,
    /// A request came in and no text has been written yet.
    Queued,
    /// Writing an answer.
    Working,
}

/// A row of the agents list. `key` is what a click selects: the agent's id, or
/// `?<kind>` for the requests that came without a key.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentRowView {
    pub key: String,
    pub name: String,
    /// "Con acceso", "Sin acceso" or "Sin clave".
    pub state: String,
    /// "Auto" or the fixed model; empty for those without a key.
    pub model: String,
    pub usage: String,
    /// "Trabajando 3 min", "En cola" or empty.
    pub busy: String,
    pub busy_kind: BusyKind,
    pub known: bool,
    pub revoked: bool,
}

/// A row of the activity table.
#[derive(Debug, Clone, PartialEq)]
pub struct ActivityRowView {
    pub when: String,
    pub model: String,
    pub tokens: String,
    pub speed: String,
    pub nodes: String,
    pub note: String,
}

/// How a kind of client reads in the window.
pub fn kind_name(kind: &str) -> String {
    match kind {
        "opencode" => "OpenCode".into(),
        "vscode" => "VS Code".into(),
        "iamule" => "IAMule".into(),
        _ => tr("Other client"),
    }
}

/// `2 min ago`; a moment in the future (clocks differ) is `0 s ago`.
fn ago(at: u64, now: u64) -> String {
    let age = iamule_control::human_age(std::time::Duration::from_secs(now.saturating_sub(at)));
    fill(&tr("{} ago"), &[&age])
}

/// What an agent with `busy` requests in flight is doing, and how to say it.
fn busy_text(busy: Option<Busy>, now: u64) -> (String, BusyKind) {
    match busy {
        None => (String::new(), BusyKind::Idle),
        Some(busy) if busy.answering => {
            let minutes = now.saturating_sub(busy.since) / 60;
            let text = match minutes {
                0 => tr("Working <1 min"),
                n => fill(&tr("Working {} min"), &[&n]),
            };
            (text, BusyKind::Working)
        }
        Some(_) => (tr("Queued"), BusyKind::Queued),
    }
}

fn usage_text(requests: u64, last: Option<u64>, now: u64) -> String {
    if requests == 0 {
        return tr("Not used");
    }
    let count = tr_n("{} request", "{} requests", requests);
    match last {
        Some(last) => format!("{count} · {}", ago(last, now)),
        None => count,
    }
}

/// The agents list: those with access, then the requests without a key, then those
/// whose access was removed.
pub fn agents_view(reply: &AgentsReply, now: u64) -> Vec<AgentRowView> {
    let known = |agent: &Agent| {
        let (busy, busy_kind) = busy_text(agent.busy, now);
        AgentRowView {
            key: agent.id.clone(),
            name: agent.name.clone(),
            state: if agent.revoked {
                tr("No access")
            } else {
                tr("Has access")
            },
            model: agent.model.clone().unwrap_or_else(|| "Auto".into()),
            usage: usage_text(agent.requests, agent.last, now),
            busy,
            busy_kind,
            known: true,
            revoked: agent.revoked,
        }
    };
    let unknown = reply.unknown.iter().map(|unknown| {
        let (busy, busy_kind) = busy_text(unknown.busy, now);
        AgentRowView {
            key: format!("?{}", unknown.kind),
            name: fill(&tr("Unknown ({})"), &[&kind_name(&unknown.kind)]),
            state: tr("No key"),
            model: String::new(),
            usage: usage_text(unknown.requests, Some(unknown.last), now),
            busy,
            busy_kind,
            known: false,
            revoked: false,
        }
    });
    let (revoked, live): (Vec<_>, Vec<_>) = reply.agents.iter().partition(|a| a.revoked);
    live.into_iter()
        .map(known)
        .chain(unknown)
        .chain(revoked.into_iter().map(known))
        .collect()
}

/// The activity of the `selected` row (an agent id or `?<kind>`), newest first as the API gives it.
pub fn activity_view(entries: &[Entry], selected: &str, now: u64) -> Vec<ActivityRowView> {
    let is_selected = |entry: &Entry| match selected.strip_prefix('?') {
        Some(kind) => entry.agent.is_none() && entry.kind == kind,
        None => entry.agent.as_deref() == Some(selected),
    };
    entries
        .iter()
        .filter(|entry| is_selected(entry))
        .map(|entry| ActivityRowView {
            when: ago(entry.at, now),
            model: entry.model.clone(),
            tokens: format!("{} + {}", entry.prompt_tokens, entry.completion_tokens),
            speed: fill(&tr("{} tok/s"), &[&decimal(entry.tokens_per_sec, 1)]),
            nodes: entry.nodes.to_string(),
            note: route_note(entry),
        })
        .collect()
}

/// What the activity says of how the model of `entry` was chosen.
fn route_note(entry: &Entry) -> String {
    if let Some(asked) = &entry.unavailable {
        return fill(
            &tr("asked for {}, not available: served by {}"),
            &[asked, &entry.model],
        );
    }
    let Some(route) = &entry.route else {
        return String::new();
    };
    let auto = match route.weight.as_str() {
        "light" => tr("Auto (light request)"),
        "heavy" => tr("Auto (heavy request)"),
        _ => "Auto".into(),
    };
    match &route.skipped {
        Some(skipped) => fill(
            &tr("{}: {} saturated, served by {}"),
            &[&auto, skipped, &entry.model],
        ),
        None => auto,
    }
}

/// What an agent's model selector offers: Auto, the network's models, and the
/// agent's fixed one if the network does not have it now.
pub fn model_options(status: Option<&Status>, fixed: Option<&str>) -> Vec<String> {
    let mut options = vec!["Auto".to_string()];
    let network = status.into_iter().flat_map(|status| &status.network);
    for id in network
        .filter_map(|model| model.id.clone())
        .chain(fixed.map(str::to_string))
    {
        if !options.contains(&id) {
            options.push(id);
        }
    }
    options
}

/// One choice in the chat model selector, with the real state in the label.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatModelOption {
    pub id: String,
    pub label: String,
}

fn auto_label(status: &Status) -> String {
    match status.model.chosen.as_deref() {
        Some(id) if !id.is_empty() => fill(&tr("Auto (picks: {})"), &[&id]),
        _ => tr("Auto"),
    }
}

/// The chat selector's label: the library's own state, plus what choosing it would cost.
fn chat_model_label(model: &LibraryModel) -> String {
    let (state, kind) = model_state(model);
    let state = match (kind, model.status.as_str()) {
        _ if model.downloading => state,
        (StateKind::Missing, _) if model.needs_network && model.nodes == 0 => {
            tr("Does not fit and the network does not serve it")
        }
        (StateKind::Missing, "parcial") if !model.lacking.is_empty() => state,
        (StateKind::Missing, _) => fill(
            &tr("Not downloaded: {} to download"),
            &[&size(&model.total)],
        ),
        _ => state,
    };
    match network_note(model) {
        Some(note) => format!("{} · {state} · {note}", model_name(&model.label)),
        None => format!("{} · {state}", model_name(&model.label)),
    }
}

/// Whether the nodes' offered memory covers the model, as the node counted it (the ladder's
/// rule); what that means for a question that has to wait. `None` where the node says nothing.
fn network_note(model: &LibraryModel) -> Option<String> {
    let fit = model.network_fit.as_ref()?;
    let offered = gib_number(fit.offered.bytes);
    let needed = gib(&fit.needed);
    Some(if fit.offered.bytes >= fit.needed.bytes {
        fill(
            &tr("The network can serve it (offers {} of {})"),
            &[&offered, &needed],
        )
    } else if model.needs_network {
        fill(
            &tr("The network falls short (offers {} of {}): it waits for more nodes"),
            &[&offered, &needed],
        )
    } else {
        fill(
            &tr("The network falls short (offers {} of {}): it runs only here"),
            &[&offered, &needed],
        )
    })
}

/// Chat model options with real state: Auto first, then catalogue models.
pub fn chat_model_options(
    library: Option<&Library>,
    status: Option<&Status>,
    fixed: Option<&str>,
) -> Vec<ChatModelOption> {
    let mut options = Vec::new();
    let auto = status.map(auto_label).unwrap_or_else(|| tr("Auto"));
    options.push(ChatModelOption {
        id: "auto".into(),
        label: auto,
    });
    if let Some(library) = library {
        for model in &library.models {
            options.push(ChatModelOption {
                id: model.id.clone(),
                label: chat_model_label(model),
            });
        }
    } else if let Some(status) = status {
        for id in status.network.iter().filter_map(|model| model.id.clone()) {
            if options.iter().all(|option| option.id != id) {
                options.push(ChatModelOption {
                    id: id.clone(),
                    label: id,
                });
            }
        }
    }
    if let Some(fixed) = fixed
        && options.iter().all(|option| option.id != fixed)
    {
        options.push(ChatModelOption {
            id: fixed.into(),
            label: fixed.into(),
        });
    }
    options
}

/// The rows of the chat selector that match what the person typed: the positions in
/// `options`, in order. The match ignores case and surrounding spaces; no text is all.
pub fn filter_chat_models(options: &[ChatModelOption], query: &str) -> Vec<usize> {
    let query = query.trim().to_lowercase();
    (options.iter().enumerate())
        .filter(|(_, option)| option.label.to_lowercase().contains(&query))
        .map(|(index, _)| index)
        .collect()
}

fn library_model<'a>(library: Option<&'a Library>, id: &str) -> Option<&'a LibraryModel> {
    library?.models.iter().find(|model| model.id == id)
}

/// Whether a model cannot be had at all: it does not fit here and no node serves it.
fn model_unavailable(model: &LibraryModel) -> bool {
    !model.downloading
        && matches!(model.status.as_str(), "parcial" | "no disponible")
        && model.needs_network
        && model.nodes == 0
}

/// Whether a chat can ask `id` now. Auto, an unknown model or an unknown library do not
/// wait: the node decides. A model on disk or without nodes is asked as soon as the node
/// has taken the choice (`selected`): its import or its layers are then the node's to
/// settle, and the question waits for them like any other (the chat retries while loading).
/// A model that cannot be had does not wait either: the label already says so.
pub fn chat_model_ready(library: Option<&Library>, id: &str) -> bool {
    let Some(model) = library_model(library, id) else {
        return true;
    };
    if model_unavailable(model) {
        return true;
    }
    !model.downloading
        && match model.status.as_str() {
            "listo" => true,
            "en disco" => model.selected,
            "cliente" => model.nodes > 0 || model.selected,
            _ => false,
        }
}

/// Whether the chat still has orders to give for `id`: it is not ready to be asked, or it
/// cannot be had and the person is to be told.
pub fn chat_needs_orders(library: Option<&Library>, id: &str) -> bool {
    !chat_model_ready(library, id) || chat_model_step(library, id) == ChatModelStep::Unavailable
}

/// Whether the poll gives the chat's orders for `id` again: only for the chat on screen with a
/// question waiting (else they are given when a question is sent, and a chat that is not
/// looked at never overrules the model the node serves now), or to warn of a model that cannot
/// be had.
pub fn chat_orders_due(library: Option<&Library>, id: &str, question_waits: bool) -> bool {
    chat_needs_orders(library, id)
        && (question_waits || chat_model_step(library, id) == ChatModelStep::Unavailable)
}

/// What choosing a model in the chat sets going.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatModelStep {
    /// Nothing to order: ready, unknown, or already downloading.
    Nothing,
    /// Download what is missing; the node is told to choose it once it is here.
    Download,
    /// Tell the node to choose it (it imports it, or asks the network for its layers).
    Choose,
    /// It does not fit here and no node serves it: warn instead of waiting.
    Unavailable,
}

pub fn chat_model_step(library: Option<&Library>, id: &str) -> ChatModelStep {
    let Some(model) = library_model(library, id) else {
        return ChatModelStep::Nothing;
    };
    if model_unavailable(model) {
        return ChatModelStep::Unavailable;
    }
    if model.downloading {
        return ChatModelStep::Nothing;
    }
    match model.status.as_str() {
        "parcial" | "no disponible" => ChatModelStep::Download,
        _ if model.selected => ChatModelStep::Nothing,
        _ => ChatModelStep::Choose,
    }
}

/// What is happening to a model the chat waits for, from the real state.
pub fn prepare_progress(library: Option<&Library>, id: &str) -> String {
    let Some(model) = library_model(library, id) else {
        return String::new();
    };
    match model.status.as_str() {
        _ if model.downloading => fill(&tr("Downloading {} %"), &[&decimal(model.percent, 0)]),
        "en disco" => tr("Importing the model…"),
        "cliente" => tr("Spreading the layers…"),
        _ => String::new(),
    }
}

/// A row of the chats list. `id` is the chat's id in decimal, what a click selects.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRowView {
    pub id: String,
    pub title: String,
    pub when: String,
}

pub fn chats_view(chats: &[Summary], now: u64) -> Vec<ChatRowView> {
    chats
        .iter()
        .map(|chat| ChatRowView {
            id: chat.id.to_string(),
            title: chat.title.clone(),
            when: ago(chat.updated, now),
        })
        .collect()
}

/// The "Peers" figure: the nodes connected, and how many of them serve layers when
/// not all do.
fn peers_summary(nodes: &Nodes) -> String {
    let (connected, serving) = (nodes.connected_count(), nodes.peers.len());
    if connected > serving {
        fill(&tr("{} ({} serving layers)"), &[&connected, &serving])
    } else {
        connected.to_string()
    }
}

/// "Peers", "Credits", "GPU" and "Network" (its version, and a newer one seen
/// about) of the node, as `(name, value)`; "—" for what is not known.
pub fn node_summary(status: Option<&Status>) -> Vec<(String, String)> {
    let unknown = || UNKNOWN.to_string();
    let peers = status.map_or_else(unknown, |s| peers_summary(&s.nodes));
    let credits = status
        .and_then(|s| s.credits.value)
        .map_or_else(unknown, |v| decimal(v as f64, 0));
    let gpu = status
        .map(|s| s.nodes.local.device.as_str())
        .filter(|device| !device.is_empty() && *device != "unknown")
        .map_or_else(unknown, str::to_string);
    let network = status
        .map(|s| &s.versions)
        .filter(|v| !v.network.is_empty())
        .map_or_else(unknown, |v| match &v.newer_network {
            Some(newer) => fill(&tr("{} (update: {})"), &[&v.network, newer]),
            None => v.network.clone(),
        });
    vec![
        (tr("Peers"), peers),
        (tr("Credits"), credits),
        ("GPU".into(), gpu),
        (tr("Network"), network),
    ]
}

/// "Modelo: Auto", "Modelo: Auto · qwen3-4b" or "Modelo: qwen3-4b"; a fixed model that
/// another one answered for says so.
pub fn model_label(fixed: Option<&str>, answering: &str) -> String {
    match (fixed, answering) {
        (None, "") => tr("Model: Auto"),
        (None, answered) => fill(&tr("Model: Auto · {}"), &[&answered]),
        (Some(fixed), "") => fill(&tr("Model: {}"), &[&fixed]),
        (Some(fixed), answered) if fixed == answered => fill(&tr("Model: {}"), &[&fixed]),
        (Some(fixed), answered) => fill(&tr("Model: {} · served by {}"), &[&fixed, &answered]),
    }
}

/// The sources of a web search as a Markdown list of links, for the foldable row of the
/// chat. `[` and `]` of a title would break its link.
pub fn sources_markdown(search: &Search) -> String {
    if search.sources.is_empty() {
        return tr("No results.");
    }
    let links: Vec<String> = (search.sources.iter())
        .map(|s| format!("- [{}]({})", s.title.replace(['[', ']'], ""), s.url))
        .collect();
    links.join("\n")
}

/// The whole chat as text, to copy: who wrote each message, then what it says (the
/// model's with its Markdown as it wrote it). A web search is "Buscado: " and its sources.
pub fn transcript(messages: &[Message]) -> String {
    fn who(message: &Message) -> String {
        match (message.role.as_str(), message.model.as_str()) {
            ("user", _) => tr("You"),
            (_, "") => "IAMule".into(),
            (_, model) => model.into(),
        }
    }
    let turns: Vec<String> = (messages.iter())
        .map(|message| match &message.search {
            Some(search) => {
                let sources = (search.sources.iter())
                    .map(|s| format!("\n- {}: {}", s.title, s.url))
                    .collect::<String>();
                fill(
                    &tr("Searched: {}"),
                    &[&format!("{}{sources}", search.query)],
                )
            }
            None => format!("{}:\n{}", who(message), message.content),
        })
        .collect();
    turns.join("\n\n")
}

/// "Contexto: 1234 tokens (800 ya en los nodos)"; empty before the first answer.
pub fn context_text(usage: Option<&Usage>) -> String {
    usage.map_or_else(String::new, |u| {
        fill(
            &tr("Context: {} tokens ({} already on the nodes)"),
            &[&(u.prompt_tokens + u.completion_tokens), &u.cached_tokens],
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::Route;
    use crate::i18n::{decimal_in, tr_in};
    use crate::status::{ModelPieces, NodeShare, Progress, Vote};

    const FIXTURE: &str = include_str!("../tests/fixtures/status.json");

    fn library_fixture() -> Library {
        serde_json::from_str(include_str!("../tests/fixtures/library.json"))
            .expect("the fixture is what the API serializes")
    }

    fn downloads_fixture() -> Downloads {
        serde_json::from_str(include_str!("../tests/fixtures/downloads.json"))
            .expect("the fixture is what the API serializes")
    }

    #[test]
    fn the_credits_screen_shows_piece_receipts() {
        let mut status = fixture();
        status.credits.pieces = Some(crate::status::PieceCredits {
            given: 2048,
            confirmed: 1024,
            received: 512,
        });
        let rows = credits_view(&status);
        let value = |name: &str| {
            let row = rows.iter().find(|(n, _)| *n == tr(name));
            row.unwrap_or_else(|| panic!("no row {name}")).1.clone()
        };
        assert_eq!(value("Model pieces given"), "2 KiB");
        assert_eq!(value("Model pieces given, confirmed by receipts"), "1 KiB");
        assert_eq!(value("Model pieces received"), "512 B");
        assert_eq!(
            value("Clients of this PC"),
            tr("Credits received include what the clients on this PC asked for through this node.")
        );
    }

    #[test]
    fn the_credits_screen_explains_the_priority() {
        let mut status = fixture();
        status.credits.peers = vec![crate::status::CreditPeer {
            peer: "12D3KooWa".into(),
            given: 1,
            confirmed: 0,
            received: 2,
            priority_here: 3,
            priority_there: 1,
        }];
        let rows = credits_view(&status);
        let rule = &rows.iter().find(|(name, _)| *name == tr("Priority"));
        let rule = &rule.expect("a row explains the priority").1;
        // The whole rule, which ends saying where the credits count.
        let text = tr(
            "Who has done more work for this node goes first here: ×2 from 100,000 layer-tokens, ×3 from 1,000,000, ×4 from 10,000,000. One call in four still goes in turn, and the extra weight never takes from another PC what it holds within half of the cache memory. Credits count only at the node that signed them.",
        );
        assert_eq!(*rule, text);
        let peer = &rows.last().unwrap().1;
        let line = tr("given {} · received {} · confirmed {} · priority here ×{} · there ×{}");
        assert_eq!(*peer, fill(&line, &[&"1", &"2", &"0", &3, &1]));
    }

    #[test]
    fn a_running_download_says_what_why_from_where_and_how_long() {
        let library = library_fixture();
        let view = transfers_view(&downloads_fixture(), Some(&library));
        let row = &view.rows[0];
        let label = &library
            .models
            .iter()
            .find(|m| m.id == "qwen3-4b")
            .unwrap()
            .label;
        assert_eq!(row.title, format!("tokenizer.json · {label}"));
        assert_eq!(row.purpose, tr("Use as a client"));
        assert_eq!(row.origin, tr("Hugging Face"));
        assert_eq!(row.kind, TransferKind::Active);
        assert!((row.fraction - 0.305).abs() < 0.001, "{}", row.fraction);
        assert_eq!(
            row.progress,
            fill(
                &tr("{} of {} · {}/s · {} left"),
                &[&"312 MiB", &"1,0 GiB", &"4 MiB", &"2 min"]
            )
        );
        assert!(view.active);
    }

    #[test]
    fn a_stopped_download_always_has_a_reason_and_a_hint() {
        let mut row = downloads_fixture().rows[4].clone();
        for reason in [
            "no_network",
            "server",
            "retries_exhausted",
            "no_space",
            "cancelled",
            "checksum",
            "not_allowed",
            "restarted",
            "node_stopped",
            "other",
            "something_new",
        ] {
            row.reason = Some(reason.to_string());
            for resume in [Some("qwen3-4b".to_string()), None] {
                row.resume = resume;
                let shown = transfer_row(&row, None);
                // A node set not to download has nothing to retry.
                let silent = reason == "not_allowed" && row.resume.is_none();
                assert!(
                    !shown.reason.is_empty() && (silent || !shown.hint.is_empty()),
                    "{reason}"
                );
            }
        }
    }

    #[test]
    fn a_failure_of_the_api_points_to_the_api_log_and_shows_its_cause() {
        let mut row = downloads_fixture().rows[4].clone();
        row.reason = Some("other".to_string());
        row.by = "node".to_string();
        let by_node = transfer_row(&row, None).reason;
        assert_eq!(by_node, tr("It failed; the node's log has the details."));
        row.by = "api".to_string();
        row.error = "failed to fill whole buffer".to_string();
        let by_api = transfer_row(&row, None).reason;
        assert!(by_api.starts_with(&tr("It failed; the API's log has the details.")));
        assert!(by_api.contains("failed to fill whole buffer"), "{by_api}");
    }

    #[test]
    fn an_import_from_a_local_copy_is_not_shown_as_a_download() {
        let mut row = downloads_fixture().rows[3].clone();
        assert_eq!(
            (row.kind.as_str(), row.origin.as_str()),
            ("import", "local_copy")
        );
        row.state = "downloading".into();
        row.purpose = "adopted".into();
        let shown = transfer_row(&row, None);
        assert_eq!(shown.state, tr("Importing"));
        assert_ne!(shown.state, tr("Downloading"));
        assert_eq!(shown.purpose, tr("Already on this PC"));
        assert_ne!(shown.purpose, tr("Use as a client"));
        assert_eq!(
            shown.origin,
            tr("Local copy on this PC: it does not use the internet")
        );

        row.state = "stopped".into();
        row.reason = Some("restarted".into());
        let stopped = transfer_row(&row, None);
        assert_eq!(
            stopped.reason,
            tr("Interrupted: IAMule was closed while it imported.")
        );
        assert_ne!(
            stopped.reason,
            tr("Interrupted: IAMule was closed while it ran.")
        );
    }

    #[test]
    fn only_a_network_or_server_stop_says_it_gave_up_after_retries() {
        let mut row = downloads_fixture().rows[4].clone();
        row.attempt = 3;
        for (reason, gave_up) in [("no_network", true), ("server", true), ("cancelled", false)] {
            row.reason = Some(reason.to_string());
            let shown = transfer_row(&row, None);
            assert_eq!(
                shown.reason.contains("3"),
                gave_up,
                "{reason}: {}",
                shown.reason
            );
        }
    }

    #[test]
    fn a_server_stop_names_the_status_and_can_be_resumed() {
        let view = transfers_view(&downloads_fixture(), None);
        let row = &view.rows[4];
        assert_eq!(row.kind, TransferKind::Stopped);
        assert!(row.reason.contains("503"), "{}", row.reason);
        assert_eq!(row.resume, "qwen3-4b");
        assert_eq!(
            row.hint,
            tr("Press Resume: it goes on from where it stopped.")
        );
        // A running download has neither reason nor resume.
        assert!(view.rows[0].reason.is_empty() && view.rows[0].resume.is_empty());
    }

    #[test]
    fn pieces_from_peers_name_each_peer_and_the_fallback() {
        let row = &transfers_view(&downloads_fixture(), None).rows[2];
        assert_eq!(
            row.purpose,
            fill(&tr("Layers this node serves ({})"), &[&"layers 12..18"])
        );
        assert_eq!(row.origin, tr("Other nodes of the network"));
        assert!(row.peers.contains("…abcd1234"), "{}", row.peers);
        assert!(
            row.peers
                .contains(&fill(&tr("{} did not answer"), &[&"…ef567890"]))
        );
        assert!(row.peers.contains(&fill(
            &tr("{} pieces came from Hugging Face instead"),
            &[&3]
        )));
    }

    #[test]
    fn the_banner_tells_a_client_download_from_a_whole_model() {
        let mut downloads = downloads_fixture();
        assert_eq!(
            transfers_view(&downloads, None).banner,
            fill(
                &tr("Ready to use as a client ({}). The network serves the layers."),
                &[&"1,0 GiB"]
            )
        );
        downloads.last.whole = true;
        assert_eq!(
            transfers_view(&downloads, None).banner,
            tr("The whole model is on this PC.")
        );
        downloads.last.state = "failed".into();
        downloads.last.reason = Some("no_network".into());
        assert!(
            transfers_view(&downloads, None)
                .banner
                .contains(&tr("No connection: the server could not be reached."))
        );
    }

    #[test]
    fn a_zero_total_and_too_many_bytes_keep_the_fraction_in_range() {
        let mut row = downloads_fixture().rows[0].clone();
        row.total = 0;
        assert_eq!(transfer_row(&row, None).fraction, 0.0);
        row.state = "done".into();
        assert_eq!(transfer_row(&row, None).fraction, 1.0);
        row.total = 10;
        row.done = 50;
        assert_eq!(transfer_row(&row, None).fraction, 1.0);
        row.state = "downloading".into();
        row.bytes_per_s = 0;
        row.eta_s = None;
        assert_eq!(
            transfer_row(&row, None).progress,
            fill(&tr("{} of {}"), &[&"50 B", &"10 B"])
        );
    }

    #[test]
    fn what_was_sent_lists_each_peer_and_the_total() {
        let view = transfers_view(&downloads_fixture(), None);
        assert_eq!(view.sent, [("…abcd1234".to_string(), "4 KiB".to_string())]);
        assert_eq!(
            view.sent_total,
            format!(
                "{}: 4 KiB",
                tr("Sent to other nodes since the node started")
            )
        );
    }

    #[test]
    fn nothing_to_show_is_an_empty_view() {
        let view = transfers_view(&Downloads::default(), None);
        assert!(view.rows.is_empty() && view.banner.is_empty() && !view.active);
        assert!(view.sent.is_empty());
    }

    #[test]
    fn a_search_is_listed_as_markdown_links_and_named_in_the_transcript() {
        use crate::chats::Source;
        let search = Search {
            query: "iamule".into(),
            sources: vec![Source {
                title: "IA[Mule]".into(),
                url: "https://example.org/a".into(),
                snippet: "s".into(),
            }],
        };
        assert_eq!(
            sources_markdown(&search),
            "- [IAMule](https://example.org/a)"
        );
        let none = Search {
            query: "x".into(),
            sources: vec![],
        };
        assert_eq!(sources_markdown(&none), "Sin resultados.");
        let messages = [Message {
            role: "search".into(),
            search: Some(search),
            ..Message::default()
        }];
        let text = transcript(&messages);
        assert!(
            text.contains("Buscado: iamule") && text.contains("- IA[Mule]: https://example.org/a"),
            "{text}"
        );
    }

    #[test]
    fn the_catalogue_rows_say_size_memory_place_and_state() {
        let view = catalogue_view(&library_fixture());
        let row = |id: &str| view.rows.iter().find(|r| r.id == id).unwrap();
        assert_eq!(view.rows.len(), 4);
        assert!(!view.auto);
        assert_eq!(row("qwen3-4b").state, "Completo en este equipo");
        let chosen = row("qwen3-4b");
        assert!(chosen.chosen && !chosen.can_choose && !chosen.can_delete);
        let small = row("qwen3.5-0.8b");
        assert_eq!(small.state, "No descargado");
        assert_eq!(small.place, "Cabe en este PC");
        assert!(small.can_download && small.can_choose);
        assert_eq!(row("hy3").place, "Necesita la red");
        assert!(row("hy3").can_choose);
        assert!(!row("qwen3-0.6b").can_choose);
        assert!(small.size.ends_with("GiB") && small.memory.ends_with("GiB"));
    }

    #[test]
    fn a_running_download_shows_its_percent_and_locks_the_other_buttons() {
        let mut library = library_fixture();
        library.download.running = true;
        library.download.id = Some("qwen3.5-0.8b".into());
        let small = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3.5-0.8b")
            .unwrap();
        small.downloading = true;
        small.percent = 42.0;
        let view = catalogue_view(&library);
        let row = view.rows.iter().find(|r| r.id == "qwen3.5-0.8b").unwrap();
        assert_eq!(row.state, "Descargando 42 %");
        assert_eq!(row.state_kind, StateKind::Loading);
        assert!(view.rows.iter().all(|r| !r.can_download && !r.can_delete));
    }

    #[test]
    fn a_partial_download_and_a_failed_one_and_auto_are_shown() {
        let mut library = library_fixture();
        library.selected.clear();
        library.download.error = Some("the download failed".into());
        let small = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3.5-0.8b")
            .unwrap();
        small.status = "parcial".into();
        small.downloaded.bytes = 1;
        small.have_percent = 42.0;
        small.lacking = vec!["tokenizer.json".into()];
        small.lacking_bytes = Memory { bytes: 1 << 30 };
        let view = catalogue_view(&library);
        assert!(view.auto);
        assert_eq!(view.notice, "La última descarga falló.");
        let row = view.rows.iter().find(|r| r.id == "qwen3.5-0.8b").unwrap();
        assert_eq!(row.state, "Parcial 42 %: faltan 1,0 GiB");
    }

    #[test]
    fn a_gguf_on_disk_and_a_client_are_not_shown_as_not_downloaded() {
        let mut library = library_fixture();
        let small = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3.5-0.8b")
            .unwrap();
        small.status = "en disco".into();
        let row = catalogue_view(&library).rows.remove(1);
        assert_eq!(row.state, "En disco, se importa al usarlo");
        assert_eq!(row.state_kind, StateKind::Ready);
        assert!(!row.can_download);
        let small = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3.5-0.8b")
            .unwrap();
        small.status = "cliente".into();
        let row = catalogue_view(&library).rows.remove(1);
        assert_eq!(row.state, "Listo como cliente: las capas las sirve la red");
        assert_eq!(row.state_kind, StateKind::Ready);
        let small = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3.5-0.8b")
            .unwrap();
        small.nodes = 3;
        let row = catalogue_view(&library).rows.remove(1);
        assert_eq!(row.state, "Listo como cliente: lo sirven 3 nodos");
    }

    #[test]
    fn a_gguf_with_its_small_files_missing_can_still_download_them() {
        let mut library = library_fixture();
        let small = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3.5-0.8b")
            .unwrap();
        small.status = "en disco".into();
        small.lacking = vec!["tokenizer.json".into()];
        let row = catalogue_view(&library).rows.remove(1);
        assert_eq!(row.state, "En disco, se importa al usarlo");
        assert!(row.can_download);
    }

    #[test]
    fn a_small_missing_size_is_shown_in_mib_and_an_empty_partial_is_not_downloaded() {
        assert_eq!(size(&Memory { bytes: 300 << 20 }), "300,0 MiB");
        assert_eq!(size(&Memory { bytes: 3 << 30 }), "3,0 GiB");
        let mut library = library_fixture();
        let small = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3.5-0.8b")
            .unwrap();
        small.status = "parcial".into();
        small.lacking = vec!["tokenizer.json".into()];
        small.lacking_bytes = Memory { bytes: 2 << 20 };
        small.have_percent = 90.0;
        let row = catalogue_view(&library).rows.remove(1);
        assert_eq!(row.state, "Parcial 90 %: faltan 2,0 MiB");
        let small = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3.5-0.8b")
            .unwrap();
        small.lacking.clear();
        let row = catalogue_view(&library).rows.remove(1);
        assert_eq!(row.state, "No descargado");
    }

    #[test]
    fn the_downloads_list_models_outside_the_ladder_that_are_on_disk() {
        let mut library = library_fixture();
        let small = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3.5-0.8b")
            .unwrap();
        small.downloaded.bytes = small.total.bytes / 2;
        small.percent = 50.0;
        let rows = downloads_view(&Status::default(), Some(&library));
        let names: Vec<&str> = rows.iter().map(|(name, _)| name.as_str()).collect();
        // The ladder's model and the one with nothing on disk are not listed again.
        assert!(names.contains(&"Qwen3.5-0.8B"), "{names:?}");
        assert!(names.contains(&"Qwen3-0.6B"), "{names:?}");
        assert!(!names.contains(&"Hy3") && !names.contains(&"Qwen3-4B"));
        assert_eq!(downloads_view(&Status::default(), None).len(), 3);
    }

    fn fixture() -> Status {
        serde_json::from_str(FIXTURE).expect("the fixture is what the API serializes")
    }

    #[test]
    fn the_contract_fixture_parses_and_fills_both_screens() {
        let status = fixture();
        let network = network_view(&status);
        assert_eq!(network.peers.len(), 3);
        assert!(network.peers[0].local);
        assert_eq!(network.peers[0].link, "Este PC");
        assert_eq!(network.peers[0].latency, "—");
        assert_eq!(network.peers[1].latency, "12 ms");
        assert_eq!(network.peers[1].link, "Por relé");

        let models = models_view(&status);
        let row = &models.models[0];
        assert_eq!(row.name, "Qwen3-4B-Q4_K_M");
        assert_eq!(row.covered, "36/36 capas");
        assert_eq!(row.fraction, 1.0);
        assert_eq!(row.state, "Listo");
        assert_eq!(row.speed, "≈ 13,9 tok/s");
        assert_eq!(row.detail.len(), 2);
        assert_eq!(models.votes[0].model, "ninguno");
        assert_eq!(models.votes[0].accepts, "glm-4.7-flash, qwen3-4b");
    }

    #[test]
    fn a_slow_measured_speed_is_not_shown_as_zero() {
        let mut status = fixture();
        status.network[0].tokens_per_second = Some(0.034);
        let models = models_view(&status);
        assert_eq!(models.models[0].speed, "≈ 0,034 tok/s");
    }

    const GIB: u64 = 1 << 30;

    fn pieces(
        id: &str,
        count: usize,
        total: usize,
        bytes: u64,
        total_bytes: u64,
        percent: f64,
    ) -> ModelPieces {
        ModelPieces {
            id: id.into(),
            pieces: Progress {
                count,
                total,
                bytes: Memory { bytes },
                total_bytes: Memory { bytes: total_bytes },
                percent,
            },
            error: None,
        }
    }

    #[test]
    fn ages_and_sizes_follow_the_language() {
        let ago = |code| fill(&tr_in(code, "{} ago"), &[&"2 min"]);
        assert_eq!(ago("en"), "2 min ago");
        assert_eq!(ago("es"), "hace 2 min");
        assert_eq!(format!("{} GiB", decimal_in("en", 1.5, 1)), "1.5 GiB");
        assert_eq!(format!("{} GiB", decimal_in("es", 1.5, 1)), "1,5 GiB");
    }

    fn row(rows: &[(String, String)], key: &str) -> String {
        rows.iter().find(|(k, _)| k == key).unwrap().1.clone()
    }

    #[test]
    fn the_downloads_totals_are_the_sum_of_the_model_rows() {
        let mut status = Status {
            models: vec![
                pieces("qwen3-4b", 36, 36, 2 * GIB, 2 * GIB, 100.0),
                pieces("qwen3-14b", 0, 40, 0, 8 * GIB, 0.0),
            ],
            ..Status::default()
        };
        status.downloads.done = Progress {
            count: 4,
            total: 7,
            bytes: Memory { bytes: GIB },
            ..Progress::default()
        };
        status.downloads.queued.bytes = Memory { bytes: 3 * GIB };
        let rows = downloads_view(&status, None);
        assert_eq!(row(&rows, "En el disco"), "2,0 GiB");
        assert_eq!(row(&rows, "Pendiente de bajar"), "8,0 GiB");
        assert_eq!(
            row(&rows, "qwen3-4b"),
            "36/36 piezas · 2,0 GiB en disco · 0,0 GiB pendiente (100 %)"
        );
        assert_eq!(
            row(&rows, "qwen3-14b"),
            "0/40 piezas · 0,0 GiB en disco · 8,0 GiB pendiente (0 %)"
        );
        assert_eq!(
            row(&rows, "Cola de descarga"),
            "4/7 ficheros · 1,0 GiB en disco · 3,0 GiB pendiente"
        );
        assert!(rows.iter().all(|(key, _)| key != "Piezas en el disco"));
    }

    #[test]
    fn a_model_that_could_not_be_read_adds_nothing_to_the_totals() {
        let mut status = Status::default();
        let mut failed = pieces("broken", 1, 4, GIB, 4 * GIB, 25.0);
        failed.error = Some("unreadable".into());
        status.models = vec![failed, pieces("qwen3-4b", 36, 36, 2 * GIB, 2 * GIB, 100.0)];
        let rows = downloads_view(&status, None);
        assert_eq!(row(&rows, "En el disco"), "2,0 GiB");
        assert_eq!(row(&rows, "Pendiente de bajar"), "0,0 GiB");
        assert_eq!(row(&rows, "broken"), "no se pudo leer");
    }

    #[test]
    fn the_status_carries_the_total_bytes_of_a_progress() {
        let json = r#"{"count":1,"total":2,"bytes":{"bytes":5},"total_bytes":{"bytes":9}}"#;
        let progress: Progress = serde_json::from_str(json).unwrap();
        assert_eq!(progress.total_bytes.bytes, 9);
        let progress: Progress = serde_json::from_str(r#"{"count":1}"#).unwrap();
        assert_eq!(progress.total_bytes.bytes, 0);
    }

    #[test]
    fn the_folder_hint_is_on_for_a_default_folder_with_no_pieces() {
        let mut status = fixture();
        assert!(needs_folder_hint(&status));

        status.models_dir.as_mut().unwrap().source = "legacy".into();
        assert!(needs_folder_hint(&status));

        status.models_dir.as_mut().unwrap().source = "config".into();
        assert!(!needs_folder_hint(&status));

        status.models_dir.as_mut().unwrap().source = "env".into();
        assert!(!needs_folder_hint(&status));
    }

    #[test]
    fn the_folder_hint_is_off_when_there_are_pieces_or_downloads() {
        let mut status = fixture();
        status.downloads.done.count = 1;
        assert!(!needs_folder_hint(&status));

        status.downloads.done.count = 0;
        status.models.push(ModelPieces {
            id: "qwen3-4b".into(),
            pieces: Progress {
                count: 1,
                total: 36,
                ..Progress::default()
            },
            ..ModelPieces::default()
        });
        assert!(!needs_folder_hint(&status));
    }

    #[test]
    fn the_folder_hint_is_off_without_models_dir() {
        let status = Status::default();
        assert!(!needs_folder_hint(&status));
    }

    #[test]
    fn an_empty_status_shows_no_rows_and_does_not_panic() {
        let status = Status::default();
        let network = network_view(&status);
        assert_eq!(network.summary, "0 conectados, 0 sirven capas · sin modelo");
        assert_eq!(network.peers.len(), 1, "only this PC");
        let models = models_view(&status);
        assert!(models.models.is_empty() && models.votes.is_empty());
        assert_eq!(network.peers[0].serving, "nada");
        assert_eq!(network.peers[0].hardware, "—");
        let _ = (downloads_view(&status, None), credits_view(&status));
    }

    #[test]
    fn an_older_api_without_network_gives_an_empty_models_screen() {
        let status: Status =
            serde_json::from_str(r#"{"model":{"chosen":null,"ladder":[]}}"#).unwrap();
        let models = models_view(&status);
        assert!(models.models.is_empty() && models.votes.is_empty());
    }

    #[test]
    fn unknown_state_and_link_values_are_shown_as_unknown() {
        let status: Status = serde_json::from_str(
            r#"{"network":[{"name":"X","state":"weird","covered":2}],
                "nodes":{"peers":[{"peer":"p","link":"weird"}]}}"#,
        )
        .unwrap();
        assert_eq!(models_view(&status).models[0].state, "Desconocido");
        assert_eq!(network_view(&status).peers[1].link, "—");
    }

    fn share(serving: &[(u32, u32)], loading: &[(u32, u32)]) -> NodeShare {
        NodeShare {
            peer: "p".into(),
            serving: serving.to_vec(),
            loading: loading.to_vec(),
            ..NodeShare::default()
        }
    }

    #[test]
    fn segments_are_fractions_of_the_model() {
        let found = segments(&share(&[(0, 18)], &[(18, 36)]), 36);
        assert_eq!(
            found,
            vec![
                Segment {
                    start: 0.0,
                    len: 0.5,
                    kind: SegmentKind::Serving
                },
                Segment {
                    start: 0.5,
                    len: 0.5,
                    kind: SegmentKind::Loading
                },
            ]
        );
        assert_eq!(
            share_text(&share(&[(0, 18)], &[(18, 36)])),
            "0–17 · cargando 18–35"
        );
    }

    #[test]
    fn a_model_without_a_measured_speed_shows_a_dash_and_not_zero_tok_s() {
        let model = NetworkModel {
            name: "X".into(),
            tokens_per_second: None,
            ..NetworkModel::default()
        };
        assert_eq!(model_row(&model, None).speed, NONE);
    }

    #[test]
    fn a_model_with_zero_layers_has_no_bar_and_no_division_by_zero() {
        assert!(segments(&share(&[(0, 4)], &[]), 0).is_empty());
        let model = NetworkModel {
            name: "X".into(),
            layers: Some(0),
            ..NetworkModel::default()
        };
        let row = model_row(&model, None);
        assert_eq!(row.fraction, 0.0);
        assert_eq!(row.covered, "0/0 capas");
        // With no known total, the bar uses the farthest layer seen.
        let unknown = NetworkModel {
            name: "Y".into(),
            nodes: vec![share(&[(0, 4)], &[])],
            ..NetworkModel::default()
        };
        assert_eq!(model_row(&unknown, None).detail[0].segments[0].len, 1.0);
    }

    #[test]
    fn peers_are_shortened_and_memory_uses_a_comma() {
        assert_eq!(short_peer("12D3KooWabcdefgh12345678"), "…12345678");
        assert_eq!(short_peer("short"), "short");
        let memory = Memory {
            bytes: (5.25 * (1u64 << 30) as f64) as u64,
        };
        assert_eq!(gib(&memory), "5,3 GiB");
    }

    #[test]
    fn unmeasured_traffic_says_so() {
        let network = network_view(&Status::default());
        let value = |name: &str| {
            network
                .traffic
                .iter()
                .find(|(n, _)| n == name)
                .unwrap()
                .1
                .clone()
        };
        assert_eq!(value("Turnos atendidos a otros"), "sin medir");
        assert_eq!(value("Bytes compartidos"), "sin medir");
        assert_eq!(network.credits, "sin medir");
    }

    #[test]
    fn hardware_and_layers_read_as_the_design_says() {
        let status: Status = serde_json::from_str(
            r#"{"nodes":{"local":{"peer":"me","device":"vulkan: RTX 3060 Ti",
                "ram":{"total":{"bytes":17072668262},"free":{"bytes":8589934592}},
                "layers":[{"model":"M.gguf","tramos":[{"tramo":"0..18","trunk":true}],
                           "disk":["35..36"],"taking":["18..35 (trunk)"]}]},
                "peers":[{"peer":"x","ram":{"offered":{"bytes":3968000000}},"layer_micros":3000}]}}"#,
        )
        .unwrap();
        let view = network_view(&status);
        assert_eq!(
            view.peers[0].hardware,
            "vulkan: RTX 3060 Ti · RAM 15,9 GiB (libre 8,0)"
        );
        assert_eq!(
            view.peers[0].serving,
            "M 0–17 · disco 35–35 · cargando 18–34"
        );
        assert_eq!(view.peers[1].hardware, "RAM ofrecida 3,7 GiB · 3,0 ms/capa");
        let _: Vote = Vote::default();
    }

    const AGENTS: &str = include_str!("../tests/fixtures/agents.json");
    const ACTIVITY: &str = include_str!("../tests/fixtures/activity.json");
    const NOW: u64 = 1_765_000_120;

    fn agents_fixture() -> AgentsReply {
        serde_json::from_str(AGENTS).unwrap()
    }

    fn activity_fixture() -> Vec<Entry> {
        serde_json::from_str::<crate::agents::ActivityReply>(ACTIVITY)
            .unwrap()
            .entries
    }

    #[test]
    fn agents_are_listed_with_access_first_then_unknown_then_revoked() {
        let rows = agents_view(&agents_fixture(), NOW);
        let keys: Vec<_> = rows.iter().map(|r| r.key.as_str()).collect();
        assert_eq!(keys, ["opencode", "?opencode", "vscode"]);
        assert_eq!(
            rows[0],
            AgentRowView {
                key: "opencode".into(),
                name: "OpenCode".into(),
                state: "Con acceso".into(),
                model: "Auto".into(),
                usage: "3 peticiones · hace 2 min".into(),
                busy: "Trabajando 5 min".into(),
                busy_kind: BusyKind::Working,
                known: true,
                revoked: false,
            }
        );
        assert_eq!(rows[1].name, "Desconocida (OpenCode)");
        assert_eq!(rows[1].state, "Sin clave");
        assert!(!rows[1].known);
        assert_eq!(rows[2].state, "Sin acceso");
        assert_eq!(rows[2].model, "qwen3-4b");
    }

    #[test]
    fn an_agent_that_never_asked_says_so() {
        let mut reply = agents_fixture();
        reply.agents[0].requests = 0;
        reply.agents[0].last = None;
        assert_eq!(agents_view(&reply, NOW)[0].usage, "Sin uso");
    }

    #[test]
    fn one_request_is_singular() {
        let mut reply = agents_fixture();
        reply.agents[0].requests = 1;
        assert_eq!(agents_view(&reply, NOW)[0].usage, "1 petición · hace 2 min");
    }

    #[test]
    fn the_activity_is_of_the_selected_agent_only() {
        let entries = activity_fixture();
        let rows = activity_view(&entries, "opencode", NOW);
        assert_eq!(rows.len(), 4);
        assert_eq!(
            rows[0].note,
            "pedido qwen3-14b, no disponible: atendido por qwen3-4b"
        );
        assert_eq!(rows[0].tokens, "24 + 3");
        assert_eq!(rows[0].speed, "1,5 tok/s");
        assert_eq!(rows[0].nodes, "2");
        assert_eq!(rows[1].note, "");
        assert_eq!(
            activity_view(&entries, "?opencode", NOW).len(),
            1,
            "those without a key, by kind"
        );
        assert!(activity_view(&entries, "nobody", NOW).is_empty());
    }

    #[test]
    fn the_activity_says_how_auto_chose() {
        let rows = activity_view(&activity_fixture(), "opencode", NOW);
        let notes: Vec<&str> = rows.iter().map(|row| row.note.as_str()).collect();
        assert!(notes.contains(&"Auto (petición pesada)"), "{notes:?}");
        let skipped = "Auto (petición ligera): qwen3-4b saturado, atendido por qwen3-14b";
        assert!(notes.contains(&skipped), "{notes:?}");
        let unavailable = "pedido qwen3-14b, no disponible: atendido por qwen3-4b";
        assert!(notes.contains(&unavailable), "{notes:?}");
        assert!(notes.contains(&""), "an entry without a route has no note");
    }

    #[test]
    fn an_unknown_weight_is_still_auto() {
        let route = Route {
            weight: "huge".into(),
            skipped: None,
        };
        let entry = Entry {
            route: Some(route),
            agent: Some("a".into()),
            ..Entry::default()
        };
        assert_eq!(activity_view(&[entry], "a", NOW)[0].note, "Auto");
    }

    #[test]
    fn an_entry_from_the_future_does_not_panic() {
        let entries = activity_fixture();
        assert_eq!(activity_view(&entries, "opencode", 0)[0].when, "hace 0 s");
    }

    #[test]
    fn the_model_options_start_with_auto_and_keep_a_fixed_model_the_network_lost() {
        assert_eq!(model_options(None, None), ["Auto"]);
        assert_eq!(
            model_options(None, Some("qwen3-14b")),
            ["Auto", "qwen3-14b"]
        );
        let status = fixture();
        let ids: Vec<String> = status.network.iter().filter_map(|m| m.id.clone()).collect();
        let options = model_options(Some(&status), Some(&ids[0]));
        assert_eq!(options.len(), 1 + ids.len(), "no duplicates: {options:?}");
        assert_eq!(options[1], ids[0]);
    }

    #[test]
    fn a_working_agent_says_for_how_long_and_a_waiting_one_is_queued() {
        let rows = agents_view(&agents_fixture(), 1765000000);
        let busy = |row: usize| (rows[row].busy.as_str(), rows[row].busy_kind);
        assert_eq!(busy(0), ("Trabajando 3 min", BusyKind::Working));
        assert_eq!(busy(1), ("En cola", BusyKind::Queued));
        assert_eq!(busy(2), ("", BusyKind::Idle));
    }

    #[test]
    fn an_agent_that_never_asked_is_without_use() {
        let mut reply = agents_fixture();
        reply.agents[0].requests = 0;
        reply.agents[0].last = None;
        reply.agents[0].busy = None;
        let row = &agents_view(&reply, NOW)[0];
        assert_eq!(
            (row.usage.as_str(), row.busy_kind),
            ("Sin uso", BusyKind::Idle)
        );
    }

    #[test]
    fn working_for_less_than_a_minute_says_so() {
        let mut reply = agents_fixture();
        reply.agents[0].busy = Some(Busy {
            since: 1764999980,
            answering: true,
        });
        assert_eq!(agents_view(&reply, 1765000000)[0].busy, "Trabajando <1 min");
    }

    #[test]
    fn the_chats_list_says_when_each_was_last_used() {
        let chats = [Summary {
            id: 1765000000000,
            title: "hola".into(),
            updated: 1765000000 - 120,
        }];
        let rows = chats_view(&chats, 1765000000);
        assert_eq!(
            rows,
            [ChatRowView {
                id: "1765000000000".into(),
                title: "hola".into(),
                when: "hace 2 min".into()
            }]
        );
    }

    #[test]
    fn the_node_summary_counts_peers_credits_and_device() {
        let mut status = fixture();
        status.credits.value = Some(1234);
        let rows = node_summary(Some(&status));
        let names: Vec<_> = rows.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(names, ["Pares", "Créditos", "GPU", "Red"]);
        let newer = &rows[3].1;
        assert!(
            newer.starts_with("0.11.0") && newer.contains("0.13.0"),
            "{newer}"
        );
        status.versions.newer_network = None;
        assert_eq!(node_summary(Some(&status))[3].1, "0.11.0");
        status.versions = Default::default();
        assert_eq!(node_summary(Some(&status))[3].1, UNKNOWN, "an older API");
        let peer_count = status.nodes.peers.len();
        // The fixture: one node serving layers and one more connected.
        assert_eq!(status.nodes.connected, 2);
        assert_eq!(rows[0].1, "2 (1 sirven capas)");
        status.nodes.connected = peer_count as u32;
        assert_eq!(node_summary(Some(&status))[0].1, peer_count.to_string());
        status.nodes.connected = 0;
        assert_eq!(
            node_summary(Some(&status))[0].1,
            peer_count.to_string(),
            "a node of an earlier version does not say"
        );
        assert_eq!(rows[1].1, "1234");
        assert_eq!(rows[2].1, status.nodes.local.device);
        let summary = network_view(&status).summary;
        assert!(
            summary.starts_with(&format!(
                "{peer_count} conectados, {peer_count} sirven capas"
            )),
            "{summary}"
        );
        let none: Vec<_> = node_summary(None).into_iter().map(|r| r.1).collect();
        assert_eq!(none, ["—", "—", "—", "—"]);
    }

    #[test]
    fn the_network_lists_the_connected_nodes_that_serve_no_layers() {
        let status = fixture();
        let view = network_view(&status);
        // This PC, the node with layers, and the connected one without.
        assert_eq!(
            view.peers.len(),
            1 + status.nodes.peers.len() + status.nodes.idle.len()
        );
        let idle = view.peers.last().unwrap();
        assert_eq!(idle.peer, "12D3KooWIdlePeerWithoutLayers");
        assert_eq!(idle.short, short_peer(&idle.peer));
        assert_eq!(
            (idle.serving.as_str(), idle.latency.as_str()),
            ("sin capas", "41 ms")
        );
        // The summary counts the same as the foot: both from `connected`.
        assert!(
            view.summary.starts_with("2 conectados, 1 sirven capas"),
            "{}",
            view.summary
        );
        assert_eq!(node_summary(Some(&status))[0].1, "2 (1 sirven capas)");
    }

    #[test]
    fn the_model_label_says_who_really_answers() {
        assert_eq!(model_label(None, ""), "Modelo: Auto");
        assert_eq!(model_label(None, "qwen3-4b"), "Modelo: Auto · qwen3-4b");
        assert_eq!(
            model_label(Some("qwen3-4b"), "qwen3-4b"),
            "Modelo: qwen3-4b"
        );
        assert_eq!(
            model_label(Some("qwen3-14b"), "qwen3-4b"),
            "Modelo: qwen3-14b · atendido por qwen3-4b"
        );
    }

    #[test]
    fn the_transcript_names_who_wrote_each_message() {
        let message = |role: &str, content: &str, model: &str| Message {
            role: role.into(),
            content: content.into(),
            model: model.into(),
            ..Message::default()
        };
        let messages = [
            message("user", "hola", ""),
            message("assistant", "**Hola**", "qwen3-4b"),
            message("assistant", "x", ""),
        ];
        assert_eq!(
            transcript(&messages),
            "Tú:\nhola\n\nqwen3-4b:\n**Hola**\n\nIAMule:\nx"
        );
    }

    #[test]
    fn the_context_text_counts_prompt_and_answer() {
        let usage = Usage {
            prompt_tokens: 1200,
            completion_tokens: 34,
            cached_tokens: 800,
        };
        assert_eq!(
            context_text(Some(&usage)),
            "Contexto: 1234 tokens (800 ya en los nodos)"
        );
        assert_eq!(context_text(None), "");
    }

    #[test]
    fn kinds_have_names() {
        assert_eq!(kind_name("vscode"), "VS Code");
        assert_eq!(kind_name("whatever"), "Otro cliente");
    }

    #[test]
    fn chat_model_options_show_ready_download_disk_and_unavailable_states() {
        let mut library = library_fixture();
        // ready on this PC
        library.models[0].status = "listo".into();
        library.models[0].downloading = false;
        // downloading / missing size
        let small = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3.5-0.8b")
            .unwrap();
        small.downloading = true;
        small.downloaded.bytes = 0;
        small.total.bytes = 1 << 30;
        small.percent = 0.0;
        // on disk, imported when used
        let mini = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3-0.6b")
            .unwrap();
        mini.status = "en disco".into();
        mini.downloading = false;
        // unavailable: does not fit and network does not serve it
        let hy = library.models.iter_mut().find(|m| m.id == "hy3").unwrap();
        hy.status = "no disponible".into();
        hy.needs_network = true;
        hy.nodes = 0;
        hy.lacking = vec!["model.gguf".into()];
        // served by nodes (client ready)
        let q4 = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3-4b")
            .unwrap();
        q4.status = "cliente".into();
        q4.nodes = 2;

        let mut status = Status::default();
        status.model.chosen = Some("qwen3-4b".into());

        let options = chat_model_options(Some(&library), Some(&status), None);
        assert_eq!(options[0].id, "auto");
        assert_eq!(options[0].label, "Auto (elige: qwen3-4b)");
        let labels: Vec<&str> = options[1..].iter().map(|o| o.label.as_str()).collect();
        assert_eq!(
            labels,
            [
                "Qwen3-4B · Listo como cliente: lo sirven 2 nodos",
                "Qwen3.5-0.8B · Descargando 0 %",
                "Hy3 · No cabe y la red no lo sirve",
                "Qwen3-0.6B · En disco, se importa al usarlo",
            ]
        );
        // The state is the very text the Models screen shows for the model.
        for (option, model) in options[1..].iter().zip(&library.models) {
            if model.status != "no disponible" {
                assert!(option.label.ends_with(&catalogue_row(model, false).state));
            }
        }
    }

    #[test]
    fn a_missing_model_that_fits_is_offered_with_its_size() {
        let mut library = library_fixture();
        let model = &mut library.models[0];
        model.status = "no disponible".into();
        model.downloading = false;
        model.needs_network = false;
        model.total.bytes = 2 << 30;
        assert_eq!(
            chat_model_label(model),
            format!(
                "{} · Sin descargar: se bajan 2,0 GiB",
                model_name(&model.label)
            )
        );
        let id = library.models[0].id.clone();
        assert_eq!(
            chat_model_step(Some(&library), &id),
            ChatModelStep::Download
        );
    }

    /// The library's first model with the given state.
    fn with_state(status: &str, selected: bool, nodes: usize) -> (Library, String) {
        let mut library = library_fixture();
        let model = &mut library.models[0];
        model.status = status.into();
        model.selected = selected;
        model.nodes = nodes;
        model.downloading = false;
        model.needs_network = false;
        let id = model.id.clone();
        (library, id)
    }

    #[test]
    fn each_row_says_whether_the_network_can_serve_the_model() {
        let (mut library, _) = with_state("listo", false, 0);
        let fit = |offered: u64, needed: u64| {
            serde_json::from_value(serde_json::json!({
                "offered": {"bytes": offered << 30},
                "needed": {"bytes": needed << 30},
            }))
            .unwrap()
        };
        let model = &mut library.models[0];
        let name = model_name(&model.label).to_string();
        let state = model_state(model).0;
        // Without the node's account the row is as it was.
        assert_eq!(chat_model_label(model), format!("{name} · {state}"));
        model.network_fit = Some(fit(24, 17));
        assert_eq!(
            chat_model_label(model),
            format!("{name} · {state} · La red puede servirlo (ofrece 24,0 de 17,0 GiB)")
        );
        model.network_fit = Some(fit(9, 17));
        assert_eq!(
            chat_model_label(model),
            format!(
                "{name} · {state} · La red no llega (ofrece 9,0 de 17,0 GiB): solo funcionará aquí"
            )
        );
        model.needs_network = true;
        assert_eq!(
            chat_model_label(model),
            format!(
                "{name} · {state} · La red no llega (ofrece 9,0 de 17,0 GiB): la pregunta espera a que se unan más nodos"
            )
        );
    }

    #[test]
    fn a_model_is_ready_when_this_pc_or_the_node_can_take_it() {
        // (status, selected, nodes, ready)
        for (status, selected, nodes, ready) in [
            ("listo", false, 0, true),
            // On disk: the node imports it once it chose it, so the wait ends then.
            ("en disco", false, 0, false),
            ("en disco", true, 0, true),
            // A client with nodes is ready; without them the node's choice settles it.
            ("cliente", false, 2, true),
            ("cliente", false, 0, false),
            ("cliente", true, 0, true),
            ("parcial", true, 0, false),
            ("no disponible", false, 0, false),
        ] {
            let (library, id) = with_state(status, selected, nodes);
            assert_eq!(
                chat_model_ready(Some(&library), &id),
                ready,
                "{status} selected={selected} nodes={nodes}"
            );
        }
        let (library, _) = with_state("listo", false, 0);
        assert!(chat_model_ready(Some(&library), "auto"));
        assert!(chat_model_ready(None, "qwen3-4b"));
    }

    #[test]
    fn choosing_a_model_orders_what_its_state_needs() {
        // (status, selected, nodes, step)
        for (status, selected, nodes, step) in [
            ("listo", false, 0, ChatModelStep::Choose),
            ("listo", true, 0, ChatModelStep::Nothing),
            // On disk or without nodes the node is told to choose it, which imports it.
            ("en disco", false, 0, ChatModelStep::Choose),
            ("cliente", false, 0, ChatModelStep::Choose),
            ("parcial", false, 0, ChatModelStep::Download),
            ("no disponible", false, 0, ChatModelStep::Download),
        ] {
            let (library, id) = with_state(status, selected, nodes);
            assert_eq!(
                chat_model_step(Some(&library), &id),
                step,
                "{status} selected={selected}"
            );
        }
        // Downloading: nothing more to order.
        let (mut library, id) = with_state("parcial", false, 0);
        library.models[0].downloading = true;
        assert_eq!(chat_model_step(Some(&library), &id), ChatModelStep::Nothing);
        // Does not fit and nobody serves it: warn, do not download.
        let (mut library, id) = with_state("no disponible", false, 0);
        library.models[0].needs_network = true;
        assert_eq!(
            chat_model_step(Some(&library), &id),
            ChatModelStep::Unavailable
        );
        assert!(chat_model_ready(Some(&library), &id), "it does not wait");
        // With a node that serves it, it is a download like any other.
        library.models[0].nodes = 1;
        assert_eq!(
            chat_model_step(Some(&library), &id),
            ChatModelStep::Download
        );
        assert_eq!(chat_model_step(None, &id), ChatModelStep::Nothing);
        // A model that is not ready, or cannot be had, still has orders; a ready one has none.
        assert!(chat_needs_orders(Some(&library), &id));
        let (ready, id) = with_state("listo", true, 0);
        assert!(!chat_needs_orders(Some(&ready), &id));
        let (disk, id) = with_state("en disco", false, 0);
        assert!(chat_needs_orders(Some(&disk), &id));
        assert!(!chat_needs_orders(None, &id));
        // Orders again only for a waiting question (or to warn); never for a chat nobody asks.
        assert!(chat_orders_due(Some(&disk), &id, true));
        assert!(!chat_orders_due(Some(&disk), &id, false));
        let (mut gone, id) = with_state("no disponible", false, 0);
        gone.models[0].needs_network = true;
        assert!(chat_orders_due(Some(&gone), &id, false));
        assert!(!chat_orders_due(Some(&ready), &id, true));
    }

    #[test]
    fn the_model_search_ignores_case_and_keeps_the_order() {
        let option = |id: &str, label: &str| ChatModelOption {
            id: id.into(),
            label: label.into(),
        };
        let options = [
            option("auto", "Auto (elige: qwen3-4b)"),
            option("qwen3-4b", "Qwen3-4B · Listo como cliente"),
            option("hy3", "Hy3 · No cabe y la red no lo sirve"),
            option("qwen3-14b", "Qwen3-14B · En disco, se importa al usarlo"),
        ];
        assert_eq!(filter_chat_models(&options, ""), [0, 1, 2, 3]);
        assert_eq!(filter_chat_models(&options, "  QWEN3 "), [0, 1, 3]);
        assert_eq!(filter_chat_models(&options, "14b"), [3]);
        assert_eq!(filter_chat_models(&options, "en disco"), [3]);
        assert_eq!(filter_chat_models(&options, "nada"), Vec::<usize>::new());
    }

    #[test]
    fn the_wait_says_what_the_model_is_doing() {
        let (mut library, id) = with_state("parcial", false, 0);
        library.models[0].downloading = true;
        library.models[0].percent = 41.6;
        assert_eq!(prepare_progress(Some(&library), &id), "Descargando 42 %");
        library.models[0].downloading = false;
        library.models[0].status = "en disco".into();
        assert_eq!(prepare_progress(Some(&library), &id), "Importando modelo…");
        library.models[0].status = "cliente".into();
        assert_eq!(prepare_progress(Some(&library), &id), "Repartiendo capas…");
    }
}
