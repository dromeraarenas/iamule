//! What the screens show, as plain data: no Slint types, so every text and every
//! number can be tested without a window.

use std::collections::BTreeSet;

use iamule_control::{Idle, Startup};

use crate::agents::{Agent, AgentsReply, Busy, Entry};
use crate::chats::{Message, Search, Summary};
use crate::downloads::{self, Downloads};
use crate::i18n::{decimal, fill, tr, tr_n};
use crate::library::{Library, LibraryModel, Stars};
use crate::scope::OwnPeer;
use crate::session::{Mark, Sight};
use crate::status::{
    IdlePeer, LayerStatus, Memory, NetworkModel, NetworkState, NodeShare, NodeStatus, Status, Tramo,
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

/// A PC of the Network screen.
#[derive(Debug, Clone, PartialEq)]
pub struct PeerRow {
    pub peer: String,
    /// What the person calls it in their list, or the end of its code.
    pub name: String,
    pub local: bool,
    /// It holds layers now.
    pub working: bool,
    pub serving: String,
    pub latency: String,
    /// How soon it attends this PC; empty for this PC itself.
    pub priority: String,
    /// Above the normal one.
    pub preferred: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NetworkView {
    pub peers: Vec<PeerRow>,
    pub summary: String,
    pub credits: String,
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
    /// Which PCs hold it: "Shared among 3 PCs".
    pub spread: String,
    /// How much of it the network holds: `30 %`.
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

fn latency_text(node: &NodeStatus, local: bool) -> String {
    match node.rtt_ms {
        Some(rtt) if !local => format!("{rtt:.0} ms"),
        _ => NONE.into(),
    }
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

fn disk_text(start: u32, end: u32) -> String {
    fill(&tr("disk {}"), &[&layers_text(start, end)])
}

fn loading_text(start: u32, end: u32) -> String {
    fill(&tr("loading {}"), &[&layers_text(start, end)])
}

/// The models a node holds layers of, or is taking them of, by name.
fn serving_text(node: &NodeStatus) -> String {
    let mut names = Vec::new();
    for layers in &node.layers {
        let empty = layers.tramos.is_empty() && layers.disk.is_empty() && layers.taking.is_empty();
        let name = model_name(&layers.model).to_string();
        if !empty && !names.contains(&name) {
            names.push(name);
        }
    }
    match names.is_empty() {
        true => tr("nothing"),
        false => names.join(", "),
    }
}

/// A connected node that serves no layers: what the API knows of it and "nothing".
fn idle_row(node: &IdlePeer) -> PeerRow {
    let known = NodeStatus {
        peer: node.peer.clone(),
        rtt_ms: node.rtt_ms,
        link: node.link.clone(),
        ..NodeStatus::default()
    };
    PeerRow {
        serving: tr("nothing"),
        ..peer_row(&known, false)
    }
}

fn peer_row(node: &NodeStatus, local: bool) -> PeerRow {
    PeerRow {
        peer: node.peer.clone(),
        name: short_peer(&node.peer),
        local,
        working: (node.layers.iter()).any(|l| !l.tramos.is_empty() || !l.disk.is_empty()),
        serving: serving_text(node),
        latency: latency_text(node, local),
        priority: String::new(),
        preferred: false,
    }
}

/// The model this PC serves layers of now, as the Network screen names it.
fn served_here(node: &NodeStatus) -> Option<&str> {
    let serves = |l: &&LayerStatus| l.tramos.iter().any(|t| t.trunk) || !l.disk.is_empty();
    (node.layers.iter())
        .find(serves)
        .map(|layers| model_name(&layers.model))
}

/// What the band says while the node reviews the models of this PC; empty without a review.
pub fn review_text(status: &Status) -> String {
    const GB: u64 = 1_000_000_000;
    let Some(review) = status.reviewing else {
        return String::new();
    };
    let mut text = if review.total < GB {
        tr("Reviewing the models you already have…")
    } else {
        let gb = |bytes: u64| bytes.saturating_add(GB / 2) / GB;
        fill(
            &tr("Reviewing the models you already have: {} of {} GB."),
            &[&gb(review.done.min(review.total)), &gb(review.total)],
        )
    };
    if let Some(model) = served_here(&status.nodes.local) {
        text.push(' ');
        text.push_str(&fill(&tr("This PC keeps serving {}."), &[&model]));
    }
    text
}

/// The line and the bar of a load under way on this PC; `None` with nothing to draw.
pub fn loading_progress(phase: &Startup) -> Option<(String, f32)> {
    let Startup::Loading {
        model,
        progress: Some(progress),
    } = phase
    else {
        return None;
    };
    let name = model_name(model);
    if progress.total == 0 {
        return None;
    }
    let percent = percent(progress.done, progress.total);
    let line = match progress.eta_secs {
        Some(secs) => {
            let left = iamule_control::human_age(std::time::Duration::from_secs(secs));
            fill(
                &tr("Loading {} — {}% · about {} left"),
                &[&name, &percent, &left],
            )
        }
        None => fill(&tr("Loading {} — {}%"), &[&name, &percent]),
    };
    Some((line, fraction_of(progress.done, progress.total)))
}

/// The bar of a load the chat waits for: its fraction, `UNKNOWN_FRACTION` for a load
/// that says no figures and `FULL` for one done that is not ready. `None` for no load,
/// or the load of a model other than `only`.
pub fn loading_bar(phase: &Startup, only: Option<&str>) -> Option<f32> {
    let (model, fraction) = match phase {
        Startup::Loading { model, .. } => (
            model,
            loading_progress(phase).map_or(UNKNOWN_FRACTION, |(_, fraction)| fraction),
        ),
        Startup::Warming { model } => (model, FULL),
        _ => return None,
    };
    if only.is_some_and(|only| model_name(only) != model_name(model)) {
        return None;
    }
    Some(fraction)
}

/// A bar with no figures: it moves.
pub const UNKNOWN_FRACTION: f32 = -1.0;
/// A bar that is full without a percentage to say: any above 1.
pub const FULL: f32 = 2.0;

/// Whether the PCs a question may reach serve the model `id` whole: it is asked at
/// once, whatever the node of this PC is doing.
pub fn answerable(
    library: Option<&Library>,
    status: Option<&Status>,
    duty: &Duty,
    id: &str,
) -> bool {
    let listed = library_model(library, id).is_some_and(|m| m.network_covers);
    let announced = status.is_some_and(|status| {
        (status.network.iter()).any(|m| {
            m.id.as_deref() == Some(id) && m.layers.is_some_and(|all| all > 0 && m.covered >= all)
        })
    });
    // Asking the network loads and downloads nothing here (`iamule`'s `asker`): a file
    // this PC lacks does not hold the question.
    duty.down.is_none()
        && (listed || announced)
        && (duty.allowed.as_ref()).is_none_or(|allowed| allowed.contains(id))
}

/// `status` as it is once the node of this PC said it is ready after writing it:
/// what it was taking it holds.
pub fn settled(status: &Status) -> Status {
    let mut status = status.clone();
    for layers in &mut status.nodes.local.layers {
        for taken in std::mem::take(&mut layers.taking) {
            if let Some((start, end)) = parse_range(&taken) {
                layers.tramos.push(Tramo {
                    tramo: format!("{start}..{end}"),
                    trunk: true,
                });
            }
        }
    }
    for model in &mut status.network {
        let mut mine = false;
        for node in model.nodes.iter_mut().filter(|node| node.local) {
            mine |= !node.loading.is_empty();
            node.serving.append(&mut node.loading);
        }
        if mine && model.state == NetworkState::Loading {
            model.state = NetworkState::Ready;
        }
    }
    status
}

/// The Network screen: the local node first, then the peers that serve layers and, below
/// them, the connected ones that serve none (the count of the foot and the node button).
/// `own` gives the names the person put.
pub fn network_view(status: &Status, own: &[OwnPeer]) -> NetworkView {
    let named = |mut row: PeerRow| {
        if row.local {
            row.name = tr("This PC");
            return row;
        }
        if let Some(mine) = own.iter().find(|mine| mine.id == row.peer) {
            row.name = mine.shown();
        }
        // A PC with no account has no history: it attends this one as anyone.
        let weight = (status.credits.peers.iter())
            .find(|account| account.peer == row.peer)
            .map_or(1, |account| account.priority_there);
        row.priority = priority_text(weight);
        row.preferred = weight > 1;
        row
    };
    let peers: Vec<PeerRow> = std::iter::once(peer_row(&status.nodes.local, true))
        .chain(status.nodes.peers.iter().map(|node| peer_row(node, false)))
        .chain(status.nodes.idle.iter().map(idle_row))
        .map(named)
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
    NetworkView {
        peers,
        summary,
        credits: credits_text(status),
    }
}

/// The weight a PC gives this one (1 to 4), as a label.
fn priority_text(weight: u32) -> String {
    match weight {
        0 | 1 => tr("Normal"),
        2 => tr("High"),
        3 => tr("Very high"),
        _ => tr("Highest"),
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

/// Who holds a model of `total` layers: one PC, several with the whole of it, or
/// several with a part each.
fn spread_text(model: &NetworkModel, total: u32) -> String {
    let whole = |share: &NodeShare| {
        let mut ranges = [&share.serving[..], &share.disk[..]].concat();
        ranges.sort_unstable();
        let reached = (ranges.iter()).fold(0, |to, &(start, end)| match start <= to {
            true => end.max(to),
            false => to,
        });
        total > 0 && reached >= total
    };
    match &model.nodes[..] {
        [] => String::new(),
        [one] if one.local => tr("On this PC"),
        [_] => tr("On 1 PC"),
        nodes if nodes.iter().any(whole) => fill(&tr("On {} PCs"), &[&nodes.len()]),
        nodes => fill(&tr("Shared among {} PCs"), &[&nodes.len()]),
    }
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
        NetworkState::Missing => (tr("Incomplete"), StateKind::Missing),
        NetworkState::Unknown => (tr("Unknown"), StateKind::Unknown),
    };
    ModelRow {
        name: model_name(&model.name).to_string(),
        id: model.id.clone().unwrap_or_default(),
        spread: spread_text(model, total),
        covered: match model.layers {
            Some(layers) if layers > 0 => {
                format!("{} %", percent(model.covered.into(), layers.into()))
            }
            _ => String::new(),
        },
        fraction: match model.layers {
            Some(layers) if layers > 0 => (model.covered as f32 / layers as f32).min(1.0),
            _ => 0.0,
        },
        state,
        state_kind,
        speed: model.tokens_per_second.map_or_else(String::new, |tps| {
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

/// A model with something on this PC's disk, as the Downloads screen lists it.
#[derive(Debug, Clone, PartialEq)]
pub struct DiskRow {
    pub id: String,
    pub name: String,
    pub size: String,
    /// What it is when it is not the whole model, or that it is in use.
    pub note: String,
    pub can_delete: bool,
    /// This PC can be pinned to it.
    pub can_pin: bool,
}

/// What is on this PC: a row per model and what they all take, empty for nothing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DiskView {
    pub rows: Vec<DiskRow>,
    pub total: String,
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
        // Its share is some layers: that is done, not half a download.
        (_, "parcial" | "cliente") if !model.local_layers.is_empty() => (
            fill(
                &tr("Ready: you have layers {}"),
                &[&layer_runs(model.local_layers.iter().map(String::as_str))],
            ),
            StateKind::Ready,
        ),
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

/// Why the node does not answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Down {
    Stopped,
    /// Starting, or not answering yet.
    Silent,
}

/// What this PC serves by the person's wish, and whether it could lend itself.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Duty {
    /// The model it is pinned to.
    pub pinned: Option<String>,
    /// The model on loan, and the seconds left.
    pub loan: Option<(String, u64)>,
    /// The node runs and shares: a loan would be served.
    pub can_lend: bool,
    /// The node has just started, or started over: what it serves is not known yet.
    pub settling: bool,
    /// The models the node is already bringing (see [`node_fetching`]).
    pub fetching: BTreeSet<String>,
    /// The node has not got the model on loan up yet: it is switching to it.
    pub loading: bool,
    /// A question to the model on loan is being answered: its time does not run.
    pub in_use: bool,
    /// The node does not answer: what is known of the models is old.
    pub down: Option<Down>,
    /// This PC may download model pieces.
    pub download: bool,
    /// The catalogue has had long enough to come: a question does not wait for it any more.
    pub catalogue_overdue: bool,
    /// The models held whole by the PCs a question may reach, when it may not
    /// reach the whole network.
    pub allowed: Option<BTreeSet<String>>,
    /// The node said it is ready after the status in hand was written.
    pub just_ready: bool,
}

impl Duty {
    /// Whether this PC serves `id` because the person wants it to.
    pub fn serves(&self, id: &str) -> bool {
        self.pinned.as_deref() == Some(id) || self.loan.as_ref().is_some_and(|(lent, _)| lent == id)
    }

    /// Whether the PCs a question may reach serve `model` whole.
    fn covered(&self, model: &LibraryModel) -> bool {
        model.network_covers
            && (self.allowed.as_ref()).is_none_or(|allowed| allowed.contains(&model.id))
    }

    /// Whether this PC may already be getting `id` to serve it: too soon to say nobody does.
    pub fn may_be_getting(&self, id: &str) -> bool {
        self.settling || self.fetching.contains(id)
    }
}

/// The models with something of their own on this PC's disk.
pub fn disk_view(library: &Library, duty: &Duty) -> DiskView {
    let here = || library.models.iter().filter(|m| m.disk_bytes.bytes > 0);
    let rows: Vec<DiskRow> = here()
        .map(|model| {
            let part = !matches!(model.status.as_str(), "listo" | "en disco");
            let pinned = duty.pinned.as_deref() == Some(model.id.as_str());
            let partial = match (part, model.local_layers.is_empty()) {
                (true, true) => tr("only a part"),
                (true, false) => fill(
                    &tr("only a part: layers {}"),
                    &[&model.local_layers.join(", ")],
                ),
                (false, _) => String::new(),
            };
            // Why there is no "Delete": the chat or the node uses it, or a download runs.
            let locked = if pinned {
                tr("pinned")
            } else if model.selected || duty.serves(&model.id) || !model.deletable {
                tr("in use")
            } else if library.download.running {
                tr("a download is running")
            } else {
                String::new()
            };
            let can_delete = locked.is_empty();
            let note = [partial, locked]
                .into_iter()
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join(" · ");
            DiskRow {
                id: model.id.clone(),
                name: model.label.clone(),
                size: gib(&model.disk_bytes),
                note,
                can_delete,
                can_pin: !part && model.role != "draft" && !pinned,
            }
        })
        .collect();
    let total = here().map(|m| m.disk_bytes.bytes).sum();
    DiskView {
        total: if rows.is_empty() {
            String::new()
        } else {
            gib(&Memory { bytes: total })
        },
        rows,
    }
}

/// Where a model of the list stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineState {
    /// Whole on this PC.
    Here,
    Downloading,
    Missing,
}

/// A model of the Downloads screen.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelLine {
    pub id: String,
    pub name: String,
    pub size: String,
    pub note: String,
    pub state: LineState,
    /// 0 to 1, while it downloads.
    pub fraction: f32,
    pub can_delete: bool,
    pub can_pin: bool,
    pub can_get: bool,
    /// Why its download stopped, how to go on and the id to order again.
    pub reason: String,
    pub hint: String,
    pub resume: String,
}

/// One row per model, whatever the files it takes; and the stops that are no row's.
pub fn model_list(
    library: &Library,
    transfers: &TransfersView,
    duty: &Duty,
) -> (Vec<ModelLine>, Vec<TransferRow>) {
    let disk = disk_view(library, duty);
    let mut lines = Vec::new();
    for model in &library.models {
        let here = disk.rows.iter().find(|row| row.id == model.id);
        let mine = || transfers.rows.iter().filter(|t| t.model == model.id);
        let running =
            mine().find(|t| matches!(t.kind, TransferKind::Active | TransferKind::Queued));
        // Newest first: a stop that something finished after is an old story.
        let stopped = mine()
            .find(|t| matches!(t.kind, TransferKind::Stopped | TransferKind::Done))
            .filter(|t| t.kind == TransferKind::Stopped);
        if model.role == "draft" && here.is_none() && running.is_none() && stopped.is_none() {
            continue;
        }
        // With the node down the catalogue is old: what it says is coming, is not.
        let coming = model.downloading && duty.down.is_none();
        let state = if coming || running.is_some() {
            LineState::Downloading
        } else if matches!(model.status.as_str(), "listo" | "en disco") {
            LineState::Here
        } else {
            LineState::Missing
        };
        let stopped = stopped.filter(|_| state != LineState::Downloading);
        let text =
            |of: fn(&TransferRow) -> &String| stopped.map_or_else(String::new, |t| of(t).clone());
        let resume = text(|t| &t.resume);
        lines.push(ModelLine {
            id: model.id.clone(),
            name: model_name(&model.label).to_string(),
            size: here.map_or_else(|| size(&model.total), |row| row.size.clone()),
            note: here.map_or_else(String::new, |row| row.note.clone()),
            fraction: running.map_or((model.percent / 100.0) as f32, |t| t.fraction),
            can_delete: here.is_some_and(|row| row.can_delete),
            can_pin: here.is_some_and(|row| row.can_pin),
            // On the disk, it may still lack a small file that goes with it.
            can_get: (state == LineState::Missing
                || (model.status == "en disco"
                    && state == LineState::Here
                    && model.to_download.bytes > 0))
                && resume.is_empty()
                && !model.needs_network
                && !library.download.running,
            reason: text(|t| &t.reason),
            hint: text(|t| &t.hint),
            resume,
            state,
        });
    }
    let errors = (transfers.rows.iter())
        .filter(|t| t.kind == TransferKind::Stopped)
        .filter(|t| !lines.iter().any(|line| line.id == t.model))
        .cloned()
        .collect();
    (lines, errors)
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
    /// The model it brings to this PC; empty for what is no model's.
    pub model: String,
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
        "serving" => {
            let layers = layer_runs(row_layers(row));
            if layers.is_empty() {
                fill(&tr("Layers this node serves ({})"), &[&row.detail])
            } else if row.detail.ends_with(FROM_DISK) {
                let text = tr("Layers this node serves (layers {}, from disk)");
                fill(&text, &[&layers])
            } else {
                fill(&tr("Layers this node serves (layers {})"), &[&layers])
            }
        }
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
        model: match row.purpose.as_str() {
            "client" | "serving" => row.model.clone(),
            _ => String::new(),
        },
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
    let mut shown: Vec<&str> = Vec::new();
    let mut rows = Vec::new();
    for row in &downloads.rows {
        if of_one_model(row) {
            if shown.contains(&row.model.as_str()) {
                continue;
            }
            let group: Vec<&downloads::Row> = (downloads.rows.iter())
                .filter(|other| other.model == row.model && of_one_model(other))
                .collect();
            if let Some(one) = model_transfer(&group, downloads, library) {
                shown.push(&row.model);
                rows.push(one);
                continue;
            }
        }
        rows.push(transfer_row(row, library));
    }
    TransfersView {
        rows,
        banner: banner_text(&downloads.last),
        banner_warn: downloads.last.state == "failed",
        active: downloads.active,
    }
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
            name: fill(
                &tr("Programs without a key ({})"),
                &[&kind_name(&unknown.kind)],
            ),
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

/// One choice in the chat model selector: a name, whether it can be chosen and who can
/// run it. The words about it are only in `help`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatModelOption {
    pub id: String,
    pub label: String,
    /// Under the name: the model's stars (in Auto's row, of the model it picks now).
    pub sub: String,
    /// Said on hover and to screen readers.
    pub help: String,
    /// Green (`true`), red (`false`, cannot be chosen) or unknown.
    pub usable: Option<bool>,
    /// Who can run it: this PC, the network.
    pub pc: bool,
    pub net: bool,
    /// What choosing it would do, or why it cannot be chosen.
    pub outcome: String,
    /// The outcome, when the list is to show it: choosing changes something, or it
    /// cannot be chosen.
    pub note: String,
}

/// Whether this PC can run `model`: it fits, or it is whole on disk (disk mode).
fn pc_can(model: &LibraryModel) -> bool {
    !model.needs_network || matches!(model.status.as_str(), "listo" | "en disco")
}

/// Why a model cannot be chosen in a chat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Blocked {
    /// Nobody serves it and this PC is pinned to another.
    Pinned,
    /// Nobody serves it and this PC does not share, or its node is stopped.
    NotSharing,
    /// Nobody serves it and it does not fit whole on this PC.
    TooBig,
}

/// The one rule for the selector and the chat: a model can be chosen if the network serves
/// it whole, this PC serves it by wish, or this PC can take it (it fits and may be lent).
/// What the network only could run is not enough: nobody would take its layers. Nothing is
/// refused while it is too soon to say who serves what.
fn blocked(model: &LibraryModel, duty: &Duty) -> Option<Blocked> {
    let id = &model.id;
    if model.downloading || model.network_covers || duty.serves(id) || duty.may_be_getting(id) {
        None
    } else if duty.pinned.is_some() {
        Some(Blocked::Pinned)
    } else if !duty.can_lend {
        Some(Blocked::NotSharing)
    } else if model.needs_network {
        Some(Blocked::TooBig)
    } else {
        None
    }
}

/// The sentence for why `id` cannot be chosen; empty if it can, or if the node does not
/// answer and nobody can tell.
pub fn why_not(library: Option<&Library>, duty: &Duty, id: &str) -> String {
    let Some(model) = library_model(library, id).filter(|_| duty.down.is_none()) else {
        return String::new();
    };
    let name = model_name(&model.label);
    match blocked(model, duty) {
        None => String::new(),
        Some(Blocked::Pinned) => fill(
            &tr("Nobody is serving {} now, and this PC is pinned to {}."),
            &[
                &name,
                &name_of(library, duty.pinned.as_deref().unwrap_or_default()),
            ],
        ),
        Some(Blocked::NotSharing) => fill(
            &tr("Nobody is serving {} now, and this PC is not sharing or its node is stopped."),
            &[&name],
        ),
        Some(Blocked::TooBig) => fill(
            &tr("Nobody is serving {} now, and it does not fit whole on this PC."),
            &[&name],
        ),
    }
}

fn who_text(pc: bool, net: bool) -> String {
    match (pc, net) {
        (true, true) => tr("This PC and the network can run it"),
        (true, false) => tr("Only this PC can run it"),
        (false, true) => tr("Only the network can run it"),
        (false, false) => tr("Neither this PC nor the network can run it"),
    }
}

/// "Reasoning ★★☆☆ · Code no data · Agents no data".
fn stars_text(stars: Stars) -> String {
    let rating = |stars: Option<u8>| {
        stars.map_or_else(
            || tr("no data"),
            |n| {
                let n = usize::from(n.min(4));
                "★".repeat(n) + &"☆".repeat(4 - n)
            },
        )
    };
    [
        fill(&tr("Reasoning {}"), &[&rating(stars.reasoning)]),
        fill(&tr("Code {}"), &[&rating(stars.code)]),
        fill(&tr("Agents {}"), &[&rating(stars.agents)]),
    ]
    .join(" · ")
}

fn chat_model_option(library: &Library, duty: &Duty, model: &LibraryModel) -> ChatModelOption {
    let (pc, net) = (pc_can(model), model.network_can);
    let why = why_not(Some(library), duty, &model.id);
    let usable = why.is_empty();
    ChatModelOption {
        id: model.id.clone(),
        label: model_name(&model.label).to_string(),
        sub: stars_text(model.stars),
        // Only what the outcome does not say.
        help: match model_state(model) {
            _ if !usable => String::new(),
            (state, StateKind::Ready) => format!("{} · {state}", who_text(pc, net)),
            _ => who_text(pc, net),
        },
        usable: duty.down.is_none().then_some(usable),
        pc,
        net,
        outcome: model_outcome(library, duty, model),
        note: String::new(),
    }
}

/// What is left to download of the whole model.
pub fn missing_size(model: &LibraryModel) -> String {
    size(&Memory {
        bytes: model.total.bytes.saturating_sub(model.downloaded.bytes),
    })
}

/// The model the chat talks to: the one fixed for it, or the one Auto picks now.
pub fn chat_model_of<'a>(fixed: Option<&'a str>, status: Option<&'a Status>) -> Option<&'a str> {
    fixed.or_else(|| status?.model.chosen.as_deref().filter(|id| !id.is_empty()))
}

/// Which models of the catalogue see images.
pub fn sight(library: Option<&Library>, status: Option<&Status>) -> Sight {
    let seeing: Vec<_> = (library.into_iter())
        .flat_map(|library| &library.models)
        .filter(|m| m.images && m.role != "draft")
        .collect();
    // With images Auto may go to another model than without them.
    let pictured = (status.and_then(|s| s.model.chosen_images.as_deref()))
        .or_else(|| chat_model_of(None, status));
    Sight {
        listed: library.is_some(),
        auto: pictured.is_some_and(|id| seeing.iter().any(|m| m.id == id)),
        models: seeing.iter().map(|m| m.id.clone()).collect(),
        names: (seeing.iter())
            .map(|m| model_name(&m.label).to_string())
            .collect(),
    }
}

/// The Auto row, naming the model it picks now, with that model's stars.
fn auto_option(library: Option<&Library>, status: Option<&Status>) -> ChatModelOption {
    let picks = chat_model_of(None, status);
    let picked = picks.and_then(|id| library_model(library, id));
    let name = picked.map(|m| model_name(&m.label)).or(picks);
    ChatModelOption {
        id: "auto".into(),
        label: name.map_or_else(
            || tr("Auto"),
            |name| fill(&tr("{} · now {}"), &[&tr("Auto"), &name]),
        ),
        sub: picked.map_or_else(String::new, |m| stars_text(m.stars)),
        help: String::new(),
        usable: Some(true),
        pc: false,
        net: false,
        outcome: String::new(),
        note: String::new(),
    }
}

/// A row for a model known only by its id.
fn plain_option(id: &str) -> ChatModelOption {
    ChatModelOption {
        id: id.into(),
        label: id.into(),
        ..ChatModelOption::default()
    }
}

/// Chat model options: Auto first, then the catalogue (the draft is not a choice).
pub fn chat_model_options(
    library: Option<&Library>,
    status: Option<&Status>,
    fixed: Option<&str>,
    duty: &Duty,
) -> Vec<ChatModelOption> {
    let mut auto = auto_option(library, status);
    auto.outcome = auto_outcome(library, duty, status, fixed);
    if duty.down.is_some() {
        auto.usable = None;
    }
    let mut options = vec![auto];
    if let Some(library) = library {
        let choices = library.models.iter().filter(|m| m.role != "draft");
        options.extend(choices.map(|model| chat_model_option(library, duty, model)));
    } else if let Some(status) = status {
        for id in status
            .network
            .iter()
            .filter_map(|model| model.id.as_deref())
        {
            if options.iter().all(|option| option.id != id) {
                options.push(plain_option(id));
            }
        }
    }
    if let Some(fixed) = fixed
        && options.iter().all(|option| option.id != fixed)
    {
        options.push(plain_option(fixed));
    }
    for option in &mut options {
        option.note = row_note(duty, library, &option.outcome);
    }
    options
}

/// The closed selector: the chosen row, with the icons of who is serving it now.
pub fn chat_model_current(
    library: Option<&Library>,
    status: Option<&Status>,
    fixed: Option<&str>,
    duty: &Duty,
) -> ChatModelOption {
    let mut current = match fixed {
        None => auto_option(library, status),
        Some(id) => (library.zip(library_model(library, id))).map_or_else(
            || plain_option(id),
            |(library, model)| chat_model_option(library, duty, model),
        ),
    };
    let model = chat_model_of(fixed, status).and_then(|id| library_model(library, id));
    if fixed.is_none() {
        // Auto's pick may still be spreading over the network.
        current.usable = Some(model.is_none_or(|m| m.network_can || blocked(m, duty).is_none()));
    }
    (current.pc, current.net) = model.map_or((false, false), |m| (m.serving_here, m.serving_net));
    if duty.down.is_some() {
        // Who served it is old news.
        (current.pc, current.net, current.usable) = (false, false, None);
    }
    current.help = down_text(duty).unwrap_or_else(|| match (current.pc, current.net) {
        (true, true) => tr("Served now by this PC and the network"),
        (true, false) => tr("Served now by this PC"),
        (false, true) => tr("Served now by the network"),
        (false, false) => tr("Nobody is serving it now"),
    });
    current
}

/// The sentence for a model the network can run but has not spread yet.
pub fn missing_layers(library: Option<&Library>, id: &str) -> String {
    match library_model(library, id) {
        Some(m) if m.needs_network && m.network_can && m.layers_covered < m.layers => fill(
            &tr("The network serves {} of {} layers of {}: the rest are still missing."),
            &[&m.layers_covered, &m.layers, &model_name(&m.label)],
        ),
        _ => String::new(),
    }
}

/// What the chat asks before getting a model that is not on this PC.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DownloadQuestion {
    pub title: String,
    pub text: String,
    /// The whole model can be downloaded: this PC can run it.
    pub download: bool,
    /// It can be asked over the network with only the client part.
    pub network: bool,
    /// Only a file it needs to work here is missing: it is downloaded before asking.
    pub file: bool,
}

pub fn download_question(
    library: Option<&Library>,
    duty: &Duty,
    id: &str,
) -> Option<DownloadQuestion> {
    let model = library_model(library, id)?;
    match chat_model_step(library, duty, id) {
        ChatModelStep::Ask => {}
        ChatModelStep::File => {
            let name = model_name(&model.label);
            return Some(DownloadQuestion {
                title: tr("A file is missing"),
                text: fill(
                    &tr("{} still needs a download of {} to work in IAMule."),
                    &[&name, &size(&model.to_download)],
                ),
                file: true,
                ..DownloadQuestion::default()
            });
        }
        _ => return None,
    }
    let (fits, covered) = (!model.needs_network, duty.covered(model));
    let whole = missing_size(model);
    let client = size(&model.lacking_bytes);
    let text = match (fits, covered) {
        (true, true) => fill(
            &tr(
                "The network covers it all. Asking over the network needs only {}. Downloading it whole takes {} and you help serve it.",
            ),
            &[&client, &whole],
        ),
        (false, true) => fill(
            &tr(
                "This PC cannot run it, but the network covers it all. Asking over the network needs {}.",
            ),
            &[&client],
        ),
        _ => fill(&tr("Downloading it takes {}."), &[&whole]),
    };
    Some(DownloadQuestion {
        title: fill(&tr("{} is not on this PC"), &[&model_name(&model.label)]),
        text,
        download: fits,
        network: covered,
        file: false,
    })
}

/// The name of `id` in the library, or the id itself.
pub(crate) fn name_of<'a>(library: Option<&'a Library>, id: &'a str) -> &'a str {
    library_model(library, id).map_or(id, |model| model_name(&model.label))
}

/// The notice of an older app's pin to `id` that was taken back to Auto.
pub fn unpinned_text(library: Option<&Library>, id: &str) -> String {
    fill(
        &tr("This PC was pinned to {} and is back in Auto."),
        &[&name_of(library, id)],
    )
}

/// The models this PC serves now, other than `id`, as a person reads them.
fn served_besides(library: &Library, id: &str) -> String {
    let names: Vec<&str> = (library.models.iter())
        .filter(|m| m.serving_here && m.role != "draft" && m.id != id)
        .map(|m| model_name(&m.label))
        .collect();
    names.join(", ")
}

/// What it takes to download before `model` can be asked (step `Ask`).
fn ask_size(model: &LibraryModel) -> String {
    if model.network_covers {
        size(&model.lacking_bytes)
    } else {
        missing_size(model)
    }
}

/// What is said of every model while the node does not answer.
pub fn down_text(duty: &Duty) -> Option<String> {
    Some(match duty.down? {
        Down::Stopped => tr("Your node is stopped: start it to ask"),
        Down::Silent => tr("Your node is not answering yet: wait a moment to ask"),
    })
}

/// Who serves a model whose layers are all served now.
fn served_text(model: &LibraryModel) -> String {
    match (model.serving_here, model.serving_net) {
        (true, false) => tr("Your PC already serves it"),
        (true, true) => tr("Ready: your PC and the network serve it between them"),
        (false, _) => tr("Ready: the network serves it. Your PC does not change"),
    }
}

/// What choosing `model` in a chat does, in one sentence. It follows the same steps as
/// the chat itself: see [`chat_model_step`].
pub fn model_outcome(library: &Library, duty: &Duty, model: &LibraryModel) -> String {
    if let Some(down) = down_text(duty) {
        return down;
    }
    let id = &model.id;
    match blocked(model, duty) {
        Some(Blocked::Pinned) => {
            let pinned = duty.pinned.as_deref().unwrap_or_default();
            return fill(
                &tr("Not available: your PC is pinned to {} and nobody serves it"),
                &[&name_of(Some(library), pinned)],
            );
        }
        Some(Blocked::NotSharing) => {
            return tr("Not available: your PC is not sharing or is stopped, and nobody serves it");
        }
        Some(Blocked::TooBig) => {
            return tr("Not available: it does not fit on your PC and nobody serves it");
        }
        None => {}
    }
    if model.downloading {
        return tr("It is downloading");
    }
    if duty.pinned.as_deref() == Some(id) {
        return if model.serving_here {
            tr("Your PC is pinned to it and already serves it")
        } else {
            tr("Your PC is pinned to it")
        };
    }
    if duty.serves(id) && duty.loading {
        return tr("Your PC is loading it");
    }
    let covered = model.network_covers;
    if duty.serves(id) && model.serving_here {
        return if covered {
            served_text(model)
        } else {
            tr("Your PC already serves it")
        };
    }
    if !covered && duty.fetching.contains(id) {
        return tr("Your PC is downloading it");
    }
    match chat_model_step(Some(library), duty, id) {
        ChatModelStep::File => fill(
            &tr("A file is missing: {} to download. You will be asked first"),
            &[&size(&model.to_download)],
        ),
        ChatModelStep::Ask if covered => {
            let line = match (model.serving_here, model.serving_net) {
                (true, false) => tr(
                    "Your PC already serves it. Asking takes a download of {}. You will be asked first",
                ),
                (true, true) => tr(
                    "Your PC and the network serve it. Asking takes a download of {}. You will be asked first",
                ),
                (false, _) => tr(
                    "The network serves it. Asking takes a download of {}. You will be asked first",
                ),
            };
            fill(&line, &[&ask_size(model)])
        }
        ChatModelStep::Ask => fill(
            &tr("It has to be downloaded: {}. You will be asked first"),
            &[&ask_size(model)],
        ),
        _ if covered => served_text(model),
        _ if duty.settling => tr("Checking who serves it…"),
        // Also a loan the node has not taken up.
        step if step == ChatModelStep::Lend || (duty.serves(id) && duty.can_lend) => {
            match served_besides(library, id) {
                other if other.is_empty() => tr("Your PC will load it while you use it"),
                other => fill(
                    &tr("Your PC will load it and stop serving {} while you use it"),
                    &[&other],
                ),
            }
        }
        _ => String::new(),
    }
}

/// The line of a row of the list: nothing when choosing it changes nothing (the colour
/// and the icons already say it is ready), nor when the node does not answer, which is
/// said once above.
fn row_note(duty: &Duty, library: Option<&Library>, outcome: &str) -> String {
    let quiet = duty.down.is_some()
        || library.is_some_and(|library| {
            library
                .models
                .iter()
                .any(|model| outcome == served_text(model))
        })
        || [
            tr("Your PC already serves it"),
            tr("Your PC is pinned to it and already serves it"),
            tr("Your PC is pinned to it"),
            tr("Ready: IAMule picks the model. Your PC does not change"),
        ]
        .iter()
        .any(|nothing| outcome == nothing);
    match quiet {
        true => String::new(),
        false => outcome.to_string(),
    }
}

/// What choosing Auto does in a chat that has `fixed` now.
fn auto_outcome(
    library: Option<&Library>,
    duty: &Duty,
    status: Option<&Status>,
    fixed: Option<&str>,
) -> String {
    if let Some(down) = down_text(duty) {
        return down;
    }
    if let Some(pinned) = &duty.pinned {
        return fill(
            &tr("Auto uses {} while your PC is pinned to it"),
            &[&name_of(library, pinned)],
        );
    }
    if fixed.is_some() && fixed == duty.loan.as_ref().map(|(id, _)| id.as_str()) {
        return tr("Your PC goes back to Auto");
    }
    let waited = auto_wait(library, duty, status, || duty.download);
    match library.zip(waited.and_then(|id| library_model(library, &id))) {
        Some((library, model)) => model_outcome(library, duty, model),
        None => tr("Ready: IAMule picks the model. Your PC does not change"),
    }
}

/// What the app knows of this PC and the network for the two lines over the chat.
#[derive(Clone, Copy)]
pub struct Now<'a> {
    pub library: Option<&'a Library>,
    pub status: Option<&'a Status>,
    /// The node is not running.
    pub stopped: bool,
    pub api_up: bool,
}

/// The name of a model the node announces, as the selector says it.
fn announced_name<'a>(now: Now<'a>, announced: &'a str) -> &'a str {
    let id = (now.status)
        .and_then(|s| s.network.iter().find(|m| m.name == announced))
        .and_then(|m| m.id.as_deref());
    id.and_then(|id| library_model(now.library, id))
        .map_or_else(|| model_name(announced), |m| model_name(&m.label))
}

/// Whether the ranges of layers together reach all `layers` of a model.
fn all_layers<'a>(ranges: impl Iterator<Item = &'a (u32, u32)>, layers: u32) -> bool {
    let mut ranges: Vec<_> = ranges.collect();
    ranges.sort();
    let reached = ranges.iter().fold(0, |reached, &&(start, end)| {
        if start <= reached {
            reached.max(end)
        } else {
            reached
        }
    });
    reached >= layers
}

/// What this node serves now: the model, and "serving X" or "serving part of X".
fn served_now<'a>(now: Now<'a>) -> Option<(&'a str, String)> {
    let layers = &now.status?.nodes.local.layers;
    let held = (layers.iter()).find(|l| !l.tramos.is_empty() || !l.disk.is_empty())?;
    let part = (now.status?.network.iter())
        .find(|m| m.name == held.model)
        .and_then(|m| {
            let local = m.nodes.iter().find(|n| n.local)?;
            Some(!all_layers(
                local.serving.iter().chain(&local.disk),
                m.layers?,
            ))
        })
        .unwrap_or(false);
    let name = announced_name(now, &held.model);
    let said = if part {
        tr("serving part of {}")
    } else {
        tr("serving {}")
    };
    Some((name, fill(&said, &[&name])))
}

/// What this PC answers with while it gets the next model ready; `None` if it
/// prepares nothing. Nothing waits for it: the chat goes on as before.
fn preparing_state(now: Now) -> Option<String> {
    let preparing = now.status?.preparing.as_ref()?;
    let serving = announced_name(now, &preparing.serving);
    let next = announced_name(now, &preparing.model);
    Some(if preparing.ready {
        fill(
            &tr("answering with {} · {} ready; it will switch at a quiet moment"),
            &[&serving, &next],
        )
    } else if preparing.total_bytes == 0 {
        fill(&tr("answering with {} · preparing {}"), &[&serving, &next])
    } else {
        // With every byte here it is still not done until it says so.
        let percent = percent(preparing.done_bytes, preparing.total_bytes).min(99);
        fill(
            &tr("answering with {} · preparing {}, {} %"),
            &[&serving, &next, &percent],
        )
    })
}

/// The library id of the model being prepared.
pub fn preparing_id<'a>(
    library: Option<&'a Library>,
    status: Option<&'a Status>,
) -> Option<&'a str> {
    let status = status?;
    let preparing = status.preparing.as_ref()?;
    let announced = &preparing.model;
    // By name only if the node does not say which of the catalogue it is.
    (preparing.id.as_deref())
        .or_else(|| {
            (status.network.iter())
                .find(|m| &m.name == announced)
                .and_then(|m| m.id.as_deref())
        })
        .or_else(|| {
            let found =
                (library?.models.iter()).find(|m| model_name(&m.label) == model_name(announced))?;
            Some(found.id.as_str())
        })
}

/// What this PC is doing now.
fn pc_state(now: Now, duty: &Duty, phase: Option<&Startup>) -> String {
    let loading = |name: &str| fill(&tr("loading {}…"), &[&name]);
    match phase {
        Some(Startup::Switching) => return tr("changing models…"),
        Some(Startup::Loading { model, .. } | Startup::Warming { model }) => {
            let name = announced_name(now, model);
            // It already serves that one: the phase is behind.
            return match served_now(now) {
                Some((held, said)) if held == name && now.api_up && !duty.loading => said,
                _ => loading(name),
            };
        }
        _ => {}
    }
    if let Some((lent, _)) = duty.loan.as_ref().filter(|_| duty.loading) {
        return loading(name_of(now.library, lent));
    }
    if !now.api_up {
        return tr("starting…");
    }
    if let Some(preparing) = preparing_state(now) {
        return preparing;
    }
    if let Some((_, serving)) = served_now(now) {
        return serving;
    }
    match phase {
        // The status is older than the node: what it serves is not said yet.
        Some(Startup::Ready) if duty.just_ready => tr("ready"),
        Some(Startup::Starting) => tr("starting…"),
        Some(Startup::Reviewing) => tr("reviewing your models…"),
        Some(Startup::Downloading) => tr("downloading a model…"),
        Some(Startup::Nothing { why }) => match why {
            Idle::NotSharing => tr("not sharing: serving no model"),
            Idle::NoDownload => tr("not allowed to download: serving no model"),
            Idle::NothingToTake => {
                tr("serving no model: the network covers it or there is no room here")
            }
        },
        _ if duty.settling => tr("checking…"),
        _ => tr("serving no model"),
    }
}

/// "Your PC: Auto · serving X": pinned, loaded for a chat or in Auto, and what it is doing.
pub fn this_pc_line(now: Now, duty: &Duty, phase: Option<&Startup>) -> String {
    let state = if now.stopped {
        tr("node stopped")
    } else {
        pc_state(now, duty, phase)
    };
    let said = match (&duty.pinned, loaded_for_chat(now.library, duty)) {
        (Some(pinned), _) => {
            let wish = fill(&tr("pinned to {}"), &[&name_of(now.library, pinned)]);
            format!("{wish} · {state}")
        }
        (None, Some((why, back))) => {
            let lent = duty.loan.as_ref().map(|(id, _)| id.as_str());
            let name = name_of(now.library, lent.unwrap_or_default());
            // That it serves the model just named goes without saying.
            if state == fill(&tr("serving {}"), &[&name]) {
                format!("{why} · {back}")
            } else {
                format!("{why} · {state} · {back}")
            }
        }
        (None, None) => format!("{} · {state}", tr("Auto")),
    };
    fill(&tr("Your PC: {}"), &[&said])
}

/// One model of the network and how many PCs hold it; `None` if nobody does.
fn network_entry(now: Now, model: &NetworkModel) -> Option<String> {
    let holds = |n: &&NodeShare| !n.serving.is_empty() || !n.disk.is_empty();
    let holders: Vec<&NodeShare> = model.nodes.iter().filter(holds).collect();
    // Only the catalogue's models: any node can announce any name.
    let name = name_of(now.library, model.id.as_deref()?);
    let loading = || Some(fill(&tr("{} (loading)"), &[&name]));
    if model.state == NetworkState::Loading {
        return loading();
    }
    if holders.is_empty() {
        let taking = model.nodes.iter().any(|n| !n.loading.is_empty());
        return taking.then(loading).flatten();
    }
    if model.state == NetworkState::Missing {
        return Some(fill(&tr("{} (incomplete)"), &[&name]));
    }
    let (count, local) = (holders.len(), holders.iter().any(|n| n.local));
    let mut who = match (count, local) {
        (1, true) => tr("only yours"),
        (_, true) => fill(&tr("{} PCs, counting yours"), &[&count]),
        (_, false) => tr_n("{} PC", "{} PCs", count as u64),
    };
    let in_parts = count > 1
        && model.layers.is_some_and(|layers| {
            !(holders.iter()).any(|n| all_layers(n.serving.iter().chain(&n.disk), layers))
        });
    if in_parts {
        who = fill(&tr("in parts across {}"), &[&who]);
    }
    Some(format!("{name} ({who})"))
}

/// "The network: X (1 PC) · Y (2 PCs, counting yours)".
pub fn network_line(now: Now, internet: bool) -> String {
    let said = if now.stopped {
        tr("no data while your node is stopped")
    } else {
        match now.status.filter(|_| now.api_up) {
            None => tr("checking…"),
            Some(status) if status.nodes.connected_count() == 0 => tr("no other PC connected"),
            Some(status) => join_or(
                (status.network.iter())
                    .filter_map(|model| network_entry(now, model))
                    .collect(),
                &tr("nobody serves a model now"),
            ),
        }
    };
    let line = if internet {
        tr("The network: {}")
    } else {
        tr("The network (local only): {}")
    };
    fill(&line, &[&said])
}

/// How a model loaded for a chat is said: which and why, then when this PC is back in Auto.
fn loaded_for_chat(library: Option<&Library>, duty: &Duty) -> Option<(String, String)> {
    let (id, left) = duty.loan.as_ref()?;
    let why = fill(
        &tr("{}, because you chose it in a chat"),
        &[&name_of(library, id)],
    );
    let back = if duty.in_use {
        tr("back to Auto once you stop using it")
    } else {
        fill(&tr("back to Auto in {} min"), &[&left.div_ceil(60)])
    };
    Some((why, back))
}

/// `0..19` as a person reads it, "0 to 18"; several runs joined.
fn layer_runs<'a>(ranges: impl IntoIterator<Item = &'a str>) -> String {
    let mut runs: Vec<String> = Vec::new();
    for (start, end) in ranges.into_iter().filter_map(parse_range) {
        let run = fill(
            &tr("{} to {}"),
            &[&start, &end.saturating_sub(1).max(start)],
        );
        if !runs.contains(&run) {
            runs.push(run);
        }
    }
    runs.join(", ")
}

/// How the node says that it runs those layers from disk.
const FROM_DISK: &str = " (from disk)";

/// The layers a row of the node's pieces says it is for (`layers 0..19 and 30..36`).
fn row_layers(row: &downloads::Row) -> impl Iterator<Item = &str> {
    let layers = row.detail.strip_prefix("layers ").unwrap_or("");
    layers.trim_end_matches(FROM_DISK).split(" and ")
}

fn moving(row: &downloads::Row) -> bool {
    !matches!(row.state.as_str(), "done" | "stopped")
}

/// What a node's take of `id` moves now: its pieces on disk out of all of them, so that
/// one batch of layers after another does not start the bar over, and the layers it is
/// on. `None` without a take under way, or with an API that does not say the sizes.
fn node_take(
    library: Option<&Library>,
    downloads: Option<&downloads::Downloads>,
    id: &str,
) -> Option<(u64, u64, String)> {
    let model = library_model(library, id)?;
    let total = model.pieces_total_bytes.bytes;
    let mut taking = (downloads?.rows.iter())
        .filter(|row| row.model == id && row.purpose == "serving" && row.kind == "pieces")
        .filter(|row| moving(row))
        .peekable();
    if total == 0 || model.downloading || taking.peek().is_none() {
        return None;
    }
    let layers = layer_runs(taking.flat_map(row_layers));
    Some((model.pieces_bytes.bytes.min(total), total, layers))
}

/// `done` of `total`, in whole percent; 0 of nothing.
fn percent(done: u64, total: u64) -> u64 {
    // Rounded down, so it is not 100 before all is done.
    let parts = u128::from(done.min(total)) * 100;
    parts.checked_div(u128::from(total)).unwrap_or(0) as u64
}

fn fraction_of(done: u64, total: u64) -> f32 {
    if total == 0 {
        0.0
    } else {
        (done as f64 / total as f64).clamp(0.0, 1.0) as f32
    }
}

/// The line and the fraction of the download of `id` while there is one, from the
/// transfers (they count bytes as they arrive); from the catalogue without them.
pub fn chat_progress(
    library: Option<&Library>,
    downloads: Option<&downloads::Downloads>,
    id: &str,
) -> Option<(String, f32)> {
    let model = library_model(library, id);
    let name = model.map_or(id, |m| model_name(&m.label));
    if let Some((done, total, layers)) = node_take(library, downloads, id) {
        let sizes = [size_text(done), size_text(total)];
        let line = if layers.is_empty() {
            fill(&tr("{}: {} of {}"), &[&name, &sizes[0], &sizes[1]])
        } else {
            fill(
                &tr("{}: {} of {} · downloading layers {}"),
                &[&name, &sizes[0], &sizes[1], &layers],
            )
        };
        return Some((line, fraction_of(done, total)));
    }
    let rows = || {
        (downloads.into_iter().flat_map(|d| &d.rows))
            .filter(|row| row.model == id && row.state != "stopped")
    };
    // When what is moving now began: rows finished before are of an earlier download.
    let since = (rows().filter(|row| row.state != "done"))
        .map(|row| row.started)
        .min();
    let (done, total) = if let Some(since) = since {
        rows()
            .filter(|row| row.state != "done" || row.updated >= since)
            .fold((0, 0), |(done, total), row| {
                (done + row.done, total + row.total)
            })
    } else {
        let model = model.filter(|m| m.downloading)?;
        (model.downloaded.bytes, model.total.bytes)
    };
    let fraction = f64::from(fraction_of(done, total));
    let line = fill(
        &tr("Downloading {} · {} % · {} of {}"),
        &[
            &name,
            &decimal((fraction * 100.0).floor(), 0),
            &size_text(done),
            &size_text(total),
        ],
    );
    Some((line, fraction as f32))
}

/// Which rows of the Downloads screen are one bar: those of a model, not stopped.
fn of_one_model(row: &downloads::Row) -> bool {
    !row.model.is_empty()
        && matches!(row.purpose.as_str(), "client" | "serving")
        && matches!(row.kind.as_str(), "file" | "pieces")
        && row.state != "stopped"
}

/// The one row of a model's downloads, `None` if they stay as they are: a single file of a
/// client is its own row, and so is what the library knows nothing of.
fn model_transfer(
    rows: &[&downloads::Row],
    downloads: &Downloads,
    library: Option<&Library>,
) -> Option<TransferRow> {
    let model = library_model(library, &rows.first()?.model)?;
    let serving = rows.iter().any(|row| row.purpose == "serving");
    let measured = serving && model.pieces_total_bytes.bytes > 0;
    if !measured && (serving || rows.len() < 2) {
        return None;
    }
    let lead = rows.iter().find(|row| moving(row)).unwrap_or(&rows[0]);
    let mut shown = transfer_row(lead, library);
    shown.title = model_name(&model.label).to_string();
    let active = rows.iter().any(|row| moving(row));
    if let Some((done, total, layers)) = node_take(library, Some(downloads), &model.id) {
        let sizes = [size_text(done), size_text(total)];
        shown.progress = if layers.is_empty() {
            fill(&tr("{} of {}"), &[&sizes[0], &sizes[1]])
        } else {
            fill(
                &tr("{} of {} · downloading layers {}"),
                &[&sizes[0], &sizes[1], &layers],
            )
        };
        shown.fraction = fraction_of(done, total);
    } else if active {
        // Rows ended before what moves now began are of an earlier download.
        let since = rows.iter().filter(|r| moving(r)).map(|r| r.started).min()?;
        let (done, total) = (rows.iter())
            .filter(|row| moving(row) || row.updated >= since)
            .fold((0, 0), |(d, t), row| (d + row.done, t + row.total));
        shown.progress = fill(&tr("{} of {}"), &[&size_text(done), &size_text(total)]);
        shown.fraction = fraction_of(done, total);
    } else {
        let part = measured && model.pieces_bytes.bytes < model.pieces_total_bytes.bytes;
        let served = layer_runs(model.local_layers.iter().map(String::as_str));
        let layers = if served.is_empty() {
            layer_runs(rows.iter().flat_map(|row| row_layers(row)))
        } else {
            served
        };
        shown.progress = if part && !layers.is_empty() {
            fill(&tr("Ready: you have layers {}"), &[&layers])
        } else {
            let total = if measured {
                model.pieces_total_bytes.bytes
            } else {
                rows.iter().map(|row| row.total).sum()
            };
            fill(&tr("{} of {}"), &[&size_text(total), &size_text(total)])
        };
        shown.fraction = 1.0;
    }
    Some(shown)
}

/// Whether [`chat_progress`] may have something to say of any model.
pub fn anything_downloading(
    library: Option<&Library>,
    downloads: Option<&downloads::Downloads>,
) -> bool {
    (downloads.into_iter().flat_map(|d| &d.rows))
        .any(|row| !matches!(row.state.as_str(), "done" | "stopped"))
        || library.is_some_and(|l| l.models.iter().any(|m| m.downloading))
}

/// The model whose download the chat speaks of: its own, or for an Auto chat whose
/// pick is not downloading, the one that is. Never, in Auto, the one being
/// `preparing`: another answers meanwhile.
pub fn downloading_id(
    library: Option<&Library>,
    downloads: Option<&downloads::Downloads>,
    picked: Option<&str>,
    auto: bool,
    preparing: Option<&str>,
) -> Option<String> {
    let picked = picked.filter(|id| !auto || preparing != Some(*id));
    let busy = |id: &str| chat_progress(library, downloads, id).is_some();
    if !auto || picked.is_some_and(busy) {
        return picked.map(str::to_string);
    }
    let moving = (downloads.into_iter().flat_map(|d| &d.rows))
        .filter(|row| matches!(row.purpose.as_str(), "client" | "serving"))
        .filter(|row| !matches!(row.state.as_str(), "done" | "stopped"))
        .filter(|row| preparing != Some(row.model.as_str()))
        .find(|row| library_model(library, &row.model).is_some())
        .map(|row| row.model.as_str());
    let ordered = || {
        let found =
            (library?.models.iter()).find(|m| m.downloading && preparing != Some(m.id.as_str()))?;
        Some(found.id.as_str())
    };
    moving.or_else(ordered).or(picked).map(str::to_string)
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

pub fn library_model<'a>(library: Option<&'a Library>, id: &str) -> Option<&'a LibraryModel> {
    library?.models.iter().find(|model| model.id == id)
}

/// Whether a chat can ask `id` now. Auto, an unknown model or an unknown library do not
/// wait: the node decides. A missing file is asked about first, and a model this PC is to
/// serve waits until the question takes the loan (when it is sent) and the node has it.
/// One that cannot be chosen does not wait: the answer says why.
pub fn chat_model_ready(library: Option<&Library>, duty: &Duty, id: &str) -> bool {
    let Some(model) = library_model(library, id) else {
        // With no catalogue yet and a node of ours, the question waits: sent now,
        // nobody would take the loan it may need.
        // Not for ever: a catalogue that does not come leaves it to the answer.
        return library.is_some() || duty.catalogue_overdue || !(duty.can_lend || duty.settling);
    };
    match step_by_state(model, duty, id) {
        ChatModelStep::File | ChatModelStep::Lend => false,
        ChatModelStep::Blocked => true,
        ChatModelStep::Nothing | ChatModelStep::Ask => {
            !model.downloading
                && match model.status.as_str() {
                    "listo" | "en disco" => {
                        duty.covered(model) || !(duty.loading && duty.serves(id))
                    }
                    "cliente" => model.nodes > 0 || duty.serves(id),
                    _ => false,
                }
        }
    }
}

/// What a chat's model needs before it can be asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatModelStep {
    /// Nothing to order: ready, unknown, already downloading, or waiting for the network
    /// to spread its layers.
    Nothing,
    /// It is not on this PC: ask the person before downloading anything.
    Ask,
    /// A file it needs to work here is missing: ask before downloading it.
    File,
    /// It is on this PC and nobody serves it: this PC serves it once a question is sent.
    Lend,
    /// It cannot be chosen (see [`why_not`]).
    Blocked,
}

pub fn chat_model_step(library: Option<&Library>, duty: &Duty, id: &str) -> ChatModelStep {
    let Some(model) = library_model(library, id) else {
        return ChatModelStep::Nothing;
    };
    match step_by_state(model, duty, id) {
        // Too soon to say who serves what: nothing is lent nor offered for download.
        ChatModelStep::Lend if duty.may_be_getting(id) => ChatModelStep::Nothing,
        // Layers of it on their way here do not hide the small download asking takes.
        ChatModelStep::Ask if duty.settling => ChatModelStep::Nothing,
        step => step,
    }
}

/// [`chat_model_step`] by what is known of the model, however new that knowledge is.
fn step_by_state(model: &LibraryModel, duty: &Duty, id: &str) -> ChatModelStep {
    if model.downloading {
        return ChatModelStep::Nothing;
    }
    if blocked(model, duty).is_some() {
        return ChatModelStep::Blocked;
    }
    let fits = !model.needs_network;
    match model.status.as_str() {
        "parcial" | "no disponible" if fits || model.network_covers => ChatModelStep::Ask,
        // With the client part and the layers out there, it is asked as it is: the node
        // of this PC is not told to take any.
        "cliente" if !duty.covered(model) && fits => ChatModelStep::Ask,
        "en disco" if model.to_download.bytes > 0 => ChatModelStep::File,
        // Covered by the network but not by the PCs allowed: this PC takes it too, if
        // it can without undoing what the person wished.
        "listo" | "en disco"
            if !duty.covered(model)
                && !duty.serves(id)
                && (!model.network_covers || (fits && duty.can_lend && duty.pinned.is_none())) =>
        {
            ChatModelStep::Lend
        }
        _ => ChatModelStep::Nothing,
    }
}

/// What to do with a chat that waits for a model, once its state changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FollowUp {
    /// Now it can be had: ask the person before downloading.
    Ask,
    Wait,
    /// Not this chat's any more, or nothing is left to ask.
    Drop,
}

pub fn follow_up(step: ChatModelStep, same_chat: bool, answered: bool) -> FollowUp {
    match step {
        _ if !same_chat => FollowUp::Drop,
        ChatModelStep::Ask | ChatModelStep::File if !answered => FollowUp::Ask,
        ChatModelStep::Ask | ChatModelStep::File | ChatModelStep::Nothing => FollowUp::Wait,
        // The loan is taken by the question itself, when it is sent.
        ChatModelStep::Lend | ChatModelStep::Blocked => FollowUp::Drop,
    }
}

/// Whether this PC's node is already bringing `id`: it is taking pieces of it, or a
/// transfer of it is running. Nobody is to be asked whether to download it then.
pub fn node_fetching(
    status: Option<&Status>,
    downloads: Option<&downloads::Downloads>,
    id: &str,
) -> bool {
    let taking = status.is_some_and(|status| {
        let named = (status.network.iter()).find(|m| m.id.as_deref() == Some(id));
        named.is_some_and(|named| {
            (status.nodes.local.layers.iter())
                .any(|l| l.model == named.name && !l.taking.is_empty())
        })
    });
    taking
        || (downloads.into_iter().flat_map(|d| &d.rows))
            .any(|row| row.model == id && !matches!(row.state.as_str(), "done" | "stopped"))
}

/// The model an Auto chat has to wait for: this PC lacks what asking it takes and the
/// node will not fetch it by itself (it does for a model it holds layers of, when it
/// may `download`).
pub fn auto_wait(
    library: Option<&Library>,
    duty: &Duty,
    status: Option<&Status>,
    download: impl FnOnce() -> bool,
) -> Option<String> {
    let id = chat_model_of(None, status)?;
    let model = library_model(library, id)?;
    let step = chat_model_step(library, duty, id);
    if step == ChatModelStep::File {
        return Some(id.to_string());
    }
    let lacks = matches!(model.status.as_str(), "parcial" | "no disponible");
    if !lacks || (model.serving_here && download()) {
        return None;
    }
    // While it is too soon to say what to do, the question waits.
    (model.downloading || duty.may_be_getting(id) || step == ChatModelStep::Ask)
        .then(|| id.to_string())
}

/// What the wait of a chat says. Once a question was sent (`asked`) for a model this PC
/// is getting ready, it is named; else [`prepare_progress`].
pub fn waiting_text(
    library: Option<&Library>,
    duty: &Duty,
    id: &str,
    asked: bool,
) -> Option<String> {
    let model = library_model(library, id)?;
    let here = model.downloading || (duty.serves(id) && !duty.covered(model));
    // Downloading what takes asking it over the network: this PC is not to serve it.
    let asks =
        model.downloading && !duty.serves(id) && (model.network_covers || model.needs_network);
    let line = if asks {
        tr("Downloading what is needed to ask {}…")
    } else {
        tr("Preparing {} on your PC…")
    };
    (asked && here).then(|| fill(&line, &[&model_name(&model.label)]))
}

/// The wait of a queued question that wants another model than the one before.
pub fn next_model_text(library: Option<&Library>, id: &str) -> Option<String> {
    let model = library_model(library, id)?;
    let line = tr("The next question uses {}: preparing it…");
    Some(fill(&line, &[&model_name(&model.label)]))
}

/// What the chats list says of a chat; empty for nothing.
pub fn mark_text(mark: Option<Mark>) -> String {
    match mark {
        Some(Mark::Writing) => tr("writing"),
        Some(Mark::NewAnswer) => tr("new answer"),
        Some(Mark::Waiting) => tr("waiting"),
        None => String::new(),
    }
}

/// [`mark_text`] as the chats list draws it.
pub fn mark_state(mark: Option<Mark>) -> i32 {
    match mark {
        None => 0,
        Some(Mark::Writing) => 1,
        Some(Mark::Waiting) => 2,
        Some(Mark::NewAnswer) => 3,
    }
}

/// The computers drawn over the chat, and how many this one sees, itself included:
/// whether each of a few, those at work first, holds layers of `model`. With no model
/// to look for, or one nobody announces, of any.
pub fn computers(status: Option<&Status>, model: Option<&str>) -> (Vec<bool>, usize) {
    const SHOWN: usize = 3;
    let Some(status) = status else {
        return (Vec::new(), 0);
    };
    let announced = status
        .network
        .iter()
        .find(|m| model.is_some() && m.id.as_deref() == model);
    let works = |node: &NodeStatus| match announced {
        Some(model) => {
            (model.nodes.iter()).any(|share| share.peer == node.peer && !share.serving.is_empty())
        }
        None => node.layers.iter().any(|layers| !layers.tramos.is_empty()),
    };
    let total = 1 + status.nodes.connected_count();
    let mut at_work: Vec<bool> = std::iter::once(&status.nodes.local)
        .chain(&status.nodes.peers)
        .map(works)
        .collect();
    at_work.resize(total, false);
    if total > SHOWN {
        at_work.sort_by_key(|working| !working);
        at_work.truncate(SHOWN);
    }
    (at_work, total)
}

/// Whether what the wait for `id` says is a load or a download on this PC, and not the
/// network spreading layers or a question that waits for the person.
pub fn prepare_loads(library: Option<&Library>, duty: &Duty, id: &str) -> bool {
    let Some(model) = library_model(library, id) else {
        return false;
    };
    let asking = matches!(
        chat_model_step(library, duty, id),
        ChatModelStep::Ask | ChatModelStep::File
    );
    model.downloading
        || (!asking && (model.status == "en disco" || (duty.serves(id) && !duty.covered(model))))
}

/// What is happening to a model the chat waits for, from the real state.
pub fn prepare_progress(library: Option<&Library>, id: &str) -> String {
    let Some(model) = library_model(library, id) else {
        return String::new();
    };
    match model.status.as_str() {
        // The progress line says the download.
        _ if model.downloading => String::new(),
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

/// The graphics card of this PC as the node names it; empty while unknown.
pub fn gpu_text(status: Option<&Status>) -> String {
    status
        .map(|s| s.nodes.local.device.as_str())
        .filter(|device| *device != "unknown")
        .unwrap_or_default()
        .to_string()
}

/// The network version the node speaks, and a newer one seen; empty while unknown.
pub fn network_version(status: Option<&Status>) -> String {
    let versions = status.map(|s| &s.versions);
    versions
        .filter(|v| !v.network.is_empty())
        .map_or_else(String::new, |v| match &v.newer_network {
            Some(newer) => fill(&tr("{} (update: {})"), &[&v.network, newer]),
            None => v.network.clone(),
        })
}

/// Characters from which an answer without code is worth keeping in a file.
const SAVEABLE_CHARS: usize = 200;

/// Whether an answer can be saved to a file: a whole one, long or with code.
pub fn saveable(message: &Message) -> bool {
    message.role == "assistant"
        && !message.cut
        && !message.looped
        && !message.interrupted
        && (message.content.contains("```") || message.content.chars().count() >= SAVEABLE_CHARS)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::Route;
    use crate::i18n::{decimal_in, tr_in};
    use crate::status::{ModelPieces, NodeShare, Progress, Reviewing};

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
    fn auto_sees_by_the_model_it_picks_for_pictures() {
        let mut library = library_fixture();
        for model in &mut library.models {
            model.images = false;
        }
        library.models[1].images = true;
        library.models[1].role = "ladder".into();
        let mut status = Status::default();
        status.model.chosen = Some(library.models[0].id.clone());
        assert!(!sight(Some(&library), Some(&status)).auto);
        status.model.chosen_images = Some(library.models[1].id.clone());
        assert!(sight(Some(&library), Some(&status)).auto);
    }

    #[test]
    fn the_review_band_says_how_far_it_is_and_what_keeps_being_served() {
        const REVIEWING: &str = "Reviewing the models you already have: {} of {} GB.";
        const KEEPS: &str = "This PC keeps serving {}.";
        assert_eq!(
            tr_in("es", REVIEWING),
            "Revisando los modelos que ya tienes: {} de {} GB."
        );
        assert_eq!(tr_in("es", KEEPS), "Este PC sigue sirviendo {}.");
        let mut status = fixture();
        status.nodes.local.layers.clear();
        assert_eq!(review_text(&status), "");
        status.reviewing = Some(Reviewing {
            done: 12_000_000_000,
            total: 57_000_000_000,
        });
        let so_far = fill(&tr(REVIEWING), &[&12, &57]);
        assert_eq!(review_text(&status), so_far);
        status.nodes.local.layers = vec![crate::status::LayerStatus {
            model: "Qwen3-4B-Q4_K_M.gguf".into(),
            tramos: vec![crate::status::Tramo {
                tramo: "0..18".into(),
                trunk: true,
            }],
            ..Default::default()
        }];
        let keeps = fill(&tr(KEEPS), &[&"Qwen3-4B-Q4_K_M"]);
        assert_eq!(review_text(&status), format!("{so_far} {keeps}"));
        // Never past the end, and no figure for less than a GB.
        status.nodes.local.layers.clear();
        status.reviewing = Some(Reviewing {
            done: 60_000_000_000,
            total: 57_000_000_000,
        });
        assert_eq!(review_text(&status), fill(&tr(REVIEWING), &[&57, &57]));
        status.reviewing = Some(Reviewing {
            done: 0,
            total: 999_999_999,
        });
        assert_eq!(
            review_text(&status),
            tr("Reviewing the models you already have…")
        );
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
            fill(
                &tr("Layers this node serves (layers {})"),
                &[&fill(&tr("{} to {}"), &[&12, &17])]
            )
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
    fn each_model_is_one_row_and_the_stops_of_no_model_are_still_said() {
        let library = library_fixture();
        let mut downloads = downloads_fixture();
        let stopped = downloads.rows.iter().position(|r| r.state == "stopped");
        let mut libraries = downloads.rows[stopped.unwrap()].clone();
        libraries.purpose = "libraries".into();
        libraries.model = String::new();
        downloads.rows.push(libraries);
        let view = transfers_view(&downloads, Some(&library));
        let (lines, errors) = model_list(&library, &view, &Duty::default());
        let mut ids: Vec<&str> = lines.iter().map(|line| line.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), lines.len(), "one row per model");
        assert!(
            errors
                .iter()
                .any(|row| !row.reason.is_empty() && row.model.is_empty())
        );
    }

    #[test]
    fn a_model_on_the_disk_still_says_why_the_rest_of_it_stopped() {
        let mut library = library_fixture();
        library.download.running = false;
        library.models.truncate(1);
        let model = &mut library.models[0];
        (model.role, model.status) = ("ladder".into(), "en disco".into());
        (model.downloading, model.needs_network) = (false, false);
        model.to_download = Memory { bytes: 9 };
        let mut row = transfer_row(&downloads_fixture().rows[0], None);
        row.model = model.id.clone();
        (row.kind, row.reason) = (TransferKind::Stopped, "no space".into());
        row.resume = String::new();
        let mut view = TransfersView {
            rows: vec![row.clone()],
            ..TransfersView::default()
        };
        let line = |view: &TransfersView| model_list(&library, view, &Duty::default()).0.remove(0);
        let stopped = line(&view);
        assert_eq!(stopped.state, LineState::Here);
        assert_eq!(stopped.reason, "no space");
        assert!(stopped.can_get, "what is missing can be ordered");
        // Something of it finished later (the newest goes first): the stop is old.
        row.kind = TransferKind::Done;
        view.rows.insert(0, row);
        assert_eq!(line(&view).reason, "");
    }

    #[test]
    fn with_the_node_down_no_download_of_the_catalogue_is_drawn_as_moving() {
        let mut library = library_fixture();
        library.models.truncate(1);
        library.models[0].role = "ladder".into();
        library.models[0].downloading = true;
        let state = |duty: &Duty| {
            let (lines, _) = model_list(&library, &TransfersView::default(), duty);
            lines[0].state
        };
        assert_eq!(state(&Duty::default()), LineState::Downloading);
        let down = Duty {
            down: Some(Down::Stopped),
            ..Duty::default()
        };
        assert_ne!(state(&down), LineState::Downloading);
    }

    #[test]
    fn nothing_to_show_is_an_empty_view() {
        let view = transfers_view(&Downloads::default(), None);
        assert!(view.rows.is_empty() && view.banner.is_empty() && !view.active);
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
    fn the_disk_list_has_only_what_is_on_this_pc_with_its_size() {
        let mut library = library_fixture();
        library.download.running = false;
        for model in &mut library.models {
            model.disk_bytes = Memory::default();
            model.selected = false;
        }
        assert_eq!(disk_view(&library, &Duty::default()), DiskView::default());
        let (whole, part) = (&mut 0, &mut 1);
        library.models[*whole].status = "listo".into();
        library.models[*whole].disk_bytes = Memory { bytes: 2 << 30 };
        library.models[*whole].deletable = true;
        library.models[*part].status = "parcial".into();
        library.models[*part].disk_bytes = Memory { bytes: 1 << 30 };
        library.models[*part].local_layers = vec!["0..12".into()];
        library.models[*part].deletable = false;
        let view = disk_view(&library, &Duty::default());
        assert_eq!(view.total, "3,0 GiB");
        let rows: Vec<(&str, &str, bool)> = (view.rows.iter())
            .map(|r| (r.size.as_str(), r.note.as_str(), r.can_delete))
            .collect();
        assert_eq!(
            rows,
            [
                ("2,0 GiB", "", true),
                ("1,0 GiB", "solo una parte: capas 0..12 · en uso", false),
            ]
        );
        // The chosen model and a running download keep it from being deleted.
        library.models[0].selected = true;
        assert!(!disk_view(&library, &Duty::default()).rows[0].can_delete);
        assert_eq!(disk_view(&library, &Duty::default()).rows[0].note, "en uso");
        library.models[0].selected = false;
        library.download.running = true;
        assert!(!disk_view(&library, &Duty::default()).rows[0].can_delete);
        assert_eq!(
            disk_view(&library, &Duty::default()).rows[0].note,
            "hay una descarga en curso"
        );
    }

    fn fixture() -> Status {
        serde_json::from_str(FIXTURE).expect("the fixture is what the API serializes")
    }

    #[test]
    fn the_contract_fixture_parses_and_fills_both_screens() {
        let status = fixture();
        let network = network_view(&status, &[]);
        assert_eq!(network.peers.len(), 3);
        assert!(network.peers[0].local);
        assert_eq!(network.peers[0].name, "Este PC");
        assert_eq!(network.peers[0].priority, "");
        assert_eq!(network.peers[0].latency, "—");
        assert_eq!(network.peers[1].latency, "12 ms");

        let models = models_view(&status);
        let row = &models.models[0];
        assert_eq!(row.name, "Qwen3-4B-Q4_K_M");
        assert_eq!(row.covered, "100 %");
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

    #[test]
    fn ages_and_sizes_follow_the_language() {
        let ago = |code| fill(&tr_in(code, "{} ago"), &[&"2 min"]);
        assert_eq!(ago("en"), "2 min ago");
        assert_eq!(ago("es"), "hace 2 min");
        assert_eq!(format!("{} GiB", decimal_in("en", 1.5, 1)), "1.5 GiB");
        assert_eq!(format!("{} GiB", decimal_in("es", 1.5, 1)), "1,5 GiB");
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
        let network = network_view(&status, &[]);
        assert_eq!(
            network.summary,
            "0 conectados, 0 con un modelo · sin modelo"
        );
        assert_eq!(network.peers.len(), 1, "only this PC");
        let models = models_view(&status);
        assert!(models.models.is_empty() && models.votes.is_empty());
        assert_eq!(network.peers[0].serving, "nada");
    }

    #[test]
    fn an_older_api_without_network_gives_an_empty_models_screen() {
        let status: Status =
            serde_json::from_str(r#"{"model":{"chosen":null,"ladder":[]}}"#).unwrap();
        let models = models_view(&status);
        assert!(models.models.is_empty() && models.votes.is_empty());
    }

    #[test]
    fn a_model_says_whether_the_pcs_hold_it_whole_or_a_part_each() {
        let spread = |nodes: &str| {
            let json = format!(
                r#"{{"network":[{{"name":"X","state":"ready","covered":4,"layers":4,"nodes":{nodes}}}]}}"#
            );
            let status: Status = serde_json::from_str(&json).unwrap();
            models_view(&status).models[0].spread.clone()
        };
        let (first, last) = (
            r#"{"peer":"a","serving":[[0,2]]}"#,
            r#"{"peer":"b","serving":[[2,4]]}"#,
        );
        assert_eq!(spread(&format!("[{first},{last}]")), "Repartido entre 2 PC");
        let whole = r#"{"peer":"c","serving":[[2,4],[0,2]]}"#;
        assert_eq!(spread(&format!("[{first},{whole}]")), "En 2 PC");
        assert_eq!(spread(&format!("[{first}]")), "En 1 PC");
        let here = r#"[{"peer":"a","local":true,"serving":[[0,4]]}]"#;
        assert_eq!(spread(here), "En este PC");
        assert_eq!(spread("[]"), "");
    }

    #[test]
    fn unknown_state_values_are_shown_as_unknown() {
        let status: Status =
            serde_json::from_str(r#"{"network":[{"name":"X","state":"weird","covered":2}]}"#)
                .unwrap();
        assert_eq!(models_view(&status).models[0].state, "Desconocido");
    }

    #[test]
    fn each_priority_has_its_name_and_a_pc_without_history_is_normal() {
        let mut status: Status = serde_json::from_str(
            r#"{"nodes":{"peers":[{"peer":"a"},{"peer":"b"},{"peer":"c"},{"peer":"d"},{"peer":"e"}]}}"#,
        )
        .unwrap();
        status.credits.peers = [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
            .map(|(peer, weight)| crate::status::CreditPeer {
                peer: peer.into(),
                priority_there: weight,
                ..Default::default()
            })
            .to_vec();
        let own = [OwnPeer {
            id: "b".into(),
            name: "Salón".into(),
            connected: true,
            unlisted: false,
        }];
        let view = network_view(&status, &own);
        let shown: Vec<_> = (view.peers.iter().skip(1))
            .map(|p| (p.name.as_str(), p.priority.as_str(), p.preferred))
            .collect();
        assert_eq!(
            shown,
            [
                ("a", "Normal", false),
                ("Salón", "Alta", true),
                ("c", "Muy alta", true),
                ("d", "Máxima", true),
                ("e", "Normal", false),
            ]
        );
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
        assert_eq!(model_row(&model, None).speed, "");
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
        assert_eq!(row.covered, "");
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
    fn a_pc_is_said_to_serve_models_by_name() {
        let status: Status = serde_json::from_str(
            r#"{"nodes":{"local":{"peer":"me",
                "layers":[{"model":"M.gguf","tramos":[{"tramo":"0..18","trunk":true}],
                           "disk":["35..36"],"taking":["18..35 (trunk)"]}]}}}"#,
        )
        .unwrap();
        let view = network_view(&status, &[]);
        assert_eq!(view.peers[0].serving, "M");
        assert!(view.peers[0].working);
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
        assert_eq!(rows[1].name, "Programas sin clave (OpenCode)");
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
    fn the_network_lists_the_connected_nodes_that_serve_no_layers() {
        let status = fixture();
        let view = network_view(&status, &[]);
        // This PC, the node with layers, and the connected one without.
        assert_eq!(
            view.peers.len(),
            1 + status.nodes.peers.len() + status.nodes.idle.len()
        );
        let idle = view.peers.last().unwrap();
        assert_eq!(idle.peer, "12D3KooWIdlePeerWithoutLayers");
        assert_eq!(idle.name, short_peer(&idle.peer));
        assert_eq!(
            (idle.serving.as_str(), idle.latency.as_str()),
            ("nada", "41 ms")
        );
        // The summary counts the same as the foot: both from `connected`.
        assert!(
            view.summary.starts_with("2 conectados, 1 con un modelo"),
            "{}",
            view.summary
        );
    }

    #[test]
    fn only_a_whole_answer_of_some_length_is_saved() {
        let answer = |content: &str| Message {
            role: "assistant".into(),
            content: content.into(),
            ..Message::default()
        };
        assert!(!saveable(&answer("Madrid")));
        assert!(saveable(&answer(&"a".repeat(SAVEABLE_CHARS))));
        assert!(saveable(&answer("```\nx\n```")));
        let interrupted = Message {
            interrupted: true,
            ..answer(&"a".repeat(SAVEABLE_CHARS))
        };
        assert!(!saveable(&interrupted));
    }

    #[test]
    fn a_model_held_whole_within_reach_is_asked_at_once() {
        let (mut library, id) = with_state("en disco", false, 0);
        library.models[0].network_covers = false;
        let status = |covered| Status {
            network: vec![NetworkModel {
                id: Some(id.clone()),
                layers: Some(36),
                covered,
                ..NetworkModel::default()
            }],
            ..Status::default()
        };
        // The node of this PC is starting: what it announces of the others is enough.
        let asks = |library: &Library, status: &Status, duty: &Duty| {
            answerable(Some(library), Some(status), duty, &id)
        };
        assert!(asks(&library, &status(36), &lending()));
        assert!(!asks(&library, &status(12), &lending()));
        library.models[0].network_covers = true;
        assert!(asks(&library, &status(0), &lending()));
        // Not by PCs the question may not reach.
        let closed = Duty {
            allowed: Some(BTreeSet::new()),
            ..lending()
        };
        assert!(!asks(&library, &status(36), &closed));
        let held = Duty {
            allowed: Some([id.clone()].into()),
            ..lending()
        };
        assert!(asks(&library, &status(36), &held));
        // Nor does a file missing here hold a question the network answers.
        library.models[0].status = "en disco".into();
        library.models[0].to_download = Memory { bytes: 1 };
        assert!(asks(&library, &status(36), &lending()));
    }

    #[test]
    fn auto_asks_at_once_what_another_pc_holds_whole() {
        // Nothing of it here, which is what made an Auto chat wait.
        let (mut library, id) = with_state("no disponible", false, 0);
        library.models[0].network_covers = false;
        let mut status = Status {
            network: vec![NetworkModel {
                id: Some(id.clone()),
                layers: Some(36),
                covered: 36,
                ..NetworkModel::default()
            }],
            ..Status::default()
        };
        status.model.chosen = Some(id.clone());
        let picked = chat_model_of(None, Some(&status)).unwrap();
        let loading = Duty {
            loading: true,
            ..lending()
        };
        assert!(answerable(Some(&library), Some(&status), &loading, picked));
        // With “Only this PC” nobody else counts: it waits.
        let this_pc = Duty {
            allowed: Some(BTreeSet::new()),
            ..loading
        };
        assert!(!answerable(Some(&library), Some(&status), &this_pc, picked));
        let waits = auto_wait(Some(&library), &this_pc, Some(&status), || true);
        assert_eq!(waits, Some(id));
    }

    #[test]
    fn a_load_without_figures_still_has_a_bar() {
        let loading = Startup::Loading {
            model: "Qwen3-4B".into(),
            progress: None,
        };
        assert_eq!(loading_bar(&loading, None), Some(UNKNOWN_FRACTION));
        assert_eq!(loading_bar(&loading, Some("Qwen3.5-9B")), None);
        assert_eq!(loading_bar(&Startup::Ready, None), None);
        let warming = Startup::Warming {
            model: "Qwen3-4B".into(),
        };
        assert_eq!(loading_bar(&warming, None), Some(FULL));
    }

    #[test]
    fn a_few_computers_are_drawn_and_all_are_counted() {
        assert_eq!(computers(None, None), (Vec::new(), 0));
        let mut status = Status::default();
        assert_eq!(computers(Some(&status), None), (vec![false], 1));
        status.nodes.connected = 7;
        let (drawn, total) = computers(Some(&status), None);
        assert_eq!((drawn.len(), total), (3, 8));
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
    fn kinds_have_names() {
        assert_eq!(kind_name("vscode"), "VS Code");
        assert_eq!(kind_name("whatever"), "Otro cliente");
    }

    #[test]
    fn the_selector_says_who_can_run_each_model_and_leaves_the_draft_out() {
        let mut library = library_fixture();
        for model in &mut library.models {
            model.needs_network = false;
            model.network_can = false;
            model.downloading = false;
            model.network_covers = false;
        }
        library.models[0].network_can = true;
        library.models[0].status = "listo".into();
        library.models[0].serving_net = true;
        library.models[2].needs_network = true;
        let mut status = Status::default();
        status.model.chosen = Some("qwen3-4b".into());

        let options = chat_model_options(Some(&library), Some(&status), None, &lending());
        let ids: Vec<&str> = options.iter().map(|o| o.id.as_str()).collect();
        assert_eq!(ids, ["auto", "qwen3-4b", "qwen3.5-0.8b", "hy3"]);
        // Auto names the model it uses and shows that model's stars.
        assert_eq!(options[0].label, "Auto · ahora Qwen3-4B");
        assert_eq!(options[0].sub, options[1].sub);
        let idle = &chat_model_options(Some(&library), None, None, &lending())[0];
        assert_eq!((idle.label.as_str(), idle.sub.as_str()), ("Auto", ""));
        // Every model row has its three ratings; what is not rated says so.
        assert_eq!(
            options[1].sub,
            "Razonamiento ★★☆☆ · Código sin datos · Agentes sin datos"
        );
        let rows: Vec<(&str, Option<bool>, bool, bool)> = (options[1..].iter())
            .map(|o| (o.label.as_str(), o.usable, o.pc, o.net))
            .collect();
        assert_eq!(
            rows,
            [
                ("Qwen3-4B", Some(true), true, true),
                ("Qwen3.5-0.8B", Some(true), true, false),
                ("Hy3", Some(false), false, false),
            ]
        );
        // Words only in the help.
        assert_eq!(
            options[1].help,
            "Lo puede este PC y la red · Completo en este equipo"
        );
        // What the outcome says is not said twice.
        assert_eq!(options[2].help, "Solo este PC puede");
        assert_eq!(options[3].help, "");

        // Closed: the chosen one, with who serves it now.
        let auto = chat_model_current(Some(&library), Some(&status), None, &lending());
        assert_eq!(auto.label, "Auto · ahora Qwen3-4B");
        assert_eq!(auto.sub, options[1].sub);
        assert_eq!((auto.usable, auto.pc, auto.net), (Some(true), false, true));
        assert_eq!(auto.help, "Ahora lo sirve la red");
        library.models[0].serving_here = true;
        let fixed = chat_model_current(Some(&library), Some(&status), Some("qwen3-4b"), &lending());
        assert_eq!(fixed.label, "Qwen3-4B");
        assert_eq!((fixed.pc, fixed.net), (true, true));
        assert_eq!(fixed.sub, options[1].sub);
    }

    #[test]
    fn missing_layers_are_said_only_for_what_the_network_has_not_spread() {
        let (mut library, id) = with_state("cliente", false, 1);
        let model = &mut library.models[0];
        model.needs_network = true;
        model.network_can = true;
        model.layers = 36;
        model.layers_covered = 12;
        assert_eq!(
            missing_layers(Some(&library), &id),
            "La red sirve 12 de 36 capas de Qwen3-4B: faltan las demás."
        );
        library.models[0].layers_covered = 36;
        assert_eq!(missing_layers(Some(&library), &id), "");
        library.models[0].layers_covered = 12;
        library.models[0].needs_network = false;
        assert_eq!(missing_layers(Some(&library), &id), "");
    }

    #[test]
    fn the_question_offers_what_can_be_done_with_its_real_sizes() {
        let (mut library, id) = with_state("no disponible", false, 0);
        let model = &mut library.models[0];
        model.total = Memory { bytes: 18 << 30 };
        model.downloaded = Memory { bytes: 0 };
        model.lacking_bytes = Memory { bytes: 900 << 20 };
        let ask = |library: &Library| download_question(Some(library), &lending(), &id).unwrap();
        // Fits, not covered: only the whole download.
        let question = ask(&library);
        assert_eq!(question.title, "Qwen3-4B no está en este PC");
        assert_eq!((question.download, question.network), (true, false));
        assert_eq!(question.text, "Descargarlo ocupa 18,0 GiB.");
        // Fits and covered: both.
        library.models[0].network_covers = true;
        library.models[0].network_can = true;
        let question = ask(&library);
        assert_eq!((question.download, question.network), (true, true));
        assert!(
            question.text.contains("900,0 MiB") && question.text.contains("18,0 GiB"),
            "{}",
            question.text
        );
        // Does not fit, covered: only asking.
        library.models[0].needs_network = true;
        let question = ask(&library);
        assert_eq!((question.download, question.network), (false, true));
        assert!(!question.text.contains("18,0 GiB"), "{}", question.text);
        // Does not fit and the layers are not spread: nothing to ask yet.
        library.models[0].network_covers = false;
        assert_eq!(download_question(Some(&library), &lending(), &id), None);
    }

    #[test]
    fn the_progress_counts_the_transfers_of_the_model() {
        let (mut library, id) = with_state("parcial", false, 0);
        let downloads: Downloads = serde_json::from_value(serde_json::json!({"rows": [
            {"model": id, "state": "downloading", "done": 1 << 30, "total": 3u64 << 30},
            {"model": id, "state": "queued", "done": 0, "total": 1 << 30},
            {"model": "other", "state": "downloading", "done": 5, "total": 10},
            {"model": id, "state": "stopped", "done": 1, "total": 2},
        ]}))
        .unwrap();
        let (line, fraction) = chat_progress(Some(&library), Some(&downloads), &id).unwrap();
        assert_eq!(line, "Descargando Qwen3-4B · 25 % · 1,0 GiB de 4,0 GiB");
        assert_eq!(fraction, 0.25);
        // Without transfers, the catalogue's figures while it downloads, else nothing.
        assert_eq!(chat_progress(Some(&library), None, &id), None);
        library.models[0].downloading = true;
        assert!(chat_progress(Some(&library), None, &id).is_some());
    }

    #[test]
    fn finished_rows_of_an_earlier_download_do_not_count() {
        let (library, id) = with_state("parcial", false, 0);
        let downloads: Downloads = serde_json::from_value(serde_json::json!({"rows": [
            {"model": id, "state": "downloading", "done": 1, "total": 4, "started": 100, "updated": 110},
            {"model": id, "state": "done", "done": 4, "total": 4, "started": 100, "updated": 105},
            {"model": id, "state": "done", "done": 90, "total": 90, "started": 10, "updated": 20},
        ]}))
        .unwrap();
        let (_, fraction) = chat_progress(Some(&library), Some(&downloads), &id).unwrap();
        assert_eq!(fraction, 0.625);
    }

    #[test]
    fn an_auto_chat_shows_the_model_that_is_downloading() {
        let library = library_fixture();
        let downloads: Downloads = serde_json::from_value(serde_json::json!({"rows": [
            {"model": "qwen3-0.6b", "purpose": "draft", "state": "downloading", "total": 4},
            {"model": "hy3", "purpose": "serving", "state": "stopped", "total": 4},
            {"model": "qwen3.5-0.8b", "purpose": "serving", "state": "downloading", "total": 4},
        ]}))
        .unwrap();
        let shown = |downloads, picked, auto| {
            downloading_id(Some(&library), Some(downloads), Some(picked), auto, None)
        };
        assert_eq!(
            shown(&downloads, "qwen3-4b", true).as_deref(),
            Some("qwen3.5-0.8b")
        );
        // A chat with a fixed model speaks only of its own.
        assert_eq!(
            shown(&downloads, "qwen3-4b", false).as_deref(),
            Some("qwen3-4b")
        );
        // The one prepared while another answers is not the chat's to speak of.
        let next = Some("qwen3.5-0.8b");
        for picked in ["qwen3-4b", "qwen3.5-0.8b"] {
            let shown = downloading_id(Some(&library), Some(&downloads), Some(picked), true, next);
            assert_ne!(shown.as_deref(), next, "{picked}");
        }
        // The model Auto picks goes first when it is the one downloading.
        assert_eq!(
            shown(&downloads, "qwen3.5-0.8b", true).as_deref(),
            Some("qwen3.5-0.8b")
        );
        let idle = Downloads::default();
        assert_eq!(shown(&idle, "qwen3-4b", true).as_deref(), Some("qwen3-4b"));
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

    fn lending() -> Duty {
        Duty {
            can_lend: true,
            ..Duty::default()
        }
    }

    fn pinned_to(id: &str) -> Duty {
        Duty {
            pinned: Some(id.into()),
            ..lending()
        }
    }

    #[test]
    fn a_model_is_ready_when_somebody_will_answer() {
        // (status, served by this PC, nodes, ready)
        for (status, serves, nodes, ready) in [
            // Nobody serves it: this PC takes it when the question is sent.
            ("listo", false, 0, false),
            ("en disco", false, 0, false),
            ("en disco", true, 0, true),
            // A client with nodes is ready; without them this PC's wish settles it.
            ("cliente", false, 2, true),
            ("cliente", false, 0, false),
            ("cliente", true, 0, true),
            ("parcial", true, 0, false),
            ("no disponible", false, 0, false),
        ] {
            let (mut library, id) = with_state(status, false, nodes);
            library.models[0].network_covers = false;
            let duty = if serves { pinned_to(&id) } else { lending() };
            assert_eq!(
                chat_model_ready(Some(&library), &duty, &id),
                ready,
                "{status} serves={serves} nodes={nodes}"
            );
        }
        let (library, _) = with_state("listo", false, 0);
        assert!(chat_model_ready(Some(&library), &lending(), "auto"));
        // With no catalogue and no node to lend, the node decides.
        assert!(chat_model_ready(None, &Duty::default(), "qwen3-4b"));
    }

    #[test]
    fn a_model_nobody_serves_is_taken_by_this_pc() {
        for status in ["listo", "en disco"] {
            let (mut library, id) = with_state(status, false, 0);
            library.models[0].network_covers = false;
            let step = |library: &Library, duty: &Duty| chat_model_step(Some(library), duty, &id);
            assert_eq!(step(&library, &lending()), ChatModelStep::Lend);
            assert!(!chat_model_ready(Some(&library), &lending(), &id));
            // What the network serves is not what this PC is told to serve.
            library.models[0].selected = true;
            assert_eq!(step(&library, &lending()), ChatModelStep::Lend);
            // Lent or pinned: it is asked, once the node has it up.
            let lent = Duty {
                loan: Some((id.clone(), 900)),
                ..lending()
            };
            for duty in [&lent, &pinned_to(&id)] {
                assert_eq!(step(&library, duty), ChatModelStep::Nothing);
                assert!(chat_model_ready(Some(&library), duty, &id));
            }
            let switching = Duty {
                loading: true,
                ..lent.clone()
            };
            assert!(!chat_model_ready(Some(&library), &switching, &id));
            // Pinned to another, or not sharing: it cannot be chosen, and nothing waits.
            for duty in [&pinned_to("other"), &Duty::default()] {
                assert_eq!(step(&library, duty), ChatModelStep::Blocked);
                assert!(chat_model_ready(Some(&library), duty, &id));
                assert!(!why_not(Some(&library), duty, &id).is_empty());
            }
            // Somebody serves it: asked with no more ado.
            library.models[0].network_covers = true;
            assert_eq!(step(&library, &lending()), ChatModelStep::Nothing);
            assert!(chat_model_ready(Some(&library), &lending(), &id));
        }
    }

    #[test]
    fn choosing_a_model_orders_what_its_state_needs() {
        // (status, step)
        for (status, step) in [
            ("listo", ChatModelStep::Lend),
            ("en disco", ChatModelStep::Lend),
            // Only the client part, nobody covers it and it fits: ask for the whole.
            ("cliente", ChatModelStep::Ask),
            ("parcial", ChatModelStep::Ask),
            ("no disponible", ChatModelStep::Ask),
        ] {
            let (mut library, id) = with_state(status, false, 0);
            library.models[0].network_covers = false;
            assert_eq!(
                chat_model_step(Some(&library), &lending(), &id),
                step,
                "{status}"
            );
        }
        let step = |library: &Library, id: &str| chat_model_step(Some(library), &lending(), id);
        // Downloading: nothing more to order.
        let (mut library, id) = with_state("parcial", false, 0);
        library.models[0].downloading = true;
        assert_eq!(step(&library, &id), ChatModelStep::Nothing);
        // Too big and nobody serves it: warn, do not download, whatever the network offers.
        let (mut library, id) = with_state("no disponible", false, 0);
        library.models[0].needs_network = true;
        library.models[0].network_can = true;
        assert_eq!(step(&library, &id), ChatModelStep::Blocked);
        assert!(
            chat_model_ready(Some(&library), &lending(), &id),
            "it does not wait"
        );
        // It covers it all: it can be asked over the network.
        library.models[0].network_covers = true;
        assert_eq!(step(&library, &id), ChatModelStep::Ask);
        // With the client part there, it is asked as it is: nothing is told to this PC.
        library.models[0].status = "cliente".into();
        library.models[0].nodes = 1;
        assert_eq!(step(&library, &id), ChatModelStep::Nothing);
        assert_eq!(
            chat_model_step(None, &lending(), &id),
            ChatModelStep::Nothing
        );

        // What is on this PC and ready does not wait; what nobody serves yet does.
        let (ready, id) = with_state("listo", false, 0);
        assert!(chat_model_ready(Some(&ready), &pinned_to(&id), &id));
        let (mut disk, id) = with_state("en disco", false, 0);
        disk.models[0].network_covers = false;
        assert!(!chat_model_ready(Some(&disk), &lending(), &id));
    }

    #[test]
    fn a_question_sent_while_the_node_settles_waits() {
        for status in ["listo", "en disco"] {
            let (mut library, id) = with_state(status, false, 0);
            library.models[0].network_covers = false;
            let settling = Duty {
                settling: true,
                ..lending()
            };
            let fetching = Duty {
                fetching: [id.clone()].into(),
                ..lending()
            };
            let not_sharing = Duty {
                settling: true,
                ..Duty::default()
            };
            for duty in [&settling, &fetching, &not_sharing] {
                let step = chat_model_step(Some(&library), duty, &id);
                assert_eq!(step, ChatModelStep::Nothing, "{duty:?}");
                assert!(!chat_model_ready(Some(&library), duty, &id), "{duty:?}");
                assert!(why_not(Some(&library), duty, &id).is_empty(), "{duty:?}");
            }
            let other = Duty {
                fetching: ["other".to_string()].into(),
                ..lending()
            };
            let step = chat_model_step(Some(&library), &other, &id);
            assert_eq!(step, ChatModelStep::Lend);
        }
    }

    #[test]
    fn a_missing_file_is_asked_about_whoever_answers() {
        let (mut library, id) = with_state("en disco", false, 1);
        library.models[0].to_download = Memory { bytes: 11 << 20 };
        for covers in [false, true] {
            library.models[0].network_covers = covers;
            let step = chat_model_step(Some(&library), &lending(), &id);
            assert_eq!(step, ChatModelStep::File);
            assert!(!chat_model_ready(Some(&library), &lending(), &id));
        }
        let question = download_question(Some(&library), &lending(), &id).unwrap();
        assert_eq!(
            question.text,
            "A Qwen3-4B le falta por descargar 11,0 MiB para funcionar en IAMule."
        );
        assert_eq!(
            (question.file, question.download, question.network),
            (true, false, false)
        );
        let mut status = Status::default();
        status.model.chosen = Some(id.clone());
        let waits = auto_wait(Some(&library), &lending(), Some(&status), || true);
        assert_eq!(waits, Some(id.clone()), "an Auto chat too");
        // It cannot be chosen: nothing is downloaded for it.
        library.models[0].network_covers = false;
        let step = chat_model_step(Some(&library), &Duty::default(), &id);
        assert_eq!(step, ChatModelStep::Blocked);
    }

    #[test]
    fn a_model_nobody_covers_that_does_not_fit_is_not_waited_for() {
        for status in ["cliente", "parcial", "no disponible", "listo", "en disco"] {
            let (mut library, id) = with_state(status, false, 0);
            let model = &mut library.models[0];
            model.needs_network = true;
            model.network_can = true;
            model.network_covers = false;
            let step = chat_model_step(Some(&library), &lending(), &id);
            assert_eq!(step, ChatModelStep::Blocked, "{status}");
            assert!(
                chat_model_ready(Some(&library), &lending(), &id),
                "{status}"
            );
            assert_eq!(
                why_not(Some(&library), &lending(), &id),
                "Nadie está sirviendo Qwen3-4B ahora, y no cabe entero en este PC.",
            );
            // The first reason that applies is the one said.
            assert_eq!(
                why_not(Some(&library), &pinned_to("qwen3.5-0.8b"), &id),
                "Nadie está sirviendo Qwen3-4B ahora, y este PC está fijado a Qwen3.5-0.8B."
            );
            assert_eq!(
                why_not(Some(&library), &Duty::default(), &id),
                "Nadie está sirviendo Qwen3-4B ahora, y este PC no está compartiendo o su \
                 nodo está parado."
            );
        }
    }

    #[test]
    fn a_pin_and_a_loan_are_both_served() {
        let both = Duty {
            pinned: Some("qwen3.5-0.8b".into()),
            loan: Some(("qwen3-4b".into(), 61)),
            ..lending()
        };
        assert!(both.serves("qwen3-4b") && both.serves("qwen3.5-0.8b"));
        assert!(!both.serves("hy3"));
    }

    #[test]
    fn only_a_whole_model_that_is_not_the_draft_can_be_pinned() {
        let mut library = library_fixture();
        library.download.running = false;
        for model in &mut library.models {
            model.disk_bytes = Memory { bytes: 1 << 30 };
            model.selected = false;
            model.deletable = true;
            model.status = "listo".into();
        }
        let id = library.models[0].id.clone();
        library.models[1].status = "parcial".into();
        library.models[2].role = "draft".into();
        let rows = disk_view(&library, &Duty::default()).rows;
        let pins: Vec<bool> = rows.iter().map(|r| r.can_pin).collect();
        assert_eq!(pins[..3], [true, false, false]);
        library.models[0].status = "en disco".into();
        assert!(disk_view(&library, &Duty::default()).rows[0].can_pin);
        // Pinned: nothing to pin, said in its note, and not deleted.
        let row = &disk_view(&library, &pinned_to(&id)).rows[0];
        assert_eq!(
            (row.can_pin, row.can_delete, row.note.as_str()),
            (false, false, "fijado")
        );
        // Lent: in use.
        let lent = Duty {
            loan: Some((id, 60)),
            ..lending()
        };
        let row = &disk_view(&library, &lent).rows[0];
        assert_eq!(
            (row.can_pin, row.can_delete, row.note.as_str()),
            (true, false, "en uso")
        );
    }

    #[test]
    fn the_selector_and_the_chat_follow_one_rule() {
        struct Case {
            name: &'static str,
            status: &'static str,
            needs_network: bool,
            covers: bool,
            duty: Duty,
            usable: bool,
        }
        let case = |name, status, needs_network, covers, duty, usable| Case {
            name,
            status,
            needs_network,
            covers,
            duty,
            usable,
        };
        let settling = Duty {
            settling: true,
            ..Duty::default()
        };
        for c in [
            case(
                "in the network",
                "no disponible",
                true,
                true,
                Duty::default(),
                true,
            ),
            case("fits", "listo", false, false, lending(), true),
            case(
                "fits, to download",
                "no disponible",
                false,
                false,
                lending(),
                true,
            ),
            case(
                "does not fit",
                "no disponible",
                true,
                false,
                lending(),
                false,
            ),
            case("disk only", "en disco", true, false, lending(), false),
            case(
                "pinned elsewhere",
                "listo",
                false,
                false,
                pinned_to("hy3"),
                false,
            ),
            case(
                "pinned to it",
                "en disco",
                true,
                false,
                pinned_to("qwen3-4b"),
                true,
            ),
            case("not sharing", "listo", false, false, Duty::default(), false),
            case(
                "not sharing, to download",
                "no disponible",
                false,
                false,
                Duty::default(),
                false,
            ),
            case("just started", "listo", false, false, settling, true),
        ] {
            let (mut library, id) = with_state(c.status, false, 0);
            let model = &mut library.models[0];
            model.needs_network = c.needs_network;
            model.network_covers = c.covers;
            // What the network could run if it were asked to is not enough.
            model.network_can = true;
            let row = &chat_model_options(Some(&library), None, None, &c.duty)[1];
            assert_eq!(row.usable, Some(c.usable), "{}: selector", c.name);
            let step = chat_model_step(Some(&library), &c.duty, &id);
            assert_eq!(step != ChatModelStep::Blocked, c.usable, "{}: chat", c.name);
            if !c.usable {
                assert!(
                    row.outcome.starts_with("No disponible"),
                    "{}: {}",
                    c.name,
                    row.outcome
                );
                assert!(
                    !why_not(Some(&library), &c.duty, &id).is_empty(),
                    "{}",
                    c.name
                );
            }
        }
    }

    #[test]
    fn the_model_search_ignores_case_and_keeps_the_order() {
        let option = |id: &str, label: &str| ChatModelOption {
            id: id.into(),
            label: label.into(),
            ..ChatModelOption::default()
        };
        let options = [
            option("auto", "Auto"),
            option("qwen3-4b", "Qwen3-4B"),
            option("hy3", "Hy3"),
            option("qwen3-14b", "Qwen3-14B"),
        ];
        assert_eq!(filter_chat_models(&options, ""), [0, 1, 2, 3]);
        assert_eq!(filter_chat_models(&options, "  QWEN3 "), [1, 3]);
        assert_eq!(filter_chat_models(&options, "14b"), [3]);
        assert_eq!(filter_chat_models(&options, "nada"), Vec::<usize>::new());
    }

    #[test]
    fn a_chat_waiting_for_a_model_asks_once_it_can_be_had() {
        use ChatModelStep::*;
        for (step, same_chat, answered, follow) in [
            (Lend, true, false, FollowUp::Drop),
            (Blocked, true, false, FollowUp::Drop),
            (File, true, false, FollowUp::Ask),
            (File, true, true, FollowUp::Wait),
            (Ask, true, false, FollowUp::Ask),
            // Answered already: the download is on its way or said why it failed.
            (Ask, true, true, FollowUp::Wait),
            (Nothing, true, false, FollowUp::Wait),
            (Ask, false, false, FollowUp::Drop),
        ] {
            assert_eq!(
                follow_up(step, same_chat, answered),
                follow,
                "{step:?} {same_chat} {answered}"
            );
        }
    }

    #[test]
    fn auto_waits_only_for_a_model_nobody_will_fetch() {
        let (mut library, id) = with_state("no disponible", false, 0);
        let mut status = Status::default();
        status.model.chosen = Some(id.clone());
        let waits = |library: &Library, download| {
            auto_wait(Some(library), &lending(), Some(&status), || download)
        };
        assert_eq!(waits(&library, false), Some(id.clone()));
        assert_eq!(waits(&library, true), Some(id.clone()));
        // The node holds layers of it and may download: it brings the rest itself.
        library.models[0].serving_here = true;
        assert_eq!(waits(&library, true), None);
        assert_eq!(waits(&library, false), Some(id.clone()));
        library.models[0].serving_here = false;
        // Its download is running.
        library.models[0].downloading = true;
        assert_eq!(waits(&library, false), Some(id.clone()));
        library.models[0].downloading = false;
        // Neither this PC nor the network: send, and the answer says why.
        library.models[0].needs_network = true;
        assert_eq!(waits(&library, false), None);
        for status_text in ["listo", "cliente", "en disco"] {
            library.models[0].status = status_text.into();
            library.models[0].needs_network = false;
            assert_eq!(waits(&library, false), None, "{status_text}");
        }
        assert_eq!(auto_wait(None, &lending(), Some(&status), || false), None);
    }

    #[test]
    fn a_model_the_node_is_bringing_is_not_asked_about() {
        let mut status: Status = serde_json::from_value(serde_json::json!({
            "network": [{"id": "qwen3-4b", "name": "Qwen3-4B-Q4_K_M"}],
            "nodes": {"local": {"layers": [{"model": "Qwen3-4B-Q4_K_M"}]}},
        }))
        .unwrap();
        assert!(!node_fetching(Some(&status), None, "qwen3-4b"));
        status.nodes.local.layers[0].taking = vec!["0..4 (trunk)".into()];
        assert!(node_fetching(Some(&status), None, "qwen3-4b"));
        assert!(!node_fetching(Some(&status), None, "hy3"));
        let rows: downloads::Downloads = serde_json::from_value(serde_json::json!({"rows": [
            {"model": "hy3", "state": "downloading"}, {"model": "qwen3-14b", "state": "done"},
        ]}))
        .unwrap();
        assert!(node_fetching(None, Some(&rows), "hy3"));
        assert!(!node_fetching(None, Some(&rows), "qwen3-14b"));
    }

    #[test]
    fn a_take_in_batches_is_one_bar_of_the_whole_model() {
        let mut library = library_fixture();
        let model = &mut library.models[0];
        model.downloading = false;
        model.status = "parcial".into();
        model.pieces_total_bytes = Memory { bytes: 2 << 30 };
        model.pieces_bytes = Memory { bytes: 1 << 30 };
        model.local_layers = vec!["0..19".into()];
        let id = model.id.clone();
        let batches = |second: &str| -> Downloads {
            serde_json::from_value(serde_json::json!({"rows": [
                {"model": id, "purpose": "serving", "kind": "pieces", "state": second,
                 "detail": "layers 19..36", "done": 0, "total": 500},
                {"model": id, "purpose": "serving", "kind": "pieces", "state": "done",
                 "detail": "layers 0..19", "done": 1000, "total": 1000},
            ]}))
            .unwrap()
        };
        let running = batches("downloading");
        let view = transfers_view(&running, Some(&library));
        assert_eq!(view.rows.len(), 1);
        assert_eq!(view.rows[0].title, "Qwen3-4B");
        assert_eq!(
            view.rows[0].progress,
            "1,0 GiB de 2,0 GiB · bajando las capas 19 a 35"
        );
        assert_eq!(view.rows[0].fraction, 0.5);
        let (line, fraction) = chat_progress(Some(&library), Some(&running), &id).unwrap();
        assert_eq!(
            line,
            "Qwen3-4B: 1,0 GiB de 2,0 GiB · bajando las capas 19 a 35"
        );
        assert_eq!(fraction, 0.5);
        // Its share taken, it is not left as half a download.
        let done = batches("done");
        let view = transfers_view(&done, Some(&library));
        assert_eq!(view.rows.len(), 1);
        assert_eq!(view.rows[0].progress, "Listo: tienes las capas 0 a 18");
        assert_eq!(view.rows[0].fraction, 1.0);
        assert!(chat_progress(Some(&library), Some(&done), &id).is_none());
        assert_eq!(
            model_state(&library.models[0]),
            (
                "Listo: tienes las capas 0 a 18".to_string(),
                StateKind::Ready
            )
        );
    }

    #[test]
    fn the_layers_of_a_node_row_are_translated() {
        let row = |detail: &str| downloads::Row {
            purpose: "serving".into(),
            detail: detail.into(),
            ..Default::default()
        };
        assert_eq!(
            purpose_text(&row("layers 19..36 (from disk)")),
            "Capas que sirve este nodo (capas 19 a 35, desde disco)"
        );
        assert_eq!(
            purpose_text(&row("layers 0..19 and 30..36")),
            "Capas que sirve este nodo (capas 0 a 18, 30 a 35)"
        );
        assert_eq!(
            purpose_text(&row("something new")),
            "Capas que sirve este nodo (something new)"
        );
    }

    #[test]
    fn the_wait_says_what_the_model_is_doing() {
        let (mut library, id) = with_state("parcial", false, 0);
        library.models[0].downloading = true;
        library.models[0].percent = 41.6;
        // The progress line says the download already.
        assert_eq!(prepare_progress(Some(&library), &id), "");
        library.models[0].downloading = false;
        library.models[0].status = "en disco".into();
        assert_eq!(prepare_progress(Some(&library), &id), "Importando modelo…");
        library.models[0].status = "cliente".into();
        assert_eq!(prepare_progress(Some(&library), &id), "Repartiendo capas…");
    }

    /// With the start screen skipped the catalogue may not be there yet: a question to
    /// a fixed model waits for it, so that its loan is taken.
    #[test]
    fn a_question_before_the_catalogue_waits_for_it() {
        assert!(!chat_model_ready(None, &lending(), "qwen3-4b"));
        assert!(
            chat_model_ready(None, &Duty::default(), "qwen3-4b"),
            "no node of ours"
        );
    }

    /// The node bringing layers of a model the network already serves does not hide the
    /// small download that asking it takes.
    #[test]
    fn a_download_is_offered_while_the_node_brings_the_model() {
        let (mut library, id) = with_state("no disponible", false, 2);
        library.models[0].network_covers = true;
        let fetching = Duty {
            fetching: [id.clone()].into(),
            ..lending()
        };
        let step = chat_model_step(Some(&library), &fetching, &id);
        assert_eq!(step, ChatModelStep::Ask);
        assert!(download_question(Some(&library), &fetching, &id).is_some());
    }

    /// Nothing is offered for download while it is too soon to say who serves what.
    #[test]
    fn a_download_is_not_offered_while_the_node_settles() {
        let (library, id) = with_state("no disponible", false, 0);
        let settling = Duty {
            settling: true,
            ..lending()
        };
        let step = chat_model_step(Some(&library), &settling, &id);
        assert_eq!(step, ChatModelStep::Nothing);
        assert!(!chat_model_ready(Some(&library), &settling, &id));
        assert_eq!(download_question(Some(&library), &settling, &id), None);
        let mut status = Status::default();
        status.model.chosen = Some(id.clone());
        let waits = auto_wait(Some(&library), &settling, Some(&status), || true);
        assert_eq!(waits, Some(id), "an Auto chat waits too");
    }

    /// The fixture's first model (on this PC, fits, served by nobody) with `change`
    /// applied, and a second one that this PC serves whole.
    fn served_library(change: impl FnOnce(&mut LibraryModel)) -> Library {
        let mut library = library_fixture();
        for model in &mut library.models {
            (model.serving_here, model.serving_net) = (false, false);
            model.network_covers = false;
            model.downloading = false;
        }
        let other = library
            .models
            .iter_mut()
            .find(|m| m.id == "qwen3.5-0.8b")
            .unwrap();
        (other.serving_here, other.network_covers) = (true, true);
        change(&mut library.models[0]);
        library
    }

    /// This PC holds it whole.
    fn whole_here(model: &mut LibraryModel) {
        (model.serving_here, model.network_covers) = (true, true);
    }

    /// Part of its layers are here and the rest elsewhere.
    fn split(model: &mut LibraryModel) {
        whole_here(model);
        model.serving_net = true;
    }

    fn only_network(model: &mut LibraryModel) {
        (model.serving_net, model.network_covers) = (true, true);
    }

    fn lent_to(id: &str) -> Duty {
        Duty {
            loan: Some((id.into(), 600)),
            ..lending()
        }
    }

    #[test]
    fn a_closed_level_takes_a_model_the_network_covers_but_its_pcs_do_not() {
        let mut library = served_library(|m| {
            m.status = "listo".into();
            m.needs_network = false;
        });
        library.models[0].network_covers = true;
        let id = library.models[0].id.clone();
        let step = |duty: &Duty| chat_model_step(Some(&library), duty, &id);
        assert_eq!(step(&lending()), ChatModelStep::Nothing);
        let closed = Duty {
            allowed: Some(BTreeSet::new()),
            ..lending()
        };
        assert_eq!(step(&closed), ChatModelStep::Lend);
        // A pinned PC is not taken from its model.
        let pinned = Duty {
            pinned: Some("other".into()),
            ..closed.clone()
        };
        assert_eq!(step(&pinned), ChatModelStep::Nothing);
        // Nor when the PCs allowed hold it already.
        let held = Duty {
            allowed: Some([id.clone()].into()),
            ..lending()
        };
        assert_eq!(step(&held), ChatModelStep::Nothing);
    }

    fn outcome(library: &Library, duty: &Duty) -> String {
        model_outcome(library, duty, &library.models[0])
    }

    #[test]
    fn a_covered_model_says_who_serves_it() {
        for (change, list) in [
            (whole_here as fn(&mut LibraryModel), "Tu PC ya lo sirve"),
            (split, "Listo: lo sirven entre tu PC y la red"),
            (only_network, "Listo: lo sirve la red. Tu PC no cambia"),
        ] {
            let library = served_library(change);
            assert_eq!(outcome(&library, &lending()), list);
        }
        let asked = served_library(|m| {
            only_network(m);
            m.status = "no disponible".into();
            m.lacking_bytes.bytes = 1 << 30;
        });
        assert_eq!(
            outcome(&asked, &lending()),
            "Lo sirve la red. Para preguntarle hay que descargar 1,0 GiB. Se te preguntará antes"
        );
    }

    #[test]
    fn a_model_nobody_serves_says_what_this_pc_will_do() {
        let library = served_library(|_| {});
        assert_eq!(
            outcome(&library, &lending()),
            "Lo cargará tu PC y dejará de servir Qwen3.5-0.8B mientras lo uses"
        );
        // Only a part here: it loads the rest.
        let part = served_library(|m| m.serving_here = true);
        assert_eq!(
            outcome(&part, &lending()),
            "Lo cargará tu PC y dejará de servir Qwen3.5-0.8B mientras lo uses"
        );
        let settling = Duty {
            settling: true,
            ..lending()
        };
        assert_eq!(outcome(&library, &settling), "Comprobando quién lo sirve…");
        let fetching = Duty {
            fetching: ["qwen3-4b".to_string()].into(),
            ..lending()
        };
        assert_eq!(outcome(&library, &fetching), "Tu PC lo está descargando");
        let downloading = served_library(|m| m.downloading = true);
        assert_eq!(outcome(&downloading, &lending()), "Se está descargando");
        let missing = served_library(|m| {
            m.status = "no disponible".into();
            m.downloaded.bytes = 0;
        });
        assert_eq!(
            outcome(&missing, &lending()),
            "Hay que descargar 2,9 GiB. Se te preguntará antes"
        );
    }

    #[test]
    fn a_model_on_loan_is_loaded_only_once_this_pc_serves_it() {
        let lent = lent_to("qwen3-4b");
        let loaded = served_library(whole_here);
        assert_eq!(outcome(&loaded, &lent), "Tu PC ya lo sirve");
        let not_yet = served_library(|_| {});
        let loading = Duty {
            loading: true,
            ..lent.clone()
        };
        assert_eq!(outcome(&not_yet, &loading), "Tu PC lo está cargando");
    }

    #[test]
    fn a_model_that_cannot_be_chosen_says_why() {
        let library = served_library(|_| {});
        assert_eq!(
            outcome(&library, &pinned_to("hy3")),
            "No disponible: tu PC está fijado a Hy3 y nadie lo sirve"
        );
        assert_eq!(
            outcome(&library, &Duty::default()),
            "No disponible: tu PC no comparte o está parado, y nadie lo sirve"
        );
        let big = served_library(|m| m.needs_network = true);
        assert_eq!(
            outcome(&big, &lending()),
            "No disponible: no cabe en tu PC y nadie lo sirve"
        );
    }

    #[test]
    fn a_pin_says_it_serves_only_when_it_does() {
        let pinned = pinned_to("qwen3-4b");
        assert_eq!(
            outcome(&served_library(|_| {}), &pinned),
            "Tu PC está fijado a él"
        );
    }

    #[test]
    fn a_node_that_does_not_answer_says_only_that() {
        let library = served_library(whole_here);
        for (down, said) in [
            (
                Down::Stopped,
                "Tu nodo está parado: arráncalo para preguntar",
            ),
            (
                Down::Silent,
                "Tu nodo aún no responde: espera un momento para preguntar",
            ),
        ] {
            let duty = Duty {
                down: Some(down),
                ..lending()
            };
            for row in chat_model_options(Some(&library), None, None, &duty) {
                assert_eq!(row.outcome, said, "{}", row.id);
                // Neither green nor red: nobody can tell.
                assert!(row.usable.is_none(), "{}", row.id);
            }
            assert_eq!(why_not(Some(&library), &duty, "hy3"), "");
            let closed = chat_model_current(Some(&library), None, Some("qwen3-4b"), &duty);
            assert_eq!((closed.help.as_str(), closed.pc), (said, false));
        }
    }

    #[test]
    fn choosing_auto_says_what_happens_to_this_pc() {
        let lent = lent_to("qwen3-4b");
        let said = |duty: &Duty, fixed| auto_outcome(None, duty, None, fixed);
        assert_eq!(said(&lent, Some("qwen3-4b")), "Tu PC vuelve a Auto");
        assert_eq!(
            said(&lent, Some("hy3")),
            "Listo: IAMule elige el modelo. Tu PC no cambia"
        );
        assert_eq!(
            said(&pinned_to("hy3"), None),
            "Auto usa hy3 mientras tu PC esté fijado a él"
        );
        // What Auto picks has to be downloaded, unless the node does it by itself.
        let status = holding((0, 36), &[]);
        let mut picked = status.clone();
        picked.model.chosen = Some("qwen3-4b".into());
        let library = served_library(|m| {
            split(m);
            m.status = "parcial".into();
            m.lacking_bytes.bytes = 1 << 30;
        });
        let auto = |duty: &Duty| auto_outcome(Some(&library), duty, Some(&picked), None);
        assert_eq!(
            auto(&lending()),
            "Lo sirven entre tu PC y la red. Para preguntarle hay que descargar 1,0 GiB. Se te \
             preguntará antes"
        );
        let may = Duty {
            download: true,
            ..lending()
        };
        assert_eq!(auto(&may), "Listo: IAMule elige el modelo. Tu PC no cambia");
    }

    fn node_now<'a>(library: &'a Library, status: &'a Status) -> Now<'a> {
        Now {
            library: Some(library),
            status: Some(status),
            stopped: false,
            api_up: true,
        }
    }

    /// A status where this node holds `range` of the 36 layers of Qwen3-4B, and each
    /// peer of `peers` another range.
    fn holding(range: (u32, u32), peers: &[(u32, u32)]) -> Status {
        let mut status = Status::default();
        let share = |local, range| NodeShare {
            local,
            serving: vec![range],
            ..NodeShare::default()
        };
        let mut nodes = vec![share(true, range)];
        nodes.extend(peers.iter().map(|&range| share(false, range)));
        status.nodes.connected = peers.len() as u32;
        status.nodes.local.layers = vec![LayerStatus {
            model: "Qwen3-4B.gguf".into(),
            tramos: vec![Default::default()],
            ..LayerStatus::default()
        }];
        status.network = vec![NetworkModel {
            name: "Qwen3-4B.gguf".into(),
            id: Some("qwen3-4b".into()),
            layers: Some(36),
            covered: 36,
            state: NetworkState::Ready,
            tokens_per_second: None,
            nodes,
        }];
        status
    }

    #[test]
    fn the_line_of_this_pc_says_pin_or_loan_and_what_it_does() {
        let library = library_fixture();
        let status = holding((0, 36), &[]);
        let now = node_now(&library, &status);
        let line = |duty: &Duty, phase: Option<&Startup>| this_pc_line(now, duty, phase);
        assert_eq!(line(&lending(), None), "Tu PC: Auto · sirviendo Qwen3-4B");
        assert_eq!(
            line(&pinned_to("qwen3-4b"), None),
            "Tu PC: fijado a Qwen3-4B · sirviendo Qwen3-4B"
        );
        let lent = Duty {
            loan: Some(("qwen3-4b".into(), 61)),
            loading: true,
            ..lending()
        };
        assert_eq!(
            line(&lent, None),
            "Tu PC: Qwen3-4B, porque lo elegiste en un chat · cargando Qwen3-4B… · vuelve a \
             Auto en 2 min"
        );
        let used = Duty {
            loading: false,
            in_use: true,
            ..lent.clone()
        };
        assert_eq!(
            line(&used, None),
            "Tu PC: Qwen3-4B, porque lo elegiste en un chat · vuelve a Auto cuando dejes de \
             usarlo"
        );
        // It serves what the phase still says it is loading.
        let behind = Startup::Loading {
            model: "Qwen3-4B.gguf".into(),
            progress: None,
        };
        assert_eq!(
            line(&lending(), Some(&behind)),
            "Tu PC: Auto · sirviendo Qwen3-4B"
        );
        assert_eq!(
            this_pc_line(
                node_now(&library, &Status::default()),
                &lending(),
                Some(&behind)
            ),
            "Tu PC: Auto · cargando Qwen3-4B…"
        );
        assert_eq!(
            line(&lending(), Some(&Startup::Switching)),
            "Tu PC: Auto · cambiando de modelo…"
        );
        let nothing = Status::default();
        let idle = Startup::Nothing {
            why: Idle::NothingToTake,
        };
        assert_eq!(
            this_pc_line(node_now(&library, &nothing), &lending(), Some(&idle)),
            "Tu PC: Auto · sin modelo: la red ya lo cubre o aquí no cabe"
        );
        let stopped = Now {
            stopped: true,
            ..now
        };
        assert_eq!(
            this_pc_line(stopped, &lending(), None),
            "Tu PC: Auto · nodo parado"
        );
        let part = holding((0, 18), &[(18, 36)]);
        assert_eq!(
            this_pc_line(node_now(&library, &part), &lending(), None),
            "Tu PC: Auto · sirviendo parte de Qwen3-4B"
        );
    }

    #[test]
    fn the_line_of_this_pc_says_what_answers_while_another_is_prepared() {
        let library = library_fixture();
        let mut status = holding((0, 36), &[]);
        let line = |status: &Status| this_pc_line(node_now(&library, status), &lending(), None);
        // An API from before says nothing of it, and one that prepares nothing, null.
        for json in ["{}", r#"{"preparing":null}"#] {
            let read: Status = serde_json::from_str(json).unwrap();
            assert!(read.preparing.is_none(), "{json}");
        }
        assert_eq!(line(&status), "Tu PC: Auto · sirviendo Qwen3-4B");
        let read: Status = serde_json::from_str(
            r#"{"preparing":{"serving":"Qwen3-4B.gguf","model":"Next-9B.gguf",
                "done_bytes":0,"total_bytes":0,"ready":false}}"#,
        )
        .unwrap();
        status.preparing = read.preparing;
        // Without the id it is looked for by name; with it, the id is taken.
        assert_eq!(preparing_id(Some(&library), Some(&status)), None);
        let json = r#"{"preparing":{"model":"Next-9B.gguf","id":"next-9b"}}"#;
        let said: Status = serde_json::from_str(json).unwrap();
        assert_eq!(preparing_id(Some(&library), Some(&said)), Some("next-9b"));
        assert_eq!(
            line(&status),
            "Tu PC: Auto · contesta con Qwen3-4B · preparando Next-9B"
        );
        let next = status.preparing.as_mut().unwrap();
        (next.done_bytes, next.total_bytes) = (439, 1000);
        assert_eq!(
            line(&status),
            "Tu PC: Auto · contesta con Qwen3-4B · preparando Next-9B, 43 %"
        );
        status.preparing.as_mut().unwrap().done_bytes = 1000;
        assert!(line(&status).ends_with("preparando Next-9B, 99 %"));
        status.preparing.as_mut().unwrap().ready = true;
        assert_eq!(
            line(&status),
            "Tu PC: Auto · contesta con Qwen3-4B · Next-9B listo; cambiará en un momento tranquilo"
        );
        // At the handover the load is said, as always.
        let switching = this_pc_line(
            node_now(&library, &status),
            &lending(),
            Some(&Startup::Switching),
        );
        assert_eq!(switching, "Tu PC: Auto · cambiando de modelo…");
    }

    #[test]
    fn a_load_draws_a_bar_of_what_it_has_read() {
        crate::i18n::select("es");
        let phase = |done, eta_secs| Startup::Loading {
            model: "Qwen3.5-9B".into(),
            progress: Some(iamule_control::LoadProgress {
                done,
                total: 1000,
                eta_secs,
            }),
        };
        assert_eq!(
            loading_progress(&phase(439, Some(12))),
            Some((
                "Cargando Qwen3.5-9B — 43 % · Quedan unos 12 s".into(),
                0.439
            ))
        );
        assert_eq!(
            loading_progress(&phase(999, None)).unwrap().0,
            "Cargando Qwen3.5-9B — 99 %"
        );
        assert_eq!(loading_progress(&phase(1500, None)).unwrap().1, 1.0);
        let long = loading_progress(&phase(1, Some(900))).unwrap().0;
        assert_eq!(long, "Cargando Qwen3.5-9B — 0 % · Quedan unos 15 min");
        // A load that says no bytes: nothing to draw.
        let unknown = Startup::Loading {
            model: "Qwen3.5-9B".into(),
            progress: None,
        };
        assert_eq!(loading_progress(&unknown), None);
    }

    #[test]
    fn the_line_of_the_network_counts_who_holds_each_model() {
        let library = library_fixture();
        let line = |status: &Status| network_line(node_now(&library, status), true);
        assert_eq!(
            line(&holding((0, 36), &[])),
            "La red: no hay otros PC conectados"
        );
        assert_eq!(
            line(&holding((0, 36), &[(0, 36)])),
            "La red: Qwen3-4B (2 PC, contando el tuyo)"
        );
        assert_eq!(
            line(&holding((0, 18), &[(18, 36)])),
            "La red: Qwen3-4B (por partes entre 2 PC, contando el tuyo)"
        );
        let mut mine = holding((0, 36), &[]);
        mine.nodes.connected = 1;
        assert_eq!(line(&mine), "La red: Qwen3-4B (solo el tuyo)");
        let mut loading = holding((0, 36), &[(0, 36)]);
        loading.network[0].state = NetworkState::Loading;
        assert_eq!(line(&loading), "La red: Qwen3-4B (cargando)");
        mine.network.clear();
        assert_eq!(
            network_line(node_now(&library, &mine), false),
            "La red (solo local): nadie sirve ningún modelo ahora"
        );
    }

    #[test]
    fn the_line_of_the_network_names_only_catalogue_models() {
        let library = library_fixture();
        let line = |status: &Status| network_line(node_now(&library, status), true);
        let mut status = holding((0, 36), &[(0, 36)]);
        let mut other = status.network[0].clone();
        other.name = "Any name a node says".into();
        other.id = None;
        status.network.push(other);
        assert_eq!(line(&status), "La red: Qwen3-4B (2 PC, contando el tuyo)");
        status.network.remove(0);
        assert_eq!(line(&status), "La red: nadie sirve ningún modelo ahora");
    }

    #[test]
    fn a_question_sent_names_the_model_this_pc_is_getting_ready() {
        let library = served_library(|_| {});
        let lent = Duty {
            loan: Some(("qwen3-4b".into(), 600)),
            loading: true,
            ..lending()
        };
        assert_eq!(
            waiting_text(Some(&library), &lent, "qwen3-4b", true).as_deref(),
            Some("Preparando Qwen3-4B en tu PC…")
        );
        assert_eq!(waiting_text(Some(&library), &lent, "qwen3-4b", false), None);
        let asking = served_library(|m| {
            only_network(m);
            m.downloading = true;
        });
        assert_eq!(
            waiting_text(Some(&asking), &lending(), "qwen3-4b", true).as_deref(),
            Some("Descargando lo necesario para preguntar a Qwen3-4B…")
        );
        assert_eq!(
            waiting_text(Some(&library), &lending(), "qwen3-4b", true),
            None
        );
    }
}
