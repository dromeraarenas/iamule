//! Puts what the view says into the models of the window, in place: a row that
//! did not change is not touched, so the lists neither flicker nor lose their scroll.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use slint::{ComponentHandle, Image, Model, ModelRc, SharedString, VecModel};

use crate::agent_config::{self, ConfigKind};
use crate::agents::{AgentsReply, Entry};
use crate::chats::{Attachment, Message};
use crate::client::Fetch;
use crate::downloads::Downloads;
use crate::i18n::tr;
use crate::library::Library;
use crate::markdown::{self, Block};
use crate::media::THUMB_SIDE;
use crate::scope::{self, Choice, OwnPeer, OwnPeers};
use crate::session::{ChatSession, Wait, said_again};
use crate::status::Status;
use crate::view::{
    self, BusyKind, DownloadQuestion, LineState, SegmentKind, StateKind, TransferKind,
};
use crate::{
    ActivityRow, AgentRow, AllowedFolder, AppWindow, BlockKind, ChatBlock, ChatMessageRow,
    ChatModelState, ChatRow, DiskRow, FileRow, ModelChoice, ModelRow, NodeRow, OwnGroup, OwnPc,
    OwnPcs, PeerRow, QueuedRow, SegmentRow, TransferRow,
};
use iamule_control::visible;

/// A stopped download that no row of the list carries.
fn error_row(row: view::TransferRow) -> TransferRow {
    TransferRow {
        title: row.title.into(),
        reason: row.reason.into(),
        hint: row.hint.into(),
        resume: row.resume.into(),
    }
}

/// What a page says while the node starts. The pages compare their `data-state` with the same text.
pub fn starting() -> String {
    tr("Starting…")
}

/// What a page says when the API is down.
pub fn no_data() -> String {
    tr("No data: the node is not running.")
}

/// Makes `model` hold `rows`: rows that are equal stay as they are, the ones that
/// changed are replaced, and the model grows or shrinks at the end.
pub fn sync_model<T: Clone + PartialEq + 'static>(model: &VecModel<T>, rows: Vec<T>) {
    let current = model.row_count();
    for (index, row) in rows.iter().enumerate() {
        if index >= current {
            model.push(row.clone());
        } else if model.row_data(index).as_ref() != Some(row) {
            model.set_row_data(index, row.clone());
        }
    }
    while model.row_count() > rows.len() {
        model.remove(model.row_count() - 1);
    }
}

/// Where the answer to the question at `at` is, if it has one.
fn answer_of(messages: &[Message], at: usize) -> Option<usize> {
    (messages.iter().enumerate())
        .skip(at + 1)
        .take_while(|(_, m)| m.role != "user")
        .filter(|(_, m)| m.role == "assistant")
        .map(|(at, _)| at)
        .last()
}

/// The image of a PNG in base64. Slint reads no PNG from memory, but it does draw an SVG
/// with one inside.
fn thumbnail(png: &str) -> Option<Image> {
    let base64 = |c: char| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=');
    // Nothing else may get into the SVG.
    if png.is_empty() || !png.chars().all(base64) {
        return None;
    }
    let side = THUMB_SIDE;
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{side}\" height=\"{side}\">\
         <image width=\"{side}\" height=\"{side}\" href=\"data:image/png;base64,{png}\"/></svg>"
    );
    Image::load_from_svg_data(svg.as_bytes()).ok()
}

/// The blocks of a model's answer as the window draws them.
fn chat_blocks(content: &str) -> Vec<ChatBlock> {
    markdown::blocks(content)
        .into_iter()
        .map(|part| match part {
            Block::Text(text) => ChatBlock {
                kind: BlockKind::Text,
                styled: markdown::styled(&text),
                ..Default::default()
            },
            Block::Heading { level, text } => ChatBlock {
                kind: BlockKind::Heading,
                text: markdown::plain(&text).into(),
                level: level.into(),
                ..Default::default()
            },
            Block::Code { lang, text } => ChatBlock {
                kind: BlockKind::Code,
                openable: lang.eq_ignore_ascii_case("html") || lang.eq_ignore_ascii_case("svg"),
                text: text.into(),
                lang: lang.into(),
                ..Default::default()
            },
        })
        .collect()
}

/// The question the open chat would send next.
pub struct Draft<'a> {
    /// The model the chat is fixed to; `None` is Auto.
    pub fixed: Option<&'a str>,
    /// Whether it carries pictures.
    pub pictured: bool,
}

/// The models the window reads, kept to update them in place.
pub struct Models {
    peers: Rc<VecModel<PeerRow>>,
    models: Rc<VecModel<ModelRow>>,
    on_disk: Rc<VecModel<DiskRow>>,
    /// The last catalogue the API gave: the Downloads screen lists its models too.
    library: RefCell<Option<Library>>,
    /// What this PC serves by the person's wish, which the rows of its disk say.
    duty: RefCell<view::Duty>,
    /// The last transfers, and the model of the chat: its progress is theirs.
    transfer_rows: RefCell<Option<Downloads>>,
    chat_model: RefCell<Option<String>>,
    /// The closed selector's row without progress (its id is `auto` for a chat on Auto).
    chat_current: RefCell<view::ChatModelOption>,
    /// The line and the bar of the model the chat waits for while this PC loads it.
    loading: RefCell<Option<(String, f32)>>,
    /// The last model this PC loaded for the wait now showing: what follows until the
    /// first word is the end of that load, not another one.
    loaded: RefCell<Option<String>>,
    /// The person's own PCs as last listed: they name the rows of the Network screen.
    own: RefCell<Vec<OwnPeer>>,
    /// What the open chat's question waits for.
    wait: RefCell<Option<Wait>>,
    /// The id of the model this PC gets ready while another answers.
    preparing: RefCell<Option<String>>,
    nodes: Rc<VecModel<NodeRow>>,
    segments: Rc<VecModel<SegmentRow>>,
    transfers: Rc<VecModel<TransferRow>>,
    agents: Rc<VecModel<AgentRow>>,
    activity: Rc<VecModel<ActivityRow>>,
    folders: Rc<VecModel<AllowedFolder>>,
    own_groups: Rc<VecModel<OwnGroup>>,
    own_pcs: Rc<VecModel<OwnPc>>,
    model_options: Rc<VecModel<SharedString>>,
    chats: Rc<VecModel<ChatRow>>,
    chat_queue: Rc<VecModel<QueuedRow>>,
    chat_messages: Rc<VecModel<ChatMessageRow>>,
    /// The id of the chat whose rows the models hold.
    shown_chat: Cell<Option<u64>>,
    /// The files waiting to go with the next question.
    chat_attached: Rc<VecModel<FileRow>>,
    /// The thumbnails already made, by their PNG.
    thumbs: RefCell<HashMap<Arc<str>, Image>>,
    /// The blocks of each message of the chat, by position, with the text they were
    /// made from: a `ModelRc` is never equal to another, so a message that did not
    /// change keeps its own and its row is left alone.
    chat_blocks: RefCell<Vec<(bool, String, ModelRc<ChatBlock>)>>,
    chat_model_options: Rc<VecModel<SharedString>>,
    /// The selector's options (the model id of each row of `chat_model_options`): the labels
    /// carry the state, which changes, so a choice is resolved by position.
    chat_options: RefCell<Vec<view::ChatModelOption>>,
    /// What is typed in the selector's search, and the rows it leaves.
    chat_model_query: RefCell<String>,
    chat_model_rows: Rc<VecModel<ModelChoice>>,
    api_http: &'static str,
}

/// Why the last order or download failed, on Downloads and on the chat; empty for none.
pub fn set_order_notice(window: &AppWindow, text: &str) {
    window.set_catalogue_notice(text.into());
    window
        .global::<ChatModelState>()
        .set_order_notice(text.into());
}

fn model_choice(index: i32, option: &view::ChatModelOption) -> ModelChoice {
    ModelChoice {
        index,
        label: option.label.as_str().into(),
        sub: option.sub.as_str().into(),
        help: option.help.as_str().into(),
        outcome: option.outcome.as_str().into(),
        note: option.note.as_str().into(),
        bar: match option.usable {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        pc: option.pc,
        net: option.net,
        percent: SharedString::new(),
        progress: 0.0,
    }
}

fn set_progress(choice: &mut ModelChoice, fraction: f32) {
    choice.percent = format!("{} %", (fraction * 100.0).floor()).into();
    choice.progress = fraction;
}

fn state_kind(kind: StateKind) -> i32 {
    match kind {
        StateKind::Ready => 0,
        StateKind::Loading => 1,
        StateKind::Missing => 2,
        StateKind::Unknown => 3,
    }
}

fn busy_kind(kind: BusyKind) -> i32 {
    match kind {
        BusyKind::Idle => 0,
        BusyKind::Queued => 1,
        BusyKind::Working => 2,
    }
}

fn segment_kind(kind: SegmentKind) -> i32 {
    match kind {
        SegmentKind::Serving => 0,
        SegmentKind::Disk => 1,
        SegmentKind::Loading => 2,
    }
}

impl Models {
    /// Creates the models and hands them to the window.
    pub fn attach(window: &AppWindow, api_http: &'static str) -> Self {
        let me = Self {
            peers: Rc::default(),
            models: Rc::default(),
            on_disk: Rc::default(),
            transfer_rows: RefCell::default(),
            chat_model: RefCell::default(),
            chat_current: RefCell::default(),
            loading: RefCell::default(),
            loaded: RefCell::default(),
            own: RefCell::default(),
            wait: RefCell::default(),
            preparing: RefCell::default(),
            library: RefCell::default(),
            duty: RefCell::default(),
            nodes: Rc::default(),
            segments: Rc::default(),
            transfers: Rc::default(),
            agents: Rc::default(),
            activity: Rc::default(),
            folders: Rc::default(),
            own_groups: Rc::default(),
            own_pcs: Rc::default(),
            model_options: Rc::default(),
            chats: Rc::default(),
            chat_queue: Rc::default(),
            chat_messages: Rc::default(),
            shown_chat: Cell::default(),
            chat_attached: Rc::default(),
            thumbs: RefCell::default(),
            chat_blocks: RefCell::default(),
            chat_model_options: Rc::default(),
            chat_options: RefCell::default(),
            chat_model_query: RefCell::default(),
            chat_model_rows: Rc::default(),
            api_http,
        };
        window.set_peers(ModelRc::from(me.peers.clone()));
        window.set_models(ModelRc::from(me.models.clone()));
        window.set_on_disk(ModelRc::from(me.on_disk.clone()));
        window.set_model_nodes(ModelRc::from(me.nodes.clone()));
        window.set_model_segments(ModelRc::from(me.segments.clone()));
        window.set_transfers(ModelRc::from(me.transfers.clone()));
        window.set_agents(ModelRc::from(me.agents.clone()));
        window.set_agent_activity(ModelRc::from(me.activity.clone()));
        window.set_agent_folders(ModelRc::from(me.folders.clone()));
        let pcs = window.global::<OwnPcs>();
        pcs.set_groups(ModelRc::from(me.own_groups.clone()));
        pcs.set_rows(ModelRc::from(me.own_pcs.clone()));
        window.set_agent_model_options(ModelRc::from(me.model_options.clone()));
        window.set_chats(ModelRc::from(me.chats.clone()));
        window.set_chat_queue(ModelRc::from(me.chat_queue.clone()));
        window.set_chat_messages(ModelRc::from(me.chat_messages.clone()));
        window.set_chat_attached(ModelRc::from(me.chat_attached.clone()));
        window.set_chat_model_options(ModelRc::from(me.chat_model_options.clone()));
        window.set_chat_model_rows(ModelRc::from(me.chat_model_rows.clone()));
        me
    }

    /// Shows a fresh status.
    pub fn apply(&self, window: &AppWindow, status: &Status) {
        let network = view::network_view(status, &self.own.borrow());
        sync_model(
            &self.peers,
            network
                .peers
                .into_iter()
                .map(|row| PeerRow {
                    peer: row.peer.into(),
                    name: row.name.into(),
                    local: row.local,
                    working: row.working,
                    serving: row.serving.into(),
                    latency: row.latency.into(),
                    priority: row.priority.into(),
                    preferred: row.preferred,
                })
                .collect(),
        );
        window.set_network_summary(network.summary.into());
        window.set_credits(network.credits.into());

        let models = view::models_view(status);
        let (mut rows, mut nodes, mut segments) = (Vec::new(), Vec::new(), Vec::new());
        for (model_index, model) in models.models.iter().enumerate() {
            let model_index = model_index as i32;
            rows.push(ModelRow {
                name: model.name.clone().into(),
                id: model.id.clone().into(),
                spread: model.spread.clone().into(),
                covered: model.covered.clone().into(),
                fraction: model.fraction,
                state: model.state.clone().into(),
                state_kind: state_kind(model.state_kind),
                speed: model.speed.clone().into(),
                chosen: model.chosen,
            });
            for (node_index, node) in model.detail.iter().enumerate() {
                let node_index = node_index as i32;
                nodes.push(NodeRow {
                    model_index,
                    node_index,
                    short: node.short.clone().into(),
                    local: node.local,
                    text: node.text.clone().into(),
                });
                segments.extend(node.segments.iter().map(|segment| SegmentRow {
                    model_index,
                    node_index,
                    start: segment.start,
                    len: segment.len,
                    kind: segment_kind(segment.kind),
                }));
            }
        }
        if window.get_selected_model() >= rows.len() as i32 {
            window.set_selected_model(-1);
        }
        sync_model(&self.models, rows);
        sync_model(&self.nodes, nodes);
        sync_model(&self.segments, segments);
        window.set_folder_hint(view::needs_folder_hint(status));
        window.set_review_notice(view::review_text(status).into());
        window.set_data_state(SharedString::new());
    }

    /// Shows the catalogue the API gave. With `None` (the API stopped or starting) the last
    /// rows stay and the buttons turn off: nothing is asked of an API that does not answer.
    pub fn show_library(&self, window: &AppWindow, library: Option<&Library>) {
        window.set_catalogue_fresh(library.is_some());
        let Some(library) = library else { return };
        self.show_models(window, library);
        // A failed download says so until the next one starts (from here or the web
        // panel); an order's own notice (set by the caller) stays while the last
        // download did not fail.
        if library.download.error.is_some() {
            // The chat says it only for its own model (`show_chat_progress`).
            window.set_catalogue_notice(tr("The last download failed.").into());
        } else if library.download.running {
            set_order_notice(window, "");
        }
        *self.library.borrow_mut() = Some(library.clone());
    }

    /// What this PC serves by the person's wish changed: the rows of the models on its
    /// disk say it.
    pub fn show_duty(&self, window: &AppWindow, duty: &view::Duty) {
        if *self.duty.borrow() == *duty {
            return;
        }
        *self.duty.borrow_mut() = duty.clone();
        if let Some(library) = self.library.borrow().as_ref() {
            self.show_models(window, library);
        }
    }

    /// The one list of models: what is on disk and what is coming, one row each.
    fn show_models(&self, window: &AppWindow, library: &Library) {
        let duty = self.duty.borrow();
        let downloads = self.transfer_rows.borrow();
        let transfers = downloads
            .as_ref()
            .map(|downloads| view::transfers_view(downloads, Some(library)))
            .unwrap_or_default();
        let (lines, errors) = view::model_list(library, &transfers, &duty);
        sync_model(
            &self.on_disk,
            lines
                .into_iter()
                .map(|line| DiskRow {
                    id: line.id.into(),
                    name: line.name.into(),
                    size: line.size.into(),
                    note: line.note.into(),
                    state: match line.state {
                        LineState::Here => 0,
                        LineState::Downloading => 1,
                        LineState::Missing => 2,
                    },
                    fraction: line.fraction,
                    can_delete: line.can_delete,
                    can_pin: line.can_pin,
                    can_get: line.can_get,
                    reason: line.reason.into(),
                    hint: line.hint.into(),
                    resume: line.resume.into(),
                })
                .collect(),
        );
        sync_model(&self.transfers, errors.into_iter().map(error_row).collect());
        window.set_on_disk_total(view::disk_view(library, &duty).total.into());
    }

    /// Shows every transfer of the node and of the API. Without an answer (the API is
    /// down, starting or older than this app) the page is emptied, so no row keeps
    /// showing a speed that is no longer true, and the dot of the sidebar goes out.
    pub fn show_downloads(&self, window: &AppWindow, downloads: Option<Downloads>) {
        *self.transfer_rows.borrow_mut() = downloads;
        self.show_chat_progress(window, self.library.borrow().as_ref());
        let library = self.library.borrow();
        if let Some(library) = library.as_ref() {
            self.show_models(window, library);
        }
        let transfers = self.transfer_rows.borrow();
        let Some(downloads) = transfers.as_ref() else {
            if library.is_none() {
                sync_model(&self.transfers, Vec::new());
            }
            window.set_downloads_banner(SharedString::new());
            window.set_downloads_banner_warn(false);
            window.set_downloads_active(false);
            return;
        };
        let view = view::transfers_view(downloads, library.as_ref());
        if library.is_none() {
            // No catalogue to make the list with: a stop is still said.
            let stopped = view
                .rows
                .into_iter()
                .filter(|row| row.kind == TransferKind::Stopped);
            sync_model(&self.transfers, stopped.map(error_row).collect());
        }
        window.set_downloads_banner(view.banner.into());
        window.set_downloads_banner_warn(view.banner_warn);
        window.set_downloads_active(view.active);
    }

    /// Shows the agents, and the activity, connection and model of the selected one.
    /// The selection stays if it still exists; if not, it is cleared.
    pub fn show_agents(
        &self,
        window: &AppWindow,
        reply: &AgentsReply,
        entries: &[Entry],
        status: Option<&Status>,
        now: u64,
    ) {
        let rows = view::agents_view(reply, now);
        let mut selected = window.get_selected_agent().to_string();
        if !rows.iter().any(|row| row.key == selected) {
            selected.clear();
            window.set_selected_agent(SharedString::new());
        }
        sync_model(
            &self.agents,
            rows.into_iter()
                .map(|row| AgentRow {
                    preset: if row.known {
                        String::new()
                    } else {
                        view::kind_name(row.key.trim_start_matches('?')).to_string()
                    }
                    .into(),
                    key: row.key.into(),
                    name: row.name.into(),
                    state: row.state.into(),
                    model: row.model.into(),
                    usage: row.usage.into(),
                    busy: row.busy.into(),
                    busy_kind: busy_kind(row.busy_kind),
                    known: row.known,
                    revoked: row.revoked,
                })
                .collect(),
        );
        sync_model(
            &self.activity,
            view::activity_view(entries, &selected, now)
                .into_iter()
                .map(|row| ActivityRow {
                    when: row.when.into(),
                    model: row.model.into(),
                    tokens: row.tokens.into(),
                    speed: row.speed.into(),
                    nodes: row.nodes.into(),
                    note: row.note.into(),
                })
                .collect(),
        );
        // Those without a key or without access have no connection to show.
        let agent = reply
            .agents
            .iter()
            .find(|agent| agent.id == selected && !agent.revoked);
        let options = view::model_options(status, agent.and_then(|a| a.model.as_deref()));
        let chosen = agent.and_then(|a| a.model.as_deref()).unwrap_or("Auto");
        let index = options.iter().position(|o| o == chosen).unwrap_or(0) as i32;
        sync_model(
            &self.model_options,
            options.into_iter().map(SharedString::from).collect(),
        );
        window.set_agent_model_index(index);
        let brake = agent.and_then(|agent| agent.brake);
        window.set_agent_brake(brake.unwrap_or(false));
        window.set_agent_brake_known(brake.is_some());
        sync_model(
            &self.folders,
            agent
                .map_or(&[][..], |agent| agent.folders.as_slice())
                .iter()
                .map(|path| AllowedFolder {
                    path: path.as_str().into(),
                    shown: visible(path).into(),
                })
                .collect(),
        );
        let key = agent.map_or("", |agent| agent.key.as_str());
        let base_url = agent_config::base_url(self.api_http);
        let kind = ConfigKind::of_index(window.get_config_kind());
        window.set_agent_key(key.into());
        window.set_config_text(if key.is_empty() {
            SharedString::new()
        } else {
            agent_config::config_text(kind, &base_url, key).into()
        });
        window.set_agent_base_url(base_url.into());
    }

    /// The model id of the chat selector's row `index`; `auto` for a row that is not there.
    pub fn chat_model_id(&self, index: i32) -> String {
        usize::try_from(index)
            .ok()
            .and_then(|index| self.chat_options.borrow().get(index).map(|o| o.id.clone()))
            .unwrap_or_else(|| "auto".into())
    }

    /// The person typed in the selector's search: shows the models that match.
    pub fn search_chat_models(&self, query: &str) {
        *self.chat_model_query.borrow_mut() = query.to_string();
        self.show_chat_model_rows(self.library.borrow().as_ref());
    }

    /// Draws under the chat the load it waits for, or takes it away.
    pub fn show_loading(&self, window: &AppWindow, loading: Option<(String, f32)>) {
        if self.loading.replace(loading.clone()) != loading {
            self.show_chat_progress(window, self.library.borrow().as_ref());
        }
    }

    /// The downloads as the chat shows them: in the closed selector, in the rows of the
    /// list and under it. Read again on every poll.
    fn show_chat_progress(&self, window: &AppWindow, library: Option<&Library>) {
        let transfers = self.transfer_rows.borrow();
        let chat_model = self.chat_model.borrow();
        let current = self.chat_current.borrow();
        let auto = current.id == "auto";
        let shown = view::downloading_id(
            library,
            transfers.as_ref(),
            chat_model.as_deref(),
            auto,
            self.preparing.borrow().as_deref(),
        );
        // With the node down and no list of transfers, the catalogue is old.
        let stale = transfers.is_none() && self.duty.borrow().down.is_some();
        let progress = (shown.as_deref())
            .filter(|_| !stale)
            .and_then(|id| view::chat_progress(library, transfers.as_ref(), id));
        let state = window.global::<ChatModelState>();
        let mut choice = model_choice(state.get_current().index, &current);
        if let (Some(id), Some((_, fraction))) = (shown.as_deref(), &progress) {
            set_progress(&mut choice, *fraction);
            // Auto names the model it picks: the bar of another says which.
            if auto && chat_model.as_deref() != Some(id) {
                let name = self
                    .chat_options
                    .borrow()
                    .iter()
                    .find(|o| o.id == id)
                    .map(|o| o.label.clone());
                choice.label = format!("{} · {}", tr("Auto"), name.as_deref().unwrap_or(id)).into();
            }
        }
        state.set_current(choice);
        // The bar over the box: a download says more than the load after it, and that
        // more than a wait that gives no figures.
        let (loading, wait) = (self.loading.borrow(), self.wait.borrow());
        let preparing = wait.as_ref().filter(|wait| wait.bar).map(|wait| {
            (wait.percent).map_or(view::UNKNOWN_FRACTION, |percent| f32::from(percent) / 100.0)
        });
        let mut loaded = self.loaded.borrow_mut();
        match (wait.as_ref(), loading.as_ref()) {
            (None, _) => *loaded = None,
            (_, Some((model, _))) => *loaded = Some(model.clone()),
            _ => {}
        }
        // Nothing heard yet of the question, or the parts that answer it are loading.
        let ending = (wait.as_ref())
            .is_some_and(|wait| wait.bar || (!wait.covers && wait.text == tr("Thinking…")));
        // A download says more than the load after it, and that more than what the PC
        // that answers says of its own: (label, fraction, what it is about, whether a download).
        let bar = match progress {
            Some((_, fraction)) => Some((
                tr("Downloading model"),
                fraction,
                shown.clone().unwrap_or_default(),
                true,
            )),
            None => match loading.as_ref() {
                Some((model, fraction)) => {
                    Some((tr("Loading model"), *fraction, model.clone(), false))
                }
                None => match loaded.as_ref().filter(|_| ending) {
                    Some(model) => Some((tr("Loading model"), view::FULL, model.clone(), false)),
                    None => preparing
                        .map(|fraction| (tr("Loading model"), fraction, String::new(), false)),
                },
            },
        };
        // The bar stands for the text of the wait only when the wait is that load.
        // "Thinking…" says nothing a load's own bar does not.
        let thinking = tr("Thinking…");
        let own = |wait: &Wait| {
            (bar.as_ref())
                .is_some_and(|(_, _, _, download)| wait.bar || (!download && wait.text == thinking))
        };
        let said = (wait.as_ref()).filter(|wait| !own(wait));
        state.set_waiting(said.map_or_else(SharedString::new, |wait| (&wait.text).into()));
        state.set_waiting_covers(wait.as_ref().is_some_and(|wait| wait.covers));
        let (line, fraction, about, download) = bar.unwrap_or_default();
        state.set_progress_of(about.into());
        state.set_downloading(download);
        let failed = library.is_some_and(|l| {
            l.download.error.is_some() && l.download.id.as_deref() == chat_model.as_deref()
        });
        let failed = if failed {
            tr("The last download failed.")
        } else {
            String::new()
        };
        state.set_failed(failed.into());
        state.set_progress(line.into());
        state.set_fraction(fraction);
        self.show_chat_model_rows(library);
    }

    /// Shows who receives the questions and whether those PCs may not answer the
    /// `draft` one.
    pub fn show_level(
        &self,
        window: &AppWindow,
        choice: &Choice,
        status: Option<&Status>,
        library: Option<&Library>,
        duty: &view::Duty,
        draft: Draft<'_>,
    ) {
        let Draft { fixed, pictured } = draft;
        let shown = choice.shown();
        let settings = window.global::<OwnPcs>();
        settings.set_level_known(shown.is_some());
        settings.set_level_index(shown.map_or(-1, scope::index_of));
        settings.set_level_notice(choice.notice().into());
        let state = window.global::<ChatModelState>();
        state.set_level_notice(choice.notice().into());
        let own = status.and_then(|status| status.own_scope.as_ref());
        let warning = own.zip(shown).map(|(own, level)| {
            let loads_here = view::chat_model_of(fixed, status).is_some_and(|id| {
                view::chat_model_step(library, duty, id) == view::ChatModelStep::Lend
                    || (duty.loading && duty.serves(id))
            });
            let model = fixed.map(|id| (id, view::name_of(library, id)));
            scope::warning(own, level, model, loads_here, pictured)
        });
        state.set_level_warning(warning.unwrap_or_default().into());
    }

    /// Shows the person's groups of PCs; `None` from an API that has none.
    pub fn show_own_pcs(&self, window: &AppWindow, listed: Option<&OwnPeers>) {
        // A reading that failed, or a node that is stopped: the last list stands, but
        // nobody is known to be connected.
        let Some(listed) = listed else {
            for (at, pc) in self.own_pcs.iter().enumerate() {
                if pc.connected {
                    let connected = false;
                    self.own_pcs.set_row_data(at, OwnPc { connected, ..pc });
                }
            }
            return;
        };
        *self.own.borrow_mut() = listed.computers();
        let pcs = window.global::<OwnPcs>();
        // The first group starts unfolded; from then on it is as the person leaves it.
        if !pcs.get_known()
            && let Some(first) = listed.groups.first()
        {
            pcs.set_open(first.id.to_string().into());
        }
        pcs.set_known(true);
        pcs.set_any_on(!listed.none_on());
        pcs.set_code(listed.me.as_deref().unwrap_or_default().into());
        // The PCs before their groups: a group that appears finds its own already there.
        sync_model(
            &self.own_pcs,
            (listed.groups.iter())
                .flat_map(|group| group.peers.iter().map(move |pc| (group.id, pc)))
                .map(|(group, pc)| OwnPc {
                    group: group.to_string().into(),
                    id: pc.id.as_str().into(),
                    name: pc.shown().into(),
                    code: view::short_peer(&pc.id).into(),
                    connected: pc.connected,
                    unlisted: pc.unlisted,
                })
                .collect(),
        );
        sync_model(
            &self.own_groups,
            (listed.groups.iter())
                .map(|group| OwnGroup {
                    id: group.id.to_string().into(),
                    name: group.name.as_str().into(),
                    on: group.on,
                    count: group.peers.len() as i32,
                })
                .collect(),
        );
    }

    /// The question before getting a model that is not on this PC, or none.
    pub fn show_question(&self, window: &AppWindow, question: Option<DownloadQuestion>) {
        let question = question.unwrap_or_default();
        let state = window.global::<ChatModelState>();
        state.set_ask_title(question.title.into());
        state.set_ask_text(question.text.into());
        state.set_ask_download(question.download);
        state.set_ask_network(question.network);
        state.set_ask_file(question.file);
    }

    fn show_chat_model_rows(&self, library: Option<&Library>) {
        let transfers = self.transfer_rows.borrow();
        let options = self.chat_options.borrow();
        // Asked of every row: with nothing downloading there is nothing to look for.
        let busy = view::anything_downloading(library, transfers.as_ref());
        let rows = view::filter_chat_models(&options, &self.chat_model_query.borrow())
            .into_iter()
            .map(|index| {
                let option = &options[index];
                let mut choice = model_choice(index as i32, option);
                if busy
                    && let Some((_, fraction)) =
                        view::chat_progress(library, transfers.as_ref(), &option.id)
                {
                    set_progress(&mut choice, fraction);
                }
                choice
            })
            .collect();
        sync_model(&self.chat_model_rows, rows);
    }

    /// Shows the chats list, the open chat, its model selector and its context. The
    /// agent selection is not touched: the chat waits behind the agent's detail.
    pub fn show_chat(
        &self,
        window: &AppWindow,
        session: &ChatSession,
        status: Option<&Status>,
        library: Option<&Library>,
        now: u64,
        duty: &view::Duty,
    ) {
        let open = session.open();
        // Another chat: nothing of the one before is reused. A row written over would
        // keep its elements and their state, and the software renderer repaints the
        // whole window only when elements go away.
        if self.shown_chat.replace(Some(open.id)) != Some(open.id) {
            self.chat_messages.set_vec(Vec::new());
            self.chat_queue.set_vec(Vec::new());
            self.chat_attached.set_vec(Vec::new());
            self.chat_blocks.borrow_mut().clear();
            // The load the other one waited for: the next look says if this one does too.
            self.loading.replace(None);
            self.loaded.replace(None);
        }
        let chats = session.chats();
        let saved = chats.iter().any(|chat| chat.id == open.id);
        window.set_selected_chat(if saved {
            open.id.to_string().into()
        } else {
            SharedString::new()
        });
        sync_model(
            &self.chats,
            view::chats_view(chats, now)
                .into_iter()
                .zip(chats)
                .map(|(row, chat)| ChatRow {
                    mark: view::mark_text(session.mark(chat.id)).into(),
                    state: view::mark_state(session.mark(chat.id)),
                    id: row.id.into(),
                    title: row.title.into(),
                    when: row.when.into(),
                })
                .collect(),
        );
        let messages = session.messages();
        let count = messages.len();
        let transcript = view::transcript(&messages);
        // The button to write the answer again: at the foot of the last answer, or under
        // the last question if nothing answers it. Not while an answer is coming (here or
        // in another chat: one at a time).
        let retry_at = (!session.in_flight())
            .then(|| messages.iter().rposition(|m| m.role == "user"))
            .flatten();
        let retry_at = retry_at.map(|at| answer_of(&messages, at).unwrap_or(at));
        // Why a question failed, said once: at the foot of its half-written answer, if
        // it has one, else beside the question.
        let mut failures = vec![String::new(); count];
        for (at, message) in messages.iter().enumerate() {
            if !message.failed.is_empty() {
                failures[answer_of(&messages, at).unwrap_or(at)] = said_again(&message.failed);
            }
        }
        let free = !session.busy();
        sync_model(
            &self.chat_messages,
            messages
                .into_iter()
                .enumerate()
                .zip(failures)
                .map(|((at, message), failure)| {
                    let mine = message.role == "user";
                    // Judged before its content is moved out.
                    let saveable = failure.is_empty() && view::saveable(&message);
                    // A search row carries its sources (as Markdown links) in `text`.
                    let content = match &message.search {
                        Some(search) => view::sources_markdown(search),
                        None => message.content,
                    };
                    ChatMessageRow {
                        mine,
                        search: (message.search.as_ref())
                            .map(|s| s.query.clone())
                            .unwrap_or_default()
                            .into(),
                        blocks: self.blocks_of(at, mine, &content),
                        text: content.into(),
                        attachments: self.files_of(at, &message.attachments),
                        model: message.model.into(),
                        cut: message.cut,
                        looped: message.looped,
                        saveable,
                        retry: Some(at) == retry_at,
                        removable: free && mine && !message.failed.is_empty(),
                        note: match Some(at) == retry_at && mine && message.failed.is_empty() {
                            true if message.stopped => tr("You stopped the answer.").into(),
                            true => tr("This question has no answer.").into(),
                            false if message.interrupted => {
                                tr("The app was closed while this answer was being written.").into()
                            }
                            false => SharedString::new(),
                        },
                        failed: failure.into(),
                    }
                })
                .collect(),
        );
        self.chat_blocks.borrow_mut().truncate(count);
        sync_model(
            &self.chat_attached,
            (session.attached().iter())
                .map(|file| self.file_row(file))
                .collect(),
        );
        window.set_chat_transcript(transcript.into());
        window.set_chat_busy(session.busy());
        window.set_chat_notice(session.notice().into());
        let wait = session.wait();
        if *self.wait.borrow() != wait {
            *self.wait.borrow_mut() = wait;
            self.show_chat_progress(window, self.library.borrow().as_ref());
        }
        sync_model(
            &self.chat_queue,
            (session.queued())
                .map(|question| {
                    let files: Vec<&str> = (question.attachments.iter())
                        .map(|file| file.name.as_str())
                        .collect();
                    QueuedRow {
                        id: question.asked.to_string().into(),
                        text: question.content.as_str().into(),
                        files: files.join(", ").into(),
                    }
                })
                .collect(),
        );
        window.set_chat_paused(session.paused());
        let fixed = open.model.as_deref();
        let options = view::chat_model_options(library, status, fixed, duty);
        let index = options
            .iter()
            .position(|option| option.id == fixed.unwrap_or("auto"))
            .unwrap_or(0);
        sync_model(
            &self.chat_model_options,
            options
                .iter()
                .map(|option| SharedString::from(option.label.as_str()))
                .collect(),
        );
        *self.chat_options.borrow_mut() = options;
        window.set_chat_model_index(index as i32);
        let current = view::chat_model_current(library, status, fixed, duty);
        let state = window.global::<ChatModelState>();
        state.set_current(model_choice(index as i32, &current));
        *self.chat_current.borrow_mut() = current;
        state.set_down(view::down_text(duty).unwrap_or_default().into());
        let chat_model = view::chat_model_of(fixed, status);
        let missing = chat_model.map(|id| view::missing_layers(library, id));
        state.set_missing(missing.unwrap_or_default().into());
        let blocked = fixed.map(|id| view::why_not(library, duty, id));
        state.set_blocked(blocked.unwrap_or_default().into());
        state.set_images(view::sight(library, status).sees(fixed));
        state.set_reading(session.reading());
        state.set_file_notice(session.file_notice().into());
        state.set_images_elsewhere(session.images_elsewhere());
        state.set_reading_text(session.reading_note().into());
        let media = (session.attached().iter()).any(|f| !f.images.is_empty() || f.spoken);
        let privacy = if media {
            tr(
                "The computer that coordinates the answer receives the images and video frames. The original audio never leaves this PC: only its text.",
            )
        } else {
            String::new()
        };
        state.set_privacy(privacy.into());
        *self.chat_model.borrow_mut() = chat_model.map(str::to_string);
        *self.preparing.borrow_mut() = view::preparing_id(library, status).map(str::to_string);
        self.show_chat_progress(window, library);
    }

    /// The blocks of the message at `at`: only the model's are Markdown.
    fn blocks_of(&self, at: usize, mine: bool, content: &str) -> ModelRc<ChatBlock> {
        let mut cache = self.chat_blocks.borrow_mut();
        if let Some((was_mine, was, blocks)) = cache.get(at)
            && *was_mine == mine
            && was == content
        {
            return blocks.clone();
        }
        let rows = if mine {
            Vec::new()
        } else {
            chat_blocks(content)
        };
        let blocks = ModelRc::from(Rc::new(VecModel::from(rows)));
        cache.truncate(at);
        cache.push((mine, content.to_string(), blocks.clone()));
        blocks
    }

    /// The files of the message at `at`. The row keeps the model it had if they did not
    /// change: a new one is never equal and would write the row again.
    fn files_of(&self, at: usize, files: &[Attachment]) -> ModelRc<FileRow> {
        if files.is_empty() {
            return ModelRc::default();
        }
        let rows: Vec<FileRow> = files.iter().map(|file| self.file_row(file)).collect();
        match self.chat_messages.row_data(at) {
            Some(row) if row.attachments.iter().eq(rows.iter().cloned()) => row.attachments,
            _ => ModelRc::from(rows.as_slice()),
        }
    }

    fn file_row(&self, file: &Attachment) -> FileRow {
        let thumb = file.thumb.as_ref().and_then(|png| self.thumb_of(png));
        FileRow {
            name: file.name.as_str().into(),
            has_thumb: thumb.is_some(),
            thumb: thumb.unwrap_or_default(),
        }
    }

    fn thumb_of(&self, png: &Arc<str>) -> Option<Image> {
        if let Some(image) = self.thumbs.borrow().get(png) {
            return Some(image.clone());
        }
        let image = thumbnail(png)?;
        (self.thumbs.borrow_mut()).insert(png.clone(), image.clone());
        Some(image)
    }

    /// Shows the graphics card (Settings) and the network version (About).
    pub fn show_summary(&self, window: &AppWindow, status: Option<&Status>) {
        window.set_gpu_name(view::gpu_text(status).into());
        window.set_network_version(view::network_version(status).into());
    }

    /// Draws the computers over the chat and in the foot of the home column, and the
    /// credits beside them.
    pub fn show_computers(&self, window: &AppWindow, status: Option<&Status>) {
        let chat_model = self.chat_model.borrow();
        let (at_work, total) = view::computers(status, chat_model.as_deref());
        let state = window.global::<ChatModelState>();
        state.set_computers(ModelRc::from(Rc::new(VecModel::from(at_work))));
        state.set_computer_count(i32::try_from(total).unwrap_or(i32::MAX));
        let credits = status.and_then(|status| status.credits.value);
        state.set_credits(credits.map_or_else(SharedString::new, |value| {
            crate::i18n::decimal(value as f64, 0).into()
        }));
    }

    /// Shows what the API gave: a status is applied; without one the last good rows stay
    /// and the window says why.
    pub fn show(&self, window: &AppWindow, fetch: &Fetch) {
        if !matches!(fetch, Fetch::Ok(_)) {
            window.set_review_notice(SharedString::new());
        }
        match fetch {
            Fetch::Ok(status) => self.apply(window, status),
            Fetch::Starting => window.set_data_state(starting().into()),
            Fetch::Down => window.set_data_state(no_data().into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row whose `serial` tells whether it was written again: equality ignores it.
    #[derive(Clone, Debug)]
    struct Row {
        value: i32,
        serial: u32,
    }

    impl PartialEq for Row {
        fn eq(&self, other: &Self) -> bool {
            self.value == other.value
        }
    }

    fn rows(values: &[i32], serial: u32) -> Vec<Row> {
        values.iter().map(|&value| Row { value, serial }).collect()
    }

    fn serials(model: &VecModel<Row>) -> Vec<(i32, u32)> {
        model.iter().map(|row| (row.value, row.serial)).collect()
    }

    #[test]
    fn a_png_in_base64_is_drawn_and_nothing_else_is() {
        // One red pixel.
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
        let image = thumbnail(png).unwrap();
        let pixels = image.to_rgba8().unwrap();
        let middle = (pixels.width() * (pixels.height() / 2) + pixels.width() / 2) as usize;
        let pixel = pixels.as_slice()[middle];
        assert!(pixel.r > 200 && pixel.a > 200, "{pixel:?}");
        assert!(thumbnail("\"/><script/>").is_none());
        assert!(thumbnail("").is_none());
    }

    #[test]
    fn equal_rows_are_not_rewritten() {
        let model = VecModel::from(rows(&[1, 2, 3], 1));
        sync_model(&model, rows(&[1, 2, 3], 2));
        assert_eq!(serials(&model), [(1, 1), (2, 1), (3, 1)]);
    }

    #[test]
    fn a_changed_row_is_the_only_one_touched() {
        let model = VecModel::from(rows(&[1, 2, 3], 1));
        sync_model(&model, rows(&[1, 9, 3], 2));
        assert_eq!(serials(&model), [(1, 1), (9, 2), (3, 1)]);
    }

    #[test]
    fn rows_are_added_and_removed_at_the_end() {
        let model = VecModel::from(rows(&[1, 2], 1));
        sync_model(&model, rows(&[1, 2, 3, 4], 2));
        assert_eq!(serials(&model), [(1, 1), (2, 1), (3, 2), (4, 2)]);
        sync_model(&model, rows(&[1], 3));
        assert_eq!(serials(&model), [(1, 1)]);
        sync_model(&model, Vec::new());
        assert_eq!(model.row_count(), 0);
    }
}
