//! Puts what the view says into the models of the window, in place: a row that
//! did not change is not touched, so the lists neither flicker nor lose their scroll.

use std::cell::RefCell;
use std::rc::Rc;

use slint::{ComponentHandle, Model, ModelRc, SharedString, VecModel};

use crate::agent_config::{self, ConfigKind};
use crate::agents::{AgentsReply, Entry};
use crate::client::Fetch;
use crate::downloads::Downloads;
use crate::i18n::tr;
use crate::library::Library;
use crate::markdown::{self, Block};
use crate::session::ChatSession;
use crate::status::Status;
use crate::view::{self, BusyKind, DownloadQuestion, SegmentKind, StateKind, TransferKind};
use crate::{
    ActivityRow, AgentRow, AppWindow, BlockKind, ChatBlock, ChatMessageRow, ChatModelState,
    ChatRow, DiskRow, KeyValue, ModelChoice, ModelRow, NodeRow, PeerRow, SegmentRow, TransferRow,
    VoteRow,
};

/// What the window says when the API does not give a status.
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
                text: text.into(),
                lang: lang.into(),
                ..Default::default()
            },
        })
        .collect()
}

/// The models the window reads, kept to update them in place.
pub struct Models {
    peers: Rc<VecModel<PeerRow>>,
    traffic: Rc<VecModel<KeyValue>>,
    models: Rc<VecModel<ModelRow>>,
    on_disk: Rc<VecModel<DiskRow>>,
    /// The last catalogue the API gave: the Downloads screen lists its models too.
    library: RefCell<Option<Library>>,
    /// The last transfers, and the model of the chat: its progress is theirs.
    transfer_rows: RefCell<Option<Downloads>>,
    chat_model: RefCell<Option<String>>,
    /// The closed selector's row without progress (its id is `auto` for a chat on Auto).
    chat_current: RefCell<view::ChatModelOption>,
    nodes: Rc<VecModel<NodeRow>>,
    segments: Rc<VecModel<SegmentRow>>,
    votes: Rc<VecModel<VoteRow>>,
    transfers: Rc<VecModel<TransferRow>>,
    sent: Rc<VecModel<KeyValue>>,
    credits: Rc<VecModel<KeyValue>>,
    agents: Rc<VecModel<AgentRow>>,
    activity: Rc<VecModel<ActivityRow>>,
    model_options: Rc<VecModel<SharedString>>,
    chats: Rc<VecModel<ChatRow>>,
    chat_messages: Rc<VecModel<ChatMessageRow>>,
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
    node_summary: Rc<VecModel<KeyValue>>,
    api_http: &'static str,
}

fn key_values(rows: Vec<(String, String)>) -> Vec<KeyValue> {
    rows.into_iter()
        .map(|(key, value)| KeyValue {
            key: key.into(),
            value: value.into(),
        })
        .collect()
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

fn transfer_kind(kind: TransferKind) -> i32 {
    match kind {
        TransferKind::Active => 0,
        TransferKind::Queued => 1,
        TransferKind::Done => 2,
        TransferKind::Stopped => 3,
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
            traffic: Rc::default(),
            models: Rc::default(),
            on_disk: Rc::default(),
            transfer_rows: RefCell::default(),
            chat_model: RefCell::default(),
            chat_current: RefCell::default(),
            library: RefCell::default(),
            nodes: Rc::default(),
            segments: Rc::default(),
            votes: Rc::default(),
            transfers: Rc::default(),
            sent: Rc::default(),
            credits: Rc::default(),
            agents: Rc::default(),
            activity: Rc::default(),
            model_options: Rc::default(),
            chats: Rc::default(),
            chat_messages: Rc::default(),
            chat_blocks: RefCell::default(),
            chat_model_options: Rc::default(),
            chat_options: RefCell::default(),
            chat_model_query: RefCell::default(),
            chat_model_rows: Rc::default(),
            node_summary: Rc::default(),
            api_http,
        };
        window.set_peers(ModelRc::from(me.peers.clone()));
        window.set_traffic(ModelRc::from(me.traffic.clone()));
        window.set_models(ModelRc::from(me.models.clone()));
        window.set_on_disk(ModelRc::from(me.on_disk.clone()));
        window.set_model_nodes(ModelRc::from(me.nodes.clone()));
        window.set_model_segments(ModelRc::from(me.segments.clone()));
        window.set_votes(ModelRc::from(me.votes.clone()));
        window.set_transfers(ModelRc::from(me.transfers.clone()));
        window.set_sent(ModelRc::from(me.sent.clone()));
        window.set_credit_rows(ModelRc::from(me.credits.clone()));
        window.set_agents(ModelRc::from(me.agents.clone()));
        window.set_agent_activity(ModelRc::from(me.activity.clone()));
        window.set_agent_model_options(ModelRc::from(me.model_options.clone()));
        window.set_chats(ModelRc::from(me.chats.clone()));
        window.set_chat_messages(ModelRc::from(me.chat_messages.clone()));
        window.set_chat_model_options(ModelRc::from(me.chat_model_options.clone()));
        window.set_chat_model_rows(ModelRc::from(me.chat_model_rows.clone()));
        window.set_node_summary(ModelRc::from(me.node_summary.clone()));
        me
    }

    /// Shows a fresh status.
    pub fn apply(&self, window: &AppWindow, status: &Status) {
        let network = view::network_view(status);
        sync_model(
            &self.peers,
            network
                .peers
                .into_iter()
                .map(|row| PeerRow {
                    peer: row.peer.into(),
                    short: row.short.into(),
                    local: row.local,
                    hardware: row.hardware.into(),
                    serving: row.serving.into(),
                    latency: row.latency.into(),
                    link: row.link.into(),
                })
                .collect(),
        );
        sync_model(&self.traffic, key_values(network.traffic));
        window.set_network_summary(network.summary.into());
        window.set_credits(network.credits.into());
        window.set_credits_note(network.credits_note.into());

        let models = view::models_view(status);
        let (mut rows, mut nodes, mut segments) = (Vec::new(), Vec::new(), Vec::new());
        for (model_index, model) in models.models.iter().enumerate() {
            let model_index = model_index as i32;
            rows.push(ModelRow {
                name: model.name.clone().into(),
                id: model.id.clone().into(),
                nodes: model.nodes as i32,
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
        sync_model(
            &self.votes,
            models
                .votes
                .into_iter()
                .map(|vote| VoteRow {
                    short: vote.short.into(),
                    local: vote.local,
                    offer: vote.offer.into(),
                    model: vote.model.into(),
                    accepts: vote.accepts.into(),
                })
                .collect(),
        );
        sync_model(&self.credits, key_values(view::credits_view(status)));
        window.set_folder_hint(view::needs_folder_hint(status));
        window.set_data_state(SharedString::new());
    }

    /// Shows the catalogue the API gave. With `None` (the API stopped or starting) the last
    /// rows stay and the buttons turn off: nothing is asked of an API that does not answer.
    pub fn show_library(&self, window: &AppWindow, library: Option<&Library>) {
        window.set_catalogue_fresh(library.is_some());
        let Some(library) = library else { return };
        let view = view::disk_view(library);
        sync_model(
            &self.on_disk,
            view.rows
                .into_iter()
                .map(|row| DiskRow {
                    id: row.id.into(),
                    name: row.name.into(),
                    size: row.size.into(),
                    note: row.note.into(),
                    can_delete: row.can_delete,
                })
                .collect(),
        );
        window.set_on_disk_total(view.total.into());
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

    /// Shows every transfer of the node and of the API. Without an answer (the API is
    /// down, starting or older than this app) the page is emptied, so no row keeps
    /// showing a speed that is no longer true, and the dot of the sidebar goes out.
    pub fn show_downloads(&self, window: &AppWindow, downloads: Option<Downloads>) {
        *self.transfer_rows.borrow_mut() = downloads;
        self.show_chat_progress(window, self.library.borrow().as_ref());
        let transfers = self.transfer_rows.borrow();
        let Some(downloads) = transfers.as_ref() else {
            sync_model(&self.transfers, Vec::new());
            sync_model(&self.sent, Vec::new());
            window.set_downloads_banner(SharedString::new());
            window.set_downloads_banner_warn(false);
            window.set_sent_total(SharedString::new());
            window.set_downloads_active(false);
            return;
        };
        let library = self.library.borrow();
        let view = view::transfers_view(downloads, library.as_ref());
        sync_model(
            &self.transfers,
            view.rows
                .into_iter()
                .map(|row| TransferRow {
                    title: row.title.into(),
                    purpose: row.purpose.into(),
                    origin: row.origin.into(),
                    progress: row.progress.into(),
                    fraction: row.fraction,
                    state: row.state.into(),
                    kind: transfer_kind(row.kind),
                    reason: row.reason.into(),
                    hint: row.hint.into(),
                    peers: row.peers.into(),
                    resume: row.resume.into(),
                })
                .collect(),
        );
        sync_model(&self.sent, key_values(view.sent));
        window.set_downloads_banner(view.banner.into());
        window.set_downloads_banner_warn(view.banner_warn);
        window.set_sent_total(view.sent_total.into());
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

    /// The downloads as the chat shows them: in the closed selector, in the rows of the
    /// list and under it. Read again on every poll.
    fn show_chat_progress(&self, window: &AppWindow, library: Option<&Library>) {
        let transfers = self.transfer_rows.borrow();
        let chat_model = self.chat_model.borrow();
        let current = self.chat_current.borrow();
        let auto = current.id == "auto";
        let shown = view::downloading_id(library, transfers.as_ref(), chat_model.as_deref(), auto);
        let progress =
            (shown.as_deref()).and_then(|id| view::chat_progress(library, transfers.as_ref(), id));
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
        let (line, fraction) = progress.unwrap_or_default();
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

    /// The question before getting a model that is not on this PC, or none.
    pub fn show_question(&self, window: &AppWindow, question: Option<DownloadQuestion>) {
        let question = question.unwrap_or_default();
        let state = window.global::<ChatModelState>();
        state.set_ask_title(question.title.into());
        state.set_ask_text(question.text.into());
        state.set_ask_download(question.download);
        state.set_ask_network(question.network);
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
    ) {
        let open = session.open();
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
                .map(|row| ChatRow {
                    id: row.id.into(),
                    title: row.title.into(),
                    when: row.when.into(),
                })
                .collect(),
        );
        let messages = session.messages();
        let count = messages.len();
        let transcript = view::transcript(&messages);
        // "Reintentar" only on the last question, and not while an answer is coming.
        let retry_at = (!session.busy())
            .then(|| messages.iter().rposition(|m| m.role == "user"))
            .flatten();
        sync_model(
            &self.chat_messages,
            messages
                .into_iter()
                .enumerate()
                .map(|(at, message)| {
                    let mine = message.role == "user";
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
                        model: message.model.into(),
                        retry: !message.failed.is_empty() && Some(at) == retry_at,
                        failed: message.failed.into(),
                    }
                })
                .collect(),
        );
        self.chat_blocks.borrow_mut().truncate(count);
        window.set_chat_transcript(transcript.into());
        window.set_chat_busy(session.busy());
        window.set_chat_notice(session.notice().into());
        window.set_chat_action(session.action().into());
        window.set_chat_pending(session.pending().into());
        let fixed = open.model.as_deref();
        let options = view::chat_model_options(library, status, fixed);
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
        let current = view::chat_model_current(library, status, fixed);
        let state = window.global::<ChatModelState>();
        state.set_current(model_choice(index as i32, &current));
        *self.chat_current.borrow_mut() = current;
        let chat_model = view::chat_model_of(fixed, status);
        let missing = chat_model.map(|id| view::missing_layers(library, id));
        state.set_missing(missing.unwrap_or_default().into());
        *self.chat_model.borrow_mut() = chat_model.map(str::to_string);
        self.show_chat_progress(window, library);
        window.set_chat_model_label(
            view::model_label(
                fixed,
                view::chat_model_of(None, status),
                session.answering(),
            )
            .into(),
        );
        window.set_chat_context(view::context_text(open.usage.as_ref()).into());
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

    /// Shows the summary of the node in the foot of the home column.
    pub fn show_summary(&self, status: Option<&Status>) {
        sync_model(&self.node_summary, key_values(view::node_summary(status)));
    }

    /// Shows what the API gave: a status is applied; without one the last good rows stay
    /// and the window says why.
    pub fn show(&self, window: &AppWindow, fetch: &Fetch) {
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
