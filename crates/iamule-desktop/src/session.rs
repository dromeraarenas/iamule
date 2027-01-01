//! The chat the window shows, the answer being written and the questions that wait.
//!
//! No window code here: the window asks this for what to draw and tells it what the
//! person did and what the API said. There is one answer at a time in the whole app,
//! and it belongs to its chat, not to the screen. The other questions wait in the
//! queue of their chat and go in order of arrival. Every answer has a generation; the
//! events of an older one (stopped or deleted) are ignored.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::attach;
use crate::chat::{self, Event, Request, visible};
use crate::chats::{
    Asking, Attachment, Chat, ChatStore, Message, Queued, Search, Source, Summary, title_of,
};
use crate::i18n::{fill, tr};
use crate::media::{self, Kind};
use crate::scope;
use crate::search;
use iamule_control::Level;

/// What the person sees while the node loads the model and the question is asked again.
pub fn loading() -> String {
    tr("The model is loading… it tries again by itself")
}
/// What the person sees while the node that answers gets what reads images.
fn preparing_images() -> String {
    tr("The computer that answers is getting ready to read images (only the first time)")
}
/// Seconds between saves of the answer being written.
const SAVE_EVERY: u64 = 5;
/// The same for a chat with more than [`HEAVY_BYTES`] of attachments: each save
/// writes them all again.
const HEAVY_SAVE_EVERY: u64 = 30;
const HEAVY_BYTES: usize = 2 << 20;
/// Seconds a question with a photo waits for a node that can read it.
const NOBODY_PATIENCE: u64 = 20;
/// Seconds between one ask and the next of that wait: each sends the pictures again.
const PREPARING_EVERY: u64 = 10;
/// Seconds the chat waits for it: up to about 1 GB is downloaded.
const PREPARING_PATIENCE: u64 = 600;
/// Seconds between one ask and the next while the model loads.
pub const RETRY_EVERY: u64 = 3;
/// Seconds the chat waits for the model to load before the refusal is final.
pub const LOADING_PATIENCE: u64 = 180;
/// Seconds more for a node that says it is changing models: what it gives its answers
/// under way before loading (`DRAIN_PATIENCE` of the `iamule` crate).
const CHANGING_PATIENCE: u64 = 120;
/// Said under an answer that reached its length limit.
fn cut_off_by_length() -> String {
    tr("The answer was cut off because it reached the length limit.")
}
/// Said when an answer that was repeating itself leaves nothing to show.
fn cut_off_by_loop() -> String {
    tr("The answer was cut off because the model was repeating itself.")
}
/// The longest repeated stretch looked for in a looping answer, in bytes.
const LOOP_BYTES: usize = 2048;
/// What the copies of a stretch add up to, at least, to be the loop.
const LOOPED_BYTES: usize = 500;

/// `text`, which ends in a loop, with the repeated stretch kept once.
fn one_copy(text: &str) -> &str {
    let bytes = text.as_bytes();
    for period in 1..=LOOP_BYTES.min(bytes.len()) {
        let run = (period..bytes.len())
            .rev()
            .take_while(|&at| bytes[at] == bytes[at - period])
            .count();
        if run + period >= (6 * period).max(LOOPED_BYTES) {
            let mut end = bytes.len() - run;
            while !text.is_char_boundary(end) {
                end += 1;
            }
            return text[..end].trim_end();
        }
    }
    text
}

/// The note under a video's name while its pictures, the frames, are read.
fn watching(note: &str) -> Option<String> {
    let rest = note.strip_prefix(iamule_control::READING_IMAGES)?;
    Some(match attempts(rest) {
        Some((at, of)) => fill(
            &tr("Watching the video: moment {} of {}"),
            &[&at.to_string(), &of.to_string()],
        ),
        None => tr("Watching the video…"),
    })
}
/// Web searches the model may ask for per question.
pub const MAX_SEARCHES: u32 = 2;
/// Said when the model asks for a search that Settings do not allow, and says nothing else.
pub fn search_off() -> String {
    tr("The model wanted to search the internet, but search is off in Settings.")
}

/// Said when the model keeps asking for searches and never answers.
pub fn no_answer_after_search() -> String {
    tr("The model did not manage to answer after searching.")
}

/// What the API says while it waits, and its failures, in the person's language.
/// Anything else goes as it came. `code` is the one the API gave its error, if any.
fn say(text: &str, code: Option<&str>) -> String {
    // Refusals that carry numbers are told by their start.
    let [starting, no_memory, no_pc, no_node] = chat::STARTING;
    if text.starts_with(starting) {
        return tr("The node is still starting");
    }
    if text.starts_with(no_memory) || text.starts_with(no_pc) {
        return tr("This computer has no free memory for the conversation right now");
    }
    if text.starts_with(no_node) {
        return tr("No node that serves the model is connected yet");
    }
    // The API's refusal speaks of its terminal: said for the person at the window.
    if text.contains(chat::PREPARING_IMAGES) {
        return tr(
            "The computer that answers is still not ready to read images. Try again in a while.",
        );
    }
    // The second is how a client of one model refused another one.
    if text.contains(chat::STILL_LOADING) || text.contains("this client does not answer with ") {
        return tr("The model is still loading: try again in a few seconds.");
    }
    if text.ends_with(" cannot read images") {
        return tr("This model cannot see images.");
    }
    if code == Some(iamule_control::NOT_DOWNLOADED_CODE) {
        return tr(
            "This PC is missing a part of the model that it needs to ask. Choose the model in the selector to download it.",
        );
    }
    if text.starts_with("no node runs layers")
        || text.starts_with("the reachable nodes do not serve the whole model")
    {
        return tr("The network does not have all the layers of the model right now");
    }
    if let Some((model, _)) = coordinating_load(text) {
        return fill(&tr("Getting {} ready to answer you…"), &[&readable(model)]);
    }
    if text.starts_with("waiting for nodes to cover the model") {
        return tr("Waiting for the network to have the whole model…");
    }
    if let Some(rest) = text.strip_prefix(chat::NOBODY_SEES) {
        let model = rest
            .strip_prefix(" for ")
            .and_then(|r| r.split_once(" right now"));
        return match model {
            Some((model, _)) => fill(
                &tr(
                    "No connected computer can read images for {} right now. Remove the photo or choose another model, and write the answer again.",
                ),
                &[&model],
            ),
            None => tr(
                "No connected computer can read images right now. Remove the photo or try again in a while.",
            ),
        };
    }
    if text.starts_with("every coordinator is busy") {
        return tr("The other computers are busy: it asks again shortly…");
    }
    if text.starts_with(iamule_control::CHANGING_MODELS) {
        return tr("Preparing the model…");
    }
    if text.starts_with("every node that can answer with ") {
        return tr("Every computer that can answer is busy. Try again in a while.");
    }
    if text.starts_with("no node could coordinate ") {
        return tr("No computer could answer. Try again in a while.");
    }
    if text.contains(iamule_control::NO_LONGER_ALLOWED) {
        return tr("You changed who can answer you.");
    }
    if text.contains(", which was writing the answer, stopped: ") {
        return tr("The computer that was writing the answer stopped.");
    }
    if text.starts_with("failed: ") {
        return tr("A computer failed: asking another one…");
    }
    // Only its two numbers are shown: whoever answers writes the rest of the note.
    if let Some(rest) = text.strip_prefix(iamule_control::STARTING_OVER) {
        return match attempts(rest) {
            Some((attempt, of)) => fill(
                &tr("A computer failed or lost what it had read: starting over (attempt {} of {})"),
                &[&attempt.to_string(), &of.to_string()],
            ),
            None => tr("A computer failed or lost what it had read: starting over"),
        };
    }
    if let Some(model) = text.strip_suffix(" needs the network: no PC alone can hold it") {
        return fill(
            &tr("{} needs the network: no computer can hold it alone."),
            &[&model],
        );
    }
    if text.starts_with("no-room-quota") {
        return tr("The computer that answers has no room left for this conversation");
    }
    if let Some((_, rest)) = text.split_once("internal error ") {
        let number = rest.split(' ').next().unwrap_or_default();
        return fill(
            &tr("IAMule failed (error {}). The log of the computer that answered says why."),
            &[&number],
        );
    }
    // Only the percent is shown, as with the numbers of the notes above.
    if let Some(percent) = text
        .strip_prefix(iamule_control::READING_CONVERSATION)
        .and_then(percent_read)
    {
        return fill(
            &tr("Reading the conversation: {} %"),
            &[&percent.to_string()],
        );
    }
    // One picture alone, or an earlier version's note, has no numbers: matched below.
    if let Some((at, of)) = (text.strip_prefix(iamule_control::READING_IMAGES)).and_then(attempts) {
        return fill(
            &tr("Reading the images: {} of {}"),
            &[&at.to_string(), &of.to_string()],
        );
    }
    if text.starts_with("This model's maximum context length") {
        return tr("The conversation is too long for this model.");
    }
    if text.starts_with("the answer stopped: ") {
        return tr("It stopped before it was finished.");
    }
    match text {
        "waiting for a turn" => tr("Waiting for a turn…"),
        iamule_control::READING_IMAGES => tr("Reading the images…"),
        "the nodes are working on it" => tr("Thinking…"),
        "writing the answer" => tr("A computer is writing the answer…"),
        "writing on this machine" => tr("Writing on this machine…"),
        "this machine answers itself" => tr("No other computer could take this on: this one does…"),
        "the nodes are serving the layers" => tr("The nodes are serving the layers…"),
        chat::NO_ANSWER => tr("The IAMule API did not answer"),
        chat::CUT_OFF => tr("It stopped before it was finished."),
        other => other.to_string(),
    }
}

/// The saved reason of a failure as it is shown: an earlier version kept some as the
/// API said them.
pub(crate) fn said_again(failed: &str) -> String {
    say(failed, None)
}

/// How long after an answer half written failed, the node saying this PC is cut
/// off still explains it: it takes a few seconds to tell.
const LOST_JUST_NOW: u64 = 60;

fn connection_lost() -> String {
    tr("The connection was lost while the answer was being written")
}

/// Whether the failure `why` is what losing the connection looks like: any other
/// keeps its own reason.
fn cut_off(why: &str) -> bool {
    why == chat::CUT_OFF
        || why == chat::NO_ANSWER
        || (why.contains(", which was writing the answer, stopped: ")
            && !why.contains("internal error ")
            && !why.contains(iamule_control::NO_LONGER_ALLOWED))
}

/// The two numbers of ` (1 of 3)`, what follows [`iamule_control::STARTING_OVER`] or
/// `reading the images` in their notes.
fn attempts(rest: &str) -> Option<(u8, u8)> {
    let (attempt, of) = (rest.trim().strip_prefix('(')?.strip_suffix(')')?).split_once(" of ")?;
    Some((attempt.parse().ok()?, of.parse().ok()?))
}

/// The number of ` (45%)`, what follows [`iamule_control::READING_CONVERSATION`].
fn percent_read(rest: &str) -> Option<u8> {
    let percent = rest.trim().strip_prefix('(')?.strip_suffix("%)")?;
    percent.parse().ok()
}

/// A model file's name as a person reads it: without `.gguf` and its quantization.
fn readable(file: &str) -> &str {
    let name = file.strip_suffix(".gguf").unwrap_or(file);
    let end = ["-UD-", "-INT4-", "-Q4_", "-Q8_", "-MXFP4"]
        .iter()
        .filter_map(|mark| name.find(mark))
        .min();
    &name[..end.unwrap_or(name.len())]
}

/// A question waiting, and the chat it is for.
struct Waiting {
    chat: u64,
    question: Queued,
}

/// What "Retry" or "Regenerate" took off a chat, until the new answer has something
/// to show.
struct Replaced {
    chat: u64,
    /// The place of the question among the messages.
    at: usize,
    /// Why it had failed; empty if it had not.
    failed: String,
    /// What followed it.
    tail: Vec<Message>,
}

impl Replaced {
    /// Puts it all back, over what the new attempt left. A newer failure reason stays.
    fn restore(&self, messages: &mut Vec<Message>) {
        messages.truncate(self.at + 1);
        messages.extend_from_slice(&self.tail);
        if let Some(question) = messages.get_mut(self.at)
            && question.failed.is_empty()
        {
            question.failed.clone_from(&self.failed);
        }
    }
}

/// Which models see images, as the catalogue says.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Sight {
    /// Whether the one Auto picks now does.
    pub auto: bool,
    /// The ids of those that do, and their names.
    pub models: Vec<String>,
    pub names: Vec<String>,
    /// Whether the list of models has arrived: without it nothing is known of them.
    pub listed: bool,
}

impl Sight {
    /// Whether `model` sees; `None` is Auto.
    pub fn sees(&self, model: Option<&str>) -> bool {
        model.map_or(self.auto, |id| self.models.iter().any(|m| m == id))
    }

    /// Why a question that is only pictures was not asked.
    fn blind(&self) -> String {
        if !self.listed {
            return tr(
                "The question was not sent: the list of models is still loading. Wait a moment and try again.",
            );
        }
        if self.names.is_empty() {
            return tr(
                "The question was not sent: no model in the list can see images on this computer.",
            );
        }
        fill(
            &tr(
                "The question was not sent: the model that answers this chat cannot see images. These can: {}",
            ),
            &[&attach::some_of(&self.names)],
        )
    }
}

/// What the chats list says of a chat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mark {
    /// Its answer is being written.
    Writing,
    /// It was answered and has not been looked at since.
    NewAnswer,
    /// It has questions that wait.
    Waiting,
}

/// The model of the last answer of `chat`; empty for none.
fn last_model(chat: &Chat) -> &str {
    (chat.messages.iter().rev())
        .find(|m| m.role == "assistant")
        .map_or("", |m| m.model.as_str())
}

/// What an open chat leaves behind for when the person comes back to it.
#[derive(Default)]
struct Draft {
    files: Vec<Attachment>,
    notice: String,
}

/// The files being read, and the chat that asked for them.
struct Reading {
    chat: u64,
    /// The chat was deleted: what the reading gives is thrown away.
    dropped: bool,
}

/// The app was closed while the question of the chat `id` was being answered: what was
/// written of the answer stays. With nothing written, the question goes back to the
/// head of its chat's queue or, with no queue, says why it has no answer.
fn recover(store: &ChatStore, waiting: &mut Vec<Waiting>, id: u64) -> Result<(), String> {
    let Some(mut chat) = store.load(id) else {
        return Ok(());
    };
    let Some(at) = chat.messages.iter().rposition(|m| m.asking.is_some()) else {
        return Ok(());
    };
    let asking = chat.messages[at].asking.take().unwrap_or_default();
    if !asking.answer.is_empty() {
        chat.messages.push(Message {
            role: "assistant".into(),
            content: asking.answer,
            model: asking.writer,
            interrupted: true,
            ..Message::default()
        });
    } else if waiting.iter().any(|w| w.chat == id) {
        let first = waiting.iter().map(|w| w.question.asked).min().unwrap_or(1);
        // With the searches made for it: they are made again.
        let question = chat.messages.swap_remove(at);
        chat.messages.truncate(at);
        waiting.push(Waiting {
            chat: id,
            question: Queued {
                asked: first.saturating_sub(1),
                content: question.content,
                model: asking.model,
                system: asking.system,
                attachments: question.attachments,
                level: asking.level,
            },
        });
    } else {
        chat.messages[at].failed = tr("The app was closed before this question was answered.");
    }
    let mut queue: Vec<Queued> = (waiting.iter())
        .filter(|w| w.chat == id)
        .map(|w| w.question.clone())
        .collect();
    queue.sort_by_key(|q| q.asked);
    chat.queue = queue;
    store.save(&chat)
}

/// The narrower of two levels; one not known yet does not limit.
fn narrower(one: Option<Level>, other: Option<Level>) -> Option<Level> {
    match (one, other) {
        (Some(one), Some(other)) => Some(one.min(other)),
        _ => one.or(other),
    }
}

/// The model whose load `note` tells of, on the PC that will answer, and how far it is of
/// a hundred if it says so. `None` for any other note.
fn coordinating_load(note: &str) -> Option<(&str, Option<u8>)> {
    let model = note
        .strip_prefix("loading what coordinating ")?
        .strip_suffix(" takes")?;
    let told = (model.strip_suffix("%)")).and_then(|model| model.rsplit_once(" ("));
    Some(match told {
        Some((model, percent)) => (model, percent.parse().ok()),
        None => (model, None),
    })
}

/// What the open chat's question waits for, to be said where its answer will go.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wait {
    pub text: String,
    /// A model is being got ready: the bar over the box says it instead.
    pub bar: bool,
    /// The chat's notice says the same.
    pub covers: bool,
    /// Of a hundred, how far that is, if who gets it ready says so.
    pub percent: Option<u8>,
}

pub struct ChatSession {
    store: ChatStore,
    /// The chats list, read from disk when a chat is written or deleted, not on every draw.
    summaries: Vec<Summary>,
    open: Chat,
    /// The chat being answered, while another one is open.
    away: Option<Chat>,
    /// The questions of every chat that wait, in order of arrival.
    waiting: Vec<Waiting>,
    /// The chats whose queue does not go on by itself.
    paused: HashSet<u64>,
    /// The question being edited: its chat's queue waits meanwhile.
    editing: Option<u64>,
    /// Kept while a question is asked again.
    replaced: Option<Replaced>,
    /// The chats answered while another one was open.
    unread: HashSet<u64>,
    /// The order of the last question queued.
    stamp: u64,
    generation: u64,
    /// An answer is being written, for the open chat or for `away`.
    busy: bool,
    /// What the model wrote so far, with its `<think>` block.
    raw: String,
    /// The nodes had no memory for a long answer: this turn asks for a short one.
    short: bool,
    /// The answer being written reached its length limit.
    cut: bool,
    /// This PC is cut off from its network or the internet.
    offline: bool,
    /// The chat whose last answer was cut half written and when, to say why once it
    /// is known.
    lost_at: Option<(u64, u64)>,
    /// Files are being read to be attached.
    reading: Option<Reading>,
    /// Of the chats that are not open.
    drafts: HashMap<u64, Draft>,
    /// What to say about attaching and sending files. Apart from `notice`, which the
    /// answer being written covers and clears.
    file_notice: String,
    /// Files waiting to go with the next question.
    pending_files: Vec<Attachment>,
    /// How far the reading of files is; empty for nothing to say.
    reading_note: String,
    /// Which models see images.
    sight: Sight,
    /// Since when the node that answers is getting ready to read images.
    preparing_since: Option<u64>,
    /// The answer in flight is asked without the photos of earlier messages: nobody can
    /// read them now. Only the request: the chat keeps them.
    unpictured: bool,
    /// The model that writes the answer.
    writer: String,
    /// The model and the system message the question being answered was asked with.
    asked_model: Option<String>,
    /// The model Auto is while only this PC may answer, now and for the question in
    /// flight: the API's own Auto may pick one this PC does not hold.
    auto_here: Option<String>,
    asked_here: Option<String>,
    asked_system: String,
    /// What the answer being written waits for or does.
    progress: String,
    /// The `progress` that says a model is being got ready.
    loading_note: String,
    /// How far the load of `loading_note` is, if it says so.
    loading_percent: Option<u8>,
    notice: String,
    /// The chat of the answer being written.
    asked_chat: u64,
    /// When what is written of the answer was last saved.
    partial_saved: u64,
    /// The system message for the chats that start now (see `set_system`).
    system: String,
    /// Whether the node may still be starting: a refusal for lack of room is then
    /// waited out instead of failing.
    warming: bool,
    /// While the model loads: when to ask again, and since when the question waits.
    retry_at: Option<u64>,
    waiting_since: Option<u64>,
    /// Since when nobody reads the images of the question, apart from the load: that
    /// may have taken longer than the patience for this.
    blind_since: Option<u64>,
    /// A node said it is changing models during this wait.
    changing_seen: bool,
    /// Whether the person lets the chat search the web now (the switch of Settings).
    search: bool,
    /// What the model may be told of this PC.
    hardware: Option<String>,
    /// Who may receive the questions asked from now on; `None` if the API has not said.
    level: Option<Level>,
    /// Who could receive the question being answered when it was written.
    asked_level: Option<Level>,
    /// The level when a retry was asked for, in case it has to wait.
    retry_level: Option<Level>,
    /// The listed PCs, as code and name, to name those of a refusal.
    own_names: Vec<(String, String)>,
    /// Searches made for the question being answered.
    searches: u32,
    /// The query the model asked for, until its search is done.
    query: Option<String>,
    /// The search of `query` has not been handed out yet (see `due_search`).
    search_due: bool,
    /// Questions taken out of the queue without being asked: the window puts them back
    /// in the text field, see `take_discarded`.
    discarded: Option<String>,
    /// What the wait for the selected model is doing, `Some` while waiting (see
    /// `set_waiting_notice`). Apart from `notice`, which keeps the failures.
    preparing: Option<String>,
    /// Whether what it says is a load or a download, which a bar shows.
    preparing_loads: bool,
}

impl ChatSession {
    /// Opens on a new, empty chat (nothing is written until the first message). The
    /// queues saved on disk start paused: nothing is sent by itself.
    pub fn new(store: ChatStore, now_ms: u64) -> Self {
        let (summaries, queued, unfinished) = store.index();
        let mut waiting: Vec<Waiting> = (queued.into_iter())
            .map(|(chat, question)| Waiting { chat, question })
            .collect();
        let mut notice = String::new();
        for id in unfinished {
            if let Err(why) = recover(&store, &mut waiting, id) {
                notice = why;
            }
        }
        waiting.sort_by_key(|w| w.question.asked);
        let stamp = waiting.last().map_or(0, |w| w.question.asked).max(now_ms);
        Self {
            summaries,
            store,
            open: Chat {
                id: now_ms,
                ..Chat::default()
            },
            away: None,
            paused: waiting.iter().map(|w| w.chat).collect(),
            waiting,
            editing: None,
            replaced: None,
            unread: HashSet::new(),
            stamp,
            generation: 0,
            busy: false,
            raw: String::new(),
            reading: None,
            drafts: HashMap::new(),
            file_notice: String::new(),
            pending_files: Vec::new(),
            reading_note: String::new(),
            sight: Sight::default(),
            preparing_since: None,
            short: false,
            cut: false,
            offline: false,
            lost_at: None,
            writer: String::new(),
            asked_model: None,
            auto_here: None,
            asked_here: None,
            asked_system: String::new(),
            progress: String::new(),
            loading_note: String::new(),
            loading_percent: None,
            notice,
            asked_chat: 0,
            unpictured: false,
            partial_saved: 0,
            system: String::new(),
            warming: false,
            retry_at: None,
            waiting_since: None,
            blind_since: None,
            changing_seen: false,
            search: false,
            hardware: None,
            level: None,
            asked_level: None,
            retry_level: None,
            own_names: Vec::new(),
            searches: 0,
            query: None,
            search_due: false,
            discarded: None,
            preparing: None,
            preparing_loads: false,
        }
    }

    pub fn chats(&self) -> &[Summary] {
        &self.summaries
    }

    pub fn open(&self) -> &Chat {
        &self.open
    }

    /// Whether the open chat is being answered.
    pub fn busy(&self) -> bool {
        self.busy && self.away.is_none()
    }

    /// Whether any chat is being answered.
    pub fn in_flight(&self) -> bool {
        self.busy
    }

    /// The model the answer in flight was asked to; `None` with none or for Auto.
    pub fn writing_model(&self) -> Option<&str> {
        self.asks().filter(|_| self.busy)
    }

    /// The model the request names; `None`: the API picks it.
    fn asks(&self) -> Option<&str> {
        self.asked_model.as_deref().or(self.asked_here.as_deref())
    }

    /// The model the next question in Auto names, if this PC alone may answer it.
    pub fn set_auto_here(&mut self, model: Option<String>) {
        self.auto_here = model;
    }

    /// The model that answered last in the open chat, or is answering it; empty before
    /// the first answer.
    pub fn answering(&self) -> &str {
        if self.busy() {
            &self.writer
        } else {
            last_model(&self.open)
        }
    }

    /// What to say where the answer of the open chat will go; `None` when no
    /// question of it waits for the first word.
    pub fn wait(&self) -> Option<Wait> {
        if self.busy() {
            let (text, _) = visible(&self.raw);
            if !text.is_empty() && !(self.armed() && search::hides(text)) {
                return None;
            }
            let said = &self.progress;
            return Some(Wait {
                bar: !said.is_empty() && (*said == self.loading_note || *said == loading()),
                covers: !said.is_empty(),
                percent: (self.loading_percent).filter(|_| *said == self.loading_note),
                text: match said.is_empty() {
                    true => tr("Thinking…"),
                    false => said.clone(),
                },
            });
        }
        // A model got ready, or queued behind the answer of another chat.
        let action = self.action();
        let queued = self.queued().next().is_some() && !self.paused() && self.in_flight();
        (!action.is_empty() || queued).then(|| Wait {
            bar: !action.is_empty() && self.preparing_loads,
            covers: false,
            percent: None,
            text: match action.is_empty() {
                true => tr("Waiting for its turn…"),
                false => action.to_string(),
            },
        })
    }

    /// What to tell the person: "Pensando…", or the last failure. Empty for none.
    pub fn notice(&self) -> &str {
        if self.busy() && !self.progress.is_empty() {
            &self.progress
        } else {
            &self.notice
        }
    }

    /// The mark of the chat `id` in the list.
    pub fn mark(&self, id: u64) -> Option<Mark> {
        if self.busy && self.answered().id == id {
            Some(Mark::Writing)
        } else if self.unread.contains(&id) {
            Some(Mark::NewAnswer)
        } else {
            self.has_queue(id).then_some(Mark::Waiting)
        }
    }

    /// The questions of the open chat that wait, in order.
    pub fn queued(&self) -> impl Iterator<Item = &Queued> {
        (self.waiting.iter())
            .filter(|w| w.chat == self.open.id)
            .map(|w| &w.question)
    }

    /// Whether the open chat has a queue that waits for "Continue".
    pub fn paused(&self) -> bool {
        self.paused.contains(&self.open.id)
    }

    /// "Continue": the queue of the open chat goes on.
    pub fn resume(&mut self) {
        self.paused.remove(&self.open.id);
    }

    /// The question to ask next, once no answer is in flight: its place in `waiting`.
    fn next_index(&self) -> Option<usize> {
        if self.busy {
            return None;
        }
        let held = (self.editing)
            .and_then(|asked| self.waiting.iter().find(|w| w.question.asked == asked))
            .map(|w| w.chat);
        (self.waiting.iter()).position(|w| !self.paused.contains(&w.chat) && Some(w.chat) != held)
    }

    /// The chat and the model of the question to ask next; `None` while answering.
    pub fn next_queued(&self) -> Option<(u64, Option<&str>)> {
        let next = &self.waiting[self.next_index()?];
        Some((next.chat, next.question.model.as_deref()))
    }

    /// Whether the question to ask next wants another model than the last one asked.
    pub fn next_changes_model(&self) -> bool {
        self.generation > 0
            && self
                .next_queued()
                .is_some_and(|(_, model)| model != self.asked_model.as_deref())
    }

    /// The question of the open chat that is next and waits for its model; empty for none.
    pub fn pending(&self) -> &str {
        self.next_index()
            .map(|at| &self.waiting[at])
            .filter(|w| w.chat == self.open.id)
            .map_or("", |w| w.question.content.as_str())
    }

    /// The questions taken out of the queue since the last call, to give back.
    pub fn take_discarded(&mut self) -> Option<String> {
        self.discarded.take()
    }

    /// Tells the person something until the next question.
    pub fn set_notice(&mut self, text: &str) {
        self.notice = text.to_string();
    }

    /// What the wait for the selected model is doing; empty when not waiting.
    pub fn action(&self) -> &str {
        self.preparing.as_deref().unwrap_or("")
    }

    /// The system message for the chats that start from now on. A chat keeps the one it
    /// started with: a different one mid-chat would throw the nodes' cache of it away.
    pub fn set_system(&mut self, system: String) {
        self.system = system;
    }

    /// What the model may be told of this PC now; `None` if the person does not let it.
    pub fn set_hardware(&mut self, hardware: Option<String>) {
        self.hardware = hardware;
    }

    /// Tells whether the person lets the chat search the web now. A chat that started
    /// without the tool is offered it from its next question (see `renew_system`).
    pub fn set_search(&mut self, on: bool) {
        self.search = on;
    }

    /// Who may receive what is asked from now on, waiting questions included.
    pub fn set_level(&mut self, level: Option<Level>) {
        self.level = level;
        // What was written before the API said the level was written under this one.
        if level.is_some() {
            for waiting in &mut self.waiting {
                waiting.question.level = waiting.question.level.or(level);
            }
            self.asked_level = self.asked_level.or(level);
        }
    }

    pub fn set_own_names(&mut self, names: Vec<(String, String)>) {
        self.own_names = names;
    }

    /// Whether the question being answered was offered the search tool.
    fn armed(&self) -> bool {
        self.asked_system.contains(search::TOOL_MARK)
    }

    /// The node has not started on the model yet: the patience for its load starts later.
    pub fn hold_patience(&mut self) {
        self.waiting_since = None;
    }

    /// Tells whether the node may still be loading its model (see `warming`).
    pub fn set_warming(&mut self, warming: bool) {
        self.warming = warming;
    }

    /// The messages to draw: the saved ones plus the answer in flight, without `<think>`.
    pub fn messages(&self) -> Vec<Message> {
        let mut messages = self.open.messages.clone();
        let (text, _) = visible(&self.raw);
        let call_being_written = self.armed() && search::hides(text);
        if self.busy() && !text.is_empty() && !call_being_written {
            messages.push(self.answer(text));
        }
        messages
    }

    fn answer(&self, text: &str) -> Message {
        Message {
            role: "assistant".into(),
            content: text.to_string(),
            model: self.writer.clone(),
            ..Message::default()
        }
    }

    /// The chat being answered (the open one when none is).
    fn answered(&self) -> &Chat {
        self.away.as_ref().unwrap_or(&self.open)
    }

    fn answered_mut(&mut self) -> &mut Chat {
        self.away.as_mut().unwrap_or(&mut self.open)
    }

    /// A new empty chat; the answer in flight goes on in its own. Reuses the open one if
    /// it is still empty.
    pub fn new_chat(&mut self, now_ms: u64) {
        if self.open.messages.is_empty() && !self.has_queue(self.open.id) {
            self.notice.clear();
            self.file_notice.clear();
        } else {
            // A chat left before its first question is not in the list: this is the way
            // back to its files.
            let reading = self.reading.as_ref().filter(|r| !r.dropped);
            let unsent = (self.drafts.iter())
                .filter(|(_, draft)| !draft.files.is_empty())
                .map(|(id, _)| *id)
                .chain(reading.map(|r| r.chat))
                .find(|id| *id != self.open.id && self.summaries.iter().all(|s| s.id != *id));
            let fresh = Chat {
                id: unsent.unwrap_or(now_ms),
                ..Chat::default()
            };
            self.show(fresh, false);
        }
    }

    /// Opens a saved chat. `false` if it is gone.
    pub fn select(&mut self, id: u64) -> bool {
        self.unread.remove(&id);
        if id == self.open.id {
            self.notice.clear();
            self.file_notice.clear();
            return true;
        }
        // The one being answered is ahead of its file.
        if let Some(chat) = self.away.take_if(|chat| chat.id == id) {
            self.show(chat, true);
            return true;
        }
        let Some(chat) = self.store.load(id) else {
            return false;
        };
        self.show(chat, false);
        true
    }

    /// Puts `chat` on screen. The one that leaves it is kept if it is being answered;
    /// `from_away` if `chat` is the one that was.
    fn show(&mut self, chat: Chat, from_away: bool) {
        // With no chat `away`, the answered one is the open one. If `chat` was taken
        // from `away`, the open one is not it.
        let answering = self.busy && self.away.is_none() && !from_away;
        let left = std::mem::replace(&mut self.open, chat);
        let left_id = left.id;
        if answering {
            self.away = Some(left);
        }
        self.preparing = None;
        self.editing = None;
        self.notice.clear();
        self.lost_at = None;
        let files = std::mem::take(&mut self.pending_files);
        if !files.is_empty() {
            self.drafts.entry(left_id).or_default().files = files;
        }
        let draft = self.drafts.remove(&self.open.id).unwrap_or_default();
        self.pending_files = draft.files;
        self.file_notice = draft.notice;
    }

    /// Deletes a chat with its queue, stopping its answer; if it is the open one, a new
    /// chat opens (nothing of its answer in flight is saved back).
    pub fn delete(&mut self, id: u64, now_ms: u64) -> Result<(), String> {
        if self.busy && self.answered().id == id {
            self.drop_answer();
        }
        self.waiting.retain(|w| w.chat != id);
        self.paused.remove(&id);
        self.unread.remove(&id);
        if let Some(reading) = self.reading.as_mut().filter(|r| r.chat == id) {
            reading.dropped = true;
        }
        if id == self.open.id {
            self.pending_files.clear();
            let fresh = Chat {
                id: now_ms,
                ..Chat::default()
            };
            self.show(fresh, false);
        }
        self.drafts.remove(&id);
        let deleted = self.store.delete(id);
        if deleted.is_ok() {
            self.summaries.retain(|s| s.id != id);
        }
        deleted
    }

    /// `None` is Auto. Saved with the chat; the questions that wait keep their own.
    pub fn set_model(&mut self, model: Option<String>) {
        self.preparing = None;
        self.open.model = model;
        // The system message names the model, and the cache is lost with the model anyway.
        self.open.system = self.system.clone();
        if !self.open.messages.is_empty() || self.has_queue(self.open.id) {
            self.save();
        }
    }

    pub fn attach(&mut self, attachment: Attachment) {
        self.pending_files.push(attachment);
    }

    /// Files are being read off the interface thread: until they arrive no question is
    /// asked, so none leaves without its files.
    pub fn set_reading(&mut self, reading: bool) {
        self.reading = reading.then_some(Reading {
            chat: self.open.id,
            dropped: false,
        });
        self.reading_note.clear();
        if reading {
            self.file_notice.clear();
        }
    }

    pub fn set_reading_note(&mut self, note: String) {
        self.reading_note = note;
    }

    pub fn reading_note(&self) -> &str {
        &self.reading_note
    }

    pub fn set_sight(&mut self, sight: Sight) {
        self.sight = sight;
    }

    pub fn sight(&self) -> &Sight {
        &self.sight
    }

    /// Why the pending files cannot go with a question to the chat's model, if so.
    fn unsendable(&self) -> Option<String> {
        if attach::too_many_images(&self.pending_files) {
            return Some(tr(
                "The question was not sent: it has too many images. Remove one of its files.",
            ));
        }
        let blind = self.blind_to(&self.pending_files, self.open.model.as_deref());
        blind.then(|| self.sight.blind())
    }

    /// Whether `files` have something that only reaches a model that sees, and `model`
    /// does not.
    fn blind_to(&self, files: &[Attachment], model: Option<&str>) -> bool {
        files.iter().any(|file| file.sight_only) && !self.sight.sees(model)
    }

    /// Whether files of the open chat are being read.
    pub fn reading(&self) -> bool {
        self.reading_chat() == Some(self.open.id)
    }

    /// The chat whose files are being read, if any.
    pub fn reading_chat(&self) -> Option<u64> {
        self.reading.as_ref().filter(|r| !r.dropped).map(|r| r.chat)
    }

    /// Whether a reading has not ended: only one runs at a time.
    pub fn reading_anywhere(&self) -> bool {
        self.reading.is_some()
    }

    /// What to tell about the files of the open chat; empty for none.
    pub fn file_notice(&self) -> &str {
        &self.file_notice
    }

    pub fn set_file_notice(&mut self, text: &str) {
        self.file_notice = text.to_string();
    }

    /// Says `text` about the files of `chat`, now or when it is opened.
    fn warn(&mut self, chat: u64, text: String) {
        if chat == self.open.id {
            self.file_notice = text;
        } else {
            self.drafts.entry(chat).or_default().notice = text;
        }
    }

    /// What to say when a video of `files` goes to a `model` that only gets its sound.
    fn unseen(&self, files: &[Attachment], model: Option<&str>) -> Option<String> {
        if !self.sight.listed || self.sight.sees(model) {
            return None;
        }
        let video = files
            .iter()
            .find(|f| !f.sight_only && !f.images.is_empty())?;
        Some(fill(
            &tr(
                "{}: the model that answers cannot see images, so only the sound of the video goes.",
            ),
            &[&video.name],
        ))
    }

    /// The questions of the other chats wait for an answer that is waiting for images to
    /// be readable.
    pub fn images_elsewhere(&self) -> bool {
        self.busy && self.preparing_since.is_some() && self.answered().id != self.open.id
    }

    /// Takes what the reading gave: attaches the files to the chat that asked for them
    /// and says why the others were not. `true` if any was attached.
    pub fn add_files(&mut self, files: Vec<Result<Attachment, String>>) -> bool {
        let reading = self.reading.take();
        self.reading_note.clear();
        if reading.as_ref().is_some_and(|r| r.dropped) {
            return false;
        }
        let chat = reading.map_or(self.open.id, |r| r.chat);
        let mut draft = if chat == self.open.id {
            Draft {
                files: std::mem::take(&mut self.pending_files),
                notice: std::mem::take(&mut self.file_notice),
            }
        } else {
            self.drafts.remove(&chat).unwrap_or_default()
        };
        let mut added = false;
        let mut refused = Vec::new();
        for file in files {
            match file {
                Ok(file) if attach::too_many_images(draft.files.iter().chain([&file])) => {
                    refused.push(attach::no_room(&file.name));
                }
                Ok(file) => {
                    draft.files.push(file);
                    added = true;
                }
                Err(why) => refused.push(why),
            }
        }
        if !refused.is_empty() {
            draft.notice = refused.join(" ");
        }
        if chat == self.open.id {
            self.pending_files = draft.files;
            self.file_notice = draft.notice;
        } else {
            self.drafts.insert(chat, draft);
        }
        added
    }

    pub fn detach(&mut self, index: usize) {
        if index < self.pending_files.len() {
            self.pending_files.remove(index);
        }
    }

    /// The files that go with the next question.
    pub fn attached(&self) -> &[Attachment] {
        &self.pending_files
    }

    /// Whether what the open chat is about to ask carries pictures.
    pub fn pictured(&self) -> bool {
        (self.pending_files.iter())
            .chain(self.queued().flat_map(|q| &q.attachments))
            .any(|file| !file.images.is_empty())
    }

    /// Drops one file of the message at `message`, if it is a question that failed: the
    /// file may be why, also of a later one.
    pub fn detach_from_failed(&mut self, message: usize, index: usize) {
        if self.busy() {
            return;
        }
        let question = self.open.messages.get_mut(message);
        if let Some(question) = question
            && question.role == "user"
            && !question.failed.is_empty()
            && index < question.attachments.len()
        {
            question.attachments.remove(index);
            self.save();
        }
    }

    /// Asks `text` now in the open chat and gives the request to send with its
    /// generation. `None` while an answer is being written or if `text` is blank.
    pub fn send(&mut self, text: &str, now: u64) -> Option<(u64, Request)> {
        let text = text.trim();
        if self.busy || self.reading() || text.is_empty() {
            return None;
        }
        if let Some(why) = self.unsendable() {
            self.give_back(text);
            self.file_notice = why;
            return None;
        }
        self.preparing = None;
        self.file_notice = self
            .unseen(&self.pending_files, self.open.model.as_deref())
            .unwrap_or_default();
        if self.open.messages.is_empty() {
            self.open.title = title_of(text);
            self.open.system = self.system.clone();
        }
        self.open.messages.push(Message {
            role: "user".into(),
            content: text.to_string(),
            attachments: std::mem::take(&mut self.pending_files),
            ..Message::default()
        });
        self.open.updated = now;
        self.save();
        Some(self.ask_open(self.level))
    }

    /// Adds `text` to the queue of the open chat, with the model chosen now and the
    /// attached files; `finish_waiting` asks it. `false` if it was not taken.
    pub fn queue_send(&mut self, text: &str, now: u64) -> bool {
        let text = text.trim();
        if text.is_empty() || self.reading() {
            return false;
        }
        if let Some(why) = self.unsendable() {
            self.give_back(text);
            self.file_notice = why;
            return false;
        }
        self.file_notice.clear();
        if self.open.messages.is_empty() && !self.has_queue(self.open.id) {
            self.open.title = title_of(text);
            self.open.system = self.system.clone();
            self.open.updated = now;
        }
        self.stamp += 1;
        self.waiting.push(Waiting {
            chat: self.open.id,
            question: Queued {
                asked: self.stamp,
                content: text.to_string(),
                model: self.open.model.clone(),
                system: self.open.system.clone(),
                attachments: std::mem::take(&mut self.pending_files),
                level: self.level,
            },
        });
        self.save();
        if self.next_index().is_some() {
            self.set_waiting_notice("");
        }
        true
    }

    /// The person is editing the question `asked` of the open chat, or no longer any:
    /// meanwhile the queue of that chat waits, so the question does not leave with the
    /// old text.
    pub fn set_editing(&mut self, asked: Option<u64>) {
        if asked.is_some() {
            self.preparing = None;
        }
        self.editing = asked;
    }

    /// Changes the text of a question that waits in the open chat, and ends its editing.
    pub fn edit_queued(&mut self, asked: u64, text: &str) {
        self.editing = None;
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        let found =
            (self.waiting.iter_mut()).find(|w| w.chat == self.open.id && w.question.asked == asked);
        if let Some(found) = found {
            found.question.content = text.to_string();
            found.question.level = narrower(found.question.level, self.level);
            self.queue_changed();
        }
    }

    /// Takes a question out of the queue of the open chat.
    pub fn remove_queued(&mut self, asked: u64) {
        let open = self.open.id;
        let before = self.waiting.len();
        (self.waiting).retain(|w| w.chat != open || w.question.asked != asked);
        self.editing.take_if(|editing| *editing == asked);
        if self.waiting.len() != before {
            self.preparing = None;
            self.queue_changed();
        }
    }

    /// Whether a question is about to be asked or the wait notice is showing.
    pub fn is_waiting(&self) -> bool {
        self.preparing.is_some() || self.next_index().is_some()
    }

    /// Shows how the wait for the selected model goes, queued question or not. `true` when
    /// the text shown changed.
    pub fn set_waiting_notice(&mut self, detail: &str) -> bool {
        self.set_waiting_text(match detail {
            "" => tr("Preparing the model…"),
            detail => format!("{} {detail}", tr("Preparing the model…")),
        })
    }

    /// [`Self::set_waiting_notice`] with the whole sentence.
    pub fn set_waiting_text(&mut self, text: String) -> bool {
        if self.busy() {
            return false;
        }
        // A new wait: what the last one was for says nothing of it.
        if self.preparing.is_none() {
            self.preparing_loads = false;
        }
        let shown = Some(text);
        let changed = self.preparing != shown;
        self.preparing = shown;
        changed
    }

    /// Whether what the wait notice says is a load or a download. `true` when it changed.
    pub fn set_waiting_loads(&mut self, loads: bool) -> bool {
        std::mem::replace(&mut self.preparing_loads, loads) != loads
    }

    /// Drops the wait notice and keeps the queue. `true` if there was one.
    pub fn clear_waiting_notice(&mut self) -> bool {
        self.preparing.take().is_some()
    }

    /// The model is ready: drops the wait notice and asks the next question of the
    /// queues, if any and no answer is in flight.
    pub fn finish_waiting(&mut self, now: u64) -> Option<(u64, Request)> {
        self.preparing = None;
        let at = self.next_index()?;
        // Its model cannot see what it is about: it stays, and its queue waits.
        let next = &self.waiting[at];
        if self.blind_to(&next.question.attachments, next.question.model.as_deref()) {
            let chat = next.chat;
            self.paused.insert(chat);
            let why = self.sight.blind();
            self.warn(chat, why);
            return None;
        }
        let Waiting { chat, question } = self.waiting.remove(at);
        if chat != self.open.id {
            // A file gone or broken takes its queue with it.
            let Some(chat) = self.store.load(chat) else {
                self.waiting.retain(|w| w.chat != chat);
                return None;
            };
            self.away = Some(chat);
        }
        let system = self.system_of(&question);
        if let Some(why) = self.unseen(&question.attachments, question.model.as_deref()) {
            let asked = self.answered().id;
            self.warn(asked, why);
        }
        let answered = self.answered_mut();
        if answered.messages.is_empty() {
            answered.title = title_of(&question.content);
        }
        answered.messages.push(Message {
            role: "user".into(),
            content: question.content,
            attachments: question.attachments,
            ..Message::default()
        });
        answered.updated = now;
        self.save_answered();
        Some(self.start(question.model, system, question.level))
    }

    /// The system message `question` is asked with: the one of its chat, unless the
    /// chat has changed model since it was written.
    fn system_of(&self, question: &Queued) -> String {
        let chat = self.answered();
        if question.model == chat.model && !chat.messages.is_empty() {
            chat.system.clone()
        } else {
            question.system.clone()
        }
    }

    /// The person will not wait, or what it waits for will not come: the next question
    /// goes back to them if it is of the open chat, else its queue is paused.
    pub fn cancel_waiting(&mut self) {
        self.preparing = None;
        let Some(at) = self.next_index() else {
            return;
        };
        let chat = self.waiting[at].chat;
        if chat == self.open.id {
            let question = self.waiting.remove(at).question;
            self.take_back(question);
            self.queue_changed();
        }
        self.pause(chat);
    }

    /// The person will not have `model`: the questions of the open chat that wait for
    /// it go back to them.
    pub fn cancel_model(&mut self, model: &str) {
        self.preparing = None;
        let open = self.open.id;
        let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.waiting)
            .into_iter()
            .partition(|w| w.chat == open && w.question.model.as_deref() == Some(model));
        self.waiting = kept;
        if gone.is_empty() {
            return;
        }
        for waiting in gone {
            self.take_back(waiting.question);
        }
        self.queue_changed();
    }

    /// The person leaves the open chat without saying whether `model` is to be
    /// downloaded: its questions that need it (or Auto, which picked it) wait for
    /// "Continue" instead of holding up the other chats.
    pub fn hold_for(&mut self, model: &str) {
        let open = self.open.id;
        let needs = |w: &Waiting| {
            w.chat == open && (w.question.model.as_deref()).is_none_or(|fixed| fixed == model)
        };
        if self.waiting.iter().any(needs) {
            self.pause(open);
        }
    }

    fn give_back(&mut self, text: &str) {
        match &mut self.discarded {
            Some(all) => {
                all.push('\n');
                all.push_str(text);
            }
            None => self.discarded = Some(text.to_string()),
        }
    }

    /// A question that was not asked: its text and its files go back to the person.
    fn take_back(&mut self, question: Queued) {
        self.give_back(&question.content);
        let mut files = question.attachments;
        files.append(&mut self.pending_files);
        self.pending_files = files;
    }

    fn has_queue(&self, chat: u64) -> bool {
        self.waiting.iter().any(|w| w.chat == chat)
    }

    /// "Stop" on a retried question that waits: the queue of the open chat does not go
    /// on by itself.
    pub fn pause_open(&mut self) {
        self.preparing = None;
        self.pause(self.open.id);
    }

    /// The queue of `chat`, if it has one, waits for "Continue".
    pub fn pause(&mut self, chat: u64) {
        if self.has_queue(chat) {
            self.paused.insert(chat);
        }
    }

    /// Saves the open chat after its queue changed. One with nothing left to hold is a
    /// new chat again.
    fn queue_changed(&mut self) {
        let id = self.open.id;
        let first = self.queued().next().map(|q| title_of(&q.content));
        if first.is_none() {
            self.paused.remove(&id);
        }
        if self.open.messages.is_empty() {
            let Some(title) = first else {
                if let Err(why) = self.store.delete(id) {
                    self.notice = why;
                }
                self.summaries.retain(|s| s.id != id);
                return;
            };
            self.open.title = title;
        }
        self.save();
    }

    /// Asks again the last question: one that failed or got no answer, or one whose
    /// answer is to be written again. What it got comes back if the new answer ends with nothing
    /// written. `None` while answering or if there is neither.
    pub fn retry(&mut self, now: u64) -> Option<(u64, Request)> {
        if self.busy {
            return None;
        }
        let at = self.open.messages.iter().rposition(|m| m.role == "user")?;
        if self.blind_to(
            &self.open.messages[at].attachments,
            self.open.model.as_deref(),
        ) {
            self.file_notice = self.sight.blind();
            return None;
        }
        self.file_notice = self
            .unseen(
                &self.open.messages[at].attachments,
                self.open.model.as_deref(),
            )
            .unwrap_or_default();
        self.open.messages[at].stopped = false;
        // Not saved until the new answer ends: the file keeps the old one meanwhile.
        self.replaced = Some(Replaced {
            chat: self.open.id,
            at,
            failed: std::mem::take(&mut self.open.messages[at].failed),
            tail: self.open.messages.split_off(at + 1),
        });
        self.open.updated = now;
        // Answering again by hand is asking now: the level of now counts.
        let written = narrower(self.retry_level.take(), self.level);
        Some(self.ask_open(written))
    }

    /// A retry was just asked for and may have to wait for its model: it will not go
    /// further than who may receive it now.
    pub fn note_retry(&mut self) {
        self.retry_level = self.level;
    }

    /// The request to send again, once, when the wait for the model to load says so.
    pub fn due_retry(&mut self, now: u64) -> Option<(u64, Request)> {
        if !self.busy || self.retry_at? > now {
            return None;
        }
        self.retry_at = None;
        self.cut = false;
        self.generation += 1;
        self.renew_asked();
        Some((self.generation, self.request()))
    }

    /// Starts an answer to the open chat as it is, with the model chosen in it.
    fn ask_open(&mut self, written: Option<Level>) -> (u64, Request) {
        let (model, system) = (self.open.model.clone(), self.open.system.clone());
        self.start(model, system, written)
    }

    /// `system` with what the person has allowed or forbidden since the chat started (see
    /// [`chat::renewed`]). The chat keeps it, so the nodes read it all again only once.
    fn renew_system(&mut self, system: String) -> String {
        let searches = self.search && !scope::closed(narrower(self.asked_level, self.level));
        let renewed = chat::renewed(&system, self.hardware.as_deref(), searches);
        let chat = self.answered_mut();
        if chat.system == system {
            chat.system = renewed.clone();
        }
        renewed
    }

    /// The question in flight goes out again: with what is allowed now.
    fn renew_asked(&mut self) {
        let system = std::mem::take(&mut self.asked_system);
        self.asked_system = self.renew_system(system);
    }

    /// Starts an answer to the answered chat as it is.
    fn start(
        &mut self,
        model: Option<String>,
        system: String,
        written: Option<Level>,
    ) -> (u64, Request) {
        self.asked_level = written;
        self.generation += 1;
        self.busy = true;
        self.asked_here = self.auto_here.clone().filter(|_| model.is_none());
        self.asked_model = model;
        self.asked_system = self.renew_system(system);
        self.writer = last_model(self.answered()).to_string();
        self.progress.clear();
        self.searches = 0;
        self.short = false;
        self.cut = false;
        self.lost_at = None;
        self.forget_search();
        self.raw.clear();
        self.stop_waiting();
        self.asked_chat = self.answered().id;
        self.unpictured = false;
        self.partial_saved = 0;
        // The file says the question is being answered. A question asked again keeps
        // what it had until the new answer ends.
        if self.replaced.is_none() {
            self.save_answered();
        }
        (self.generation, self.request())
    }

    /// The request for the conversation as it is (it does not change while it waits).
    fn request(&self) -> Request {
        let chat = self.answered();
        Request {
            model: self.asks().unwrap_or("auto").to_string(),
            messages: chat.messages.clone(),
            conversation: chat.id,
            system: self.asked_system.clone(),
            max_tokens: if self.short {
                chat::SHORT_MAX_TOKENS
            } else {
                chat::MAX_TOKENS
            },
            sees: !self.unpictured && self.sight.sees(self.asks()),
            level: narrower(self.asked_level, self.level),
        }
    }

    /// Takes an event of the answer of `generation`. `false` if it is of an older one (ignored).
    pub fn on_event(&mut self, generation: u64, event: Event, now: u64) -> bool {
        if generation != self.generation || !self.busy {
            return false;
        }
        match event {
            Event::Model(model) => self.writer = model,
            Event::Text(text) => {
                // Said beside the answer, not over the wait for it.
                if self.unpictured && self.raw.is_empty() {
                    self.warn(
                        self.asked_chat,
                        tr("Answered without the photos of earlier messages."),
                    );
                }
                self.raw.push_str(&text);
                self.preparing_since = None;
                let (shown, thinking) = visible(&self.raw);
                // A call being written is not an answer: the notice stays as it is.
                if !(self.armed() && search::hides(shown)) {
                    self.progress = if thinking {
                        tr("Thinking…")
                    } else {
                        String::new()
                    };
                    if self.busy() {
                        self.notice.clear();
                    }
                }
                // Kept in case the app is closed: not at every word. A question asked
                // again is written with what it had, so there is nothing new to keep.
                if self.replaced.is_none() && now >= self.partial_saved + self.save_every() {
                    self.partial_saved = now;
                    self.save_answered();
                }
            }
            // The one note that may come while the answer is being written.
            Event::Notice(text)
                if self.raw.is_empty() || text.starts_with(iamule_control::STARTING_OVER) =>
            {
                let load = coordinating_load(&text);
                let loads = chat::changing(&text) || load.is_some();
                self.loading_percent = load.and_then(|(_, percent)| percent);
                self.progress = match chat::changing(&text) {
                    true => tr("Preparing the model…"),
                    false => (watching(&text).filter(|_| self.only_videos()))
                        .unwrap_or_else(|| say(&text, None)),
                };
                if loads {
                    self.loading_note = self.progress.clone();
                }
            }
            Event::Notice(_) => {}
            Event::Usage(usage) => self.answered_mut().usage = Some(usage),
            Event::Cut => self.cut = true,
            Event::Failed(why) => self.fail(&why, now),
            Event::Done => self.finish(now),
        }
        true
    }

    /// Seconds between saves of the answer being written.
    fn save_every(&self) -> u64 {
        let attached: usize = (self.answered().messages.iter())
            .flat_map(|m| &m.attachments)
            .map(|file| file.text.len() + file.images.iter().map(|i| i.len()).sum::<usize>())
            .sum();
        if attached > HEAVY_BYTES {
            HEAVY_SAVE_EVERY
        } else {
            SAVE_EVERY
        }
    }

    /// The answer ended. If it is a call to search the web that is allowed, the answer
    /// goes on once the search is done; otherwise what it said is the answer.
    fn finish(&mut self, now: u64) {
        if self.armed() {
            let (text, _) = visible(&self.raw);
            if let Some(query) = search::parse_call(text) {
                // The question may be more limited than what is chosen now.
                let search = self.search && !scope::closed(narrower(self.asked_level, self.level));
                if search && self.searches < MAX_SEARCHES {
                    self.progress = fill(&tr("Searching the internet: {}…"), &[&query]);
                    self.query = Some(query);
                    self.search_due = true;
                    self.raw.clear();
                    return;
                }
                let said = search::without_call(text).trim();
                self.raw = match (said.is_empty(), search) {
                    (false, _) => said.to_string(),
                    (true, true) => no_answer_after_search(),
                    (true, false) => search_off(),
                };
            }
        }
        self.halt(now);
    }

    /// The search to do now, once: its generation and its query.
    pub fn due_search(&mut self) -> Option<(u64, String)> {
        if !std::mem::take(&mut self.search_due) {
            return None;
        }
        Some((self.generation, self.query.clone()?))
    }

    /// What the search of `generation` found (`Err`: it failed, and the model is told so).
    /// Gives the request that asks again with the results; `None` if that answer was
    /// stopped meanwhile.
    pub fn on_search(
        &mut self,
        generation: u64,
        found: Result<Vec<Source>, String>,
        now: u64,
    ) -> Option<(u64, Request)> {
        if generation != self.generation || !self.busy {
            return None;
        }
        let query = self.query.take()?;
        self.answered_mut().messages.push(Message {
            role: "search".into(),
            search: Some(Search {
                query,
                sources: found.unwrap_or_default(),
            }),
            ..Message::default()
        });
        self.answered_mut().updated = now;
        self.searches += 1;
        self.cut = false;
        self.generation += 1;
        self.progress.clear();
        if self.busy() {
            self.notice.clear();
        }
        self.renew_asked();
        // After the notice is cleared: a failed save puts its reason there.
        self.save_answered();
        Some((self.generation, self.request()))
    }

    fn forget_search(&mut self) {
        self.query = None;
        self.search_due = false;
    }

    /// Whether the question being answered has no photo of its own and an earlier one
    /// has.
    fn only_earlier_pictures(&self) -> bool {
        let messages = &self.answered().messages;
        let Some(at) = messages.iter().rposition(|m| m.role == "user") else {
            return false;
        };
        let pictured = |m: &Message| m.attachments.iter().any(|f| !f.images.is_empty());
        !pictured(&messages[at]) && messages[..at].iter().any(pictured)
    }

    /// Whether every picture of the question being answered is a frame of a video.
    fn only_videos(&self) -> bool {
        let mut pictured = (self.answered().messages.iter())
            .flat_map(|m| &m.attachments)
            .filter(|f| !f.images.is_empty())
            .peekable();
        pictured.peek().is_some()
            && pictured.all(|f| media::kind_of(Path::new(&f.name)) == Some(Kind::Video))
    }

    /// The answer failed: waits and asks again if the node is only loading, else the
    /// reason stays on the question, saved with it.
    fn fail(&mut self, why: &chat::Failure, now: u64) {
        // No memory for a long answer: asked again at once for a short one, before
        // waiting for a node that is loading.
        if !self.short && self.raw.is_empty() && chat::no_memory(&why.message) {
            self.short = true;
            self.retry_at = Some(now);
            return;
        }
        // By its code; a node of an earlier version gives none, only the text.
        let code = why.code.as_deref();
        let is = |wanted: &str, text: &str| {
            code.map_or_else(|| why.message.contains(text), |code| code == wanted)
        };
        // Nobody reading them yet, one of them getting ready, is waited for.
        let preparing = is(
            iamule_control::IMAGES_PREPARING_CODE,
            chat::PREPARING_IMAGES,
        );
        let blind = self.raw.is_empty()
            && !preparing
            && (is(iamule_control::NOBODY_SEES_CODE, chat::NOBODY_SEES)
                || (code.is_none() && why.message.contains("cannot read images for")));
        // Only earlier messages have photos: the question goes without them, at once.
        if blind && !self.unpictured && self.only_earlier_pictures() {
            self.unpictured = true;
            self.retry_at = Some(now);
            return;
        }
        // The first pictures make the node that answers download what reads them.
        if self.raw.is_empty() && preparing {
            let since = *self.preparing_since.get_or_insert(now);
            if now < since + PREPARING_PATIENCE {
                self.retry_at = Some(now + PREPARING_EVERY);
                self.progress = preparing_images();
                return;
            }
        }
        // A node changing models says so: waited out wherever it is.
        let changing = chat::changing(&why.message);
        self.changing_seen |= changing;
        // The node of the model just chosen is starting: waited for as any load.
        let not_yet = is(iamule_control::MODEL_LOADING_CODE, chat::STILL_LOADING);
        let waits = self.warming || changing || not_yet;
        // The PCs allowed may not be up yet while IAMule starts or loads a model.
        let not_up =
            self.warming && (why.closed.as_ref()).is_some_and(|c| scope::may_pass(&c.cause));
        // A node that just started is not yet known to read images, but not for long.
        if blind && waits {
            let since = *self.blind_since.get_or_insert(now);
            if now < since + NOBODY_PATIENCE {
                self.retry_at = Some(now + RETRY_EVERY);
                self.progress = tr("Waiting for a computer that can read images…");
                return;
            }
        }
        if !blind
            && waits
            && self.raw.is_empty()
            && (not_yet || not_up || chat::loading(&why.message))
        {
            let since = *self.waiting_since.get_or_insert(now);
            let changing = if self.changing_seen {
                CHANGING_PATIENCE
            } else {
                0
            };
            if now < since + LOADING_PATIENCE + changing {
                self.retry_at = Some(now + RETRY_EVERY);
                self.progress = loading();
                return;
            }
        }
        let lost = !self.raw.is_empty() && cut_off(&why.message);
        let here = self.away.is_none();
        let offline = self.offline;
        let said = match &why.closed {
            Some(closed) => scope::refused(closed, &self.own_names),
            None => say(&why.message, why.code.as_deref()),
        };
        let chat = self.answered_mut();
        let id = chat.id;
        // The files of earlier questions travel with this one too.
        let attached = (chat.messages.iter()).any(|m| !m.attachments.is_empty());
        if let Some(question) = chat.messages.iter_mut().rfind(|m| m.role == "user") {
            if lost && offline {
                question.failed = connection_lost();
            } else {
                question.failed = said;
                let [_, no_room, _, _] = chat::STARTING;
                let too_long = why.code.as_deref() == Some("context_length_exceeded")
                    || why.message.starts_with(no_room);
                if too_long && attached {
                    question.failed.push(' ');
                    question
                        .failed
                        .push_str(&tr("The attached file is too long for this model."));
                }
            }
        }
        // Saves the chat with the reason on its question.
        self.halt(now);
        self.pause(id);
        self.lost_at = (lost && here).then_some((id, now));
    }

    /// Whether this PC is cut off, as the node says. It may say so only after an
    /// answer half written failed: that one is then explained by it. `true` if
    /// what a message says changed.
    pub fn set_offline(&mut self, offline: bool, now: u64) -> bool {
        let newly = offline && !self.offline;
        self.offline = offline;
        // Kept until then: the window asks every second, long before the node knows.
        let open = self.open.id;
        let just_lost = newly
            && (self.lost_at.take())
                .is_some_and(|(id, at)| id == open && now <= at + LOST_JUST_NOW);
        if !just_lost || self.busy() {
            return false;
        }
        let question = self.open.messages.iter_mut().rfind(|m| m.role == "user");
        let Some(question) = question.filter(|m| !m.failed.is_empty()) else {
            return false;
        };
        question.failed = connection_lost();
        self.save();
        true
    }

    /// The app is about to close: what is written of the answer in flight is saved.
    pub fn save_in_flight(&mut self) {
        if self.busy {
            self.save_answered();
        }
    }

    /// Stops the answer of the open chat, keeping what it wrote, and pauses its queue.
    /// With none, takes back its question that waits for the model.
    pub fn stop(&mut self, now: u64) {
        if self.busy() {
            self.preparing = None;
            self.halt(now);
            self.mark_stopped();
            self.pause(self.open.id);
        } else if self.pending().is_empty() {
            self.preparing = None;
        } else {
            self.cancel_waiting();
        }
    }

    /// Notes on the last question that its answer was stopped, if nothing answers it.
    fn mark_stopped(&mut self) {
        let last = (self.open.messages.iter_mut()).rfind(|m| m.role != "search");
        if let Some(question) = last
            && question.role == "user"
            && question.failed.is_empty()
        {
            question.stopped = true;
            self.save();
        }
    }

    /// Ends the answer in flight, if any: what it wrote is kept in its chat and its
    /// events stop counting.
    fn halt(&mut self, now: u64) {
        if !self.busy {
            return;
        }
        let here = self.away.is_none();
        let note = iamule_control::LOOPING_NOTE.trim();
        let looped = self.raw.trim_end().ends_with(note);
        let mut text = visible(&self.raw).0.trim();
        if looped {
            text = one_copy(text.strip_suffix(note).unwrap_or(text).trim_end());
        }
        let message = (!text.is_empty()).then(|| {
            let mut message = self.answer(text);
            message.cut = self.cut;
            message.looped = looped;
            message
        });
        let cut = self.cut;
        let replaced = self.replaced.take();
        self.end_answer();
        if here {
            self.notice.clear();
        }
        if let Some(message) = message {
            self.answered_mut().messages.push(message);
        } else {
            if let Some(replaced) = replaced {
                replaced.restore(&mut self.answered_mut().messages);
            }
            // The limit ran out before anything to show: no message to put it under.
            if cut && here {
                self.notice = cut_off_by_length();
            }
            if looped && here {
                self.notice = cut_off_by_loop();
            }
        }
        self.answered_mut().updated = now;
        self.save_answered();
        if let Some(chat) = self.away.take() {
            self.unread.insert(chat.id);
        }
    }

    /// Nothing of the answer in flight counts any more.
    fn end_answer(&mut self) {
        self.generation += 1;
        self.busy = false;
        self.replaced = None;
        self.progress.clear();
        self.stop_waiting();
        self.forget_search();
        self.raw.clear();
    }

    /// Drops the answer in flight without saving it: its chat is being deleted.
    fn drop_answer(&mut self) {
        self.end_answer();
        self.away = None;
    }

    fn stop_waiting(&mut self) {
        self.retry_at = None;
        self.waiting_since = None;
        self.blind_since = None;
        self.changing_seen = false;
        self.preparing_since = None;
    }

    /// Saves the open chat.
    fn save(&mut self) {
        let mut chat = std::mem::take(&mut self.open);
        self.write(&mut chat);
        self.open = chat;
    }

    /// Saves the chat being answered.
    fn save_answered(&mut self) {
        match self.away.take() {
            Some(mut chat) => {
                self.write(&mut chat);
                self.away = Some(chat);
            }
            None => self.save(),
        }
    }

    /// Writes `chat` with its queue, and its row of the list.
    fn write(&mut self, chat: &mut Chat) {
        chat.queue = (self.waiting.iter())
            .filter(|w| w.chat == chat.id)
            .map(|w| w.question.clone())
            .collect();
        // A question being asked again is written with what it had.
        let saved = match self.replaced.as_ref().filter(|r| r.chat == chat.id) {
            Some(replaced) => {
                let mut file = chat.clone();
                replaced.restore(&mut file.messages);
                self.store.save(&file)
            }
            None if self.busy && chat.id == self.asked_chat => {
                let mut file = chat.clone();
                if let Some(question) = file.messages.iter_mut().rfind(|m| m.role == "user") {
                    let answer = visible(&self.raw).0.trim();
                    let call = self.armed() && search::hides(answer);
                    question.asking = Some(Asking {
                        model: self.asked_model.clone(),
                        system: self.asked_system.clone(),
                        level: self.asked_level,
                        answer: if call {
                            String::new()
                        } else {
                            answer.to_string()
                        },
                        writer: self.writer.clone(),
                    });
                }
                self.store.save(&file)
            }
            None => self.store.save(chat),
        };
        if let Err(why) = saved {
            self.notice = why;
        }
        // The summary is updated in memory: reading every chat back on each turn
        // would deserialize them all, messages included.
        let summary = Summary {
            id: chat.id,
            title: chat.title.clone(),
            updated: chat.updated,
        };
        match self.summaries.iter_mut().find(|s| s.id == summary.id) {
            Some(found) => *found = summary,
            None => self.summaries.push(summary),
        }
        // The same order as `ChatStore::list`.
        self.summaries
            .sort_by(|a, b| b.updated.cmp(&a.updated).then(b.id.cmp(&a.id)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chats::Usage;

    fn session() -> (tempfile::TempDir, ChatSession) {
        let dir = tempfile::tempdir().unwrap();
        let store = ChatStore::beside(&dir.path().join("identity.key"));
        let session = ChatSession::new(store, 1765000000000);
        (dir, session)
    }

    fn store(dir: &tempfile::TempDir) -> ChatStore {
        ChatStore::beside(&dir.path().join("identity.key"))
    }

    fn answer(session: &mut ChatSession, generation: u64, text: &str) {
        for event in [
            Event::Model("qwen3-4b".into()),
            Event::Text(text.into()),
            Event::Done,
        ] {
            assert!(session.on_event(generation, event, 11));
        }
    }

    /// An invented loop: an answer that goes on saying the same clause.
    const CLAUSE: &str = "→ in short, it may mean “maño” or “maño” ";

    #[test]
    fn a_looping_answer_after_a_search_is_kept_with_one_copy() {
        let (_dir, mut session) = armed();
        let (g, _) = session.send("news?", 10).unwrap();
        answer(&mut session, g, CALL);
        let (g, _) = session.due_search().unwrap();
        let (g, _) = session.on_search(g, Ok(Vec::new()), 12).unwrap();
        let looped = format!(
            "The word is unclear. {}{}",
            CLAUSE.repeat(40),
            iamule_control::LOOPING_NOTE
        );
        answer(&mut session, g, &looped);
        let last = session.open().messages.last().unwrap();
        assert!(last.looped && !last.cut);
        assert_eq!(
            last.content,
            format!("The word is unclear. {CLAUSE}").trim_end()
        );
    }

    #[test]
    fn a_long_table_is_left_whole() {
        let table: String = (0..200)
            .map(|n| format!("| {n} | item | {} |\n", n * 3))
            .collect();
        assert_eq!(one_copy(&table), table);
    }

    #[test]
    fn the_frames_of_a_video_are_said_as_moments_of_it() {
        crate::i18n::select("es");
        assert_eq!(
            watching("reading the images (3 of 6)").as_deref(),
            Some("Viendo el vídeo: momento 3 de 6")
        );
        assert_eq!(
            watching("reading the images").as_deref(),
            Some("Viendo el vídeo…")
        );
        assert_eq!(watching("writing the answer"), None);
    }

    fn closed_failure(cause: &str, peers: &[&str]) -> chat::Failure {
        chat::Failure {
            message: "no PC can answer with my PCs only: english".into(),
            code: Some("no_allowed_pcs".into()),
            closed: Some(chat::Closed {
                cause: cause.into(),
                peers: peers.iter().map(|p| p.to_string()).collect(),
            }),
        }
    }

    #[test]
    fn a_closed_refusal_names_the_listed_pc_and_never_shows_the_api_text() {
        let (_dir, mut session) = session();
        session.set_level(Some(Level::MyPcs));
        session.set_own_names(vec![("12D3other".into(), "Salón".into())]);
        let (g, request) = session.send("q", 10).unwrap();
        assert_eq!(request.level, Some(Level::MyPcs));
        let why = closed_failure("not_listed", &["12D3other"]);
        session.on_event(g, Event::Failed(why), 11);
        let failed = session.messages()[0].failed.clone();
        assert!(failed.starts_with("Salón "), "{failed}");
        assert!(!failed.contains("english"), "{failed}");
    }

    #[test]
    fn a_closed_question_waits_while_iamule_starts() {
        let (_dir, mut session) = session();
        session.set_warming(true);
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Failed(closed_failure("not_covered", &[])), 11);
        assert!(session.busy());
        assert!(session.messages()[0].failed.is_empty());
        // An empty list does not fill by itself.
        session.on_event(g, Event::Failed(closed_failure("empty_list", &[])), 12);
        assert!(!session.busy());
        assert!(!session.messages()[0].failed.is_empty());
    }

    #[test]
    fn a_queued_question_never_goes_further_than_when_it_was_written() {
        let (_dir, mut session) = session();
        session.set_level(Some(Level::MyPcs));
        let (first, _) = session.send("first", 1).unwrap();
        assert!(session.queue_send("second", 2));
        session.set_level(Some(Level::Network));
        assert!(session.queue_send("third", 3));
        session.on_event(first, Event::Text("yes".into()), 4);
        session.on_event(first, Event::Done, 4);
        let (second, request) = session.finish_waiting(5).unwrap();
        assert_eq!(request.level, Some(Level::MyPcs));
        session.on_event(second, Event::Text("yes".into()), 6);
        session.on_event(second, Event::Done, 6);
        // Narrowed after it was written: the level of now counts.
        session.set_level(Some(Level::ThisPc));
        let (third, request) = session.finish_waiting(7).unwrap();
        assert_eq!(request.level, Some(Level::ThisPc));
        // Answering again by hand is asking now.
        session.on_event(third, Event::Failed("boom".to_string().into()), 8);
        session.set_level(Some(Level::Network));
        let (_, request) = session.retry(9).unwrap();
        assert_eq!(request.level, Some(Level::Network));
    }

    #[test]
    fn a_question_written_as_limited_searches_nothing_after_the_level_widens() {
        let (_dir, mut session) = armed();
        session.set_level(Some(Level::Network));
        let (first, _) = session.send("first", 1).unwrap();
        session.set_level(Some(Level::MyPcs));
        assert!(session.queue_send("second", 2));
        session.set_level(Some(Level::Network));
        session.on_event(first, Event::Text("yes".into()), 3);
        session.on_event(first, Event::Done, 3);
        let (second, _) = session.finish_waiting(4).unwrap();
        session.on_event(second, Event::Text(CALL.into()), 5);
        session.on_event(second, Event::Done, 5);
        assert_eq!(session.due_search(), None);
    }

    const CALL: &str = "<tool_call>\n{\"name\": \"web_search\", \"arguments\": {\"query\": \"news today\"}}\n</tool_call>";

    fn armed() -> (tempfile::TempDir, ChatSession) {
        let (dir, mut session) = session();
        session.set_system(chat::system_prompt(None, None, true));
        session.set_search(true);
        (dir, session)
    }

    fn sources() -> Vec<Source> {
        vec![Source {
            title: "A".into(),
            url: "https://example.org/a".into(),
            snippet: "s".into(),
        }]
    }

    #[test]
    fn the_refusals_of_the_api_are_said_without_terminal_advice() {
        let refusal = "the network serves qwen3-4b, and this machine lacks its first and last \
             step (9 MB to download): start the API again with -y, or answer yes when it asks";
        let said = say(refusal, Some(iamule_control::NOT_DOWNLOADED_CODE));
        assert!(said.contains("selector") && !said.contains("-y"), "{said}");
        assert!(say("no node runs layers 13..36", None).contains("capas"));
    }

    /// Every note a node or the API sends while an answer waits.
    #[test]
    fn every_waiting_note_reaches_the_chat_in_spanish() {
        crate::i18n::select("es");
        let changing = format!("{}: asking again in 8 s", iamule_control::CHANGING_MODELS);
        let again = format!("{} (1 of 3)", iamule_control::STARTING_OVER);
        for note in [
            "waiting for a turn",
            "the nodes are working on it",
            "loading what coordinating Qwen3.5-9B-Q4_K_M.gguf takes",
            "loading what coordinating Qwen3.5-9B-Q4_K_M.gguf (43%) takes",
            "reading the images",
            "waiting for nodes to cover the model: layers 1, 2 (nodes are taking them)",
            "every coordinator is busy: asking again in 4 s",
            changing.as_str(),
            again.as_str(),
            "writing the answer",
            "failed: connection closed",
            "writing on this machine",
            "this machine answers itself",
        ] {
            let said = say(note, None);
            assert_ne!(said, note, "untranslated");
            for english in ["node", "the ", "waiting", "reading", "this ", "writing"] {
                assert!(!said.contains(english), "{note}: {said}");
            }
        }
        assert_eq!(say("reading the images", None), "Leyendo las imágenes…");
        let read = format!("{} (45%)", iamule_control::READING_CONVERSATION);
        assert_eq!(say(&read, None), "Leyendo la conversación: 45 %");
        assert_eq!(
            say("reading the images (3 of 8)", None),
            "Leyendo las imágenes: 3 de 8"
        );
    }

    /// What the API says to the chat while it waits, and when it fails: each sample,
    /// with a piece of it as written in the source of `iamule` (so that a text
    /// reworded there fails here) and the `code` it comes with.
    #[test]
    fn no_known_text_of_the_api_reaches_the_chat_untranslated() {
        crate::i18n::select("es");
        let sources = concat!(
            include_str!("../../iamule/src/coordinate.rs"),
            include_str!("../../iamule/src/asker.rs"),
            include_str!("../../iamule/src/api.rs"),
            include_str!("../../iamule/src/client.rs"),
            include_str!("../../iamule/src/outward.rs"),
        );
        for (written, text) in [
            ("NOBODY_SEES", "no connected node can read images right now"),
            (
                "NOBODY_SEES",
                "no connected node can read images for qwen3-4b right now (12D3KooW: this \
                 machine cannot read images for qwen3-4b)",
            ),
            ("waiting for a turn", "waiting for a turn"),
            (
                "loading what coordinating {name} takes",
                "loading what coordinating Qwen3.5-9B-Q4_K_M.gguf takes",
            ),
            ("the nodes are working on it", "the nodes are working on it"),
            (
                "waiting for nodes to cover the model: ",
                "waiting for nodes to cover the model: layers 1, 2 (nodes are taking them)",
            ),
            (
                "every coordinator is busy",
                "every coordinator is busy: asking again in 4 s",
            ),
            ("writing the answer", "writing the answer"),
            ("failed: {why}", "failed: connection closed"),
            ("WRITING_HERE", iamule_control::WRITING_HERE),
            ("this machine answers itself", "this machine answers itself"),
            (
                "the nodes are serving the layers",
                "the nodes are serving the layers",
            ),
            (
                "every node that can answer with {model} is busy",
                "every node that can answer with qwen3-4b is busy (this node is changing \
                 models): try again in a while",
            ),
            (
                "no node could coordinate {}",
                "no node could coordinate qwen3-4b (12D3KooW: it did not answer)",
            ),
            (
                ", which was writing the answer, stopped: ",
                "12D3KooW, which was writing the answer, stopped: timed out",
            ),
            (
                "the reachable nodes do not serve the whole model: ",
                "the reachable nodes do not serve the whole model: layers 13..36 (1 node \
                 connected).",
            ),
            (
                "needs the network: no PC alone can hold it",
                "hy3 needs the network: no PC alone can hold it",
            ),
            (
                "internal error",
                "internal error 3 (details in that node's log)",
            ),
            (
                "(details in that node's log)",
                "no-room-quota: internal error 5 (details in that node's log)",
            ),
            ("the answer stopped: {e}", "the answer stopped: boom"),
            (
                "This model's maximum context length is",
                "This model's maximum context length is 40960 tokens. However, you requested \
                 50000 tokens.",
            ),
        ] {
            assert!(sources.contains(written), "no longer written: {written}");
            let said = say(text, None);
            assert_ne!(said, text, "untranslated");
            for english in ["node", "the ", "waiting", "this ", "model's"] {
                assert!(!said.contains(english), "{text}: {said}");
            }
        }
        assert_eq!(
            say(
                "loading what coordinating Qwen3.5-9B-Q4_K_M.gguf takes",
                None
            ),
            "Preparando Qwen3.5-9B para contestarte…"
        );
        assert_eq!(say("the nodes are working on it", None), "Pensando…");
        // Shown after "The answer was cut off: ", which they must not repeat.
        for reason in [iamule_control::NO_LONGER_ALLOWED, chat::CUT_OFF] {
            let said = say(reason, None);
            assert!(!said.contains("La respuesta se"), "{said}");
        }
    }

    #[test]
    fn the_load_of_the_pc_that_answers_gives_its_percentage() {
        let (_dir, mut session) = armed();
        let (g, _) = session.send("hello", 10).unwrap();
        let note = "loading what coordinating Qwen3.5-9B-Q4_K_M.gguf takes";
        let percent = |s: &ChatSession| s.wait().map(|wait| (wait.bar, wait.percent));
        session.on_event(g, Event::Notice(note.into()), 11);
        assert_eq!(percent(&session), Some((true, None)));
        session.on_event(g, Event::Notice(note.replace(" takes", " (43%) takes")), 11);
        assert_eq!(percent(&session), Some((true, Some(43))));
        session.on_event(g, Event::Notice("the nodes are working on it".into()), 12);
        assert_eq!(percent(&session), Some((false, None)));
    }

    #[test]
    fn a_call_is_searched_once_and_asked_again_with_the_results() {
        let (dir, mut session) = armed();
        let (g, _) = session.send("what happened today?", 10).unwrap();
        session.on_event(g, Event::Text(CALL.into()), 11);
        assert_eq!(session.messages().len(), 1, "the call is not drawn");
        session.on_event(g, Event::Done, 11);
        assert!(session.busy());
        assert_eq!(session.notice(), "Buscando en internet: news today…");
        assert_eq!(session.due_search(), Some((g, "news today".into())));
        assert_eq!(session.due_search(), None, "only once");
        let (g2, request) = session.on_search(g, Ok(sources()), 12).unwrap();
        assert!(g2 > g);
        assert_eq!(request.messages[1].role, "search");
        answer(&mut session, g2, "It rained. [A](https://example.org/a)");
        let saved = store(&dir).load(session.open().id).unwrap();
        let roles: Vec<&str> = saved.messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "search", "assistant"]);
        assert_eq!(
            saved.messages[1].search.as_ref().unwrap().sources,
            sources()
        );
        assert!(!session.busy());
    }

    #[test]
    fn with_the_switch_off_a_call_is_never_searched() {
        let (_dir, mut session) = armed();
        session.set_search(false);
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Text(CALL.into()), 11);
        session.on_event(g, Event::Done, 11);
        assert_eq!(session.due_search(), None);
        assert!(!session.busy());
        assert_eq!(session.messages().last().unwrap().content, search_off());
    }

    #[test]
    fn a_chat_that_never_offered_the_tool_is_left_as_it_was() {
        let (_dir, mut session) = session();
        session.set_search(true);
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Text(CALL.into()), 11);
        assert_eq!(session.messages().len(), 2, "drawn as any text");
        session.on_event(g, Event::Done, 11);
        assert_eq!(session.due_search(), None);
        assert_eq!(session.messages().last().unwrap().content, CALL);
    }

    #[test]
    fn a_failed_search_still_gets_an_answer() {
        let (_dir, mut session) = armed();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Text(CALL.into()), 11);
        session.on_event(g, Event::Done, 11);
        session.due_search().unwrap();
        let failed = Err("the search engine did not answer".into());
        let (g2, request) = session.on_search(g, failed, 12).unwrap();
        assert!(
            request.messages[1]
                .search
                .as_ref()
                .unwrap()
                .sources
                .is_empty()
        );
        answer(&mut session, g2, "I could not check it.");
        assert_eq!(
            session.messages().last().unwrap().content,
            "I could not check it."
        );
        assert!(session.open().messages.iter().all(|m| m.failed.is_empty()));
    }

    #[test]
    fn a_search_result_of_a_stopped_answer_is_ignored() {
        let (dir, mut session) = armed();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Text(CALL.into()), 11);
        session.on_event(g, Event::Done, 11);
        session.due_search().unwrap();
        session.stop(12);
        assert_eq!(session.on_search(g, Ok(sources()), 13), None);
        session.new_chat(1765000000999);
        assert_eq!(session.on_search(g, Ok(sources()), 14), None);
        let saved = store(&dir).list();
        assert_eq!(saved.len(), 1);
        let chat = store(&dir).load(saved[0].id).unwrap();
        assert!(chat.messages.iter().all(|m| m.role != "search"));
    }

    #[test]
    fn no_more_than_two_searches_per_question() {
        let (_dir, mut session) = armed();
        let (mut g, _) = session.send("q", 10).unwrap();
        for _ in 0..MAX_SEARCHES {
            session.on_event(g, Event::Text(CALL.into()), 11);
            session.on_event(g, Event::Done, 11);
            session.due_search().unwrap();
            g = session.on_search(g, Ok(sources()), 12).unwrap().0;
        }
        session.on_event(g, Event::Text(CALL.into()), 13);
        session.on_event(g, Event::Done, 13);
        assert_eq!(session.due_search(), None);
        assert_eq!(
            session.messages().last().unwrap().content,
            no_answer_after_search()
        );
        let (g, _) = session.send("another", 20).unwrap();
        session.on_event(g, Event::Text(CALL.into()), 21);
        session.on_event(g, Event::Done, 21);
        assert!(session.due_search().is_some(), "the count is per question");
    }

    #[test]
    fn retrying_a_failed_question_drops_its_searches() {
        let (_dir, mut session) = armed();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Text(CALL.into()), 11);
        session.on_event(g, Event::Done, 11);
        session.due_search().unwrap();
        let (g2, _) = session.on_search(g, Ok(sources()), 12).unwrap();
        session.on_event(g2, Event::Failed("the answer was cut off".into()), 13);
        let (_, request) = session.retry(14).unwrap();
        assert_eq!(request.messages.len(), 1);
    }

    #[test]
    fn sending_saves_the_question_and_asks_with_the_whole_conversation() {
        let (dir, mut session) = session();
        let (_, request) = session.send("hi", 10).unwrap();
        assert_eq!(request.model, "auto");
        assert_eq!(request.conversation, session.open().id);
        assert_eq!(request.messages.len(), 1);
        let saved = store(&dir).load(session.open().id).unwrap();
        assert_eq!(saved.messages[0].content, "hi");
        assert_eq!(saved.title, "hi");
    }

    #[test]
    fn text_events_grow_the_answer_and_done_saves_it_with_its_model() {
        let (dir, mut session) = session();
        let (g, _) = session.send("capital?", 10).unwrap();
        let usage = Usage {
            prompt_tokens: 12,
            completion_tokens: 3,
            cached_tokens: 8,
        };
        session.on_event(g, Event::Model("qwen3-4b".into()), 11);
        session.on_event(g, Event::Text("Mad".into()), 11);
        assert_eq!(session.messages().last().unwrap().content, "Mad");
        session.on_event(g, Event::Text("rid".into()), 11);
        session.on_event(g, Event::Usage(usage.clone()), 11);
        session.on_event(g, Event::Done, 12);
        let last = session.messages().pop().unwrap();
        assert_eq!(
            (
                last.role.as_str(),
                last.content.as_str(),
                last.model.as_str()
            ),
            ("assistant", "Madrid", "qwen3-4b")
        );
        assert!(!session.busy());
        let saved = store(&dir).load(session.open().id).unwrap();
        assert_eq!(saved.messages.len(), 2);
        assert_eq!(saved.usage, Some(usage));
        assert_eq!(session.answering(), "qwen3-4b");
    }

    #[test]
    fn the_think_block_never_reaches_the_messages_nor_the_next_request() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("capital?", 10).unwrap();
        session.on_event(g, Event::Text("<think>x".into()), 11);
        assert_eq!(session.notice(), "Pensando…");
        assert_eq!(session.messages().len(), 1, "no answer text yet");
        session.on_event(g, Event::Text("</think>\n\nMadrid".into()), 11);
        session.on_event(g, Event::Done, 12);
        assert_eq!(session.messages().last().unwrap().content, "Madrid");
        let (_, next) = session.send("and France?", 13).unwrap();
        assert!(next.messages.iter().all(|m| !m.content.contains("think")));
    }

    #[test]
    fn events_of_an_old_generation_are_ignored() {
        let (dir, mut session) = session();
        let (g1, _) = session.send("one", 10).unwrap();
        session.stop(11);
        let (g2, _) = session.send("two", 12).unwrap();
        assert_ne!(g1, g2);
        assert!(!session.on_event(g1, Event::Text("late".into()), 13));
        assert!(session.messages().iter().all(|m| m.content != "late"));

        // Deleting the chat in the middle of an answer.
        session.stop(14);
        let (g3, _) = session.send("three", 15).unwrap();
        session.delete(session.open().id, 2_000_000).unwrap();
        assert!(!session.on_event(g3, Event::Text("late".into()), 16));
        assert!(session.messages().is_empty());
        assert!(store(&dir).list().is_empty());
    }

    #[test]
    fn stopping_keeps_what_was_written() {
        let (dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Model("qwen3-4b".into()), 11);
        session.on_event(g, Event::Text("Mad".into()), 11);
        session.stop(12);
        assert!(!session.busy());
        let saved = store(&dir).load(session.open().id).unwrap();
        assert_eq!(saved.messages[1].content, "Mad");
        assert_eq!(saved.messages[1].model, "qwen3-4b");
    }

    #[test]
    fn a_failure_keeps_the_question_and_frees_the_input() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Failed("the API did not answer".into()), 11);
        assert!(!session.busy());
        assert_eq!(session.notice(), "");
        assert_eq!(session.messages()[0].failed, "La API de IAMule no contestó");
        assert_eq!(session.messages()[0].content, "q");
        assert!(
            session.send("q again", 12).is_some(),
            "the person can retry"
        );
    }

    const NO_ROOM: &str =
        "no-room-memory: the turn needs 9 bytes of cache and this node can free 0";

    #[test]
    fn a_startup_refusal_while_warming_waits_and_asks_again_by_itself() {
        let (_dir, mut session) = session();
        session.set_warming(true);
        let (g, first) = session.send("hi", 10).unwrap();
        session.on_event(g, Event::Failed(NO_ROOM.into()), 11);
        assert!(session.busy(), "the question is still being answered");
        // The first refusal for memory asks again at once, with fewer tokens.
        let (g, short) = session.due_retry(11).unwrap();
        session.on_event(g, Event::Failed(NO_ROOM.into()), 11);
        assert_eq!(session.notice(), loading());
        assert!(session.due_retry(12).is_none(), "not yet");
        let (g2, again) = session.due_retry(14).unwrap();
        assert_ne!(g, g2);
        assert_ne!(short, first);
        assert_eq!(again, short);
        assert!(session.due_retry(15).is_none(), "asked once");
        answer(&mut session, g2, "hello");
        assert_eq!(session.messages().len(), 2);
        assert_eq!(session.notice(), "");
    }

    #[test]
    fn the_wait_for_the_model_gives_up_after_its_patience() {
        let (_dir, mut session) = session();
        session.set_warming(true);
        let (mut g, _) = session.send("hi", 10).unwrap();
        let mut now = 11;
        while session.busy() {
            session.on_event(g, Event::Failed(NO_ROOM.into()), now);
            if let Some((next, _)) = session.due_retry(now + RETRY_EVERY) {
                g = next;
            }
            now += RETRY_EVERY;
            assert!(now < 11 + 2 * LOADING_PATIENCE, "it never gave up");
        }
        assert!(session.due_retry(now + 100).is_none());
        let why = &session.messages()[0].failed;
        assert!(why.starts_with("Este equipo no tiene memoria"), "{why}");
    }

    #[test]
    fn the_same_refusal_on_a_warm_node_fails_at_once() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("hi", 10).unwrap();
        session.on_event(g, Event::Failed(NO_ROOM.into()), 11);
        let (g, _) = session.due_retry(11).unwrap();
        session.on_event(g, Event::Failed(NO_ROOM.into()), 11);
        assert!(!session.busy());
        assert!(session.due_retry(20).is_none());
    }

    #[test]
    fn stopping_during_the_wait_cancels_the_retry_and_leaving_does_not() {
        for leave in 0..3 {
            let (_dir, mut session) = session();
            session.set_warming(true);
            let (g, _) = session.send("hi", 10).unwrap();
            session.on_event(g, Event::Failed(NO_ROOM.into()), 11);
            match leave {
                0 => session.stop(12),
                1 => session.new_chat(12_000),
                _ => assert!(session.select(session.open().id)),
            }
            assert_eq!(session.due_retry(20).is_some(), leave != 0, "way {leave}");
            assert_eq!(session.in_flight(), leave != 0, "way {leave}");
        }
    }

    #[test]
    fn a_refusal_after_some_text_is_a_failure_not_a_wait() {
        let (_dir, mut session) = session();
        session.set_warming(true);
        let (g, _) = session.send("hi", 10).unwrap();
        session.on_event(g, Event::Text("par".into()), 11);
        session.on_event(g, Event::Failed(NO_ROOM.into()), 11);
        assert!(!session.busy());
    }

    #[test]
    fn a_failure_stays_on_its_question_and_survives_reopening() {
        let (dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Failed("the answer was cut off".into()), 11);
        assert_eq!(session.messages()[0].failed, "Se paró antes de terminar.");
        let saved = store(&dir).load(session.open().id).unwrap();
        assert_eq!(saved.messages[0].failed, "Se paró antes de terminar.");
    }

    #[test]
    fn retrying_asks_the_same_question_again_without_repeating_it() {
        let (_dir, mut session) = session();
        let (g, first) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Text("par".into()), 11);
        session.on_event(g, Event::Failed("the answer was cut off".into()), 11);
        assert_eq!(session.messages().len(), 2, "the partial answer is kept");
        let (g2, again) = session.retry(12).unwrap();
        assert_eq!(
            again.messages, first.messages,
            "the partial answer is dropped"
        );
        assert_eq!(session.messages()[0].failed, "");
        answer(&mut session, g2, "Paris");
        assert_eq!(session.messages().len(), 2);
    }

    #[test]
    fn a_question_stopped_before_its_answer_can_be_asked_again_also_after_a_restart() {
        let (dir, mut session) = session();
        session.attach(file("a.txt"));
        session.send("q", 10).unwrap();
        session.stop(11);
        assert!(session.messages()[0].stopped);
        let id = session.open().id;
        let mut session = ChatSession::new(store(&dir), 1765000000001);
        assert!(session.select(id));
        assert!(session.messages()[0].stopped);
        let (generation, request) = session.retry(12).unwrap();
        assert_eq!(request.messages[0].attachments, [file("a.txt")]);
        assert!(!session.messages()[0].stopped);
        answer(&mut session, generation, "A");
        assert_eq!(session.messages().len(), 2);
    }

    #[test]
    fn a_retry_stopped_with_nothing_written_keeps_the_half_written_answer() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Text("Mad".into()), 11);
        session.on_event(g, Event::Failed("boom".into()), 11);
        session.retry(12).unwrap();
        session.stop(13);
        assert_eq!(session.messages()[0].failed, "boom");
        assert_eq!(session.messages()[1].content, "Mad");
        assert!(!session.messages()[0].stopped);
    }

    #[test]
    fn there_is_nothing_to_retry_in_an_empty_chat_or_while_answering() {
        let (_dir, mut session) = session();
        assert!(session.retry(9).is_none(), "empty chat");
        let (g, _) = session.send("q", 10).unwrap();
        assert!(session.retry(11).is_none(), "answering");
        answer(&mut session, g, "A");
    }

    #[test]
    fn the_failure_never_goes_to_the_model() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Failed("the answer was cut off".into()), 11);
        let (_, next) = session.send("again", 12).unwrap();
        assert_eq!(
            next.messages[0].failed, "Se paró antes de terminar.",
            "history keeps it"
        );
        assert!(!crate::chat::body(&next).contains("failed"));
    }

    #[test]
    fn the_system_message_is_fixed_when_the_chat_starts_and_saved_with_it() {
        let (dir, mut session) = session();
        session.set_system("A".into());
        let (g, first) = session.send("hi", 10).unwrap();
        assert_eq!(first.system, "A");
        answer(&mut session, g, "hello");
        session.set_system("B".into());
        let (_, second) = session.send("again", 12).unwrap();
        assert_eq!(
            second.system, "A",
            "changing it mid-chat would throw the cache away"
        );
        assert_eq!(store(&dir).load(session.open().id).unwrap().system, "A");
    }

    #[test]
    fn a_chat_under_way_follows_the_switches_changed_since() {
        let (dir, mut session) = session();
        session.set_system("A".into());
        let (g, first) = session.send("hi", 10).unwrap();
        assert_eq!(first.system, "A");
        answer(&mut session, g, "hello");
        session.set_search(true);
        let (g, second) = session.send("search it", 12).unwrap();
        assert!(second.system.starts_with('A'), "{}", second.system);
        assert_eq!(second.system.matches(search::TOOL_MARK).count(), 1);
        answer(&mut session, g, "done");
        let saved = store(&dir).load(session.open().id).unwrap();
        assert_eq!(saved.system, second.system);
        // Off again, it stays as it is: no search is made, and nothing is read again.
        session.set_search(false);
        let (g, third) = session.send("more", 14).unwrap();
        assert_eq!(third.system, second.system);
        answer(&mut session, g, "ok");
        // This PC is told of while the person lets it, and no longer.
        session.set_hardware(Some("PC X".into()));
        let (g, told) = session.send("my pc?", 16).unwrap();
        assert!(told.system.contains("This PC: PC X."), "{}", told.system);
        answer(&mut session, g, "X");
        session.set_hardware(None);
        let (g, untold) = session.send("and now?", 18).unwrap();
        assert_eq!(untold.system, second.system);
        answer(&mut session, g, "no");
        // A question limited to some PCs is not offered the search.
        session.new_chat(2_000_000);
        session.set_search(true);
        session.set_level(Some(Level::MyPcs));
        let (_, limited) = session.send("hi", 20).unwrap();
        assert_eq!(limited.system, "A");
    }

    #[test]
    fn a_question_sent_again_by_itself_follows_the_switches_too() {
        let (_dir, mut session) = armed();
        session.set_hardware(Some("PC X".into()));
        let (g, first) = session.send("hi", 10).unwrap();
        assert!(first.system.contains("This PC: PC X."), "{}", first.system);
        let loading = Event::Failed("the model is still loading".into());
        assert!(session.on_event(g, loading, 11));
        session.set_hardware(None);
        let (g, again) = session.due_retry(20).expect("it is asked again");
        assert!(!again.system.contains("This PC:"), "{}", again.system);
        assert_eq!(again.system.matches(search::TOOL_MARK).count(), 1);
        // Nor does it go with what a search found.
        session.set_hardware(Some("PC X".into()));
        let failed = Event::Failed("the model is still loading".into());
        assert!(session.on_event(g, failed, 21));
        let (g, told) = session.due_retry(30).expect("and again");
        assert!(told.system.contains("This PC: PC X."), "{}", told.system);
        session.on_event(g, Event::Text(CALL.into()), 31);
        session.on_event(g, Event::Done, 31);
        session.set_hardware(None);
        let (_, found) = session.on_search(g, Ok(sources()), 32).unwrap();
        assert!(!found.system.contains("This PC:"), "{}", found.system);
    }

    #[test]
    fn auto_with_this_pc_alone_names_its_model() {
        let (_dir, mut session) = session();
        session.set_auto_here(Some("m".into()));
        let (g, first) = session.send("hi", 10).unwrap();
        assert_eq!(first.model, "m");
        assert_eq!(session.writing_model(), Some("m"));
        assert_eq!(session.open().model, None, "the chat stays in Auto");
        answer(&mut session, g, "hello");
        session.set_auto_here(None);
        let (_, second) = session.send("more", 12).unwrap();
        assert_eq!(second.model, "auto");
        assert_eq!(session.writing_model(), None);
    }

    #[test]
    fn a_chat_saved_without_a_system_message_keeps_asking_without_one() {
        let (dir, mut session) = session();
        let (g, _) = session.send("hi", 10).unwrap();
        answer(&mut session, g, "hello");
        let id = session.open().id;
        let mut old = store(&dir).load(id).unwrap();
        old.system.clear();
        store(&dir).save(&old).unwrap();
        session.new_chat(2_000_000);
        session.set_system("A".into());
        assert!(session.select(id));
        let (_, request) = session.send("more", 13).unwrap();
        assert_eq!(request.system, "");
    }

    #[test]
    fn choosing_another_model_renews_the_system_message() {
        let (_dir, mut session) = session();
        session.set_system("B".into());
        session.set_model(Some("qwen3-0.6b".into()));
        let (_, request) = session.send("hi", 10).unwrap();
        assert_eq!(request.system, "B");
        assert_eq!(request.model, "qwen3-0.6b");
    }

    #[test]
    fn nothing_is_sent_while_answering_or_for_blank_text() {
        let (_dir, mut session) = session();
        assert!(session.send("  ", 10).is_none());
        assert!(session.send("a", 10).is_some());
        assert!(session.send("b", 10).is_none());
    }

    #[test]
    fn a_new_chat_is_not_written_until_its_first_message() {
        let (_dir, mut session) = session();
        session.new_chat(1765000000500);
        assert!(session.chats().is_empty());
    }

    #[test]
    fn a_new_chat_leaves_the_one_that_has_messages() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("a", 10).unwrap();
        answer(&mut session, g, "A");
        let first = session.open().id;
        session.new_chat(1765000009000);
        assert_ne!(session.open().id, first);
        assert!(session.messages().is_empty());
        assert!(session.select(first));
        assert_eq!(session.messages().len(), 2);
        assert_eq!(session.answering(), "qwen3-4b");
    }

    #[test]
    fn switching_chat_mid_answer_and_back_shows_the_whole_text() {
        let (dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Model("qwen3-4b".into()), 11);
        session.on_event(g, Event::Text("Mad".into()), 11);
        let first = session.open().id;
        session.new_chat(1765000009000);
        assert!(!session.busy() && session.in_flight());
        assert!(!session.select(99), "a chat that is gone changes nothing");
        assert_eq!(session.mark(first), Some(Mark::Writing));
        assert!(session.on_event(g, Event::Text("rid".into()), 12));
        assert!(session.messages().is_empty(), "never in another chat");
        assert!(session.select(first));
        assert_eq!(session.messages().last().unwrap().content, "Madrid");
        session.new_chat(1765000009001);
        session.on_event(g, Event::Done, 13);
        assert!(session.messages().is_empty());
        assert!(!session.in_flight());
        assert_eq!(session.mark(first), Some(Mark::NewAnswer));
        let saved = store(&dir).load(first).unwrap();
        assert_eq!(saved.messages[1].content, "Madrid");
        assert!(session.select(first));
        assert_eq!(session.mark(first), None);
        assert_eq!(session.answering(), "qwen3-4b");
    }

    #[test]
    fn queued_questions_go_in_order_of_arrival_and_once_each() {
        let (dir, mut session) = session();
        let (mut g, _) = session.send("zero", 10).unwrap();
        let first = session.open().id;
        assert!(session.queue_send("one", 11));
        session.new_chat(1765000009000);
        assert!(session.queue_send("two", 12));
        let second = session.open().id;
        assert_eq!(session.mark(second), Some(Mark::Waiting));
        assert!(session.select(first));
        assert!(session.queue_send("three", 13));
        assert!(session.finish_waiting(14).is_none(), "one answer at a time");
        let mut asked = Vec::new();
        for now in 20..23 {
            answer(&mut session, g, "ok");
            let (next, request) = session.finish_waiting(now).unwrap();
            asked.push(request.messages.last().unwrap().content.clone());
            g = next;
        }
        answer(&mut session, g, "ok");
        assert!(session.finish_waiting(30).is_none());
        assert_eq!(asked, ["one", "two", "three"]);
        let second = store(&dir).load(second).unwrap();
        assert_eq!(second.messages.len(), 2);
        assert_eq!(second.title, "two");
        assert!(store(&dir).index().1.is_empty());
    }

    #[test]
    fn a_queued_question_keeps_its_model_and_files() {
        let (_dir, mut session) = session();
        session.set_system("A".into());
        let (g, _) = session.send("q", 10).unwrap();
        session.set_model(Some("qwen3-4b".into()));
        session.attach(file("a.txt"));
        assert!(session.queue_send("next", 11));
        assert!(session.attached().is_empty());
        session.set_model(None);
        answer(&mut session, g, "ok");
        assert!(session.next_changes_model());
        let (_, request) = session.finish_waiting(12).unwrap();
        assert_eq!(request.model, "qwen3-4b");
        assert_eq!(request.messages[2].attachments, [file("a.txt")]);
    }

    #[test]
    fn stopping_pauses_the_queue_and_sends_nothing() {
        let (_dir, mut session) = session();
        let (_, _) = session.send("q", 10).unwrap();
        assert!(session.queue_send("one", 11));
        session.stop(12);
        assert!(session.paused());
        assert!(session.finish_waiting(13).is_none());
        assert_eq!(session.queued().count(), 1);
        session.resume();
        assert!(session.finish_waiting(14).is_some());
    }

    #[test]
    fn a_failure_pauses_its_queue_and_another_chat_goes_on() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        let first = session.open().id;
        assert!(session.queue_send("one", 11));
        session.new_chat(1765000009000);
        assert!(session.queue_send("two", 12));
        session.on_event(g, Event::Failed("boom".into()), 13);
        let (_, request) = session.finish_waiting(14).unwrap();
        assert_eq!(request.messages[0].content, "two");
        assert!(session.select(first));
        assert!(session.paused());
        assert_eq!(session.messages()[0].failed, "boom");
    }

    #[test]
    fn a_download_nobody_accepted_holds_only_the_chat_that_was_left() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = ChatSession::new(ChatStore::beside(&dir.path().join("identity.key")), 1);
        session.set_model(Some("missing".into()));
        assert!(session.queue_send("needs a download", 1));
        // Another model is not what is asked about.
        session.hold_for("other");
        assert!(!session.paused());
        session.hold_for("missing");
        assert!(session.paused());
        session.new_chat(2);
        assert!(session.queue_send("goes on", 2));
        let (_, request) = session.finish_waiting(3).expect("asked");
        assert_eq!(request.conversation, 2);
    }

    #[test]
    fn deleting_the_chat_being_answered_stops_it_and_drops_its_queue() {
        let (dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        let first = session.open().id;
        assert!(session.queue_send("one", 11));
        session.new_chat(1765000009000);
        session.delete(first, 1765000009001).unwrap();
        assert!(!session.in_flight());
        assert!(!session.on_event(g, Event::Done, 12));
        assert!(session.finish_waiting(13).is_none());
        assert!(store(&dir).list().is_empty());
    }

    #[test]
    fn a_restart_leaves_the_saved_queue_paused() {
        let (dir, mut session) = session();
        let (_, _) = session.send("q", 10).unwrap();
        let first = session.open().id;
        assert!(session.queue_send("one", 11));
        let mut again = ChatSession::new(store(&dir), 1765000009000);
        assert!(again.finish_waiting(12).is_none(), "nothing by itself");
        assert!(again.select(first));
        assert!(again.paused());
        again.resume();
        // The one being answered goes first, and only once.
        let (g, request) = again.finish_waiting(13).unwrap();
        assert_eq!(request.messages.last().unwrap().content, "q");
        assert_eq!(request.messages.len(), 1);
        again.on_event(g, Event::Text("a".into()), 14);
        again.on_event(g, Event::Done, 14);
        let (_, request) = again.finish_waiting(15).unwrap();
        assert_eq!(request.messages.last().unwrap().content, "one");
        assert_eq!(request.messages.len(), 3);
    }

    #[test]
    fn a_search_returns_to_its_own_chat() {
        let (dir, mut session) = armed();
        let (g, _) = session.send("q", 10).unwrap();
        let first = session.open().id;
        session.on_event(g, Event::Text(CALL.into()), 11);
        session.on_event(g, Event::Done, 11);
        session.due_search().unwrap();
        session.new_chat(1765000009000);
        let (_, request) = session.on_search(g, Ok(sources()), 12).unwrap();
        assert_eq!(request.conversation, first);
        assert!(session.messages().is_empty());
        let saved = store(&dir).load(first).unwrap();
        assert_eq!(saved.messages[1].role, "search");
    }

    #[test]
    fn a_queued_question_can_be_edited_and_removed() {
        let (dir, mut session) = session();
        let (_, _) = session.send("q", 10).unwrap();
        assert!(session.queue_send("one", 11));
        assert!(session.queue_send("two", 12));
        let ids: Vec<u64> = session.queued().map(|q| q.asked).collect();
        session.edit_queued(ids[0], "  uno ");
        session.remove_queued(ids[1]);
        let saved = store(&dir).load(session.open().id).unwrap();
        let texts: Vec<&str> = saved.queue.iter().map(|q| q.content.as_str()).collect();
        assert_eq!(texts, ["uno"]);
    }

    #[test]
    fn a_question_being_edited_holds_only_the_queue_of_its_chat() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        let first = session.open().id;
        assert!(session.queue_send("one", 11));
        session.new_chat(1765000009000);
        assert!(session.queue_send("two", 12));
        assert!(session.select(first));
        let asked = session.queued().next().unwrap().asked;
        session.set_editing(Some(asked));
        answer(&mut session, g, "ok");
        let (g, request) = session.finish_waiting(13).unwrap();
        assert_eq!(request.messages[0].content, "two");
        answer(&mut session, g, "ok");
        assert!(session.finish_waiting(14).is_none(), "held");
        session.edit_queued(asked, "uno");
        let (_, request) = session.finish_waiting(15).unwrap();
        assert_eq!(request.messages.last().unwrap().content, "uno");
    }

    #[test]
    fn leaving_or_removing_the_edited_question_ends_the_hold() {
        let (_dir, mut session) = session();
        assert!(session.queue_send("one", 1));
        assert!(session.queue_send("two", 2));
        let first = session.open().id;
        let asked = session.queued().next().unwrap().asked;
        session.set_editing(Some(asked));
        assert!(session.next_queued().is_none());
        session.remove_queued(asked);
        assert!(session.next_queued().is_some());
        let asked = session.queued().next().unwrap().asked;
        session.set_editing(Some(asked));
        session.new_chat(1765000009000);
        assert_eq!(session.next_queued(), Some((first, None)));
    }

    #[test]
    fn asking_again_keeps_the_old_answer_until_there_is_a_new_one() {
        let (dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        answer(&mut session, g, "A");
        let id = session.open().id;
        let saved = || store(&dir).load(id).unwrap().messages;
        // Stopped before the first token.
        session.retry(11).unwrap();
        assert_eq!(saved()[1].content, "A", "a crash loses nothing");
        assert!(session.queue_send("next", 12));
        assert_eq!(saved()[1].content, "A", "nor does writing the queue");
        session.stop(13);
        assert_eq!(session.messages()[1].content, "A");
        assert_eq!(saved()[1].content, "A");
        // Failed with nothing written.
        let (g, _) = session.retry(14).unwrap();
        session.on_event(g, Event::Failed("boom".into()), 15);
        assert_eq!(session.messages()[0].failed, "boom");
        assert_eq!(saved()[1].content, "A");
    }

    #[test]
    fn a_queued_question_does_not_bring_back_the_system_message_of_another_model() {
        let (_dir, mut session) = session();
        session.set_system("A".into());
        session.set_model(Some("qwen3-4b".into()));
        assert!(session.queue_send("one", 1));
        session.set_system("B".into());
        session.set_model(Some("qwen3-0.6b".into()));
        assert!(session.queue_send("two", 2));
        let (g, request) = session.finish_waiting(3).unwrap();
        assert_eq!(request.system, "A");
        answer(&mut session, g, "ok");
        let (_, request) = session.finish_waiting(4).unwrap();
        assert_eq!(request.system, "B");
    }

    #[test]
    fn a_good_answer_can_be_written_again() {
        let (_dir, mut session) = session();
        let (g, first) = session.send("q", 10).unwrap();
        answer(&mut session, g, "A");
        let (g, again) = session.retry(11).unwrap();
        assert_eq!(again.messages, first.messages);
        answer(&mut session, g, "B");
        assert_eq!(session.messages()[1].content, "B");
        assert_eq!(session.messages().len(), 2);
    }

    #[test]
    fn deleting_the_open_chat_opens_a_new_one() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("a", 10).unwrap();
        answer(&mut session, g, "A");
        let id = session.open().id;
        session.delete(id, 1765000009000).unwrap();
        assert!(session.open().messages.is_empty());
        assert!(session.chats().iter().all(|c| c.id != id));
    }

    #[test]
    fn deleting_a_chat_that_is_answering_does_not_bring_it_back() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("a", 10).unwrap();
        session.on_event(g, Event::Text("par".into()), 11);
        let id = session.open().id;
        session.delete(id, 1765000009000).unwrap();
        assert!(!session.on_event(g, Event::Done, 12));
        assert!(session.chats().is_empty());
    }

    #[test]
    fn photos_of_earlier_messages_are_left_out_when_nobody_can_read_them() {
        let (dir, mut session) = session();
        session.set_sight(Sight {
            auto: true,
            ..seeing()
        });
        session.attach(picture("cat.png", 1));
        let (g, _) = session.send("what?", 1).unwrap();
        answer(&mut session, g, "a cat");
        let (g, request) = session.send("and Ruidera?", 2).unwrap();
        assert!(request.sees);
        let why = "no connected node can read images for qwen3.5-0.8b right now";
        session.on_event(g, Event::Failed(why.into()), 3);
        let (g, request) = session.due_retry(3).unwrap();
        assert!(!request.sees);
        assert!(session.file_notice().is_empty(), "not over the wait");
        answer(&mut session, g, "lakes");
        assert!(!session.file_notice().is_empty());
        let saved = store(&dir).load(session.open().id).unwrap();
        assert_eq!(saved.messages[0].attachments, [picture("cat.png", 1)]);
    }

    #[test]
    fn a_new_photo_waits_for_its_reader_also_after_a_long_load() {
        let (_dir, mut session) = session();
        session.set_sight(Sight {
            auto: true,
            ..seeing()
        });
        session.set_warming(true);
        session.attach(picture("cat.png", 1));
        let (g, _) = session.send("what?", 1).unwrap();
        session.on_event(g, Event::Failed(chat::STILL_LOADING.into()), 2);
        let loaded = 2 + 2 * NOBODY_PATIENCE;
        let (g, _) = session.due_retry(loaded).unwrap();
        let why = "no connected node can read images right now";
        session.on_event(g, Event::Failed(why.into()), loaded);
        assert!(session.busy(), "it did not wait");
        let (g, _) = session.due_retry(loaded + RETRY_EVERY).unwrap();
        session.on_event(g, Event::Failed(why.into()), loaded + NOBODY_PATIENCE);
        assert!(!session.busy());
    }

    #[test]
    fn a_new_photo_nobody_can_read_fails_after_a_few_seconds() {
        let (_dir, mut session) = session();
        session.set_sight(Sight {
            auto: true,
            ..seeing()
        });
        session.set_warming(true);
        session.attach(picture("cat.png", 1));
        let (g, _) = session.send("what?", 1).unwrap();
        let why = "no connected node can read images right now";
        session.on_event(g, Event::Failed(why.into()), 2);
        assert!(session.busy());
        // Asked again, its events come with a new generation.
        let (g, _) = session.due_retry(2 + RETRY_EVERY).unwrap();
        assert!(session.on_event(g, Event::Failed(why.into()), 2 + NOBODY_PATIENCE));
        assert!(!session.busy());
        assert!(!session.open().messages[0].failed.is_empty());
    }

    #[test]
    fn a_model_that_is_still_loading_is_waited_for_and_then_said_in_spanish() {
        crate::i18n::select("es");
        let (_dir, mut session) = session();
        let (g, _) = session.send("hi", 1).unwrap();
        let why = "the model is still loading: ask again in a few seconds";
        session.on_event(g, Event::Failed(why.into()), 2);
        assert!(session.busy());
        let (g, _) = session.due_retry(2 + RETRY_EVERY).unwrap();
        let late = 2 + LOADING_PATIENCE;
        assert!(session.on_event(g, Event::Failed(why.into()), late));
        assert!(!session.busy());
        assert_eq!(
            session.open().messages[0].failed,
            "El modelo se está cargando; vuelve a intentarlo en unos segundos."
        );
    }

    #[test]
    fn closing_the_app_saves_all_that_was_written() {
        let (dir, mut session) = session();
        let (g, _) = session.send("first", 10).unwrap();
        session.on_event(g, Event::Text("half".into()), 11);
        session.on_event(g, Event::Text(" and more".into()), 12);
        session.save_in_flight();
        let id = session.open().id;
        drop(session);
        let mut again = ChatSession::new(store(&dir), 1);
        assert!(again.select(id));
        assert_eq!(again.open().messages[1].content, "half and more");
    }

    #[test]
    fn a_question_in_flight_when_the_app_closes_heads_its_queue_again() {
        let (dir, mut session) = session();
        session.set_model(Some("qwen3-4b".into()));
        session.attach(file("a.txt"));
        session.send("first", 10).unwrap();
        assert!(session.queue_send("second", 11));
        let id = session.open().id;
        drop(session);
        let mut again = ChatSession::new(store(&dir), 1);
        assert!(again.select(id));
        assert!(again.messages().is_empty());
        let queued: Vec<_> = again.queued().map(|q| q.content.as_str()).collect();
        assert_eq!(queued, ["first", "second"]);
        let first = again.queued().next().unwrap();
        assert_eq!(first.model.as_deref(), Some("qwen3-4b"));
        assert_eq!(first.attachments, [file("a.txt")]);
        assert!(again.paused());
    }

    #[test]
    fn a_question_alone_when_the_app_closes_says_why_and_can_be_asked_again() {
        let (dir, mut session) = session();
        session.send("first", 10).unwrap();
        let id = session.open().id;
        drop(session);
        let mut again = ChatSession::new(store(&dir), 1);
        assert!(again.select(id));
        assert!(!again.open().messages[0].failed.is_empty());
        assert_eq!(again.queued().count(), 0);
        assert!(again.retry(20).is_some());
    }

    #[test]
    fn half_an_answer_is_kept_when_the_app_closes_on_a_chat_that_was_not_open() {
        let (dir, mut session) = session();
        let (g, _) = session.send("first", 10).unwrap();
        session.on_event(g, Event::Text("half".into()), 11);
        let id = session.open().id;
        session.new_chat(id + 1);
        drop(session);
        let mut again = ChatSession::new(store(&dir), 1);
        assert!(again.select(id));
        let messages = &again.open().messages;
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].content, "half");
        assert!(messages[1].interrupted && messages[0].asking.is_none());
    }

    #[test]
    fn a_stopped_question_is_not_asked_again_at_the_start() {
        let (dir, mut session) = session();
        session.send("first", 10).unwrap();
        assert!(session.queue_send("second", 11));
        session.stop(12);
        let id = session.open().id;
        drop(session);
        let mut again = ChatSession::new(store(&dir), 1);
        assert!(again.select(id));
        assert!(again.open().messages[0].stopped);
        assert_eq!(again.queued().count(), 1);
    }

    #[test]
    fn deleting_another_chat_leaves_the_open_one_as_it_was() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("a", 10).unwrap();
        answer(&mut session, g, "A");
        let other = session.open().id;
        session.new_chat(other + 1);
        session.send("b", 11).unwrap();
        session.attach(file("a.txt"));
        let open = session.open().id;
        session.delete(other, other + 2).unwrap();
        assert_eq!(session.open().id, open);
        assert!(session.busy());
        assert_eq!(session.attached().len(), 1);
        assert!(session.chats().iter().all(|c| c.id != other));
    }

    #[test]
    fn the_fixed_model_goes_in_the_request_and_is_saved() {
        let (dir, mut session) = session();
        session.set_model(Some("qwen3-4b".into()));
        let (_, request) = session.send("hi", 10).unwrap();
        assert_eq!(request.model, "qwen3-4b");
        let saved = store(&dir).load(session.open().id).unwrap();
        assert_eq!(saved.model.as_deref(), Some("qwen3-4b"));
    }

    #[test]
    fn an_answer_that_starts_over_says_so_even_after_its_first_text() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("hi", 10).unwrap();
        session.on_event(g, Event::Text("a".into()), 11);
        let note = format!("{} (2 of 3)", iamule_control::STARTING_OVER);
        session.on_event(g, Event::Notice(note), 12);
        assert_eq!(
            session.notice(),
            "Un ordenador ha fallado o ha perdido lo que había leído: se vuelve a empezar (intento 2 de 3)"
        );
        session.on_event(g, Event::Text("b".into()), 13);
        assert_eq!(session.notice(), "");
    }

    #[test]
    fn an_answer_lost_with_the_connection_says_so_and_can_be_retried() {
        let lost = "Se ha cortado la conexión mientras se escribía la respuesta";
        // The node may say it before the answer fails, or after.
        for told_first in [true, false] {
            let (_dir, mut session) = session();
            let (g, _) = session.send("hi", 10).unwrap();
            session.on_event(g, Event::Text("par".into()), 11);
            if told_first {
                session.set_offline(true, 12);
            }
            session.on_event(g, Event::Failed("the answer was cut off".into()), 13);
            assert_eq!(session.set_offline(true, 20), !told_first);
            assert_eq!(session.open().messages[0].failed, lost);
            assert!(session.retry(21).is_some());
        }
        // One that failed long ago, or had written nothing, is left as it was.
        let (_dir, mut session) = session();
        let (g, _) = session.send("hi", 10).unwrap();
        session.on_event(g, Event::Text("par".into()), 11);
        session.on_event(g, Event::Failed("the answer was cut off".into()), 13);
        assert!(!session.set_offline(true, 200));
        assert_ne!(session.open().messages[0].failed, lost);
    }

    #[test]
    fn the_connection_still_explains_a_cut_the_node_is_slow_to_tell() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("hi", 10).unwrap();
        session.on_event(g, Event::Text("par".into()), 11);
        session.on_event(g, Event::Failed("the answer was cut off".into()), 13);
        // The window asks every second while the node has not noticed yet.
        for now in 14..30 {
            assert!(!session.set_offline(false, now));
        }
        assert!(session.set_offline(true, 30));
        assert_eq!(
            session.open().messages[0].failed,
            "Se ha cortado la conexión mientras se escribía la respuesta"
        );
    }

    #[test]
    fn a_lost_answer_of_one_chat_does_not_relabel_another() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("hi", 1).unwrap();
        session.on_event(g, Event::Failed("first reason".into()), 2);
        let first = session.open().id;
        session.new_chat(5000);
        let (g, _) = session.send("hi", 10).unwrap();
        session.on_event(g, Event::Text("par".into()), 11);
        session.on_event(g, Event::Failed("the answer was cut off".into()), 13);
        assert!(session.select(first));
        assert!(!session.set_offline(true, 15));
        assert_eq!(session.open().messages[0].failed, "first reason");
    }

    #[test]
    fn a_failure_that_is_not_a_cut_keeps_its_reason_offline() {
        for offline_first in [true, false] {
            let (_dir, mut session) = session();
            let (g, _) = session.send("hi", 10).unwrap();
            session.on_event(g, Event::Text("par".into()), 11);
            session.set_offline(offline_first, 12);
            let why = "peer, which was writing the answer, stopped: internal error 12";
            session.on_event(g, Event::Failed(why.into()), 13);
            session.set_offline(true, 20);
            let failed = &session.open().messages[0].failed;
            assert!(!failed.contains("conexión"), "{failed}");
        }
    }

    #[test]
    fn a_start_over_note_without_two_numbers_shows_no_text_of_the_coordinator() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("hi", 10).unwrap();
        session.on_event(g, Event::Text("a".into()), 11);
        let note = format!("{} (call 900 now of 3)", iamule_control::STARTING_OVER);
        session.on_event(g, Event::Notice(note), 12);
        assert_eq!(
            session.notice(),
            "Un ordenador ha fallado o ha perdido lo que había leído: se vuelve a empezar"
        );
    }

    #[test]
    fn a_wait_notice_shows_until_the_text_starts() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("hi", 10).unwrap();
        session.on_event(g, Event::Notice("writing on this machine".into()), 11);
        assert_eq!(session.notice(), "Escribiendo en esta máquina…");
        session.on_event(g, Event::Text("a".into()), 11);
        assert_eq!(session.notice(), "");
    }

    #[test]
    fn session_pending_message_is_sent_when_model_becomes_ready() {
        let (_dir, mut session) = session();
        assert!(session.queue_send("  hola  ", 1));
        assert!(session.is_waiting());
        assert_eq!(session.pending(), "hola");
        let (_, request) = session.finish_waiting(1).expect("queued message");
        assert!(!session.is_waiting());
        assert!(request.messages.iter().any(|m| m.content == "hola"));
        assert!(session.busy());
        assert_eq!(session.take_discarded(), None);
    }

    #[test]
    fn session_shows_progress_while_waiting_and_clears_it_when_ready() {
        let (_dir, mut session) = session();
        assert!(!session.queue_send("   ", 1));
        // Progress shows with no message queued too.
        session.set_waiting_notice("Descargando 40 %");
        assert!(session.is_waiting());
        assert!(session.action().contains("40 %"), "{}", session.action());
        assert_eq!(session.notice(), "", "the wait is not a notice");
        assert!(session.finish_waiting(1).is_none());
        assert_eq!(session.action(), "");
    }

    #[test]
    fn cancelling_the_wait_gives_the_question_and_its_files_back() {
        let (dir, mut session) = session();
        session.set_model(Some("qwen3-4b".into()));
        session.attach(file("a.txt"));
        assert!(session.queue_send("hola", 1));
        session.cancel_waiting();
        assert_eq!(session.open().model.as_deref(), Some("qwen3-4b"));
        assert!(!session.is_waiting());
        assert_eq!(session.take_discarded().as_deref(), Some("hola"));
        assert_eq!(session.take_discarded(), None);
        assert_eq!(session.attached(), [file("a.txt")]);
        assert!(store(&dir).list().is_empty(), "a new chat again");
    }

    #[test]
    fn cancelling_a_model_takes_back_only_its_questions() {
        let (_dir, mut session) = session();
        assert!(session.queue_send("auto", 1));
        session.set_model(Some("qwen3-4b".into()));
        assert!(session.queue_send("fixed", 2));
        session.cancel_model("qwen3-4b");
        assert_eq!(session.take_discarded().as_deref(), Some("fixed"));
        assert_eq!(session.pending(), "auto");
    }

    #[test]
    fn the_wait_notice_reports_whether_its_text_changed() {
        let (_dir, mut session) = session();
        assert!(session.set_waiting_notice("40 %"));
        // Only what is said to be a load or a download gets the bar.
        assert!(session.wait().is_some_and(|wait| !wait.bar));
        assert!(session.set_waiting_loads(true));
        assert!(!session.set_waiting_loads(true));
        assert!(session.wait().is_some_and(|wait| wait.bar));
        assert!(!session.set_waiting_notice("40 %"));
        assert!(session.set_waiting_notice("41 %"));
    }

    fn file(name: &str) -> Attachment {
        Attachment {
            name: name.into(),
            text: "x".into(),
            ..Attachment::default()
        }
    }

    fn picture(name: &str, pictures: usize) -> Attachment {
        Attachment {
            name: name.into(),
            images: vec!["AAAA".into(); pictures],
            sight_only: true,
            ..Attachment::default()
        }
    }

    fn seeing() -> Sight {
        Sight {
            auto: false,
            models: vec!["qwen3.5-9b".into()],
            names: vec!["Qwen3.5 9B".into()],
            listed: true,
        }
    }

    #[test]
    fn a_picture_is_not_sent_to_a_model_that_cannot_see() {
        let (_dir, mut session) = session();
        session.set_sight(seeing());
        session.attach(picture("cat.png", 1));
        assert!(!session.queue_send("what?", 1));
        assert!(
            session.file_notice().contains("Qwen3.5 9B"),
            "{}",
            session.file_notice()
        );
        assert_eq!(session.take_discarded().as_deref(), Some("what?"));
        assert_eq!(session.attached().len(), 1);
        session.set_model(Some("qwen3.5-9b".into()));
        assert!(session.queue_send("what?", 2));
        let (_, request) = session.finish_waiting(3).unwrap();
        assert!(request.sees);
        assert_eq!(request.messages[0].attachments, [picture("cat.png", 1)]);
    }

    #[test]
    fn a_queued_picture_keeps_waiting_if_its_model_stops_seeing() {
        let (_dir, mut session) = session();
        session.set_sight(Sight {
            auto: true,
            ..seeing()
        });
        session.attach(picture("cat.png", 1));
        assert!(session.queue_send("what?", 1));
        session.set_sight(seeing());
        assert!(session.finish_waiting(2).is_none());
        assert!(session.paused() && session.queued().count() == 1);
    }

    fn video(name: &str) -> Attachment {
        Attachment {
            name: name.into(),
            text: "words".into(),
            images: vec!["AAAA".into()],
            spoken: true,
            ..Attachment::default()
        }
    }

    #[test]
    fn what_is_said_of_a_file_stays_while_an_answer_is_written() {
        let (_dir, mut session) = session();
        let (generation, _) = session.send("hi", 1).unwrap();
        session.add_files(vec![Err("a.wav failed".into())]);
        session.on_event(generation, Event::Text("hello".into()), 2);
        assert_eq!(session.file_notice(), "a.wav failed");
        session.stop(3);
        assert_eq!(session.file_notice(), "a.wav failed");
        session.send("again", 4).unwrap();
        assert_eq!(session.file_notice(), "");
    }

    #[test]
    fn files_being_read_belong_to_the_chat_that_asked_for_them() {
        let (_dir, mut session) = session();
        session.send("hi", 1).unwrap();
        session.stop(2);
        let asked = session.open().id;
        session.set_reading(true);
        session.new_chat(asked + 1);
        assert!(!session.reading() && session.reading_anywhere());
        assert!(
            session.send("other", 3).is_some(),
            "another chat still sends"
        );
        session.stop(4);
        session.add_files(vec![Ok(file("a.txt")), Err("b failed".into())]);
        assert!(session.attached().is_empty() && session.file_notice().is_empty());
        assert!(session.select(asked));
        assert_eq!(session.attached().len(), 1);
        assert_eq!(session.file_notice(), "b failed");

        session.set_reading(true);
        session.delete(asked, asked + 2).unwrap();
        assert_eq!(session.reading_chat(), None);
        assert!(!session.add_files(vec![Ok(file("c.txt"))]));
        assert!(session.attached().is_empty());
    }

    #[test]
    fn a_video_for_a_model_that_cannot_see_says_that_only_its_sound_goes() {
        let (_dir, mut session) = session();
        session.set_sight(Sight {
            auto: true,
            ..seeing()
        });
        session.attach(video("a.mp4"));
        assert!(session.queue_send("what?", 1));
        session.set_sight(seeing());
        assert!(session.finish_waiting(2).is_some());
        assert!(
            session.file_notice().contains("a.mp4"),
            "{}",
            session.file_notice()
        );
    }

    #[test]
    fn with_no_list_of_models_yet_it_says_that_it_is_loading() {
        let (_dir, mut session) = session();
        session.attach(picture("cat.png", 1));
        assert!(!session.queue_send("what?", 1));
        assert_eq!(
            session.file_notice(),
            tr(
                "The question was not sent: the list of models is still loading. Wait a moment and try again."
            )
        );
    }

    #[test]
    fn deleting_a_chat_only_takes_its_row_out_of_the_list() {
        let (dir, mut session) = session();
        session.send("hi", 1).unwrap();
        session.stop(2);
        let id = session.open().id;
        // Written behind the session's back: it shows only if every chat is read again.
        let behind = Chat {
            id: id + 1,
            ..Chat::default()
        };
        store(&dir).save(&behind).unwrap();
        session.delete(id, id + 2).unwrap();
        assert!(session.chats().is_empty());
    }

    #[test]
    fn the_queues_of_other_chats_say_that_images_are_being_prepared() {
        let (_dir, mut session) = session();
        let (generation, _) = session.send("hi", 1).unwrap();
        let why = format!("12D3KooW: {}", chat::PREPARING_IMAGES);
        session.on_event(generation, Event::Failed(why.as_str().into()), 2);
        assert!(!session.images_elsewhere());
        session.new_chat(session.open().id + 1);
        assert!(session.images_elsewhere());
        session.on_event(generation, Event::Text("a cat".into()), 3);
        assert!(!session.images_elsewhere());
    }

    #[test]
    fn a_question_cannot_carry_more_pictures_than_a_request() {
        let (_dir, mut session) = session();
        let added = session.add_files(vec![Ok(picture("a.mp4", 6)), Ok(picture("b.mp4", 6))]);
        assert!(added && session.attached().len() == 1);
        assert!(
            session.file_notice().contains("b.mp4"),
            "{}",
            session.file_notice()
        );
    }

    #[test]
    fn a_node_getting_ready_to_read_images_is_waited_for() {
        let (_dir, mut session) = session();
        let (generation, _) = session.send("hola", 100).unwrap();
        let why = "still preparing to read images for qwen3.5-9b: try again in a while";
        session.on_event(generation, Event::Failed(why.into()), 100);
        assert!(session.busy());
        assert!(session.due_retry(109).is_none());
        let (generation, _) = session.due_retry(110).unwrap();
        session.on_event(
            generation,
            Event::Failed(why.into()),
            100 + PREPARING_PATIENCE,
        );
        assert!(!session.busy() && !session.messages()[0].failed.is_empty());
    }

    #[test]
    fn nobody_seeing_while_one_gets_ready_keeps_the_photos() {
        let old = "no connected node can read images for qwen3.5-9b right now (a: still \
                   preparing to read images for qwen3.5-9b: try again in a while)";
        for (why, code) in [
            (old, None),
            ("reworded", Some(iamule_control::IMAGES_PREPARING_CODE)),
        ] {
            let (_dir, mut session) = session();
            session.set_sight(Sight {
                auto: true,
                ..seeing()
            });
            session.attach(picture("cat.png", 1));
            let (g, _) = session.send("what?", 1).unwrap();
            answer(&mut session, g, "a cat");
            let (g, _) = session.send("and now?", 100).unwrap();
            let failure = chat::Failure {
                message: why.into(),
                code: code.map(str::to_string),
                closed: None,
            };
            session.on_event(g, Event::Failed(failure), 100);
            assert!(session.due_retry(109).is_none());
            let (_, request) = session.due_retry(110).unwrap();
            assert!(request.sees);
        }
    }

    /// What is saved of the answer in flight.
    fn saved_so_far(dir: &tempfile::TempDir, session: &ChatSession) -> String {
        let chat = store(dir).load(session.open().id).unwrap();
        let asking = chat.messages.iter().find_map(|m| m.asking.as_ref());
        asking.map_or_else(String::new, |asking| asking.answer.clone())
    }

    #[test]
    fn a_chat_with_heavy_attachments_is_saved_less_often() {
        let (dir, mut session) = session();
        session.attach(Attachment {
            text: "x".repeat(HEAVY_BYTES + 1).into(),
            ..file("big.txt")
        });
        let (g, _) = session.send("read it", 1).unwrap();
        session.on_event(g, Event::Text("a".into()), 100);
        session.on_event(g, Event::Text("b".into()), 100 + SAVE_EVERY);
        assert_eq!(saved_so_far(&dir, &session), "a");
        session.on_event(g, Event::Text("c".into()), 100 + HEAVY_SAVE_EVERY);
        assert_eq!(saved_so_far(&dir, &session), "abc");
    }

    #[test]
    fn a_question_asked_again_is_not_saved_while_it_is_answered() {
        let (dir, mut session) = session();
        let (g, _) = session.send("q", 1).unwrap();
        answer(&mut session, g, "first");
        let (g, _) = session.retry(2).unwrap();
        let before = store(&dir).load(session.open().id).unwrap();
        std::fs::remove_dir_all(dir.path().join(crate::chats::CHATS_DIR)).unwrap();
        session.on_event(g, Event::Text("second".into()), 100);
        assert!(store(&dir).load(before.id).is_none());
    }

    #[test]
    fn sending_takes_the_pending_attachments() {
        let (dir, mut session) = session();
        session.attach(file("a.txt"));
        session.attach(file("b.txt"));
        session.detach(0);
        session.detach(7);
        assert_eq!(session.attached(), [file("b.txt")]);
        let (g, request) = session.send("read it", 10).unwrap();
        assert!(session.attached().is_empty());
        assert_eq!(request.messages[0].attachments, [file("b.txt")]);
        assert_eq!(session.open().title, "read it");
        answer(&mut session, g, "done");
        let saved = store(&dir).load(session.open().id).unwrap();
        assert_eq!(saved.messages[0].attachments, [file("b.txt")]);
    }

    #[test]
    fn a_question_that_does_not_fit_keeps_its_attachment() {
        for (why, code) in [
            (
                "This model's maximum context length is 40960 tokens.",
                Some("context_length_exceeded"),
            ),
            (NO_ROOM, None),
        ] {
            let (_dir, mut session) = session();
            session.attach(file("a.txt"));
            let (mut g, _) = session.send("q", 10).unwrap();
            let failure = chat::Failure {
                message: why.into(),
                code: code.map(str::to_string),
                closed: None,
            };
            while session.busy() {
                session.on_event(g, Event::Failed(failure.clone()), 11);
                if let Some((next, _)) = session.due_retry(12) {
                    g = next;
                }
            }
            let question = &session.messages()[0];
            assert!(question.failed.contains("adjunto"), "{}", question.failed);
            assert_eq!(question.attachments, [file("a.txt")]);
            let (_, again) = session.retry(13).unwrap();
            assert_eq!(again.messages[0].attachments, [file("a.txt")]);
        }
    }

    fn fail_with(session: &mut ChatSession, mut g: u64, why: &str, code: Option<&str>) {
        let failure = chat::Failure {
            message: why.into(),
            code: code.map(str::to_string),
            closed: None,
        };
        while session.busy() {
            session.on_event(g, Event::Failed(failure.clone()), 11);
            if let Some((next, _)) = session.due_retry(12) {
                g = next;
            }
        }
    }

    #[test]
    fn an_older_failed_question_can_still_drop_its_file() {
        let (_dir, mut session) = session();
        session.attach(file("a.txt"));
        let (g, _) = session.send("q", 10).unwrap();
        fail_with(&mut session, g, "boom", None);
        let (g, _) = session.send("another", 20).unwrap();
        answer(&mut session, g, "done");
        session.detach_from_failed(1, 0);
        session.detach_from_failed(9, 0);
        session.detach_from_failed(0, 0);
        assert!(session.messages()[0].attachments.is_empty());
    }

    #[test]
    fn a_later_question_that_does_not_fit_is_blamed_on_the_earlier_file() {
        let (_dir, mut session) = session();
        session.attach(file("a.txt"));
        let (g, _) = session.send("q", 10).unwrap();
        answer(&mut session, g, "done");
        let (g, _) = session.send("another", 20).unwrap();
        fail_with(&mut session, g, "too many", Some("context_length_exceeded"));
        let failed = &session.messages()[2].failed;
        assert!(failed.contains("adjunto"), "{failed}");
    }

    #[test]
    fn a_pc_out_of_memory_is_not_blamed_on_the_file() {
        let (_dir, mut session) = session();
        session.attach(file("a.txt"));
        let (g, _) = session.send("q", 10).unwrap();
        fail_with(&mut session, g, "this PC has 1 GiB free", None);
        let failed = &session.messages()[0].failed;
        assert!(
            !failed.is_empty() && !failed.contains("adjunto"),
            "{failed}"
        );
    }

    #[test]
    fn an_attachment_can_be_dropped_from_a_failed_question() {
        let (dir, mut session) = session();
        session.attach(file("a.txt"));
        session.attach(file("b.txt"));
        let (g, _) = session.send("q", 10).unwrap();
        session.detach_from_failed(0, 0);
        assert_eq!(
            session.messages()[0].attachments.len(),
            2,
            "not while asking"
        );
        session.on_event(g, Event::Failed("the answer was cut off".into()), 11);
        session.detach_from_failed(0, 0);
        session.detach_from_failed(0, 9);
        let saved = store(&dir).load(session.open().id).unwrap();
        assert_eq!(saved.messages[0].attachments, [file("b.txt")]);
    }

    #[test]
    fn picked_files_are_attached_and_the_refused_ones_are_said() {
        let (_dir, mut session) = session();
        session.set_reading(true);
        assert!(session.reading());
        let refused = "b.docx was refused".to_string();
        assert!(session.add_files(vec![Ok(file("a.txt")), Err(refused)]));
        assert!(!session.reading());
        assert_eq!(session.attached().len(), 1);
        assert!(
            session.file_notice().contains("b.docx"),
            "{}",
            session.file_notice()
        );
        assert!(!session.add_files(vec![Err("no".into())]));
    }

    #[test]
    fn nothing_is_asked_while_files_are_read() {
        let (_dir, mut session) = session();
        session.set_reading(true);
        assert_eq!(session.send("q", 10), None);
        session.add_files(vec![Ok(file("a.txt"))]);
        let (_, request) = session.send("q", 10).unwrap();
        assert_eq!(request.messages[0].attachments, [file("a.txt")]);
    }

    /// Another PC finishing its answers takes up to two minutes, and then loads.
    #[test]
    fn a_node_changing_models_is_waited_for_longer_than_a_load() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("hi", 10).unwrap();
        let busy = format!(
            "every node that can answer with x is busy: {}",
            iamule_control::CHANGING_MODELS
        );
        session.on_event(g, Event::Failed(busy.as_str().into()), 11);
        let (g, _) = session.due_retry(11 + RETRY_EVERY).unwrap();
        session.on_event(g, Event::Failed(busy.as_str().into()), 11 + 120);
        let (g, _) = session.due_retry(11 + 120 + RETRY_EVERY).unwrap();
        // It has changed and is loading: the load has its own patience.
        session.set_warming(true);
        session.on_event(g, Event::Failed("the API did not answer".into()), 11 + 250);
        assert!(session.busy(), "still preparing");
    }

    #[test]
    fn a_wait_for_a_node_changing_models_reads_as_preparing() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("hi", 10).unwrap();
        let note = format!("{}: asking again in 8 s", iamule_control::CHANGING_MODELS);
        session.on_event(g, Event::Notice(note), 11);
        assert_eq!(session.notice(), tr("Preparing the model…"));
    }
}
