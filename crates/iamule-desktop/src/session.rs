//! The chat the window shows, and the answer being written into it.
//!
//! No window code here: the window asks this for what to draw and tells it what the
//! person did and what the API said. Every answer has a generation; the events of an
//! older one (a chat that was stopped or left) are ignored.

use crate::chat::{self, Event, Request, visible};
use crate::chats::{Chat, ChatStore, Message, Search, Source, Summary, title_of};
use crate::i18n::tr;
use crate::search;

/// What the person sees while the node loads the model and the question is asked again.
pub fn loading() -> String {
    tr("The model is loading… it tries again by itself")
}
/// Seconds between one ask and the next while the model loads.
pub const RETRY_EVERY: u64 = 3;
/// Seconds the chat waits for the model to load before the refusal is final.
pub const LOADING_PATIENCE: u64 = 180;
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
    if code == Some(iamule_control::NOT_DOWNLOADED_CODE) {
        return tr(
            "This PC is missing a part of the model that it needs to ask. Choose the model in the selector to download it.",
        );
    }
    if text.starts_with("no node runs layers") {
        return tr("The network does not have all the layers of the model right now");
    }
    match text {
        "writing on this machine" => tr("Writing on this machine…"),
        "this machine answers itself" => tr("This machine answers by itself…"),
        "the nodes are serving the layers" => tr("The nodes are serving the layers…"),
        chat::NO_ANSWER => tr("The IAMule API did not answer"),
        chat::CUT_OFF => tr("The answer was cut off"),
        other => other.to_string(),
    }
}

pub struct ChatSession {
    store: ChatStore,
    /// The chats list, read from disk when a chat is written or deleted, not on every draw.
    summaries: Vec<Summary>,
    open: Chat,
    generation: u64,
    busy: bool,
    /// What the model wrote so far, with its `<think>` block.
    raw: String,
    /// The model that answered last, or is answering.
    answering: String,
    notice: String,
    /// The system message for the chats that start now (see `set_system`).
    system: String,
    /// Whether the node may still be starting: a refusal for lack of room is then
    /// waited out instead of failing.
    warming: bool,
    /// While the model loads: when to ask again, and since when the question waits.
    retry_at: Option<u64>,
    waiting_since: Option<u64>,
    /// Whether the person lets the chat search the web now (the switch of Settings).
    search: bool,
    /// Searches made for the question being answered.
    searches: u32,
    /// The query the model asked for, until its search is done.
    query: Option<String>,
    /// The search of `query` has not been handed out yet (see `due_search`).
    search_due: bool,
    /// A message waiting for the selected model to become ready.
    pending_send: Option<String>,
    /// A queued message that was dropped (another model or chat, stop): the window puts it
    /// back in the text field, see `take_discarded`.
    discarded: Option<String>,
    /// What the wait for the selected model is doing, `Some` while waiting (see
    /// `set_waiting_notice`). Apart from `notice`, which keeps the failures.
    preparing: Option<String>,
}

impl ChatSession {
    /// Opens on a new, empty chat (nothing is written until the first message).
    pub fn new(store: ChatStore, now_ms: u64) -> Self {
        Self {
            summaries: store.list(),
            store,
            open: Chat {
                id: now_ms,
                ..Chat::default()
            },
            generation: 0,
            busy: false,
            raw: String::new(),
            answering: String::new(),
            notice: String::new(),
            system: String::new(),
            warming: false,
            retry_at: None,
            waiting_since: None,
            search: false,
            searches: 0,
            query: None,
            search_due: false,
            pending_send: None,
            discarded: None,
            preparing: None,
        }
    }

    pub fn chats(&self) -> &[Summary] {
        &self.summaries
    }

    pub fn open(&self) -> &Chat {
        &self.open
    }

    pub fn busy(&self) -> bool {
        self.busy
    }

    /// The model that answered last, or is answering; empty before the first answer.
    pub fn answering(&self) -> &str {
        &self.answering
    }

    /// What to tell the person: "Pensando…", or the last failure. Empty for none.
    pub fn notice(&self) -> &str {
        &self.notice
    }

    /// The message queued for when the model is ready; empty for none.
    pub fn pending(&self) -> &str {
        self.pending_send.as_deref().unwrap_or("")
    }

    /// The queued message that was dropped since the last call, to give back to the person.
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

    /// Tells whether the person lets the chat search the web now. A chat that started
    /// without the tool in its system message never searches, whatever this says.
    pub fn set_search(&mut self, on: bool) {
        self.search = on;
    }

    /// Whether this chat offered the search tool to the model when it started.
    fn armed(&self) -> bool {
        self.open.system.contains(search::TOOL_MARK)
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
        if self.busy && !text.is_empty() && !call_being_written {
            messages.push(self.answer(text));
        }
        messages
    }

    fn answer(&self, text: &str) -> Message {
        Message {
            role: "assistant".into(),
            content: text.to_string(),
            model: self.answering.clone(),
            ..Message::default()
        }
    }

    /// A new empty chat; stops an answer in flight. Reuses the open one if it is still empty.
    pub fn new_chat(&mut self, now_ms: u64) {
        self.halt(now_ms / 1000);
        if self.open.messages.is_empty() {
            self.notice.clear();
        } else {
            self.reset(now_ms);
        }
    }

    /// Opens a saved chat. The answer in flight is stopped first, so a chat that is
    /// gone still frees the input. `false` if it is gone.
    pub fn select(&mut self, id: u64, now: u64) -> bool {
        self.halt(now);
        let Some(chat) = self.store.load(id) else {
            return false;
        };
        self.answering = (chat.messages.iter().rev())
            .find(|m| m.role == "assistant")
            .map(|m| m.model.clone())
            .unwrap_or_default();
        self.open = chat;
        self.notice.clear();
        true
    }

    /// Deletes a chat; if it is the open one, a new chat opens (nothing of its answer in
    /// flight is saved back).
    pub fn delete(&mut self, id: u64, now_ms: u64) -> Result<(), String> {
        if id == self.open.id {
            self.reset(now_ms);
        }
        let deleted = self.store.delete(id);
        self.summaries = self.store.list();
        deleted
    }

    /// `None` is Auto. Saved with the chat.
    pub fn set_model(&mut self, model: Option<String>) {
        self.drop_waiting();
        self.open.model = model;
        // The system message names the model, and the cache is lost with the model anyway.
        self.open.system = self.system.clone();
        if !self.open.messages.is_empty() {
            self.save();
        }
    }

    /// Adds the person's message and gives the request to send with its generation.
    /// `None` while an answer is being written or if `text` is blank.
    pub fn send(&mut self, text: &str, now: u64) -> Option<(u64, Request)> {
        let text = text.trim();
        if self.busy || text.is_empty() {
            return None;
        }
        self.drop_waiting();
        if self.open.messages.is_empty() {
            self.open.title = title_of(text);
            self.open.system = self.system.clone();
        }
        self.open.messages.push(Message {
            role: "user".into(),
            content: text.to_string(),
            model: String::new(),
            ..Message::default()
        });
        self.open.updated = now;
        self.save();
        Some(self.ask())
    }

    /// Queues a message to send when the selected model becomes ready. Returns `false` when
    /// the text is blank, an answer is in flight or another message already waits (the
    /// caller gives the text back to the person: one question waits at a time).
    pub fn queue_send(&mut self, text: &str) -> bool {
        let text = text.trim();
        if text.is_empty() || self.busy {
            return false;
        }
        if self.pending_send.is_some() {
            self.discarded = Some(text.to_string());
            return false;
        }
        self.pending_send = Some(text.to_string());
        self.set_waiting_notice("");
        true
    }

    /// Whether a message is queued or the wait notice is showing.
    pub fn is_waiting(&self) -> bool {
        self.pending_send.is_some() || self.preparing.is_some()
    }

    /// Shows how the wait for the selected model goes, queued message or not. `true` when
    /// the text shown changed.
    pub fn set_waiting_notice(&mut self, detail: &str) -> bool {
        if self.busy {
            return false;
        }
        let shown = Some(match detail {
            "" => tr("Preparing the model…"),
            detail => format!("{} {detail}", tr("Preparing the model…")),
        });
        let changed = self.preparing != shown;
        self.preparing = shown;
        changed
    }

    /// The model is ready: drops the wait notice and sends the queued message, if any.
    pub fn finish_waiting(&mut self, now: u64) -> Option<(u64, Request)> {
        let text = self.pending_send.take();
        self.drop_waiting();
        let text = text?;
        let sent = self.send(&text, now);
        if sent.is_none() {
            // Not accepted (an answer is in flight): the question goes back to the person.
            self.discarded = Some(text);
        }
        sent
    }

    /// The person will not wait: the queued message goes back to them, the model stays.
    pub fn cancel_waiting(&mut self) {
        self.drop_waiting();
    }

    /// Forgets the wait notice; the queued message is kept to give back (`take_discarded`).
    fn drop_waiting(&mut self) {
        if let Some(text) = self.pending_send.take() {
            self.discarded = Some(text);
        }
        self.preparing = None;
    }

    /// Asks again the last question that failed, dropping what the failed answer left
    /// behind. `None` while answering, or if the last question did not fail.
    pub fn retry(&mut self, now: u64) -> Option<(u64, Request)> {
        if self.busy {
            return None;
        }
        let at = self.open.messages.iter().rposition(|m| m.role == "user")?;
        if self.open.messages[at].failed.is_empty() {
            return None;
        }
        self.open.messages.truncate(at + 1);
        self.open.messages[at].failed.clear();
        self.open.updated = now;
        self.save();
        Some(self.ask())
    }

    /// The request to send again, once, when the wait for the model to load says so.
    pub fn due_retry(&mut self, now: u64) -> Option<(u64, Request)> {
        if !self.busy || self.retry_at? > now {
            return None;
        }
        self.retry_at = None;
        self.generation += 1;
        Some((self.generation, self.request()))
    }

    /// Starts an answer to the conversation as it is.
    fn ask(&mut self) -> (u64, Request) {
        self.generation += 1;
        self.busy = true;
        self.searches = 0;
        self.forget_search();
        self.raw.clear();
        self.stop_waiting();
        (self.generation, self.request())
    }

    /// The request for the conversation as it is (it does not change while it waits).
    fn request(&self) -> Request {
        Request {
            model: self.open.model.clone().unwrap_or_else(|| "auto".into()),
            messages: self.open.messages.clone(),
            conversation: self.open.id,
            system: self.open.system.clone(),
        }
    }

    /// Takes an event of the answer of `generation`. `false` if it is of an older one (ignored).
    pub fn on_event(&mut self, generation: u64, event: Event, now: u64) -> bool {
        if generation != self.generation || !self.busy {
            return false;
        }
        match event {
            Event::Model(model) => self.answering = model,
            Event::Text(text) => {
                self.raw.push_str(&text);
                let (shown, thinking) = visible(&self.raw);
                // A call being written is not an answer: the notice stays as it is.
                if !(self.armed() && search::hides(shown)) {
                    self.notice = if thinking {
                        tr("Thinking…")
                    } else {
                        String::new()
                    };
                }
            }
            Event::Notice(text) if self.raw.is_empty() => self.notice = say(&text, None),
            Event::Notice(_) => {}
            Event::Usage(usage) => self.open.usage = Some(usage),
            Event::Failed(why) => self.fail(&why, now),
            Event::Done => self.finish(now),
        }
        true
    }

    /// The answer ended. If it is a call to search the web that is allowed, the answer
    /// goes on once the search is done; otherwise what it said is the answer.
    fn finish(&mut self, now: u64) {
        if self.armed() {
            let (text, _) = visible(&self.raw);
            if let Some(query) = search::parse_call(text) {
                if self.search && self.searches < MAX_SEARCHES {
                    self.notice = format!("Buscando en internet: {query}…");
                    self.query = Some(query);
                    self.search_due = true;
                    self.raw.clear();
                    return;
                }
                let said = search::without_call(text).trim();
                self.raw = match (said.is_empty(), self.search) {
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
        self.open.messages.push(Message {
            role: "search".into(),
            search: Some(Search {
                query,
                sources: found.unwrap_or_default(),
            }),
            ..Message::default()
        });
        self.open.updated = now;
        self.searches += 1;
        self.generation += 1;
        self.notice.clear();
        // After the notice is cleared: a failed save puts its reason there.
        self.save();
        Some((self.generation, self.request()))
    }

    fn forget_search(&mut self) {
        self.query = None;
        self.search_due = false;
    }

    /// The answer failed: waits and asks again if the node is only loading, else the
    /// reason stays on the question, saved with it.
    fn fail(&mut self, why: &chat::Failure, now: u64) {
        if self.warming && self.raw.is_empty() && chat::loading(&why.message) {
            let since = *self.waiting_since.get_or_insert(now);
            if now < since + LOADING_PATIENCE {
                self.retry_at = Some(now + RETRY_EVERY);
                self.notice = loading();
                return;
            }
        }
        self.halt(now);
        if let Some(question) = self.open.messages.iter_mut().rfind(|m| m.role == "user") {
            question.failed = say(&why.message, why.code.as_deref());
            self.save();
        }
    }

    /// Stops the answer in flight, keeping what it wrote so far.
    pub fn stop(&mut self, now: u64) {
        self.halt(now);
    }

    /// Ends the answer in flight, if any: what it wrote is kept and its events stop counting.
    fn halt(&mut self, now: u64) {
        self.drop_waiting();
        if !self.busy {
            return;
        }
        self.generation += 1;
        self.busy = false;
        self.notice.clear();
        self.stop_waiting();
        self.forget_search();
        let raw = std::mem::take(&mut self.raw);
        let text = visible(&raw).0.trim();
        if !text.is_empty() {
            let message = self.answer(text);
            self.open.messages.push(message);
        }
        self.open.updated = now;
        self.save();
    }

    /// Opens a new empty chat, dropping the answer in flight without saving it.
    fn reset(&mut self, now_ms: u64) {
        self.generation += 1;
        self.busy = false;
        self.stop_waiting();
        self.forget_search();
        self.raw.clear();
        self.answering.clear();
        self.drop_waiting();
        self.notice.clear();
        self.open = Chat {
            id: now_ms,
            ..Chat::default()
        };
    }

    fn stop_waiting(&mut self) {
        self.retry_at = None;
        self.waiting_since = None;
    }

    fn save(&mut self) {
        if let Err(why) = self.store.save(&self.open) {
            self.notice = why;
        }
        // The open chat's summary is updated in memory: reading every chat back on
        // each turn would deserialize them all, messages included.
        let summary = Summary {
            id: self.open.id,
            title: self.open.title.clone(),
            updated: self.open.updated,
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

        // Leaving the chat in the middle of an answer.
        session.stop(14);
        let other = Chat {
            id: 5,
            title: "other".into(),
            ..Chat::default()
        };
        store(&dir).save(&other).unwrap();
        let (g3, _) = session.send("three", 15).unwrap();
        assert!(session.select(5, 16));
        assert!(!session.on_event(g3, Event::Text("late".into()), 16));
        assert!(session.messages().is_empty());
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
        assert_eq!(session.notice(), loading());
        assert!(session.due_retry(12).is_none(), "not yet");
        let (g2, again) = session.due_retry(14).unwrap();
        assert_ne!(g, g2);
        assert_eq!(again, first);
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
        assert!(!session.busy());
        assert!(session.due_retry(20).is_none());
    }

    #[test]
    fn stopping_or_leaving_during_the_wait_cancels_the_retry() {
        for leave in 0..3 {
            let (_dir, mut session) = session();
            session.set_warming(true);
            let (g, _) = session.send("hi", 10).unwrap();
            session.on_event(g, Event::Failed(NO_ROOM.into()), 11);
            match leave {
                0 => session.stop(12),
                1 => session.new_chat(12_000),
                _ => {
                    let id = session.open().id;
                    session.select(id, 12);
                }
            }
            assert!(session.due_retry(20).is_none(), "way {leave}");
            assert!(!session.busy(), "way {leave}");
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
        assert_eq!(session.messages()[0].failed, "La respuesta se cortó");
        let saved = store(&dir).load(session.open().id).unwrap();
        assert_eq!(saved.messages[0].failed, "La respuesta se cortó");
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
    fn there_is_nothing_to_retry_while_answering_or_after_a_good_answer() {
        let (_dir, mut session) = session();
        assert!(session.retry(9).is_none(), "empty chat");
        let (g, _) = session.send("q", 10).unwrap();
        assert!(session.retry(11).is_none(), "answering");
        answer(&mut session, g, "A");
        assert!(session.retry(12).is_none(), "answered");
    }

    #[test]
    fn the_failure_never_goes_to_the_model() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Failed("the answer was cut off".into()), 11);
        let (_, next) = session.send("again", 12).unwrap();
        assert_eq!(
            next.messages[0].failed, "La respuesta se cortó",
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
        assert!(session.select(id, 12));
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
        assert!(session.select(first, 12));
        assert_eq!(session.messages().len(), 2);
        assert_eq!(session.answering(), "qwen3-4b");
    }

    #[test]
    fn selecting_a_missing_chat_while_answering_frees_the_input() {
        let (_dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Text("par".into()), 11);
        assert!(!session.select(99, 12), "the chat is gone");
        assert!(!session.busy(), "the input is free");
        assert!(!session.on_event(g, Event::Text("late".into()), 13));
        assert_eq!(session.messages().last().unwrap().content, "par");
    }

    #[test]
    fn leaving_a_chat_stamps_it_with_the_time_it_was_left() {
        let (dir, mut session) = session();
        let (g, _) = session.send("q", 10).unwrap();
        session.on_event(g, Event::Text("par".into()), 11);
        let first = session.open().id;
        let other = Chat {
            id: 5,
            title: "other".into(),
            ..Chat::default()
        };
        store(&dir).save(&other).unwrap();
        assert!(session.select(5, 20));
        let left = store(&dir).load(first).unwrap();
        assert_eq!(left.updated, 20, "not the time of its last message");
        assert_eq!(left.messages.last().unwrap().content, "par");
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
    fn the_fixed_model_goes_in_the_request_and_is_saved() {
        let (dir, mut session) = session();
        session.set_model(Some("qwen3-4b".into()));
        let (_, request) = session.send("hi", 10).unwrap();
        assert_eq!(request.model, "qwen3-4b");
        let saved = store(&dir).load(session.open().id).unwrap();
        assert_eq!(saved.model.as_deref(), Some("qwen3-4b"));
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
        assert!(session.queue_send("  hola  "));
        assert!(session.is_waiting());
        let (_, request) = session.finish_waiting(1).expect("queued message");
        assert!(!session.is_waiting());
        assert!(request.messages.iter().any(|m| m.content == "hola"));
        assert!(session.busy());
    }

    #[test]
    fn session_shows_progress_while_waiting_and_clears_it_when_ready() {
        let (_dir, mut session) = session();
        assert!(!session.queue_send("   "));
        // Progress shows with no message queued too.
        session.set_waiting_notice("Descargando 40 %");
        assert!(session.is_waiting());
        assert!(session.action().contains("40 %"), "{}", session.action());
        assert_eq!(session.notice(), "", "the wait is not a notice");
        assert!(session.finish_waiting(1).is_none());
        assert_eq!(session.action(), "");
    }

    #[test]
    fn session_drops_the_queued_message_when_the_chat_or_model_changes() {
        let (_dir, mut session) = session();
        assert!(session.queue_send("hola"));
        session.set_model(Some("qwen3-4b".into()));
        assert!(!session.is_waiting());
        assert_eq!(session.action(), "");
        assert!(session.queue_send("hola"));
        session.new_chat(1000);
        assert!(session.finish_waiting(1).is_none());
        assert!(session.queue_send("hola"));
        session.stop(1);
        assert!(!session.is_waiting());
    }

    #[test]
    fn cancelling_the_wait_keeps_the_model_of_the_chat() {
        let (_dir, mut session) = session();
        session.set_model(Some("qwen3-4b".into()));
        assert!(session.queue_send("hola"));
        session.cancel_waiting();
        assert_eq!(session.open().model.as_deref(), Some("qwen3-4b"));
        assert!(!session.is_waiting());
        assert_eq!(session.take_discarded().as_deref(), Some("hola"));
    }

    #[test]
    fn a_dropped_queued_message_is_given_back_once() {
        let (_dir, mut session) = session();
        assert!(session.queue_send("hola"));
        assert_eq!(session.pending(), "hola");
        session.set_model(Some("qwen3-4b".into()));
        assert_eq!(session.pending(), "");
        assert_eq!(session.take_discarded().as_deref(), Some("hola"));
        assert_eq!(session.take_discarded(), None);
        // A sent message is not given back.
        assert!(session.queue_send("otra"));
        assert!(session.finish_waiting(1).is_some());
        assert_eq!(session.take_discarded(), None);
        // New chat and stop give it back too.
        session.stop(2);
        assert!(session.queue_send("tercera"));
        session.new_chat(2000);
        assert_eq!(session.take_discarded().as_deref(), Some("tercera"));
    }

    #[test]
    fn a_queued_message_that_cannot_be_sent_is_given_back() {
        let (_dir, mut session) = session();
        assert!(session.queue_send("hola"));
        // An answer started meanwhile (a retry, say).
        session.busy = true;
        assert!(session.finish_waiting(1).is_none());
        assert_eq!(session.take_discarded().as_deref(), Some("hola"));
        assert!(!session.is_waiting());
    }

    #[test]
    fn a_second_message_does_not_replace_the_queued_one() {
        let (_dir, mut session) = session();
        assert!(session.queue_send("primera"));
        assert!(!session.queue_send("segunda"));
        assert_eq!(session.pending(), "primera");
        assert_eq!(session.take_discarded().as_deref(), Some("segunda"));
    }

    #[test]
    fn the_wait_notice_reports_whether_its_text_changed() {
        let (_dir, mut session) = session();
        assert!(session.set_waiting_notice("40 %"));
        assert!(!session.set_waiting_notice("40 %"));
        assert!(session.set_waiting_notice("41 %"));
    }
}
