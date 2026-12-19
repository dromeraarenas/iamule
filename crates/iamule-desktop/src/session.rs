//! The chat the window shows, and the answer being written into it.
//!
//! No window code here: the window asks this for what to draw and tells it what the
//! person did and what the API said. Every answer has a generation; the events of an
//! older one (a chat that was stopped or left) are ignored.

use crate::chat::{Event, Request, visible};
use crate::chats::{Chat, ChatStore, Message, Summary, title_of};

const THINKING: &str = "Pensando…";

/// What the API says while it waits, and its failures, in the person's language.
/// Anything else goes as it came.
fn say(text: &str) -> String {
    match text {
        "writing on this machine" => "Escribiendo en esta máquina…",
        "this machine answers itself" => "Esta máquina responde sola…",
        "the nodes are serving the layers" => "Los nodos sirven las capas…",
        "the API did not answer" => "La API de IAMule no contestó",
        "the answer was cut off" => "La respuesta se cortó",
        other => other,
    }
    .to_string()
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

    /// What to tell the person: "Pensando…", a wait notice, or the last failure. Empty for none.
    pub fn notice(&self) -> &str {
        &self.notice
    }

    /// The messages to draw: the saved ones plus the answer in flight, without `<think>`.
    pub fn messages(&self) -> Vec<Message> {
        let mut messages = self.open.messages.clone();
        let (text, _) = visible(&self.raw);
        if self.busy && !text.is_empty() {
            messages.push(self.answer(text));
        }
        messages
    }

    fn answer(&self, text: &str) -> Message {
        Message {
            role: "assistant".into(),
            content: text.to_string(),
            model: self.answering.clone(),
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
        self.open.model = model;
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
        if self.open.messages.is_empty() {
            self.open.title = title_of(text);
        }
        self.open.messages.push(Message {
            role: "user".into(),
            content: text.to_string(),
            model: String::new(),
        });
        self.open.updated = now;
        self.save();
        self.generation += 1;
        self.busy = true;
        self.raw.clear();
        let request = Request {
            model: self.open.model.clone().unwrap_or_else(|| "auto".into()),
            messages: self.open.messages.clone(),
            conversation: self.open.id,
        };
        Some((self.generation, request))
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
                self.notice = if visible(&self.raw).1 {
                    THINKING.into()
                } else {
                    String::new()
                };
            }
            Event::Notice(text) if self.raw.is_empty() => self.notice = say(&text),
            Event::Notice(_) => {}
            Event::Usage(usage) => self.open.usage = Some(usage),
            Event::Failed(why) => {
                self.halt(now);
                self.notice = say(&why);
            }
            Event::Done => self.halt(now),
        }
        true
    }

    /// Stops the answer in flight, keeping what it wrote so far.
    pub fn stop(&mut self, now: u64) {
        self.halt(now);
    }

    /// Ends the answer in flight, if any: what it wrote is kept and its events stop counting.
    fn halt(&mut self, now: u64) {
        if !self.busy {
            return;
        }
        self.generation += 1;
        self.busy = false;
        self.notice.clear();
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
        self.raw.clear();
        self.answering.clear();
        self.notice.clear();
        self.open = Chat {
            id: now_ms,
            ..Chat::default()
        };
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
        assert_eq!(session.notice(), "La API de IAMule no contestó");
        assert_eq!(session.messages()[0].content, "q");
        assert!(
            session.send("q again", 12).is_some(),
            "the person can retry"
        );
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
}
