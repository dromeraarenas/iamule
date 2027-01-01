//! The chat history of the app: one JSON file per chat in a folder beside the identity.
//! Only this machine reads it; nothing goes to the network.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use iamule_control::Level;
use serde::{Deserialize, Serialize};

use crate::i18n::tr;

/// The folder of the chats, beside the identity.
pub const CHATS_DIR: &str = "iamule-chats";
/// How many characters of the first message make the title.
pub const TITLE_CHARS: usize = 40;

/// Tokens of the last answer, as the API counted them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
}

/// What a file attached to a question holds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AttachmentKind {
    /// The only kind: an earlier version must still open the chat, so pictures and
    /// audio are told apart by the fields of [`Attachment`].
    #[default]
    Text,
}

/// A file the person attached to a question, as it was read then.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Attachment {
    pub kind: AttachmentKind,
    /// The file name, never its path.
    pub name: String,
    /// Shared: the messages are copied on every redraw.
    pub text: Arc<str>,
    /// The pictures the model gets with the question: JPEG files in base64.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<Arc<str>>,
    /// A small PNG of a picture or a video, in base64.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thumb: Option<Arc<str>>,
    /// `text` is what is said in an audio or a video file.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub spoken: bool,
    /// A picture, or a video without speech: nothing of it reaches a model that
    /// cannot see.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub sight_only: bool,
}

/// One web result the model was given.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Source {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// A web search the model asked for, with what came back (empty: nothing or it failed).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Search {
    pub query: String,
    pub sources: Vec<Source>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Message {
    /// `user`, `assistant` or `search` (a web search made at this point of the chat; it is
    /// only kept in the file, never sent as such).
    pub role: String,
    pub content: String,
    /// The model that wrote it; empty for the person's messages.
    pub model: String,
    /// Why the answer to this (person's) message failed, in the person's language.
    /// Empty when it did not; never sent to the model.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub failed: String,
    /// Only in a message of role `search`: the search done at this point of the chat.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search: Option<Search>,
    /// The files that go with the person's question.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
    /// The answer stopped at its length limit.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub cut: bool,
    /// The answer was stopped because the model was repeating itself; `content`
    /// keeps the repeated stretch once.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub looped: bool,
    /// The person stopped the answer to this question before anything of it was written.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub stopped: bool,
    /// In the file only: the answer to this question is being written. Found when a chat
    /// is loaded at the start, the app was closed meanwhile.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asking: Option<Asking>,
    /// The app was closed while this answer was being written.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub interrupted: bool,
}

/// How a question being answered was asked, and what of its answer is written.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Asking {
    pub model: Option<String>,
    pub system: String,
    pub answer: String,
    pub writer: String,
    /// As in [`Queued::level`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level: Option<Level>,
}

/// A question waiting for its turn to be asked.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Queued {
    /// The order of arrival among the questions of every chat.
    pub asked: u64,
    pub content: String,
    /// The model chosen when it was written; `None` is Auto.
    pub model: Option<String>,
    /// The system message of the chat when it was written: it names that model.
    pub system: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
    /// Who could receive the questions when it was written: it never goes further.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level: Option<Level>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Chat {
    /// Unix milliseconds of its creation; also the `conversation` of its requests.
    pub id: u64,
    pub title: String,
    /// Unix seconds of the last message.
    pub updated: u64,
    /// Library id of the model the person fixed; `None` is Auto.
    pub model: Option<String>,
    pub messages: Vec<Message>,
    /// Of the last answer.
    pub usage: Option<Usage>,
    /// The system message the chat started with; empty for none (a chat saved before
    /// there was one). Fixed for the chat: changing it would throw the nodes' cache away.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub system: String,
    /// The questions not asked yet, in order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub queue: Vec<Queued>,
}

/// A chat as the list shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub id: u64,
    pub title: String,
    pub updated: u64,
}

/// What the list needs of a chat file.
#[derive(Default, Deserialize)]
#[serde(default)]
struct Head {
    id: u64,
    title: String,
    updated: u64,
    /// Read apart: a queue that does not parse does not hide its chat.
    queue: serde_json::Value,
}

/// Read apart too: messages that do not parse do not hide their chat.
#[derive(Default, Deserialize)]
#[serde(default)]
struct Body {
    messages: Vec<Unfinished>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Unfinished {
    asking: Option<serde::de::IgnoredAny>,
}

pub struct ChatStore {
    dir: PathBuf,
}

impl ChatStore {
    /// The store beside `identity`. Nothing is created until the first save.
    pub fn beside(identity: &Path) -> Self {
        Self {
            dir: iamule_control::beside(identity, CHATS_DIR),
        }
    }

    fn file(&self, id: u64) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    /// The chats, the latest first. Files that do not parse are skipped, never deleted.
    pub fn list(&self) -> Vec<Summary> {
        self.index().0
    }

    /// [`Self::list`], the questions every chat has waiting, with the id of its chat, and
    /// the chats left with a question being answered, reading each file once.
    pub fn index(&self) -> (Vec<Summary>, Vec<(u64, Queued)>, Vec<u64>) {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Default::default();
        };
        let mut waiting = Vec::new();
        let mut unfinished = Vec::new();
        let mut chats: Vec<Summary> = entries
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                let id = path.file_stem()?.to_str()?.parse::<u64>().ok()?;
                (path.extension()? == "json").then_some(id)
            })
            .filter_map(|id| {
                // Only what is used here: the attached files can be megabytes.
                let file = fs::read(self.file(id)).ok()?;
                let head: Head = serde_json::from_slice(&file).ok()?;
                let queue = Vec::<Queued>::deserialize(head.queue).unwrap_or_default();
                waiting.extend(queue.into_iter().map(|question| (id, question)));
                // Parsed only when the bytes can hold an answer in flight.
                let mark: &[u8] = b"\"asking\":";
                let asking = file.windows(mark.len()).any(|bytes| bytes == mark);
                let body: Body = asking
                    .then(|| serde_json::from_slice(&file).ok())
                    .flatten()
                    .unwrap_or_default();
                if body.messages.iter().any(|m| m.asking.is_some()) {
                    unfinished.push(id);
                }
                Some(Summary {
                    id: head.id,
                    title: head.title,
                    updated: head.updated,
                })
            })
            .collect();
        chats.sort_by(|a, b| b.updated.cmp(&a.updated).then(b.id.cmp(&a.id)));
        (chats, waiting, unfinished)
    }

    pub fn load(&self, id: u64) -> Option<Chat> {
        let text = fs::read_to_string(self.file(id)).ok()?;
        serde_json::from_str(&text).ok()
    }

    pub fn save(&self, chat: &Chat) -> Result<(), String> {
        let text =
            serde_json::to_string(chat).map_err(|e| format!("could not write the chat: {e}"))?;
        iamule_control::private_dir(&self.dir)
            .map_err(anyhow::Error::from)
            .and_then(|()| iamule_control::write_atomic(&self.file(chat.id), &text))
            .map_err(|e| format!("could not write the chat: {e:#}"))
    }

    /// Takes the chats folder away from the other accounts of the PC, for one that an
    /// earlier version left open to them.
    pub fn close_to_others(&self) {
        if self.dir.is_dir() {
            // Best effort: `save` asks again, and says if it cannot.
            let _ = iamule_control::private_dir(&self.dir);
        }
    }

    /// Deletes a chat; one that is already gone is not an error.
    pub fn delete(&self, id: u64) -> Result<(), String> {
        match fs::remove_file(self.file(id)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                Err(format!("could not delete the chat: {e}"))
            }
            _ => Ok(()),
        }
    }
}

/// The title of a chat from its first message: one line, at most [`TITLE_CHARS`] chars.
pub fn title_of(first: &str) -> String {
    let line = first.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.is_empty() {
        return tr("New chat");
    }
    line.chars().take(TITLE_CHARS).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_reads_no_more_than_it_shows() {
        let dir = tempfile::tempdir().unwrap();
        let store = ChatStore::beside(&dir.path().join("identity.key"));
        store.save(&chat(1, 10)).unwrap();
        let odd = r#"{"id":5,"title":"t","updated":30,"messages":"not a list"}"#;
        fs::write(store.file(5), odd).unwrap();
        let ids: Vec<u64> = store.list().iter().map(|chat| chat.id).collect();
        assert_eq!(ids, [5, 1]);
    }

    fn chat(id: u64, updated: u64) -> Chat {
        Chat {
            id,
            title: format!("chat {id}"),
            updated,
            model: Some("qwen3-4b".into()),
            messages: vec![
                Message {
                    role: "user".into(),
                    content: "hola".into(),
                    model: String::new(),
                    ..Message::default()
                },
                Message {
                    role: "assistant".into(),
                    content: "Madrid".into(),
                    model: "qwen3-4b".into(),
                    ..Message::default()
                },
            ],
            usage: Some(Usage {
                prompt_tokens: 12,
                completion_tokens: 3,
                cached_tokens: 8,
            }),
            system: "You are IAMule.".into(),
            queue: Vec::new(),
        }
    }

    #[test]
    fn a_message_without_attachments_writes_no_field_and_old_chats_load() {
        let text = serde_json::to_string(&chat(1, 2)).unwrap();
        assert!(!text.contains("attachments"), "{text}");
        let old = r#"{"id":1,"messages":[{"role":"user","content":"hola","model":""}]}"#;
        let loaded: Chat = serde_json::from_str(old).unwrap();
        assert!(loaded.messages[0].attachments.is_empty());
        let mut with = chat(1, 2);
        with.messages[0].attachments.push(Attachment {
            name: "a.txt".into(),
            text: "x".into(),
            ..Attachment::default()
        });
        let text = serde_json::to_string(&with).unwrap();
        assert_eq!(serde_json::from_str::<Chat>(&text).unwrap(), with);
    }

    fn store(dir: &tempfile::TempDir) -> ChatStore {
        ChatStore::beside(&dir.path().join("identity.key"))
    }

    #[test]
    fn a_search_is_saved_with_its_sources_and_old_chats_have_none() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(&dir);
        let mut saved = chat(9, 10);
        saved.messages.insert(
            1,
            Message {
                role: "search".into(),
                search: Some(Search {
                    query: "iamule".into(),
                    sources: vec![Source {
                        title: "IAMule".into(),
                        url: "https://example.org/".into(),
                        snippet: "A network.".into(),
                    }],
                }),
                ..Message::default()
            },
        );
        store.save(&saved).unwrap();
        assert_eq!(store.load(9), Some(saved));
        let plain = serde_json::to_string(&chat(7, 10)).unwrap();
        assert!(!plain.contains("search"), "{plain}");
    }

    #[test]
    fn a_queue_is_saved_with_its_chat_and_an_old_file_has_none() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(&dir);
        let plain = serde_json::to_string(&chat(1, 2)).unwrap();
        assert!(!plain.contains("queue"), "{plain}");
        let mut with = chat(2, 3);
        with.queue.push(Queued {
            asked: 4,
            content: "next".into(),
            ..Queued::default()
        });
        store.save(&with).unwrap();
        fs::write(store.file(1), r#"{"id":1,"title":"old","messages":[]}"#).unwrap();
        assert_eq!(store.load(1).unwrap().queue, []);
        assert_eq!(store.load(2), Some(with.clone()));
        assert_eq!(store.index().1, [(2, with.queue[0].clone())]);
    }

    #[test]
    fn a_saved_chat_comes_back_equal() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(&dir);
        store.save(&chat(7, 10)).unwrap();
        assert_eq!(store.load(7), Some(chat(7, 10)));
        assert!(dir.path().join(CHATS_DIR).join("7.json").is_file());
    }

    #[test]
    fn the_list_is_latest_first() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(&dir);
        store.save(&chat(1, 10)).unwrap();
        store.save(&chat(2, 20)).unwrap();
        let ids: Vec<u64> = store.list().iter().map(|c| c.id).collect();
        assert_eq!(ids, [2, 1]);
    }

    #[test]
    fn a_broken_file_is_skipped_not_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(&dir);
        store.save(&chat(8, 10)).unwrap();
        let broken = dir.path().join(CHATS_DIR).join("7.json");
        fs::write(&broken, "{").unwrap();
        let ids: Vec<u64> = store.list().iter().map(|c| c.id).collect();
        assert_eq!(ids, [8]);
        assert_eq!(store.load(7), None);
        assert_eq!(fs::read_to_string(&broken).unwrap(), "{");
    }

    #[test]
    fn a_missing_folder_is_an_empty_list() {
        let dir = tempfile::tempdir().unwrap();
        assert!(store(&dir).list().is_empty());
        assert!(!dir.path().join(CHATS_DIR).exists());
    }

    #[test]
    fn deleting_removes_only_that_chat() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(&dir);
        store.save(&chat(1, 10)).unwrap();
        store.save(&chat(2, 20)).unwrap();
        store.delete(1).unwrap();
        let ids: Vec<u64> = store.list().iter().map(|c| c.id).collect();
        assert_eq!(ids, [2]);
        assert_eq!(store.delete(99), Ok(()), "a missing chat is not an error");
    }

    #[test]
    fn the_title_is_one_line_of_forty_chars() {
        assert_eq!(title_of("  hola\nmundo  "), "hola mundo");
        assert_eq!(title_of(&"ñ".repeat(60)).chars().count(), TITLE_CHARS);
        assert_eq!(title_of(""), "Chat nuevo");
    }

    #[test]
    fn a_chat_of_a_newer_version_still_parses() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(&dir);
        let folder = dir.path().join(CHATS_DIR);
        fs::create_dir_all(&folder).unwrap();
        fs::write(
            folder.join("5.json"),
            r#"{"id":5,"title":"x","future":{"a":1},"messages":[{"role":"user","content":"q","tools":[]}]}"#,
        )
        .unwrap();
        let loaded = store.load(5).unwrap();
        assert_eq!(loaded.id, 5);
        assert_eq!(loaded.updated, 0);
        assert_eq!(loaded.model, None);
        assert_eq!(loaded.messages[0].content, "q");
    }

    #[test]
    fn a_chat_saved_before_failures_existed_still_loads() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(&dir);
        fs::create_dir_all(&store.dir).unwrap();
        fs::write(
            store.file(7),
            r#"{"id":7,"title":"t","messages":[{"role":"user","content":"q","model":""}]}"#,
        )
        .unwrap();
        let loaded = store.load(7).unwrap();
        assert_eq!(loaded.messages[0].failed, "");
        let json = serde_json::to_string(&loaded).unwrap();
        assert!(!json.contains("failed"), "{json}");
        let failed = Message {
            failed: "x".into(),
            ..Message::default()
        };
        assert!(
            serde_json::to_string(&failed)
                .unwrap()
                .contains("\"failed\":\"x\"")
        );
    }

    #[cfg(unix)]
    #[test]
    fn the_chats_and_their_folder_are_only_the_users() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let store = ChatStore::beside(&dir.path().join("identity.key"));
        let mode =
            |path: &std::path::Path| fs::metadata(path).unwrap().permissions().mode() & 0o077;
        // A folder an earlier version left open to others.
        fs::create_dir(&store.dir).unwrap();
        fs::set_permissions(&store.dir, fs::Permissions::from_mode(0o755)).unwrap();
        store.close_to_others();
        assert_eq!(mode(&store.dir), 0);
        store.save(&chat(1, 10)).unwrap();
        assert_eq!(mode(&store.file(1)), 0);
    }
}
