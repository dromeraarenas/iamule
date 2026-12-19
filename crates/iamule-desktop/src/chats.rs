//! The chat history of the app: one JSON file per chat in a folder beside the identity.
//! Only this machine reads it; nothing goes to the network.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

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

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Message {
    /// `user` or `assistant`.
    pub role: String,
    pub content: String,
    /// The model that wrote it; empty for the person's messages.
    pub model: String,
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
}

/// A chat as the list shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub id: u64,
    pub title: String,
    pub updated: u64,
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
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut chats: Vec<Summary> = entries
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                let id = path.file_stem()?.to_str()?.parse::<u64>().ok()?;
                (path.extension()? == "json").then_some(id)
            })
            .filter_map(|id| self.load(id))
            .map(|chat| Summary {
                id: chat.id,
                title: chat.title,
                updated: chat.updated,
            })
            .collect();
        chats.sort_by(|a, b| b.updated.cmp(&a.updated).then(b.id.cmp(&a.id)));
        chats
    }

    pub fn load(&self, id: u64) -> Option<Chat> {
        let text = fs::read_to_string(self.file(id)).ok()?;
        serde_json::from_str(&text).ok()
    }

    pub fn save(&self, chat: &Chat) -> Result<(), String> {
        let text =
            serde_json::to_string(chat).map_err(|e| format!("could not write the chat: {e}"))?;
        iamule_control::write_atomic(&self.file(chat.id), &text)
            .map_err(|e| format!("could not write the chat: {e:#}"))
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
        return "Chat nuevo".into();
    }
    line.chars().take(TITLE_CHARS).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
                },
                Message {
                    role: "assistant".into(),
                    content: "Madrid".into(),
                    model: "qwen3-4b".into(),
                },
            ],
            usage: Some(Usage {
                prompt_tokens: 12,
                completion_tokens: 3,
                cached_tokens: 8,
            }),
        }
    }

    fn store(dir: &tempfile::TempDir) -> ChatStore {
        ChatStore::beside(&dir.path().join("identity.key"))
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
}
