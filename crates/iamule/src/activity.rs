//! The last requests the API answered, for the app's activity table.
//!
//! One entry per answer: when, who asked, which model answered, tokens, speed and
//! nodes. Never the conversation. Only this machine reads it; nothing goes to the network.

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use serde::{Deserialize, Serialize};

use crate::clients::ClientKind;
use crate::router::Weight;

/// How many requests are remembered.
pub const KEEP: usize = 500;

/// The file with the activity, derived from the identity of this machine.
pub fn file(identity: &Path) -> PathBuf {
    identity.with_extension("activity")
}

/// One answered request. Never its text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    /// Unix seconds, when the answer ended.
    pub at: u64,
    /// Agent id; `None` = no key.
    pub agent: Option<String>,
    /// From the User-Agent.
    pub kind: ClientKind,
    /// The model that answered.
    pub model: String,
    /// The fixed model the agent asked for that the network did not serve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub tokens_per_sec: f64,
    pub nodes: usize,
    /// How Auto chose the model; `None` when it did not (a model was named or fixed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<Route>,
}

/// How Auto chose the model of a request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Route {
    pub weight: Weight,
    /// The model it would have gone to, had it not been saturated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
}

pub struct Activity {
    file: PathBuf,
    entries: Mutex<VecDeque<Entry>>,
}

impl Activity {
    /// Loads the log, keeping the last [`KEEP`]. A missing or broken file is an empty log.
    pub fn load(file: PathBuf) -> Self {
        let mut entries: VecDeque<Entry> = fs::read_to_string(&file)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default();
        trim(&mut entries);
        Self {
            file,
            entries: Mutex::new(entries),
        }
    }

    fn entries(&self) -> MutexGuard<'_, VecDeque<Entry>> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Adds an entry and writes the file while holding the lock, so two answers that
    /// end together neither lose one nor tear the file. A write error is only logged:
    /// this is information for the app, not worth failing a request over.
    pub fn note(&self, entry: Entry) {
        let mut entries = self.entries();
        entries.push_back(entry);
        trim(&mut entries);
        let written = serde_json::to_string(&*entries)
            .map_err(anyhow::Error::from)
            .and_then(|text| crate::write_atomic(&self.file, &text));
        if let Err(e) = written {
            tracing::debug!("could not write the activity log: {e}");
        }
    }

    pub fn newest_first(&self) -> Vec<Entry> {
        self.entries().iter().rev().cloned().collect()
    }
}

fn trim(entries: &mut VecDeque<Entry>) {
    while entries.len() > KEEP {
        entries.pop_front();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(at: u64) -> Entry {
        Entry {
            at,
            agent: Some("opencode".into()),
            kind: ClientKind::OpenCode,
            model: "qwen3-4b".into(),
            unavailable: None,
            prompt_tokens: 24,
            completion_tokens: 3,
            tokens_per_sec: 1.5,
            nodes: 2,
            route: None,
        }
    }

    #[test]
    fn an_entry_without_a_route_reads_and_writes_as_before() {
        let old = r#"{"at":1,"agent":null,"kind":"other","model":"qwen3-4b","prompt_tokens":1,"completion_tokens":1,"tokens_per_sec":1.0,"nodes":1}"#;
        let entry: Entry = serde_json::from_str(old).unwrap();
        assert_eq!(entry.route, None);
        assert!(!serde_json::to_string(&entry).unwrap().contains("route"));
        let routed = Entry {
            route: Some(Route {
                weight: Weight::Light,
                skipped: Some("qwen3-4b".into()),
            }),
            ..entry
        };
        let text = serde_json::to_string(&routed).unwrap();
        assert!(
            text.contains(r#""route":{"weight":"light","skipped":"qwen3-4b"}"#),
            "{text}"
        );
    }

    #[test]
    fn only_the_last_500_are_kept_newest_first() {
        let dir = tempfile::tempdir().unwrap();
        let log = Activity::load(dir.path().join("identity.activity"));
        for at in 0..(KEEP as u64 + 20) {
            log.note(entry(at));
        }
        let entries = log.newest_first();
        assert_eq!(entries.len(), 500);
        assert_eq!(entries[0].at, 519);
        assert_eq!(entries[499].at, 20);
    }

    #[test]
    fn the_log_survives_a_restart_and_trims_a_longer_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.activity");
        let many: Vec<Entry> = (0..600).map(entry).collect();
        std::fs::write(&file, serde_json::to_string(&many).unwrap()).unwrap();
        let log = Activity::load(file.clone());
        assert_eq!(log.newest_first().len(), 500);
        log.note(entry(600));
        assert_eq!(Activity::load(file).newest_first()[0].at, 600);
    }

    #[test]
    fn a_broken_file_reads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.activity");
        std::fs::write(&file, "[{").unwrap();
        assert!(Activity::load(file).newest_first().is_empty());
    }

    #[test]
    fn concurrent_notes_lose_nothing_and_respect_the_cap() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.activity");
        let log = std::sync::Arc::new(Activity::load(file.clone()));
        for at in 0..495 {
            log.note(entry(at));
        }
        let threads: Vec<_> = (0..8u64)
            .map(|t| {
                let log = log.clone();
                std::thread::spawn(move || {
                    for i in 0..5 {
                        log.note(entry(1000 + t * 10 + i));
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        let entries = log.newest_first();
        assert_eq!(entries.len(), 500);
        assert_eq!(entries.iter().filter(|e| e.at >= 1000).count(), 40);
        assert_eq!(
            Activity::load(file).newest_first().len(),
            500,
            "the file is whole"
        );
    }

    #[test]
    fn an_entry_has_no_field_for_the_conversation() {
        let mut e = entry(1);
        e.unavailable = Some("qwen3-14b".into());
        let value = serde_json::to_value(&e).unwrap();
        let mut keys: Vec<_> = value.as_object().unwrap().keys().cloned().collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "agent",
                "at",
                "completion_tokens",
                "kind",
                "model",
                "nodes",
                "prompt_tokens",
                "tokens_per_sec",
                "unavailable"
            ]
        );
    }
}
