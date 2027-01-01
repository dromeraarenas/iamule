//! What the node is doing while it starts, for the app's startup screen. Kept apart
//! from the status file, which is only published once there is something to serve.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::files::write_atomic;

/// The phase of a starting node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "phase", rename_all = "kebab-case")]
pub enum Startup {
    /// Finishing the answers under way before serving another model.
    Switching,
    Starting,
    /// Reading the models already on this PC, to review them or to load the one
    /// chosen; a node with nothing else to serve waits for it.
    Reviewing,
    /// Fetching pieces: it takes long, so nothing waits for it.
    Downloading,
    Loading {
        model: String,
        /// How much of the weights is read, when that can be told.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        progress: Option<LoadProgress>,
    },
    Warming {
        model: String,
    },
    Ready,
    /// This node loads nothing.
    Nothing {
        why: Idle,
    },
}

/// How far a load of weights has got.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadProgress {
    /// Bytes read, of the `total` this load has to read.
    pub done: u64,
    pub total: u64,
    /// The time left, once what was read tells.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_secs: Option<u64>,
}

/// Why a node loads nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Idle {
    NotSharing,
    NoDownload,
    /// The network covers it, or there is no room here.
    NothingToTake,
}

/// The phase file of `base`, the identity or the status file: both give the same path.
pub fn startup_file(base: &Path) -> PathBuf {
    base.with_extension("startup.json")
}

/// Saves the phase. It is only information for a screen: a failure is only reported.
pub fn write_startup(base: &Path, phase: &Startup) {
    let written = serde_json::to_string(phase)
        .map_err(anyhow::Error::from)
        .and_then(|text| write_atomic(&startup_file(base), &text));
    if let Err(e) = written {
        eprintln!("could not save the startup phase: {e:#}");
    }
}

/// The saved phase; `None` if it is missing, unreadable or unknown.
pub fn read_startup(base: &Path) -> Option<Startup> {
    let text = std::fs::read_to_string(startup_file(base)).ok()?;
    serde_json::from_str(&text).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loading_phase_without_progress_still_reads() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("identity.key");
        std::fs::write(
            startup_file(&base),
            r#"{"phase":"loading","model":"qwen3-4b"}"#,
        )
        .unwrap();
        let loading = Startup::Loading {
            model: "qwen3-4b".into(),
            progress: None,
        };
        assert_eq!(read_startup(&base), Some(loading));
    }

    #[test]
    fn a_phase_written_beside_the_identity_is_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let loading = Startup::Loading {
            model: "qwen3-4b".into(),
            progress: Some(LoadProgress {
                done: 500,
                total: 1000,
                eta_secs: Some(12),
            }),
        };
        write_startup(&dir.path().join("identity.key"), &loading);
        assert!(dir.path().join("identity.startup.json").is_file());
        assert_eq!(
            read_startup(&dir.path().join("identity.status")),
            Some(loading)
        );
    }

    #[test]
    fn the_review_phase_is_written_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("identity.key");
        write_startup(&base, &Startup::Reviewing);
        assert_eq!(read_startup(&base), Some(Startup::Reviewing));
    }

    #[test]
    fn a_broken_or_unknown_phase_reads_as_none() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("identity.key");
        assert_eq!(read_startup(&base), None);
        for text in [r#"{"phase":"loa"#, r#"{"phase":"teleporting"}"#] {
            std::fs::write(startup_file(&base), text).unwrap();
            assert_eq!(read_startup(&base), None, "{text}");
        }
    }
}
