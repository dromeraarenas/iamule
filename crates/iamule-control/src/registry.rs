//! The children a supervisor started, kept in a file beside the identity, and the
//! check that a recorded PID is still the process we started.
//!
//! Windows and Unix reuse PIDs: a PID is only ours if a process with that PID
//! exists, is not a zombie, started at the recorded time and is an `iamule*`
//! executable. Anything else is never signalled.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hash, Hasher};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sysinfo::{
    Pid, Process, ProcessRefreshKind, ProcessStatus, ProcessesToUpdate, System, UpdateKind,
};

use crate::files::write_atomic;

pub const CHILDREN_FILE: &str = "iamule-children.json";

/// A process: its PID and when it started (unix seconds), which tells it apart from
/// whatever reuses the PID later.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcRef {
    pub pid: u32,
    pub started: u64,
}

/// Who started the children.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Owner {
    App,
    Panel,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pair {
    pub node: ProcRef,
    pub api: ProcRef,
    pub owner: Owner,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Registry {
    /// Handed to the children (`IAMULE_CONTROL`); their status file carries it back.
    /// It survives a stop: the node's status outlives it for a while.
    pub token: String,
    pub children: Option<Pair>,
}

impl Registry {
    /// A missing or unreadable file is an empty registry.
    pub fn read(file: &Path) -> Registry {
        std::fs::read_to_string(file)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    }

    pub fn write(&self, file: &Path) -> Result<()> {
        write_atomic(file, &serde_json::to_string(self)?)
    }
}

/// 16 hex digits that differ between starts. Not a secret: it only tells whose
/// status file is whose.
pub fn new_token() -> String {
    let mut hasher = RandomState::new().build_hasher();
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default()
        .hash(&mut hasher);
    std::process::id().hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

/// What a live process looks like, apart from `sysinfo`, so the rule can be tested.
struct Seen<'a> {
    started: u64,
    exe_stem: &'a str,
    zombie: bool,
}

fn is_ours(recorded: &ProcRef, seen: &Seen) -> bool {
    !seen.zombie && seen.started == recorded.started && is_iamule(seen.exe_stem)
}

/// `iamule` itself or one of its builds (`iamule-cuda12`), on any system.
fn is_iamule(stem: &str) -> bool {
    // Linux names the exe of a replaced binary "iamule (deleted)": an upgrade under a
    // running node must not make it look dead.
    let stem = stem.trim_end_matches(" (deleted)").to_ascii_lowercase();
    stem == "iamule" || stem.starts_with("iamule-")
}

/// Reads one process, if it exists.
fn with_process<T>(pid: u32, read: impl FnOnce(&Process) -> T) -> Option<T> {
    let pid = Pid::from_u32(pid);
    let mut system = System::new().ok()?;
    system.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[pid]),
        true,
        ProcessRefreshKind::nothing().with_exe(UpdateKind::OnlyIfNotSet),
    );
    system.process(pid).map(read)
}

/// The process `pid` as it is now.
pub fn proc_ref(pid: u32) -> Option<ProcRef> {
    with_process(pid, |process| ProcRef {
        pid,
        started: process.start_time(),
    })
}

fn matches_record(process: &Process, recorded: &ProcRef) -> bool {
    let stem = process
        .exe()
        .and_then(|exe| exe.file_stem())
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    is_ours(
        recorded,
        &Seen {
            started: process.start_time(),
            exe_stem: &stem,
            zombie: matches!(process.status(), ProcessStatus::Zombie),
        },
    )
}

/// Whether `proc` is still the `iamule` process we recorded.
pub fn alive(proc: &ProcRef) -> bool {
    with_process(proc.pid, |process| matches_record(process, proc)).unwrap_or(false)
}

/// Waits until `proc` is gone, for at most `timeout`.
pub fn wait_gone(proc: &ProcRef, timeout: Duration) {
    let end = Instant::now() + timeout;
    while alive(proc) && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Kills `proc` only if it is still the process we recorded.
pub fn kill(proc: &ProcRef) -> bool {
    with_process(proc.pid, |process| {
        matches_record(process, proc) && process.kill()
    })
    .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reused_pid_is_never_ours() {
        let rec = ProcRef {
            pid: 7,
            started: 1000,
        };
        let seen = |started, exe_stem, zombie| Seen {
            started,
            exe_stem,
            zombie,
        };
        assert!(is_ours(&rec, &seen(1000, "iamule", false)));
        assert!(is_ours(&rec, &seen(1000, "iamule-cuda12", false)));
        assert!(is_ours(&rec, &seen(1000, "iamule (deleted)", false)));
        assert!(!is_ours(&rec, &seen(1001, "iamule", false)));
        assert!(!is_ours(&rec, &seen(1000, "notepad", false)));
        assert!(!is_ours(&rec, &seen(1000, "iamule", true)));
        // A pid with no process at all is not ours either.
        assert!(!alive(&ProcRef {
            pid: u32::MAX - 1,
            started: 1000
        }));
    }

    #[test]
    fn the_registry_roundtrips_and_a_broken_file_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(CHILDREN_FILE);
        assert_eq!(Registry::read(&file), Registry::default());
        let registry = Registry {
            token: "abc".into(),
            children: Some(Pair {
                node: ProcRef {
                    pid: 1,
                    started: 10,
                },
                api: ProcRef {
                    pid: 2,
                    started: 11,
                },
                owner: Owner::App,
            }),
        };
        registry.write(&file).unwrap();
        assert_eq!(Registry::read(&file), registry);
        std::fs::write(&file, "{").unwrap();
        assert_eq!(Registry::read(&file), Registry::default());
    }

    #[test]
    fn this_test_process_is_not_an_iamule_child() {
        let me = proc_ref(std::process::id()).expect("this process exists");
        assert!(!alive(&me), "a test binary is not an iamule child");
        assert!(!kill(&me));
    }

    #[test]
    fn tokens_differ() {
        assert_ne!(new_token(), new_token());
        assert_eq!(new_token().len(), 16);
    }
}
