//! Importing a local GGUF into a piece store: one reader at a time across
//! processes (the `api` and the `serve` it launches would otherwise make a
//! slow disk seek between two readers) and a progress that is logged every few
//! seconds and left beside the store for `/api/status`, which may run in
//! another process than the import.

use std::cell::RefCell;
use std::fs::{self, File, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use anyhow::Result;
use serde::{Deserialize, Serialize};

const LOCK_FILE: &str = "import.lock";
const PROGRESS_FILE: &str = "import.progress";
/// How often the progress is logged and written; well under the minute the
/// issue allows without a line.
const REPORT_EVERY: Duration = Duration::from_secs(5);
/// How often a process waiting for the other reader says so.
const WAIT_REPORT_EVERY: Duration = Duration::from_secs(15);
/// A progress file not touched for this long belongs to a process that died.
/// Well over `REPORT_EVERY`, so a slow step does not make `importing` blink.
const STALE_SECS: u64 = 120;

/// What the import is doing, for the log and `/api/status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub model: String,
    /// `"verifying"` (hashing the copy once) or `"importing"` (cutting the pieces).
    pub phase: String,
    pub done: u64,
    pub total: u64,
    pub bytes_per_s: u64,
    pub updated: u64,
}

/// The step of the import that `advance` counts bytes of.
#[derive(Clone, Copy)]
pub enum Phase {
    Verifying,
    Importing,
}

struct Reporter {
    file: PathBuf,
    model: String,
    phase: &'static str,
    done: u64,
    total: u64,
    at: Instant,
    done_at: u64,
    speed: u64,
}

impl Reporter {
    fn report(&mut self) {
        let secs = self.at.elapsed().as_secs_f64();
        if secs > 0.0 {
            self.speed = ((self.done - self.done_at) as f64 / secs) as u64;
        }
        self.at = Instant::now();
        self.done_at = self.done;
        tracing::info!(
            "{} {} from the local copy: {:.1} / {:.1} GB, {:.0} MB/s",
            self.phase,
            self.model,
            self.done as f64 / 1e9,
            self.total as f64 / 1e9,
            self.speed as f64 / 1e6,
        );
        let snapshot = Snapshot {
            model: self.model.clone(),
            phase: self.phase.to_string(),
            done: self.done,
            total: self.total,
            bytes_per_s: self.speed,
            updated: crate::unix_now(),
        };
        // Whole or not at all: a reader in another process never sees half of it.
        if let Ok(json) = serde_json::to_vec(&snapshot) {
            let tmp = self.file.with_extension("tmp");
            if fs::write(&tmp, json).is_ok() {
                let _ = fs::rename(tmp, &self.file);
            }
        }
    }
}

thread_local! {
    /// The import this thread is making, if any: the hashing and the reads it
    /// does (`advance`) belong to it.
    static ACTIVE: RefCell<Option<Reporter>> = const { RefCell::new(None) };
}

/// Starts a step of the active import, with `total` bytes to go through.
pub(crate) fn phase(phase: Phase, total: u64) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(r) = active {
            r.phase = match phase {
                Phase::Verifying => "verifying",
                Phase::Importing => "importing",
            };
            (r.done, r.total, r.done_at, r.speed) = (0, total, 0, 0);
            r.report();
        }
    });
}

/// Counts `n` more bytes read in the active import, if there is one.
pub(crate) fn advance(n: u64) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(r) = active {
            r.done += n;
            if r.at.elapsed() >= REPORT_EVERY {
                r.report();
            }
        }
    });
}

/// The right to read the local copy of a model into the store at `dir`: held
/// while the import runs, so a second process (or thread) importing the same
/// model waits and then finds the pieces already there.
pub(crate) struct Import {
    /// Unlocks on drop, also if the process dies.
    _lock: Option<File>,
    progress: Option<PathBuf>,
}

impl Import {
    /// Waits for the other reader, if any, until `cancel` is set, and takes its
    /// place. A store folder that cannot hold the lock file is imported without it.
    pub(crate) fn begin(dir: &Path, model: &str, cancel: &AtomicBool) -> Result<Self> {
        let lock = crate::local_gguf::open_lock(&dir.join(LOCK_FILE)).ok();
        if let Some(lock) = &lock {
            let mut said = Instant::now();
            let mut waiting = false;
            loop {
                match lock.try_lock() {
                    Ok(()) => break,
                    Err(TryLockError::WouldBlock) => {
                        crate::local_gguf::go_on(cancel)?;
                        if !waiting || said.elapsed() >= WAIT_REPORT_EVERY {
                            tracing::info!(
                                "{model} is already being imported by another reader: waiting for it"
                            );
                            (waiting, said) = (true, Instant::now());
                        }
                        std::thread::sleep(Duration::from_millis(200));
                    }
                    // A file system without locks: no waiting, as without the file.
                    Err(TryLockError::Error(_)) => break,
                }
            }
        }
        let file = dir.join(PROGRESS_FILE);
        ACTIVE.set(Some(Reporter {
            file: file.clone(),
            model: model.to_string(),
            phase: "verifying",
            done: 0,
            total: 0,
            at: Instant::now(),
            done_at: 0,
            speed: 0,
        }));
        Ok(Self {
            _lock: lock,
            progress: Some(file),
        })
    }
}

impl Drop for Import {
    fn drop(&mut self) {
        ACTIVE.set(None);
        if let Some(file) = self.progress.take() {
            let _ = fs::remove_file(file);
        }
    }
}

/// The progress of an import running in the store at `dir` (in any process), if
/// its progress file is recent.
pub fn running(dir: &Path) -> Option<Snapshot> {
    let snapshot: Snapshot =
        serde_json::from_slice(&fs::read(dir.join(PROGRESS_FILE)).ok()?).ok()?;
    (crate::unix_now().saturating_sub(snapshot.updated) <= STALE_SECS).then_some(snapshot)
}
