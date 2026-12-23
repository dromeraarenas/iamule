//! A registry of everything this process transfers (model files, pieces asked of other
//! nodes, imports from a local copy, GPU libraries), for the Downloads screen.
//!
//! Each process keeps its own registry and, when told where, saves it to a small JSON
//! file so that another process (the API) can show it and a restart can say what was
//! interrupted. The registry never calls into the code that reports to it.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::unix_now;

/// What is transferred.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    File,
    Pieces,
    Import,
    Library,
}

/// What for.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum Purpose {
    Client,
    Serving,
    Draft,
    Libraries,
    /// A local GGUF copied into the piece store at start, which nobody asked for.
    Adopted,
}

/// Where the bytes come from.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    HuggingFace,
    Mirror,
    Peers,
    LocalCopy,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Queued,
    Downloading,
    Verifying,
    Done,
    Stopped,
}

impl State {
    /// Queued, downloading or verifying.
    pub fn running(self) -> bool {
        matches!(self, State::Queued | State::Downloading | State::Verifying)
    }
}

/// Why a transfer stopped.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    NoNetwork,
    Server,
    RetriesExhausted,
    NoSpace,
    Cancelled,
    Checksum,
    NotAllowed,
    Restarted,
    NodeStopped,
    Other,
}

/// The process that runs a transfer.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum By {
    Api,
    Node,
}

/// Why something is transferred; `detail` is free text such as "layers 12..18".
#[derive(Clone, Debug)]
pub struct Why {
    pub purpose: Purpose,
    pub detail: String,
    /// A download of the client part only: kept in the row, so that resuming it after a
    /// restart does not fetch the whole model.
    pub client_only: bool,
}

impl Why {
    pub fn new(purpose: Purpose, detail: impl Into<String>) -> Self {
        Self {
            purpose,
            detail: detail.into(),
            client_only: false,
        }
    }

    /// The default: files a client needs.
    pub fn client() -> Self {
        Self::new(Purpose::Client, "")
    }
}

/// Context marker: the retries of a download ran out after `0` attempts.
#[derive(Debug)]
pub struct Exhausted(pub u32);

impl fmt::Display for Exhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gave up after {} attempts", self.0)
    }
}

/// Context marker: the downloaded bytes failed their SHA-256.
#[derive(Debug)]
pub struct BadChecksum;

impl fmt::Display for BadChecksum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("checksum mismatch")
    }
}

impl std::error::Error for Exhausted {}
impl std::error::Error for BadChecksum {}

impl StopReason {
    /// The reason an error stands for, and the HTTP status if a server gave one.
    pub fn of(error: &anyhow::Error, cancelled: bool) -> (StopReason, Option<u16>) {
        if cancelled {
            return (StopReason::Cancelled, None);
        }
        let mut network = false;
        let mut status = None;
        for cause in error.chain() {
            if let Some(io) = cause.downcast_ref::<std::io::Error>() {
                if io.kind() == std::io::ErrorKind::StorageFull
                    || matches!(io.raw_os_error(), Some(112 | 28))
                {
                    return (StopReason::NoSpace, None);
                }
            } else if let Some(e) = cause.downcast_ref::<ureq::Error>() {
                match e {
                    ureq::Error::StatusCode(code) => status = status.or(Some(*code)),
                    other => network |= crate::models::is_network(other),
                }
            }
        }
        // The markers are added as context, so they are found by downcasting the error.
        if error.downcast_ref::<BadChecksum>().is_some() {
            return (StopReason::Checksum, None);
        }
        if let Some(code) = status {
            (StopReason::Server, Some(code))
        } else if network {
            (StopReason::NoNetwork, None)
        } else if error.downcast_ref::<Exhausted>().is_some() {
            (StopReason::RetriesExhausted, None)
        } else {
            (StopReason::Other, None)
        }
    }
}

/// What one other node gave in a download.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PeerRow {
    pub peer: String,
    pub pieces: u32,
    pub bytes: u64,
    pub bytes_per_s: u64,
    pub failed: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Row {
    pub id: u64,
    pub by: By,
    pub kind: Kind,
    pub purpose: Purpose,
    /// Catalogue id, "" if unknown.
    pub model: String,
    /// A file name, or "<n> pieces".
    pub name: String,
    pub detail: String,
    pub origin: Origin,
    pub host: String,
    pub state: State,
    pub done: u64,
    pub total: u64,
    pub bytes_per_s: u64,
    pub eta_s: Option<u64>,
    /// 1 while the first try runs.
    pub attempt: u32,
    pub reason: Option<StopReason>,
    pub http_status: Option<u16>,
    /// What went wrong, for a failure with no reason of its own: the root cause of the
    /// error, which names no path. Empty otherwise.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub error: String,
    pub peers: Vec<PeerRow>,
    pub peer_fallbacks: u32,
    /// Filled by the API only.
    pub resume: Option<String>,
    /// See [`Why::client_only`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub client_only: bool,
    /// Unix seconds.
    pub started: u64,
    pub updated: u64,
}

/// What this node gave to one other node.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct UploadRow {
    pub peer: String,
    pub bytes: u64,
    pub last: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Uploads {
    pub total: u64,
    pub peers: Vec<UploadRow>,
}

/// What a process saves for the others to read.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Saved {
    pub updated: u64,
    pub rows: Vec<Row>,
    pub uploads: Uploads,
}

/// The speed of a transfer is measured over this window.
const WINDOW: Duration = Duration::from_secs(10);
/// Bytes-only changes are saved at most this often.
const SAVE_EVERY: Duration = Duration::from_secs(1);
/// Speed samples are at least this far apart.
const SAMPLE_EVERY: Duration = Duration::from_millis(100);
/// Ended rows kept.
const KEEP_ENDED: usize = 100;
/// Peers listed in the uploads.
const MAX_UPLOAD_PEERS: usize = 50;

struct Entry {
    row: Row,
    samples: VecDeque<(Instant, u64)>,
}

struct Inner {
    by: By,
    next_id: u64,
    entries: Vec<Entry>,
    file: Option<PathBuf>,
    last_save: Option<Instant>,
    /// A save was skipped by the throttle and is still owed.
    dirty: bool,
    gave: HashMap<String, (u64, u64)>,
    gave_total: u64,
}

pub struct Transfers {
    inner: Arc<Mutex<Inner>>,
}

/// One running transfer. Dropping it without `done` or `stopped` stops it with `Other`.
pub struct Transfer {
    inner: Arc<Mutex<Inner>>,
    id: u64,
    ended: bool,
}

/// The registry of this process.
pub fn global() -> &'static Transfers {
    static GLOBAL: OnceLock<Transfers> = OnceLock::new();
    GLOBAL.get_or_init(|| Transfers::new(By::Node))
}

fn lock(inner: &Mutex<Inner>) -> MutexGuard<'_, Inner> {
    inner.lock().unwrap_or_else(|e| e.into_inner())
}

impl Inner {
    fn entry(&mut self, id: u64) -> Option<&mut Entry> {
        self.entries.iter_mut().find(|e| e.row.id == id)
    }

    /// Saves the registry; unless `force`, only if the last save is older than a second.
    fn save(&mut self, force: bool) {
        if self.file.is_none() {
            return;
        }
        let now = Instant::now();
        if !force
            && self
                .last_save
                .is_some_and(|t| now.duration_since(t) < SAVE_EVERY)
        {
            self.dirty = true;
            return;
        }
        self.last_save = Some(now);
        self.dirty = false;
        let saved = Saved {
            updated: unix_now(),
            rows: self.rows_at(now),
            uploads: self.uploads(),
        };
        if let (Some(file), Ok(text)) = (&self.file, serde_json::to_string(&saved)) {
            // A failed save only costs the other process a stale view.
            let _ = crate::write_atomic(file, &text);
        }
    }

    fn rows_at(&self, now: Instant) -> Vec<Row> {
        self.entries
            .iter()
            .rev()
            .map(|e| {
                let mut row = e.row.clone();
                if row.state.running() {
                    let speed = speed_at(&e.samples, now);
                    row.bytes_per_s = speed;
                    row.eta_s =
                        (speed > 0 && row.total > row.done && row.state == State::Downloading)
                            .then(|| (row.total - row.done).div_ceil(speed));
                } else {
                    row.bytes_per_s = 0;
                    row.eta_s = None;
                }
                row
            })
            .collect()
    }

    fn uploads(&self) -> Uploads {
        let mut peers: Vec<UploadRow> = self
            .gave
            .iter()
            .map(|(peer, (bytes, last))| UploadRow {
                peer: peer.clone(),
                bytes: *bytes,
                last: *last,
            })
            .collect();
        peers.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.peer.cmp(&b.peer)));
        peers.truncate(MAX_UPLOAD_PEERS);
        Uploads {
            total: self.gave_total,
            peers,
        }
    }

    fn insert(&mut self, row: Row) {
        // Starting the same transfer again replaces its ended row.
        // A pieces row is named by how many pieces are missing, which changes between
        // tries, so its name does not count.
        let same = |a: &Row| {
            (a.kind, &a.model, a.purpose) == (row.kind, &row.model, row.purpose)
                && if row.kind == Kind::Pieces {
                    a.detail == row.detail
                } else {
                    a.name == row.name
                }
        };
        self.entries
            .retain(|e| e.row.state.running() || !same(&e.row));
        self.entries.push(Entry {
            row,
            samples: VecDeque::new(),
        });
        self.prune();
    }

    /// Drops the oldest ended rows beyond `KEEP_ENDED`.
    fn prune(&mut self) {
        let mut excess = self
            .entries
            .iter()
            .filter(|e| !e.row.state.running())
            .count()
            .saturating_sub(KEEP_ENDED);
        self.entries.retain(|e| {
            let drop = excess > 0 && !e.row.state.running();
            excess -= usize::from(drop);
            !drop
        });
    }

    fn row(&mut self, kind: Kind, name: &str, model: &str, total: u64, why: &Why) -> Row {
        self.next_id += 1;
        let now = unix_now();
        Row {
            id: self.next_id,
            by: self.by,
            kind,
            purpose: why.purpose,
            model: model.to_string(),
            name: name.to_string(),
            detail: why.detail.clone(),
            origin: if kind == Kind::Import {
                Origin::LocalCopy
            } else {
                Origin::HuggingFace
            },
            host: String::new(),
            state: State::Queued,
            done: 0,
            total,
            bytes_per_s: 0,
            eta_s: None,
            attempt: 1,
            reason: None,
            http_status: None,
            error: String::new(),
            peers: Vec::new(),
            peer_fallbacks: 0,
            resume: None,
            client_only: why.client_only,
            started: now,
            updated: now,
        }
    }
}

/// Bytes per second over the last `WINDOW`; 0 if nothing arrived in it.
fn speed_at(samples: &VecDeque<(Instant, u64)>, now: Instant) -> u64 {
    let (Some(&(first_t, first)), Some(&(last_t, last))) = (samples.front(), samples.back()) else {
        return 0;
    };
    if now.saturating_duration_since(last_t) > WINDOW {
        return 0;
    }
    let secs = last_t.saturating_duration_since(first_t).as_secs_f64();
    if secs <= 0.0 {
        return 0;
    }
    (last.saturating_sub(first) as f64 / secs) as u64
}

impl Transfers {
    pub fn new(by: By) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                by,
                next_id: 0,
                entries: Vec::new(),
                file: None,
                last_save: None,
                dirty: false,
                gave: HashMap::new(),
                gave_total: 0,
            })),
        }
    }

    pub fn begin(&self, kind: Kind, name: &str, model: &str, total: u64, why: &Why) -> Transfer {
        let mut inner = lock(&self.inner);
        let row = inner.row(kind, name, model, total, why);
        let id = row.id;
        inner.insert(row);
        inner.save(true);
        Transfer {
            inner: self.inner.clone(),
            id,
            ended: false,
        }
    }

    /// A transfer that never started, with its reason (e.g. no disk space).
    pub fn refused(
        &self,
        kind: Kind,
        name: &str,
        model: &str,
        total: u64,
        why: &Why,
        reason: StopReason,
    ) {
        let mut inner = lock(&self.inner);
        let mut row = inner.row(kind, name, model, total, why);
        row.state = State::Stopped;
        row.reason = Some(reason);
        inner.insert(row);
        inner.save(true);
    }

    /// Drops the row `refused` left for `model` (named after it): the download is now
    /// accepted, and its own rows tell the rest.
    pub fn forget_refused(&self, model: &str) {
        lock(&self.inner).entries.retain(|e| {
            let r = &e.row;
            !(r.state == State::Stopped
                && r.reason == Some(StopReason::NoSpace)
                && r.model == model
                && r.name == model)
        });
    }

    /// Newest first, with the speeds of this moment.
    pub fn rows(&self) -> Vec<Row> {
        lock(&self.inner).rows_at(Instant::now())
    }

    #[cfg(test)]
    fn rows_at(&self, now: Instant) -> Vec<Row> {
        lock(&self.inner).rows_at(now)
    }

    /// Loads what `file` holds (rows left running become stopped as restarted), marks
    /// this registry as `by`, and saves to `file` from now on. A file that cannot be
    /// read or parsed is ignored.
    pub fn persist_to(&self, file: PathBuf, by: By) {
        let mut inner = lock(&self.inner);
        // Once per process: a node runs several rounds, and what it saved is its own.
        if inner.file.is_some() {
            return;
        }
        inner.by = by;
        if let Some(saved) = read_saved(&file) {
            for mut row in saved.rows.into_iter().rev() {
                if row.state.running() {
                    row.state = State::Stopped;
                    row.reason = Some(StopReason::Restarted);
                }
                row.by = by;
                row.bytes_per_s = 0;
                row.eta_s = None;
                inner.next_id = inner.next_id.max(row.id);
                inner.entries.push(Entry {
                    row,
                    samples: VecDeque::new(),
                });
            }
        }
        inner.file = Some(file);
        inner.save(true);
    }

    /// Bytes this node gave to `peer` (a short id).
    pub fn gave(&self, peer: &str, bytes: u64) {
        let mut inner = lock(&self.inner);
        inner.gave_total += bytes;
        let now = unix_now();
        match inner.gave.get_mut(peer) {
            Some(slot) => *slot = (slot.0 + bytes, now),
            None => {
                inner.gave.insert(peer.to_string(), (bytes, now));
            }
        }
        inner.save(false);
    }

    /// Saves what the throttle held back; the node calls it on each status cycle.
    pub fn flush(&self) {
        let mut inner = lock(&self.inner);
        if inner.dirty {
            inner.save(true);
        }
    }

    #[cfg(test)]
    pub fn uploads(&self) -> Uploads {
        lock(&self.inner).uploads()
    }
}

/// Saves this process's registry beside the status file, as `by`.
pub fn persist_beside(status_file: &Path, by: By) {
    let name = match by {
        By::Api => iamule_control::DOWNLOADS_API_FILE,
        By::Node => iamule_control::DOWNLOADS_NODE_FILE,
    };
    global().persist_to(iamule_control::beside(status_file, name), by);
}

/// What another process saved, or `None` if missing or unreadable.
pub fn read_saved(file: &Path) -> Option<Saved> {
    serde_json::from_str(&std::fs::read_to_string(file).ok()?).ok()
}

impl Transfer {
    fn with(&self, change: impl FnOnce(&mut Entry), force: bool) {
        let mut inner = lock(&self.inner);
        if let Some(entry) = inner.entry(self.id) {
            change(entry);
            entry.row.updated = unix_now();
            inner.save(force);
        }
    }

    pub fn origin(&self, origin: Origin, host: &str) {
        self.with(
            |e| {
                e.row.origin = origin;
                e.row.host = host.to_string();
            },
            true,
        );
    }

    /// Absolute bytes so far; the transfer is now downloading.
    pub fn advance(&self, done: u64) {
        self.advance_at(done, Instant::now());
    }

    pub(crate) fn advance_at(&self, done: u64, now: Instant) {
        let mut inner = lock(&self.inner);
        let Some(entry) = inner.entry(self.id) else {
            return;
        };
        // A change of state is saved at once; bytes alone are throttled.
        let state_changed = entry.row.state != State::Downloading;
        entry.row.state = State::Downloading;
        entry.row.done = if entry.row.total == 0 {
            done
        } else {
            done.min(entry.row.total)
        };
        entry.row.updated = unix_now();
        // `read` calls this very often: one sample per 100 ms is enough for the speed.
        match entry.samples.back_mut() {
            Some(last) if now.saturating_duration_since(last.0) < SAMPLE_EVERY => {
                *last = (now, done)
            }
            _ => entry.samples.push_back((now, done)),
        }
        while entry
            .samples
            .front()
            .is_some_and(|&(t, _)| now.saturating_duration_since(t) > WINDOW)
        {
            entry.samples.pop_front();
        }
        inner.save(state_changed);
    }

    /// Attempt number `attempt` (2 or more after a failure).
    pub fn retrying(&self, attempt: u32) {
        self.with(
            |e| {
                e.row.attempt = attempt;
                e.row.state = State::Queued;
                e.samples.clear();
            },
            true,
        );
    }

    pub fn verifying(&self) {
        self.with(|e| e.row.state = State::Verifying, true);
    }

    pub fn peers(&self, peers: Vec<PeerRow>, fallbacks: u32) {
        self.with(
            |e| {
                e.row.peers = peers;
                e.row.peer_fallbacks = fallbacks;
            },
            false,
        );
    }

    pub fn done(mut self) {
        self.ended = true;
        self.with(
            |e| {
                e.row.state = State::Done;
                e.row.done = e.row.total;
                e.row.reason = None;
            },
            true,
        );
        lock(&self.inner).prune();
    }

    pub fn stopped(mut self, reason: StopReason, http_status: Option<u16>) {
        self.ended = true;
        self.stop(reason, http_status);
    }

    /// Stops the transfer for the reason `error` stands for; a failure with no reason
    /// of its own keeps the root cause on the row, so the screen can say what happened.
    pub fn failed(self, error: &anyhow::Error) {
        let (reason, status) = StopReason::of(error, false);
        if reason == StopReason::Other {
            let cause = error.root_cause().to_string();
            self.with(|e| e.row.error = cause, false);
        }
        self.stopped(reason, status);
    }

    fn stop(&self, reason: StopReason, http_status: Option<u16>) {
        self.with(
            |e| {
                e.row.state = State::Stopped;
                e.row.reason = Some(reason);
                e.row.http_status = http_status;
            },
            true,
        );
        lock(&self.inner).prune();
    }
}

impl Drop for Transfer {
    fn drop(&mut self) {
        if !self.ended {
            self.stop(StopReason::Other, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique(name: &str) -> String {
        format!("{name}-{}", std::process::id())
    }

    fn client() -> Why {
        Why::client()
    }

    #[test]
    fn a_retry_of_the_pieces_replaces_the_stopped_row_whatever_its_count() {
        let reg = Transfers::new(By::Api);
        let why = client();
        reg.begin(Kind::Pieces, "12 pieces", "m", 100, &why)
            .stopped(StopReason::NoNetwork, None);
        reg.begin(Kind::Pieces, "7 pieces", "m", 70, &why);
        let rows = reg.rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].name, "7 pieces");
    }

    #[test]
    fn a_throttled_save_is_owed_until_flushed() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("t.json");
        let reg = Transfers::new(By::Node);
        reg.persist_to(file.clone(), By::Node);
        reg.gave("peer", 5);
        reg.gave("peer", 7);
        assert_eq!(read_saved(&file).unwrap().uploads.total, 0);
        reg.flush();
        assert_eq!(read_saved(&file).unwrap().uploads.total, 12);
    }

    #[test]
    fn a_new_transfer_is_queued_and_becomes_downloading_at_its_first_byte() {
        let reg = Transfers::new(By::Api);
        let t = reg.begin(Kind::File, "tokenizer.json", "qwen3-4b", 100, &client());
        let rows = reg.rows();
        assert_eq!(rows[0].state, State::Queued);
        assert_eq!(rows[0].attempt, 1);
        t.advance(10);
        let rows = reg.rows();
        assert_eq!(rows[0].state, State::Downloading);
        assert_eq!(rows[0].done, 10);
        assert!(reg.rows().iter().any(|r| r.state.running()));
    }

    #[test]
    fn the_speed_is_the_bytes_of_the_last_ten_seconds_and_the_eta_follows() {
        let reg = Transfers::new(By::Api);
        let total = 100 << 20;
        let t = reg.begin(Kind::File, "a.gguf", "m", total, &client());
        let t0 = Instant::now();
        t.advance_at(0, t0);
        t.advance_at(20 << 20, t0 + Duration::from_secs(4));
        let rows = reg.rows_at(t0 + Duration::from_secs(4));
        assert_eq!(rows[0].bytes_per_s, 5 << 20);
        assert_eq!(rows[0].eta_s, Some(16));
    }

    #[test]
    fn a_stalled_transfer_has_no_speed_and_no_eta() {
        let reg = Transfers::new(By::Api);
        let t = reg.begin(Kind::File, "a.gguf", "m", 100 << 20, &client());
        let t0 = Instant::now();
        t.advance_at(0, t0);
        t.advance_at(20 << 20, t0 + Duration::from_secs(4));
        let rows = reg.rows_at(t0 + Duration::from_secs(15));
        assert_eq!(rows[0].bytes_per_s, 0);
        assert_eq!(rows[0].eta_s, None);
    }

    #[test]
    fn the_percent_inputs_never_overflow() {
        let reg = Transfers::new(By::Api);
        let zero = reg.begin(Kind::File, "zero", "m", 0, &client());
        let t0 = Instant::now();
        zero.advance_at(0, t0);
        zero.advance_at(50, t0 + Duration::from_secs(1));
        let row = reg.rows_at(t0 + Duration::from_secs(1)).remove(0);
        assert_eq!(row.eta_s, None);
        let over = reg.begin(Kind::File, "over", "m", 100, &client());
        over.advance(150);
        let row = reg.rows().into_iter().find(|r| r.name == "over").unwrap();
        assert_eq!(row.done, 100);
    }

    #[test]
    fn done_and_stopped_end_the_activity_and_keep_the_row() {
        let reg = Transfers::new(By::Api);
        let t = reg.begin(Kind::File, "a", "m", 100, &client());
        t.advance(40);
        t.done();
        let rows = reg.rows();
        assert_eq!(rows[0].state, State::Done);
        assert_eq!(rows[0].done, 100);
        assert!(!reg.rows().iter().any(|r| r.state.running()));
        let t = reg.begin(Kind::File, "b", "m", 100, &client());
        t.stopped(StopReason::Server, Some(503));
        let rows = reg.rows();
        assert_eq!(rows[0].state, State::Stopped);
        assert_eq!(rows[0].reason, Some(StopReason::Server));
        assert_eq!(rows[0].http_status, Some(503));
    }

    #[test]
    fn a_dropped_transfer_is_stopped_with_other() {
        let reg = Transfers::new(By::Api);
        drop(reg.begin(Kind::File, "a", "m", 100, &client()));
        let rows = reg.rows();
        assert_eq!(rows[0].state, State::Stopped);
        assert_eq!(rows[0].reason, Some(StopReason::Other));
    }

    #[test]
    fn starting_the_same_transfer_again_replaces_its_ended_row() {
        let reg = Transfers::new(By::Api);
        reg.begin(Kind::File, "a", "m", 100, &client())
            .stopped(StopReason::NoNetwork, None);
        let _again = reg.begin(Kind::File, "a", "m", 100, &client());
        let rows = reg.rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].state, State::Queued);
    }

    #[test]
    fn only_the_hundred_newest_ended_rows_are_kept() {
        let reg = Transfers::new(By::Api);
        for n in 0..130 {
            reg.begin(Kind::File, &format!("f{n}"), "m", 1, &client())
                .done();
        }
        let rows = reg.rows();
        assert_eq!(rows.len(), 100);
        assert_eq!(rows[0].name, "f129");
        assert_eq!(rows[99].name, "f30");
    }

    #[test]
    fn a_refused_transfer_shows_its_reason() {
        let reg = Transfers::new(By::Api);
        reg.refused(Kind::File, "m.gguf", "m", 9, &client(), StopReason::NoSpace);
        let rows = reg.rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].state, State::Stopped);
        assert_eq!(rows[0].reason, Some(StopReason::NoSpace));
        assert_eq!(rows[0].done, 0);
    }

    fn reason_of(e: anyhow::Error) -> (StopReason, Option<u16>) {
        StopReason::of(&e, false)
    }

    #[test]
    fn a_cancel_wins_over_any_error() {
        let e = anyhow::Error::new(ureq::Error::StatusCode(500));
        assert_eq!(StopReason::of(&e, true), (StopReason::Cancelled, None));
    }

    #[test]
    fn a_full_disk_is_no_space() {
        for code in [112, 28] {
            let e = anyhow::Error::new(std::io::Error::from_raw_os_error(code)).context("writing");
            assert_eq!(reason_of(e), (StopReason::NoSpace, None));
        }
    }

    #[test]
    fn a_status_code_is_a_server_reason_with_its_code() {
        let e = anyhow::Error::new(ureq::Error::StatusCode(404));
        assert_eq!(reason_of(e), (StopReason::Server, Some(404)));
    }

    #[test]
    fn an_unreachable_host_is_no_network() {
        let e = anyhow::Error::new(ureq::Error::HostNotFound).context(Exhausted(5));
        assert_eq!(reason_of(e), (StopReason::NoNetwork, None));
    }

    #[test]
    fn retries_that_ran_out_without_a_known_cause_say_so() {
        let e = anyhow::anyhow!("x").context(Exhausted(5));
        assert_eq!(reason_of(e), (StopReason::RetriesExhausted, None));
    }

    #[test]
    fn a_bad_checksum_is_told_apart() {
        let e = anyhow::Error::new(BadChecksum).context("verifying");
        assert_eq!(reason_of(e), (StopReason::Checksum, None));
    }

    #[test]
    fn anything_else_is_other() {
        assert_eq!(
            reason_of(anyhow::anyhow!("boom")),
            (StopReason::Other, None)
        );
    }

    #[test]
    fn what_is_saved_comes_back_and_what_was_running_is_marked_restarted() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("d.json");
        let a = Transfers::new(By::Api);
        a.persist_to(file.clone(), By::Api);
        a.begin(Kind::File, "done.json", "m", 10, &client()).done();
        let running = a.begin(Kind::File, "running.gguf", "m", 100, &client());
        running.advance(40);
        let b = Transfers::new(By::Api);
        b.persist_to(file, By::Api);
        let rows = b.rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].name, "running.gguf");
        assert_eq!(rows[0].state, State::Stopped);
        assert_eq!(rows[0].reason, Some(StopReason::Restarted));
        assert_eq!(rows[0].done, 40);
        assert!(!b.rows().iter().any(|r| r.state.running()));
        // The ids of new rows never collide with the loaded ones.
        let t = b.begin(Kind::File, "new", "m", 1, &client());
        assert!(b.rows().iter().filter(|r| r.id == 3).count() == 1);
        drop(t);
    }

    #[test]
    fn a_corrupt_file_is_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("d.json");
        std::fs::write(&file, "{not json").unwrap();
        let reg = Transfers::new(By::Api);
        reg.persist_to(file.clone(), By::Api);
        assert!(reg.rows().is_empty());
        reg.begin(Kind::File, "a", "m", 1, &client()).done();
        assert_eq!(read_saved(&file).unwrap().rows.len(), 1);
    }

    #[test]
    fn a_missing_folder_does_not_panic() {
        let dir = tempfile::tempdir().unwrap();
        let reg = Transfers::new(By::Api);
        reg.persist_to(dir.path().join("no").join("such").join("d.json"), By::Api);
        reg.begin(Kind::File, "a", "m", 1, &client()).done();
        assert_eq!(reg.rows().len(), 1);
    }

    #[test]
    fn bytes_only_changes_are_saved_at_most_once_a_second() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("d.json");
        let reg = Transfers::new(By::Api);
        reg.persist_to(file.clone(), By::Api);
        let t = reg.begin(Kind::File, "a", unique("m").as_str(), 100, &client());
        t.advance(10);
        t.advance(20);
        // The first advance changed the state (saved); the second only the bytes.
        assert_eq!(read_saved(&file).unwrap().rows[0].done, 10);
        t.done();
        assert_eq!(read_saved(&file).unwrap().rows[0].done, 100);
    }

    #[test]
    fn uploads_add_up_per_peer_and_in_total() {
        let reg = Transfers::new(By::Node);
        reg.gave("12D3abcd", 10);
        reg.gave("12D3abcd", 10);
        reg.gave("12D3other", 5);
        let uploads = reg.uploads();
        assert_eq!(uploads.total, 25);
        assert_eq!(uploads.peers[0].peer, "12D3abcd");
        assert_eq!(uploads.peers[0].bytes, 20);
    }

    #[test]
    fn the_saved_file_has_no_absolute_path() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("d.json");
        let reg = Transfers::new(By::Api);
        reg.persist_to(file.clone(), By::Api);
        reg.begin(Kind::File, "a.gguf", "m", 1, &client()).done();
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(!text.contains(":\\") && !text.contains("/home"));
        assert!(!text.contains(&dir.path().display().to_string()));
    }
}
