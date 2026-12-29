//! The review of the models the person already has, with the node on the network.

use std::collections::HashSet;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use iamule_control::{Idle, Startup};
use serde::{Deserialize, Serialize};
use tokio::task::JoinHandle;
use tracing::warn;

use crate::ladder::{ALL_RUNGS, Ceiling, Ladder};
use crate::local_gguf::{Shelf, Stopped, open_lock};
use crate::peers::PeerTable;
use crate::store::PieceStore;

pub(crate) const REVIEW_FILE: &str = "iamule-review.json";
/// How often the progress is written and the order of the review looked at.
pub(crate) const EVERY: Duration = Duration::from_secs(2);
/// A progress not written for this long belongs to a process that died.
const STALE_SECS: u64 = 120;

/// How far the review is, for the app.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reviewing {
    pub done: u64,
    pub total: u64,
    pub updated: u64,
}

/// Where the progress of the node whose status is in `status_file` is written.
pub(crate) fn progress_file(status_file: &Path) -> PathBuf {
    iamule_control::beside(status_file, REVIEW_FILE)
}

/// The right to write `progress`, held while a review runs: `None` if another
/// process has it.
fn owner_lock(progress: &Path) -> Option<File> {
    let lock = open_lock(&progress.with_extension("lock")).ok()?;
    lock.try_lock().ok()?;
    Some(lock)
}

/// Removes the progress a node killed in mid review left beside `status_file`,
/// unless a review of another process is writing it.
pub(crate) fn clear_orphan(status_file: &Path) {
    let progress = progress_file(status_file);
    if let Some(_owner) = owner_lock(&progress) {
        let _ = fs::remove_file(progress);
    }
}

/// `None` if there is no review, or nobody wrote in the last two minutes.
pub(crate) fn reviewing(status_file: &Path) -> Option<Reviewing> {
    let text = fs::read(progress_file(status_file)).ok()?;
    let reviewing: Reviewing = serde_json::from_slice(&text).ok()?;
    (crate::unix_now().saturating_sub(reviewing.updated) <= STALE_SECS).then_some(reviewing)
}

/// What a review goes through.
pub(crate) struct Review {
    /// The stores to review, by rung (a single one for a node of one model).
    pub stores: Vec<Arc<PieceStore>>,
    pub shelf: Shelf,
    /// The ladder, what it accepts and the rung served now; `None` for a node of
    /// one model.
    pub ladder: Option<(Ladder, Arc<AtomicU8>, Arc<AtomicUsize>)>,
    /// How far up a node that asks first may go: told what each copy turns out to be.
    pub ceiling: Option<Arc<Ceiling>>,
    /// [`EVERY`], but in tests.
    pub every: Duration,
    /// Beside the status file.
    pub progress: PathBuf,
}

/// Stops the review, and removes its progress, when the round ends.
pub(crate) struct Running {
    stop: Arc<Mutex<Stop>>,
    progress: PathBuf,
    /// Released after the progress is removed.
    _owner: Option<File>,
    /// For tests to wait for.
    #[cfg(test)]
    pub task: Option<JoinHandle<()>>,
}

/// What `Running` says to its task. The progress is written and removed under
/// the same lock, so none is left behind.
#[derive(Default)]
struct Stop {
    over: bool,
    /// Stops the reading under way.
    reading: Arc<AtomicBool>,
    /// The rung being read, and how often the order was looked at, for tests.
    #[cfg(test)]
    at: usize,
    #[cfg(test)]
    looks: u64,
    /// Makes the look panic.
    #[cfg(test)]
    breaks: bool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl Drop for Running {
    fn drop(&mut self) {
        let mut stop = lock(&self.stop);
        stop.over = true;
        stop.reading.store(true, Ordering::Relaxed);
        let _ = fs::remove_file(&self.progress);
    }
}

/// The next to review among `pending`: the one `wanted`, else the least capable.
fn next(pending: &[usize], wanted: Option<usize>) -> Option<usize> {
    wanted
        .filter(|rung| pending.contains(rung))
        .or_else(|| pending.iter().copied().max())
}

impl Review {
    /// Starts it in the background. `None` if there is nothing to review.
    pub fn start(self, peers: Arc<Mutex<PeerTable>>) -> Option<Running> {
        if self.stores.iter().all(|store| store.has_node_pieces()) {
            self.close();
            return None;
        }
        let stop = Arc::default();
        let progress = self.progress.clone();
        let _owner = owner_lock(&progress);
        let _task: JoinHandle<()> = tokio::spawn(self.run(Arc::clone(&stop), peers));
        Some(Running {
            stop,
            progress,
            _owner,
            #[cfg(test)]
            task: Some(_task),
        })
    }

    async fn run(self, stop: Arc<Mutex<Stop>>, peers: Arc<Mutex<PeerTable>>) {
        let started = self.shelf.done.load(Ordering::Relaxed);
        let done = || {
            let now = self.shelf.done.load(Ordering::Relaxed);
            now.saturating_sub(started)
        };
        let mut pending: Vec<usize> = (0..self.stores.len()).collect();
        // The rungs that already made the review drop what it was reading.
        let mut jumped = HashSet::new();
        let mut said = false;
        loop {
            let left;
            (pending, left) = self.look(pending, &stop).await;
            let total = done() + left;
            if !said && !pending.is_empty() && self.accepts_nothing() {
                lock(&peers).set_startup(Startup::Reviewing);
                said = true;
            }
            let Some(rung) = next(&pending, self.wanted(&peers)) else {
                break;
            };
            let cancel = {
                let mut stop = lock(&stop);
                if stop.over {
                    return;
                }
                stop.reading = Arc::default();
                #[cfg(test)]
                {
                    stop.at = rung;
                }
                stop.reading.clone()
            };
            let reading = cancel.clone();
            let (store, shelf) = (self.stores[rung].clone(), self.shelf.clone());
            let mut read = tokio::task::spawn_blocking(move || store.review(&shelf, &reading));
            let mut tick = tokio::time::interval(self.every);
            let reviewed = loop {
                tokio::select! {
                    reviewed = &mut read => break reviewed,
                    _ = tick.tick() => {
                        self.report(&stop, done(), total);
                        if let Some(wanted) = self.wanted(&peers)
                            && wanted != rung
                            && pending.contains(&wanted)
                            && jumped.insert(wanted)
                        {
                            cancel.store(true, Ordering::Relaxed);
                        }
                        #[cfg(test)]
                        {
                            lock(&stop).looks += 1;
                        }
                    }
                }
            };
            match reviewed.map_err(anyhow::Error::from).and_then(|r| r) {
                Ok(whole) => {
                    if whole {
                        self.accept(rung);
                    } else {
                        self.reject(rung);
                    }
                    pending.retain(|&other| other != rung);
                }
                // Cut for another, or for good: it stays pending.
                Err(e) if e.is::<Stopped>() => {}
                Err(e) => {
                    let model = &self.stores[rung].manifest().model;
                    warn!("could not review the local copy of {model}: {e:#}");
                    self.reject(rung);
                    pending.retain(|&other| other != rung);
                }
            }
        }
        let stop = lock(&stop);
        if stop.over {
            return;
        }
        self.close();
        let _ = fs::remove_file(&self.progress);
        if self.accepts_nothing() {
            lock(&peers).set_startup(Startup::Nothing {
                why: Idle::NoDownload,
            });
        }
    }

    /// Nothing is left to read, even if a look failed and left rungs unsaid: no
    /// rung waits for a copy any more.
    fn close(&self) {
        for rung in 0..self.stores.len() {
            self.reject(rung);
        }
    }

    /// Those of `pending` there is still something to review of, and the bytes
    /// that would be read for them. One whose pieces are all there by now (another
    /// process linked them) is accepted.
    #[cfg_attr(not(test), allow(unused_variables))]
    async fn look(&self, pending: Vec<usize>, stop: &Mutex<Stop>) -> (Vec<usize>, u64) {
        let (stores, shelf) = (self.stores.clone(), self.shelf.clone());
        #[cfg(test)]
        let breaks = lock(stop).breaks;
        let looked = tokio::task::spawn_blocking(move || {
            #[cfg(test)]
            assert!(!breaks, "a look broken by a test");
            pending
                .into_iter()
                .map(|rung| {
                    let store = &stores[rung];
                    let whole = store.has_node_pieces();
                    (rung, whole, store.local_candidate(&shelf))
                })
                .collect::<Vec<_>>()
        })
        .await
        .unwrap_or_default();
        let (mut pending, mut left) = (Vec::new(), 0);
        for (rung, whole, candidate) in looked {
            if whole {
                self.accept(rung);
            } else if let Some(bytes) = candidate {
                pending.push(rung);
                left += bytes;
            } else {
                self.reject(rung);
            }
        }
        (pending, left)
    }

    /// The rung the node serves, or before it chooses the one most others announce.
    fn wanted(&self, peers: &Mutex<PeerTable>) -> Option<usize> {
        let (ladder, _, current) = self.ladder.as_ref()?;
        match current.load(Ordering::Relaxed) {
            usize::MAX => {
                let offers = lock(peers).offers(ladder);
                let announced = ladder.most_announced(&offers, None, ALL_RUNGS);
                announced.map(|(rung, _)| rung)
            }
            rung => Some(rung),
        }
    }

    fn accept(&self, rung: usize) {
        if let Some((_, accepts, _)) = &self.ladder {
            accepts.fetch_or(1 << rung, Ordering::Relaxed);
        }
        if let Some(ceiling) = &self.ceiling {
            ceiling.reviewed(rung, true);
        }
    }

    /// There is no copy to be had of `rung`.
    fn reject(&self, rung: usize) {
        if let Some(ceiling) = &self.ceiling {
            ceiling.reviewed(rung, false);
        }
    }

    /// Whether the node has a ladder and accepts no rung of it yet.
    fn accepts_nothing(&self) -> bool {
        (self.ladder.as_ref()).is_some_and(|(_, a, _)| a.load(Ordering::Relaxed) == 0)
    }

    fn report(&self, stop: &Mutex<Stop>, done: u64, total: u64) {
        let reviewing = Reviewing {
            done,
            total,
            updated: crate::unix_now(),
        };
        let stop = lock(stop);
        if stop.over {
            return;
        }
        let written = serde_json::to_string(&reviewing)
            .map_err(anyhow::Error::from)
            .and_then(|text| iamule_control::write_atomic(&self.progress, &text));
        if let Err(e) = written {
            warn!("could not write the progress of the review: {e:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use iamule_model::testing::{tiny_mla_gguf, tiny_moe_gguf};
    use sha2::{Digest, Sha256};
    use tokio::time::timeout;

    use super::*;
    use crate::ladder::Rung;
    use crate::local_import::Import;
    use crate::manifest::{SourceFormat, SourceSpec, generate};
    use crate::models::ModelId;

    #[test]
    fn the_wanted_model_goes_first_and_then_the_least_capable() {
        assert_eq!(next(&[0, 1, 2], Some(1)), Some(1));
        assert_eq!(next(&[0, 2], Some(1)), Some(2));
        assert_eq!(next(&[0, 1, 2], None), Some(2));
        assert_eq!(next(&[], Some(1)), None);
    }

    /// A store of the model in `gguf`, its pieces in `dir`; its source is nowhere.
    fn store_of(dir: &Path, name: &str, gguf: &[u8]) -> Arc<PieceStore> {
        let path = dir.join(name);
        fs::write(&path, gguf).unwrap();
        let sha256 = crate::models::hex_of(Sha256::new().chain_update(gguf));
        let source = SourceSpec {
            path: &path,
            format: SourceFormat::Gguf,
            url: "http://127.0.0.1:1/model.gguf".into(),
            name: String::new(),
            sha256,
        };
        let manifest = Box::leak(Box::new(generate(name, &[source]).unwrap()));
        let pieces = dir.join(format!("{name}.pieces"));
        Arc::new(PieceStore::open(pieces, manifest).unwrap())
    }

    /// Two models, with a library holding another file of the size of the first
    /// and an exact copy of the second, reviewed by a node that accepts nothing.
    struct Fixture {
        dir: tempfile::TempDir,
        library: tempfile::TempDir,
        accepts: Arc<AtomicU8>,
        ceiling: Arc<Ceiling>,
    }

    impl Fixture {
        fn new() -> (Self, Review) {
            let (dir, library) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
            let (top, bottom) = (tiny_mla_gguf(), tiny_moe_gguf());
            let stores = vec![
                store_of(dir.path(), "top.gguf", &top),
                store_of(dir.path(), "bottom.gguf", &bottom),
            ];
            let mut other = top;
            *other.last_mut().unwrap() ^= 0xFF;
            fs::write(library.path().join("other"), other).unwrap();
            fs::write(library.path().join("exact"), bottom).unwrap();
            let rung = |id, name: &str| Rung {
                id,
                name: name.into(),
                need: 1,
                cache_reserve: 0,
                coordinator: 0,
            };
            let ladder = Ladder {
                rungs: vec![
                    rung(ModelId::Glm47Flash, "top.gguf"),
                    rung(ModelId::Qwen3_4b, "bottom.gguf"),
                ],
            };
            let accepts = Arc::new(AtomicU8::new(0));
            let shelf = Shelf {
                roots: vec![fs::canonicalize(library.path()).unwrap()],
                own: Some(dir.path().join("own")),
                done: Arc::default(),
            };
            // As a node that has neither on disk starts: both copies to be read.
            let ceiling = Arc::new(Ceiling::new(usize::MAX, 0b11));
            let review = Review {
                ceiling: Some(ceiling.clone()),
                every: Duration::from_millis(20),
                stores,
                shelf,
                ladder: Some((
                    ladder,
                    accepts.clone(),
                    Arc::new(AtomicUsize::new(usize::MAX)),
                )),
                progress: progress_file(&dir.path().join("identity.status")),
            };
            (
                Self {
                    dir,
                    library,
                    accepts,
                    ceiling,
                },
                review,
            )
        }
    }

    async fn ends(task: JoinHandle<()>, within: Duration) {
        timeout(within, task)
            .await
            .expect("the review ends")
            .unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_review_accepts_what_it_finds() {
        let (fx, review) = Fixture::new();
        let progress = review.progress.clone();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let mut running = review.start(peers.clone()).unwrap();
        ends(running.task.take().unwrap(), Duration::from_secs(60)).await;
        assert_eq!(fx.accepts.load(Ordering::Relaxed), 0b10);
        assert_eq!(
            fx.ceiling.get(),
            1,
            "the other file of the top size is no reason to go up"
        );
        assert!(!progress.exists());
        assert!(fx.library.path().join("exact.verified").is_file());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_review_stops_with_the_round() {
        let (fx, review) = Fixture::new();
        let (progress, done) = (review.progress.clone(), review.shelf.done.clone());
        let lock = crate::local_gguf::review_lock(&fx.dir.path().join("own")).unwrap();
        lock.lock().unwrap();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let mut running = review.start(peers.clone()).unwrap();
        let task = running.task.take().unwrap();
        timeout(Duration::from_secs(10), async {
            while !progress.exists() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the progress is written while it waits");
        assert_eq!(
            super::lock(&peers).startup(),
            Some(&Startup::Reviewing),
            "nothing to serve until one is done"
        );
        drop(running);
        ends(task, Duration::from_secs(2)).await;
        assert!(!progress.exists());
        lock.unlock().unwrap();
        assert_eq!(done.load(Ordering::Relaxed), 0);
    }

    /// Until `rungs` are accepted.
    async fn accepted(fx: &Fixture, rungs: u8) {
        timeout(Duration::from_secs(10), async {
            while fx.accepts.load(Ordering::Relaxed) != rungs {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            let got = fx.accepts.load(Ordering::Relaxed);
            panic!("accepted {got:#b}, not {rungs:#b}")
        });
    }

    /// Holds the store of `rung`: its review waits there once it has the copy.
    fn hold(review: &Review, rung: usize) -> Import {
        let store = &review.stores[rung];
        let never = AtomicBool::new(false);
        Import::begin(store.dir(), "another reader", &never).unwrap()
    }

    /// Until `is` says so of what the review is doing.
    async fn until(running: &Running, is: impl Fn(&Stop) -> bool) {
        timeout(Duration::from_secs(60), async {
            while !is(&super::lock(&running.stop)) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the review gets there");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_review_leaves_what_it_reads_for_the_wanted_model() {
        let (fx, review) = Fixture::new();
        fs::write(fx.library.path().join("exact-top"), tiny_mla_gguf()).unwrap();
        let (top, bottom) = (hold(&review, 0), hold(&review, 1));
        let current = review.ladder.as_ref().unwrap().2.clone();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let mut running = review.start(peers).unwrap();
        // It is at the least capable one when the node turns to the other.
        until(&running, |stop| stop.looks > 0).await;
        assert_eq!(super::lock(&running.stop).at, 1);
        current.store(0, Ordering::Relaxed);
        until(&running, |stop| stop.at == 0).await;
        drop(top);
        accepted(&fx, 0b01).await;
        assert_eq!(fx.ceiling.get(), 0);
        drop(bottom);
        // The one left is still to be done.
        accepted(&fx, 0b11).await;
        ends(running.task.take().unwrap(), Duration::from_secs(10)).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_wanted_model_cuts_the_reading_only_once() {
        let (fx, review) = Fixture::new();
        fs::write(fx.library.path().join("exact-top"), tiny_mla_gguf()).unwrap();
        let (_top, bottom) = (hold(&review, 0), hold(&review, 1));
        let current = review.ladder.as_ref().unwrap().2.clone();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let running = review.start(peers).unwrap();
        until(&running, |stop| stop.looks > 0).await;
        for rung in [0, 1] {
            current.store(rung, Ordering::Relaxed);
            until(&running, |stop| stop.at == rung).await;
        }
        // Rung 0 had its turn to jump: looked at again and again, rung 1 goes on.
        current.store(0, Ordering::Relaxed);
        let seen = super::lock(&running.stop).looks;
        until(&running, |stop| stop.looks > seen + 3).await;
        assert_eq!(super::lock(&running.stop).at, 1);
        drop(bottom);
        accepted(&fx, 0b10).await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn copies_gone_before_their_turn_leave_the_ceiling_free() {
        let (fx, review) = Fixture::new();
        for name in ["other", "exact"] {
            fs::remove_file(fx.library.path().join(name)).unwrap();
        }
        let mut running = review
            .start(Arc::new(Mutex::new(PeerTable::new())))
            .unwrap();
        ends(running.task.take().unwrap(), Duration::from_secs(60)).await;
        assert_eq!(fx.ceiling.get(), usize::MAX);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_review_that_finds_nothing_says_there_is_nothing_to_serve() {
        let (fx, review) = Fixture::new();
        fs::remove_file(fx.library.path().join("exact")).unwrap();
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        let mut running = review.start(peers.clone()).unwrap();
        ends(running.task.take().unwrap(), Duration::from_secs(60)).await;
        assert_eq!(fx.accepts.load(Ordering::Relaxed), 0);
        assert_eq!(fx.ceiling.get(), usize::MAX, "nothing to hold it down");
        assert_eq!(
            super::lock(&peers).startup(),
            Some(&Startup::Nothing {
                why: Idle::NoDownload
            })
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_progress_of_a_dead_process_is_removed_and_of_a_live_one_kept() {
        let (fx, review) = Fixture::new();
        let status = fx.dir.path().join("identity.status");
        let progress = progress_file(&status);
        fs::write(&progress, "left by a killed node").unwrap();
        clear_orphan(&status);
        assert!(!progress.exists());
        let held = hold(&review, 1);
        let running = review
            .start(Arc::new(Mutex::new(PeerTable::new())))
            .unwrap();
        fs::write(&progress, "being written").unwrap();
        clear_orphan(&status);
        assert!(progress.exists());
        drop((running, held));
    }

    /// On this thread the review runs only once awaited, after it is told to break.
    #[tokio::test]
    async fn a_look_that_fails_leaves_no_rung_waiting() {
        let (fx, review) = Fixture::new();
        let mut running = review
            .start(Arc::new(Mutex::new(PeerTable::new())))
            .unwrap();
        super::lock(&running.stop).breaks = true;
        ends(running.task.take().unwrap(), Duration::from_secs(60)).await;
        assert_eq!(fx.ceiling.get(), usize::MAX);
    }

    #[test]
    fn a_review_with_nothing_to_read_leaves_no_rung_waiting() {
        let (fx, review) = Fixture::new();
        for (store, name) in review.stores.iter().zip(["top.gguf", "bottom.gguf"]) {
            store.import_file(&fx.dir.path().join(name)).unwrap();
        }
        let peers = Arc::new(Mutex::new(PeerTable::new()));
        assert!(review.start(peers).is_none());
        assert_eq!(fx.ceiling.get(), usize::MAX);
    }

    #[test]
    fn old_progress_is_no_progress() {
        let dir = tempfile::tempdir().unwrap();
        let status = dir.path().join("identity.status");
        assert_eq!(reviewing(&status), None);
        let written = |ago: u64| {
            let progress = Reviewing {
                done: 1,
                total: 2,
                updated: crate::unix_now() - ago,
            };
            let text = serde_json::to_string(&progress).unwrap();
            fs::write(progress_file(&status), text).unwrap();
        };
        written(121);
        assert_eq!(reviewing(&status), None);
        written(0);
        assert_eq!(reviewing(&status).map(|r| (r.done, r.total)), Some((1, 2)));
    }
}
