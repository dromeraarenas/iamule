//! Getting the next model of the ladder ready while the node goes on serving the one
//! it has: its headers, the pieces it will take and those to coordinate it. Then it
//! says when to let go of the old one (`handover`).

use std::collections::BTreeSet;
use std::path::Path;

use iamule_control::Level;

use super::handover::{Handover, RunsWithout};
use super::*;
use crate::models::ModelFile;
use crate::own_peers::scope_of;
use crate::peers::served_only;

/// What a task of a preparation brought.
pub(super) enum Done {
    Headers(Arc<Layout>),
    Pieces,
}

/// A task's result, with the cancel flag it was given.
pub(super) type Reported = (Arc<AtomicBool>, Result<Done>);

/// A gap between two samples this long means the PC was not running.
const SAMPLE_GAP: Duration = Duration::from_secs(30);
/// How long a rung whose model did not run is not accepted.
const FAILED_FOR: Duration = Duration::from_secs(3600);

/// The model left by a change, kept on disk until the new one runs.
pub(super) struct Fallback {
    model: String,
    /// The rung changed to.
    rung: usize,
    pub(super) store: Arc<PieceStore>,
    layout: Arc<Layout>,
    /// Since when neither model runs.
    broken_since: Option<Instant>,
}

/// The next model on its way. Dropping it stops what it was fetching; the pieces
/// stored stay.
pub(super) struct Preparation {
    pub(super) rung: usize,
    served: Served,
    reports: mpsc::UnboundedSender<Reported>,
    /// Stops the task under way, and tells its report from any other.
    pub(super) cancel: Arc<AtomicBool>,
    /// Held while pieces are fetched: a fetch that replaces another starts once that
    /// one stopped, so no piece is fetched twice.
    pub(super) fetching: Arc<Mutex<()>>,
    busy: bool,
    /// Whether it said that nothing of it falls to this node.
    said_idle: bool,
    /// After a failed task, the next one waits for this.
    due: Instant,
    layout: Option<Arc<Layout>>,
    /// The files to coordinate it, if it is a model of the catalogue.
    files: Vec<ModelFile<'static>>,
    /// The pieces to coordinate it.
    coordinating: Vec<PieceId>,
    /// The pieces it needs on disk before the change: those it takes and those to
    /// coordinate it, which would otherwise come with the first question. None
    /// before its headers are read.
    pieces: BTreeSet<PieceId>,
    /// The bytes of `pieces`.
    total_bytes: u64,
    /// When it last chose what to take.
    chose: Option<Instant>,
    /// What it will take in RAM; nothing until chosen, or if nothing is left for it.
    pub(super) want: Holdings,
    /// Since when all it takes, and all to coordinate, is on disk.
    ready: Option<Instant>,
}

impl Drop for Preparation {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Preparation {
    pub(super) fn new(
        rung: usize,
        served: Served,
        reports: mpsc::UnboundedSender<Reported>,
    ) -> Self {
        let (files, mut coordinating) = (parts_of(&served.manifest.model))
            .and_then(Result::ok)
            .unwrap_or_default();
        coordinating.extend(client::embedding_pieces(served.manifest));
        Self {
            rung,
            files,
            coordinating,
            pieces: BTreeSet::new(),
            total_bytes: 0,
            chose: None,
            want: Holdings {
                model: served.manifest.model.clone(),
                ..Default::default()
            },
            served,
            reports,
            cancel: Arc::default(),
            fetching: Arc::default(),
            busy: false,
            said_idle: false,
            due: Instant::now(),
            layout: None,
            ready: None,
        }
    }

    /// Runs `work` off the event loop and reports what it brings.
    fn spawn(&mut self, work: impl FnOnce() -> Result<Done> + Send + 'static) {
        self.busy = true;
        let (cancel, reports) = (self.cancel.clone(), self.reports.clone());
        let task = tokio::task::spawn_blocking(work);
        tokio::spawn(async move {
            // A task that panics reports too.
            let done = task.await.map_err(anyhow::Error::from).and_then(|d| d);
            let _ = reports.send((cancel, done));
        });
    }

    pub(super) fn read_headers(&mut self, now: Instant) {
        if self.layout.is_some() || self.busy || now < self.due {
            return;
        }
        let (store, manifest) = (self.served.store.clone(), self.served.manifest);
        self.spawn(move || {
            let layout = manifest.layout(&store.headers()?)?;
            Ok(Done::Headers(Arc::new(layout)))
        });
    }

    /// Takes `want` instead of what it was after, if its pieces differ.
    pub(super) fn take(&mut self, layout: &Layout, want: Holdings) -> bool {
        if choose::pieces(layout, &want) == choose::pieces(layout, &self.want) {
            return false;
        }
        self.cancel.store(true, Ordering::Relaxed);
        self.cancel = Arc::default();
        self.busy = false;
        self.ready = None;
        self.want = want;
        self.chose = Some(Instant::now());
        self.list_pieces(layout);
        true
    }

    /// Whether it chose something less than `wait` before `now`: announcements that
    /// keep changing do not make it give up one download for another each time.
    pub(super) fn just_chose(&self, now: Instant, wait: Duration) -> bool {
        !self.want.tramos.is_empty()
            && (self.chose).is_some_and(|at| now.saturating_duration_since(at) < wait)
    }

    fn list_pieces(&mut self, layout: &Layout) {
        let mut pieces = choose::pieces(layout, &self.want);
        pieces.extend(self.coordinating.iter().copied());
        let bytes = pieces
            .iter()
            .filter_map(|id| self.served.store.piece_len(id));
        self.total_bytes = bytes.sum();
        self.pieces = pieces;
    }

    pub(super) fn fetch(&mut self, download: Download, peers: Option<Arc<dyn PeerPieces>>) {
        let pieces = self.pieces.clone();
        let served = self.served.clone();
        let (cancel, fetching) = (self.cancel.clone(), self.fetching.clone());
        let why = Why::new(Purpose::Serving, serving_detail(&self.want));
        self.spawn(move || {
            let _one = lock(&fetching);
            let model = &served.manifest.model;
            // No startup phase: the node is still answering with what it serves.
            fetch_missing_telling(
                &served.store,
                &pieces,
                &cancel,
                &download,
                peers,
                &why,
                |_| {},
            )?;
            // The files to coordinate it (its tokenizer, a small draft model), after
            // the pieces: these bring in the copy of this PC the model may wait for.
            if let Some(parts) = parts_of(model) {
                fetch_files(&parts?.0, model, &download, &cancel, &why)?;
            }
            Ok(Done::Pieces)
        });
    }

    /// Takes the result of a task; whether what the node says of it changed.
    pub(super) fn report(
        &mut self,
        (cancel, done): Reported,
        now: Instant,
        retry: Duration,
    ) -> bool {
        if !Arc::ptr_eq(&cancel, &self.cancel) {
            return false;
        }
        self.busy = false;
        match done {
            Ok(Done::Headers(layout)) => {
                self.list_pieces(&layout);
                self.layout = Some(layout);
                false
            }
            Ok(Done::Pieces) => {
                self.ready = Some(now);
                true
            }
            Err(e) => {
                self.due = now + retry;
                let model = &self.served.manifest.model;
                warn!("could not get {model} ready: {e:#}. Trying again in {retry:?}");
                false
            }
        }
    }

    /// What the network hears of it.
    pub(super) fn announced(&self) -> Next {
        Next {
            rung: u8::try_from(self.rung).unwrap_or(u8::MAX),
            tramos: self.want.tramos.clone(),
            disk: Vec::new(),
            ready: self.ready.is_some(),
        }
    }

    /// What the status file says of it, `serving` the model meanwhile.
    fn status(&self, serving: &str) -> Preparing {
        let total_bytes = match self.want.tramos.is_empty() {
            true => 0,
            false => self.total_bytes,
        };
        // Once ready the disk has nothing more to tell; until then it is listed
        // once, not asked piece by piece.
        let done_bytes = if self.ready.is_some() || total_bytes == 0 {
            total_bytes
        } else {
            let store = &self.served.store;
            let stored = store.stored_sizes();
            (self.pieces.iter())
                .filter(|id| store.has_in(&stored, id))
                .filter_map(|id| store.piece_len(id))
                .sum()
        };
        Preparing {
            serving: serving.to_string(),
            model: self.served.manifest.model.clone(),
            id: crate::coordinate::model_named(&self.served.manifest.model)
                .map(|id| id.to_string()),
            done_bytes,
            total_bytes,
            ready: self.ready.is_some(),
        }
    }

    /// Whether it has all it needs on disk.
    pub(super) fn is_ready(&self) -> bool {
        self.ready.is_some()
    }

    /// Whether, chosen, nothing of it falls to this node: it says nothing of it.
    pub(super) fn idle(&self) -> bool {
        self.layout.is_some() && self.want.tramos.is_empty()
    }

    /// The bytes of the files to coordinate it not on this PC yet.
    fn files_missing(&self) -> u64 {
        let missing = crate::models::missing_in(crate::models_dir::folders(), &self.files);
        missing.iter().map(|file| file.size).sum()
    }

    pub(super) fn layout(&self) -> Option<Arc<Layout>> {
        self.layout.clone()
    }

    pub(super) fn store(&self) -> &Arc<PieceStore> {
        &self.served.store
    }

    /// The bytes to leave it on disk.
    pub(super) fn reserved_bytes(&self) -> u64 {
        let stored = self.served.store.disk_bytes();
        let files = match self.served.download {
            true => self.files_missing(),
            false => 0,
        };
        stored.max(self.total_bytes) + files
    }
}

/// Fetches the files to coordinate `model` not on this PC, if the owner lets the
/// node download: as with its pieces, none before there is room for the model, which
/// waits for its ceiling to admit it.
pub(super) fn fetch_files(
    files: &[ModelFile],
    model: &str,
    download: &Download,
    cancel: &AtomicBool,
    why: &Why,
) -> Result<()> {
    if !download.allowed
        || crate::models::missing_in(crate::models_dir::folders(), files).is_empty()
    {
        return Ok(());
    }
    ensure!(
        download.room,
        "the files to coordinate {model} wait for the model to be accepted"
    );
    let dir = crate::models::default_dir();
    // One at a time, so that a preparation given up stops between two.
    for file in files {
        ensure!(!cancel.load(Ordering::Relaxed), "given up");
        let one = std::slice::from_ref(file);
        ensure!(
            crate::models::ensure_for(&dir, one, true, model, why)?,
            "the files to coordinate {model} were not downloaded"
        );
    }
    Ok(())
}

/// What this PC needs to coordinate `model`, if it is one of the catalogue.
fn parts_of(model: &str) -> Option<Result<(Vec<ModelFile<'static>>, Vec<PieceId>)>> {
    crate::coordinate::model_named(model).map(client::client_parts)
}

/// Whether `coverage` has every piece a chain of nodes runs.
fn covers_all(layout: &Layout, coverage: &Coverage) -> bool {
    (layout.pieces.keys())
        .filter(|id| matches!(id, PieceId::Trunk(_) | PieceId::Expert { .. }))
        .all(|id| coverage.count(id) >= 1)
}

impl Adjuster {
    /// Gets the model of `served`, on rung `rung`, ready while it serves what it has,
    /// and whether to let go of that now.
    pub(super) async fn follow_next(&mut self, rung: usize, served: &Served, now: Instant) -> bool {
        let go = self.step_next(rung, served, now).await;
        self.show_next();
        go
    }

    async fn step_next(&mut self, rung: usize, served: &Served, now: Instant) -> bool {
        if !self.preparing.as_ref().is_some_and(|p| p.rung == rung) {
            info!(
                "getting {} ready, still serving {}",
                served.manifest.model,
                self.model()
            );
            let next = Preparation::new(rung, served.clone(), self.prepared.clone());
            self.preparing = Some(next);
            self.say();
        }
        let Some(next) = &mut self.preparing else {
            return false;
        };
        next.read_headers(now);
        let Some(layout) = next.layout.clone() else {
            return false;
        };
        let changed = self.choose_next(&layout, now);
        let newly_idle = self.preparing.as_mut().is_some_and(|next| {
            let newly = next.idle() && !next.said_idle;
            next.said_idle = next.idle();
            newly
        });
        if changed || newly_idle {
            self.say();
        }
        let Some(next) = &self.preparing else {
            return false;
        };
        // Nothing of it for this node: it stays with what it serves.
        if next.want.tramos.is_empty() {
            return false;
        }
        if next.ready.is_some() {
            return self.releases(now);
        }
        if next.busy || now < next.due {
            return false;
        }
        let download = Download::new(served.download, self.ceiling_of(served.manifest));
        if let Some(needed) = self.make_room_for_next(&layout, &download).await {
            self.lacked[rung] = (needed, Instant::now());
            warn!(
                "no room on disk for {}: staying with {}",
                served.manifest.model,
                self.model()
            );
            self.refused |= 1 << rung;
            self.preparing = None;
            self.say();
            return false;
        }
        let peers = NetPieces::source(
            self.node.clone(),
            self.peers.clone(),
            &served.manifest.model,
            self.piece_failures.clone(),
        );
        if let Some(next) = &mut self.preparing {
            next.fetch(download, peers);
        }
        false
    }

    /// A task of the preparation ended.
    pub(super) fn prepared(&mut self, report: Reported) {
        let retry = self.timing.retry;
        if let Some(next) = &mut self.preparing
            && next.report(report, Instant::now(), retry)
        {
            self.say();
        }
        self.show_next();
    }

    /// Gives up the next model: the choice came back to the one served.
    pub(super) fn stay(&mut self) {
        if self.preparing.take().is_some() {
            self.say();
            self.show_next();
        }
    }

    pub(super) fn show_next(&self) {
        let status = (self.preparing.as_ref())
            .filter(|next| !next.idle())
            .map(|next| next.status(self.model()));
        lock(&self.peers).set_preparing(status);
    }

    /// Chooses what to take of the next model, counting on the memory the one served
    /// leaves. What was chosen stands while the model is covered with it and it
    /// still fits, so that nodes do not chase each other. Whether it changed.
    fn choose_next(&mut self, layout: &Layout, now: Instant) -> bool {
        let Some(next) = &self.preparing else {
            return false;
        };
        let (rung, model) = (next.rung, next.served.manifest.model.clone());
        let chosen = next.want.clone();
        let Some((free, own)) = self.readings() else {
            return false;
        };
        // The share of free and own memory: the same once the old model is gone.
        let target = memory::target(free, own);
        let footprint = Footprint::new(self.baseline.unwrap_or(own), layout.experts > 0);
        let me = self.node.peer_id();
        let (network, hosts) = {
            let peers = lock(&self.peers);
            let network = peers.network_of(&model, Some(rung), now, self.timing.rival_window);
            let ram = offer_bytes(self.ram);
            (network, peers.hosts_coordinator(&model, me, ram, false))
        };
        let coverage = Coverage::from_network(layout, &model, network.served.iter());
        let taking = Coverage::from_network(layout, &model, network.taking.iter());
        let nothing = Holdings {
            model: model.clone(),
            ..Default::default()
        };
        // The layers lent to the caches of the model served are back once it goes.
        let gpu = (self.gpu.as_ref()).map_or(0, |gpu| gpu.room_for(layout));
        let found = Rung::builtin_named(&model);
        let situation = Situation {
            layout,
            model: &model,
            me,
            coverage: &coverage,
            taking: &taking,
            rivals: &network.rivals,
            mine: &nothing,
            footprint,
            own: footprint.baseline,
            caches: 0,
            droppable: 0,
            disk: u64::MAX,
            disk_work: 0,
            reserve: Reserve {
                cache_per_piece: found
                    .map_or(0.0, |r| r.cache_reserve as f64 / r.need.max(1) as f64),
                coordinator: found.filter(|_| hosts).map_or(0, |r| r.coordinator),
                coordinating: 0,
            },
            gpu,
        };
        let want = match decide(Adjust::Grow(target), &situation) {
            Change::Grow(want) => want,
            Change::Hold | Change::Shrink(_) => nothing.clone(),
        };
        // A rival that only said it is ready still takes what it took.
        let held = (network.served.iter())
            .chain(&network.taking)
            .chain(network.rivals.iter().map(|(_, rival)| rival))
            .chain([&chosen]);
        let with_chosen = Coverage::from_network(layout, &model, held);
        let fits = choose::bytes(layout, &chosen) <= footprint.piece_budget(target, 0) + gpu;
        let stands = covers_all(layout, &with_chosen)
            || (self.preparing.as_ref())
                .is_some_and(|next| next.just_chose(now, self.timing.retry));
        if !chosen.tramos.is_empty() && fits && stands {
            return false;
        }
        (self.preparing.as_mut()).is_some_and(|next| next.take(layout, want))
    }

    /// The store of the model left by a change, unless it is also the one being got
    /// ready: its pieces cannot go, and are counted once.
    pub(super) fn kept_left(&self) -> Option<&Arc<PieceStore>> {
        let next = self.preparing.as_ref().map(Preparation::store);
        (self.fallback.as_ref().map(|left| &left.store))
            .filter(|left| next.is_none_or(|next| !Arc::ptr_eq(next, left)))
    }

    /// The bytes the disk may give a model beside the one served, which keeps all
    /// it has; `None` if the free disk cannot be read.
    fn room_beside(&self, dir: &Path) -> Option<u64> {
        let served = self.served.store.disk_bytes();
        match self.meter.free_disk(dir) {
            Ok(free) => {
                let budget = memory::disk_budget(free, served + self.others_bytes);
                let left = self.kept_left().map_or(0, |left| left.disk_bytes());
                Some(budget.saturating_sub(served + left))
            }
            Err(e) => {
                warn!("cannot read the free disk: {e:#}");
                None
            }
        }
    }

    /// Accepts again a rung it had no room for, once there is room with a tenth to
    /// spare (so that it does not go to and fro) and not before `retry`.
    pub(super) fn reconsider(&mut self) {
        let before = self.refused;
        for (rung, (needed, since)) in self.lacked.into_iter().enumerate() {
            if self.refused & (1 << rung) == 0 || since.elapsed() < self.timing.retry {
                continue;
            }
            let Some(climb) = &self.climb else { return };
            let Some(model) = climb.ladder.models.get(rung) else {
                continue;
            };
            let room = self.room_beside(model.store.dir());
            if room.is_some_and(|room| room >= needed.saturating_add(needed / 10)) {
                info!("there is room on disk for {} now", model.manifest.model);
                self.refused &= !(1 << rung);
            } else {
                // Looked at again after another `retry`, not at every sample.
                self.lacked[rung].1 = Instant::now();
            }
        }
        // The network hears it accepts the rung again.
        if self.refused != before {
            self.say();
        }
    }

    /// The rungs it does not accept for now: no room, or a model that did not run.
    pub(super) fn barred(&self) -> u8 {
        self.refused | self.failed
    }

    pub(super) fn broken_for_long(&self, now: Instant) -> bool {
        (self.broken_since)
            .is_some_and(|at| now.saturating_duration_since(at) >= self.timing.broken_wait)
    }

    /// Looks at whether what is served and what was changed to run, before the
    /// choice is stepped.
    pub(super) fn watch_served(&mut self, now: Instant) {
        // Without a ladder there is no choice to tell.
        if self.climb.is_none() {
            return;
        }
        // The PC slept: what the table says is old, and no wait was lived through.
        let gap = SAMPLE_GAP.max(self.timing.sample_every.saturating_mul(20));
        if now.saturating_duration_since(self.sampled) > gap {
            self.awake = Some(now);
            self.broken_since = None;
            if let Some(left) = &mut self.fallback {
                left.broken_since = None;
            }
            if let Some(climb) = &mut self.climb {
                climb.choice.interrupted();
            }
        }
        self.sampled = now;
        let serves = self.mine.serves();
        // Looked at once, and only if something depends on it.
        let runs = (self.layout.as_ref())
            .filter(|_| serves || self.fallback.is_some())
            .map(|layout| self.network_runs(layout));
        let broken = serves && runs == Some(false);
        self.broken_since = broken.then(|| self.broken_since.unwrap_or(now));
        let mut changed = false;
        // With what it serves gone too, a rung there was no room beside it for is
        // taken in its place.
        if self.refused != 0 && self.broken_for_long(now) {
            self.refused = 0;
            changed = true;
        }
        if self.failed != 0 && now.saturating_duration_since(self.failed_at) >= FAILED_FOR {
            self.failed = 0;
            changed = true;
        }
        changed |= self.watch_fallback(now, runs);
        if changed {
            self.say();
        }
    }

    /// Gives up the model changed to if neither it nor the one left runs for a
    /// while: the node goes back, the pieces of the latter still on disk. Whether it
    /// did. `runs`: whether the model served does; `None` if its layout is unread.
    fn watch_fallback(&mut self, now: Instant, runs: Option<bool>) -> bool {
        let (Some(left), Some(runs)) = (&self.fallback, runs) else {
            return false;
        };
        if runs {
            self.fallback = None;
            return false;
        }
        // Not while the other PCs still answer, nor while this one loads.
        let waits =
            self.growing.is_some() || self.covered(&left.model, &left.layout, Scope::Everyone);
        let (rung, old) = (left.rung, left.model.clone());
        let Some(left) = &mut self.fallback else {
            return false;
        };
        if waits {
            left.broken_since = None;
            return false;
        }
        let since = *left.broken_since.get_or_insert(now);
        if now.saturating_duration_since(since) < self.timing.broken_wait {
            return false;
        }
        warn!("{} does not run: going back to {old}", self.model());
        self.failed |= 1 << rung;
        self.failed_at = now;
        self.back = (self.climb.as_ref()).and_then(|c| c.ladder.ladder.rung_of(&old));
        self.fallback = None;
        true
    }

    /// What a change to the model of `rung` leaves behind.
    pub(super) fn leaving_behind(&self, rung: usize) -> Option<Fallback> {
        Some(Fallback {
            model: self.model().to_owned(),
            rung,
            store: self.served.store.clone(),
            layout: self.layout.clone()?,
            broken_since: None,
        })
    }

    /// Makes room on disk for the next model, beside the one served; the bytes it
    /// needs if there is not enough.
    async fn make_room_for_next(
        &mut self,
        layout: &Arc<Layout>,
        download: &Download,
    ) -> Option<u64> {
        let next = self.preparing.as_ref()?;
        // Nothing of another model goes for a copy of this PC not read yet.
        if !download.allowed || !download.room {
            return None;
        }
        let (store, want, pieces) = (
            next.served.store.clone(),
            next.want.clone(),
            next.pieces.clone(),
        );
        let room = self.room_beside(store.dir())?;
        let files = next.files_missing();
        let left = self.kept_left();
        let left_bytes = left.map_or(0, |left| left.disk_bytes());
        let others = evictable(&self.others, self.leaving.as_ref(), [Some(&store), left]);
        let layout = layout.clone();
        let made = tokio::task::spawn_blocking(move || {
            let mut keep = store_keeps(&layout, [&want], [], |id| store.has(id));
            keep.extend(pieces.iter().copied());
            let others = make_room(&store, &others, &layout, room, &keep, &pieces)?;
            let missing: u64 = (pieces.iter())
                .filter(|id| !store.has(id))
                .filter_map(|id| store.piece_len(id))
                .sum();
            let needed = store.disk_bytes() + missing + files + others;
            anyhow::Ok((others + store.disk_bytes() + left_bytes, needed))
        })
        .await;
        match made.map_err(anyhow::Error::from).and_then(|m| m) {
            Ok((others, needed)) => {
                self.others_bytes = others;
                (needed > room).then_some(needed)
            }
            Err(e) => {
                warn!("could not trim the stored pieces: {e:#}");
                None
            }
        }
    }

    /// Whether to let go of the model served, the next one ready (`Handover`).
    pub(super) fn releases(&self, now: Instant) -> bool {
        let (Some(next), Some(layout)) = (&self.preparing, &self.layout) else {
            return true;
        };
        let Some(next_layout) = &next.layout else {
            return true;
        };
        let Some(since) = next.ready else {
            return false;
        };
        let model = next.served.manifest.model.as_str();
        let me = self.node.peer_id();
        let (served, ready, own_list, drain, on_it, level_base) = {
            let peers = lock(&self.peers);
            let network = peers.network(model, now, self.timing.rival_window);
            let ready = peers.ready_for(model, next.rung);
            // What each of the other PCs has of the next model.
            let on_it: Vec<(PeerId, Holdings)> = (peers.chain_peers())
                .filter(|(peer, _)| **peer != me)
                .filter_map(|(peer, entry)| match &entry.holdings {
                    Some(Some(h)) if h.model == model => Some((*peer, served_only(h))),
                    _ => None,
                })
                .collect();
            (
                network.served,
                ready,
                peers.own_list(),
                peers.drain(),
                on_it,
                peers.level_base(),
            )
        };
        let mut covered = Coverage::from_network(next_layout, model, served.iter());
        let next_served = covers_all(next_layout, &covered);
        for (_, theirs) in &ready {
            covered.add(next_layout, theirs);
        }
        covered.add(next_layout, &next.want);
        let level = level_base.map_or(Level::Network, |base| iamule_control::read_level(&base));
        let listed: BTreeSet<PeerId> = own_list.map_or_else(BTreeSet::new, |file| {
            crate::own_peers::ids_of_groups_on(&file)
        });
        // The next model on this node and the PCs of `scope` alone.
        let covered_by = |scope: &Scope| {
            let theirs = (on_it.iter())
                .filter(|(peer, _)| scope.allows(peer))
                .map(|(_, held)| held);
            let mut covered = Coverage::from_network(next_layout, model, theirs);
            for (_, takes) in ready.iter().filter(|(peer, _)| scope.allows(peer)) {
                covered.add(next_layout, takes);
            }
            covered.add(next_layout, &next.want);
            covers_all(next_layout, &covered)
        };
        let reach = scope_of(level, &listed, me);
        let next_in_level = matches!(reach, Scope::Everyone)
            || !self.runs_without(layout, &[], &reach)
            || covered_by(&reach);
        let own = scope_of(Level::MyPcs, &listed, me);
        let old = |gone: &[PeerId]| self.runs_without(layout, gone, &Scope::Everyone);
        let on_own = |gone: &[PeerId]| self.runs_without(layout, gone, &own);
        let ready: Vec<PeerId> = ready.iter().map(|(peer, _)| *peer).collect();
        // No wait counts the time the PC slept.
        let awake = (self.awake).map_or(Duration::MAX, |at| now.saturating_duration_since(at));
        Handover {
            me,
            ready: &ready,
            next_covered: covers_all(next_layout, &covered),
            next_served,
            next_in_level,
            old: &old,
            old_on_own: (!listed.is_empty()).then_some(&on_own as RunsWithout<'_>),
            ready_wait: self.timing.handover_ready,
            quiet_wait: self.timing.handover_quiet,
            ready_for: now.saturating_duration_since(since).min(awake),
            quiet_for: drain.quiet_for().min(awake),
        }
        .releases()
    }
}
