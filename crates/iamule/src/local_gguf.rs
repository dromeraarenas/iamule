//! Local copies of the exact GGUF: model libraries and caches are used without a
//! network, but only if size and SHA-256 are the manifest's.
//!
//! An Ollama blob pulled from `hf.co/…` and a Hugging Face snapshot can be the
//! same file under another name, so every file of the requested size is
//! examined, extensionless ones included. The models of the Ollama library
//! (`qwen3:4b`, `qwen3:14b`, …) have other content: they are rejected by hash
//! and the reason is logged.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use tracing::{debug, info, warn};

use crate::models::{self, ModelFile};
use crate::transfers::{self, Kind, Origin, StopReason, Transfer, Why};

/// Maximum depth below each root: enough for Hugging Face's `snapshots/<hash>/`
/// and LM Studio's per-folder models, without walking whole disks.
const MAX_DEPTH: usize = 5;

/// Extra roots, besides `models/`, given in `IAMULE_LOCAL_GGUF_DIRS`.
#[cfg(not(test))]
const DIRS_VAR: &str = "IAMULE_LOCAL_GGUF_DIRS";

#[cfg(test)]
thread_local! {
    /// The roots of each test, so the PC's real libraries are never read.
    static TEST_ROOTS: std::cell::RefCell<Option<Vec<PathBuf>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `f` searching only in `roots`. Nestable: restores the previous roots.
#[cfg(test)]
pub(crate) fn with_roots<R>(roots: Vec<PathBuf>, f: impl FnOnce() -> R) -> R {
    TEST_ROOTS.with(|cell| {
        let previous = cell.borrow_mut().replace(roots);
        let out = f();
        *cell.borrow_mut() = previous;
        out
    })
}

/// `with_roots` with a single root.
#[cfg(test)]
pub(crate) fn with_root<R>(root: &Path, f: impl FnOnce() -> R) -> R {
    with_roots(vec![root.to_path_buf()], f)
}

/// A temporary library with an extensionless blob (`sha256-local`) holding `bytes`.
#[cfg(test)]
pub(crate) fn library_with(bytes: &[u8]) -> tempfile::TempDir {
    let library = tempfile::tempdir().unwrap();
    fs::write(library.path().join("sha256-local"), bytes).unwrap();
    library
}

/// The search roots, canonical and without repeats, in order of preference.
fn roots() -> Vec<PathBuf> {
    #[cfg(test)]
    // Outside `with_roots`, tests never scan the PC's real libraries: only the
    // roots they declared themselves.
    let candidates = TEST_ROOTS
        .with(|cell| cell.borrow().clone())
        .unwrap_or_default();
    #[cfg(not(test))]
    let candidates = {
        let mut roots = crate::models_dir::search_dirs();
        if let Some(extra) = std::env::var_os(DIRS_VAR) {
            roots.extend(std::env::split_paths(&extra));
        }
        #[cfg(windows)]
        if let Some(home) = std::env::var_os("USERPROFILE") {
            let home = PathBuf::from(home);
            roots.extend([
                home.join(".lmstudio").join("models"),
                home.join(".cache").join("lm-studio").join("models"),
                home.join(".cache").join("huggingface").join("hub"),
                home.join(".ollama").join("models").join("blobs"),
                home.join(".cache").join("llama.cpp"),
            ]);
        }
        roots
    };
    let mut seen = HashSet::new();
    candidates
        .into_iter()
        .filter(|path| !path.as_os_str().is_empty())
        .filter_map(|path| {
            let path = fs::canonicalize(&path).unwrap_or(path);
            seen.insert(path.clone()).then_some(path)
        })
        .collect()
}

/// The files found not to be what their size suggested, one per line:
/// `<size> <modified nanos> <sha256> <path>`.
const REJECTED_FILE: &str = "gguf-rejected.txt";
/// Held while a file is read to find out what it is: one reader in the whole PC.
const REVIEW_LOCK: &str = "gguf-review.lock";

/// The reading was stopped: it says nothing about the file.
#[derive(Debug)]
pub(crate) struct Stopped;

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the review was stopped")
    }
}

impl std::error::Error for Stopped {}

/// Where local copies are looked for, taken in the caller's thread so that a
/// background task can use it.
#[derive(Debug, Clone)]
pub(crate) struct Shelf {
    pub roots: Vec<PathBuf>,
    /// Where the rejected list and the lock live; without it, neither is used.
    pub own: Option<PathBuf>,
    /// Bytes hashed so far by everyone in this process.
    pub done: Arc<AtomicU64>,
}

impl Shelf {
    pub fn here() -> Self {
        Self {
            roots: roots(),
            ..Self::nowhere()
        }
    }

    /// The shelf of this PC with nowhere to look: to check a file already named.
    fn nowhere() -> Self {
        // Tests never touch the real configuration folder.
        #[cfg(test)]
        let (own, done) = (None, Arc::default());
        #[cfg(not(test))]
        let (own, done) = {
            static DONE: LazyLock<Arc<AtomicU64>> = LazyLock::new(Arc::default);
            (iamule_control::config_dir().ok(), DONE.clone())
        };
        Self {
            roots: Vec::new(),
            own,
            done,
        }
    }

    /// The first thing `visit` makes of the files of the size of `file`, each file
    /// seen once, the roots in order.
    fn walk<T>(
        &self,
        file: &ModelFile,
        skip: Option<&Path>,
        mut visit: impl FnMut(&Path, &fs::Metadata) -> Result<Option<T>>,
    ) -> Result<Option<T>> {
        let mut seen = HashSet::new();
        seen.extend(skip.and_then(|path| fs::canonicalize(path).ok()));
        for root in &self.roots {
            if let Some(found) = search(root, file, 0, &mut seen, &mut visit)? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// What it would take to have `file`, without reading anything: `None` if no
    /// file here can be it, `Some(0)` if one is known to be, and otherwise the
    /// bytes of the files that would have to be read.
    pub fn look(&self, file: &ModelFile) -> Option<u64> {
        let mut to_read = 0;
        let known_here = self.walk(file, None, |path, meta| {
            Ok(match known(path, meta, file, self) {
                Some(true) => Some(()),
                Some(false) => None,
                None => {
                    to_read += meta.len();
                    None
                }
            })
        });
        match known_here {
            Ok(Some(())) => Some(0),
            _ => (to_read > 0).then_some(to_read),
        }
    }

    /// Whether `take` accepts one of the files of the size of `file`.
    pub fn any_of_size(&self, file: &ModelFile, mut take: impl FnMut(&Path) -> bool) -> bool {
        let taken = self.walk(file, None, |path, _| Ok(take(path).then_some(())));
        matches!(taken, Ok(Some(())))
    }

    /// The right to read a file, waited for until `cancel` is set, or only asked for
    /// if not `waits`; without a place for the lock the file is read without it.
    fn turn(&self, cancel: &AtomicBool, waits: bool) -> Result<Option<File>> {
        let lock = self.own.as_deref().and_then(review_lock);
        loop {
            go_on(cancel)?;
            match lock.as_ref().map(File::try_lock) {
                Some(Err(TryLockError::WouldBlock)) if !waits => return Ok(None),
                Some(Err(TryLockError::WouldBlock)) => {
                    std::thread::sleep(Duration::from_millis(200));
                }
                Some(Ok(())) => return Ok(lock),
                // A file system without locks: as without the file.
                None | Some(Err(TryLockError::Error(_))) => return Ok(None),
            }
        }
    }

    /// The SHA-256 the file at `path` was found to have, while it stays untouched.
    fn rejected(&self, path: &Path, meta: &fs::Metadata) -> Option<String> {
        let list = fs::read_to_string(self.own.as_ref()?.join(REJECTED_FILE)).ok()?;
        let (size, nanos) = (meta.len(), modified_nanos(meta)?);
        list.lines()
            .filter_map(rejected_line)
            .find(|line| line.path == path && line.size == size && line.nanos == nanos)
            .map(|line| line.sha256.to_string())
    }

    /// Writes down that the file at `path` has `sha256`. Called with the turn held,
    /// so there are no two writers. Best effort: without it the file is read again.
    fn reject(&self, path: &Path, meta: &fs::Metadata, sha256: &str) {
        let Some((own, nanos)) = self.own.as_ref().zip(modified_nanos(meta)) else {
            return;
        };
        let list = own.join(REJECTED_FILE);
        let old = fs::read_to_string(&list).unwrap_or_default();
        let mut new: String = old
            .lines()
            .filter(|line| {
                rejected_line(line).is_some_and(|line| line.path != path && line.path.exists())
            })
            .map(|line| format!("{line}\n"))
            .collect();
        new.push_str(&format!(
            "{} {nanos} {sha256} {}\n",
            meta.len(),
            path.display()
        ));
        if let Err(e) = iamule_control::write_atomic(&list, &new) {
            warn!(path = %list.display(), error = %e, "cannot note a rejected local GGUF");
        }
    }
}

struct Rejected<'a> {
    size: u64,
    nanos: u128,
    sha256: &'a str,
    /// Last in the line: it may hold spaces.
    path: &'a Path,
}

fn rejected_line(line: &str) -> Option<Rejected<'_>> {
    let mut fields = line.splitn(4, ' ');
    Some(Rejected {
        size: fields.next()?.parse().ok()?,
        nanos: fields.next()?.parse().ok()?,
        sha256: fields.next()?,
        path: Path::new(fields.next()?),
    })
}

/// The lock file of the reviews of this PC, in `own`, created if missing.
pub(crate) fn review_lock(own: &Path) -> Option<File> {
    fs::create_dir_all(own).ok()?;
    open_lock(&own.join(REVIEW_LOCK)).ok()
}

/// The lock file at `path`, created if missing and left as it is otherwise.
pub(crate) fn open_lock(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(path)
}

/// `Err(Stopped)` once `cancel` is set.
pub(crate) fn go_on(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err(Stopped.into());
    }
    Ok(())
}

/// Searches for an exact copy of `file` and returns its canonical path. `skip`
/// is a file already examined by the caller, so it is not hashed again.
pub(crate) fn find(file: &ModelFile, skip: Option<&Path>) -> Option<PathBuf> {
    let shelf = Shelf::here();
    find_on(&shelf, file, skip, &AtomicBool::new(false))
        .ok()
        .flatten()
}

/// [`find`] on `shelf`, stopping once `cancel` is set.
pub(crate) fn find_on(
    shelf: &Shelf,
    file: &ModelFile,
    skip: Option<&Path>,
    cancel: &AtomicBool,
) -> Result<Option<PathBuf>> {
    shelf.walk(file, skip, |path, meta| {
        match check(path, meta, file, shelf, cancel, true, |_| {}) {
            Ok(exact) => Ok(exact.then(|| path.to_path_buf())),
            Err(e) if e.is::<Stopped>() => Err(e),
            Err(e) => {
                warn!(path = %path.display(), error = %e,
                    "cannot hash a local GGUF of the expected size");
                Ok(None)
            }
        }
    })
}

/// Whether the file at `path`, of `file`'s size, is `file`. It is read only if neither
/// its mark nor the rejected list tells, one file at a time in the whole PC.
fn check(
    path: &Path,
    meta: &fs::Metadata,
    file: &ModelFile,
    shelf: &Shelf,
    cancel: &AtomicBool,
    waits: bool,
    mut on_read: impl FnMut(u64),
) -> Result<bool> {
    if let Some(known) = known(path, meta, file, shelf) {
        return Ok(known);
    }
    let turn = shelf.turn(cancel, waits)?;
    // Whoever had the turn may have read this very file.
    if let Some(known) = known(path, meta, file, shelf) {
        return Ok(known);
    }
    let mut read = 0;
    let hash = models::sha256_hex_watched(path, |n| {
        go_on(cancel)?;
        read += n;
        shelf.done.fetch_add(n, Ordering::Relaxed);
        on_read(n);
        Ok(())
    })
    .inspect_err(|_| {
        // What was read and thrown away does not count.
        shelf.done.fetch_sub(read, Ordering::Relaxed);
    })?;
    // Changed while it was read: the hash is of neither file.
    let now = fs::metadata(path)?;
    if now.len() != meta.len() || modified_nanos(&now) != modified_nanos(meta) {
        return Ok(false);
    }
    if hash == file.sha256 {
        info!(path = %path.display(), size = file.size, sha256 = %hash,
            "found an exact local GGUF");
        mark_verified(path, file);
        return Ok(true);
    }
    info!(path = %path.display(), size = file.size, sha256 = %hash,
        expected = %file.sha256, "rejected a local GGUF with a different hash");
    // Read out of turn, whoever has it may be writing the list.
    if waits || turn.is_some() {
        shelf.reject(path, meta, &hash);
    }
    Ok(false)
}

/// What is known of the file without reading it.
fn known(path: &Path, meta: &fs::Metadata, file: &ModelFile, shelf: &Shelf) -> Option<bool> {
    if marked(path, meta, file) {
        return Some(true);
    }
    // An entry with the very hash wanted proves nothing on its own: it is read.
    (shelf.rejected(path, meta)? != file.sha256).then_some(false)
}

/// Like [`find`], but also walks `extra` and the dirs in `IAMULE_LOCAL_GGUF_DIRS`
/// before the standard roots. Used to look for a safetensors shard beside the
/// GGUF that named it (the shard is not in the model libraries when the GGUF
/// sits in a downloads folder). The `#[ignore]`d real-model tests call this
/// through `PieceStore::import_mtp_local`, so it reads the env var directly
/// (the rest of `roots` is empty in tests to keep them isolated).
#[cfg(test)]
pub(crate) fn find_with_extra(
    file: &ModelFile,
    extra: &Path,
    skip: Option<&Path>,
) -> Option<PathBuf> {
    let mut shelf = Shelf::here();
    let roots = &mut shelf.roots;
    if let Ok(extra) = fs::canonicalize(extra)
        && !roots.contains(&extra)
    {
        roots.insert(0, extra);
    }
    // The extra dirs a real-model test names through the env var: the standard
    // libraries are empty in tests, so the shards in a downloads folder would
    // otherwise be invisible to `import_mtp_local`.
    if let Some(dirs) = std::env::var_os("IAMULE_LOCAL_GGUF_DIRS") {
        for dir in std::env::split_paths(&dirs) {
            if let Ok(dir) = fs::canonicalize(&dir)
                && !roots.contains(&dir)
            {
                roots.push(dir);
            }
        }
    }
    find_on(&shelf, file, skip, &AtomicBool::new(false))
        .ok()
        .flatten()
}

/// Walks `dir` down to `MAX_DEPTH`, giving `visit` the files of the size of `file`
/// until it makes something of one. `seen` keeps the same path from being examined
/// twice (Windows junctions, linked caches or overlapping roots).
fn search<T>(
    dir: &Path,
    file: &ModelFile,
    depth: usize,
    seen: &mut HashSet<PathBuf>,
    visit: &mut impl FnMut(&Path, &fs::Metadata) -> Result<Option<T>>,
) -> Result<Option<T>> {
    if depth > MAX_DEPTH {
        return Ok(None);
    }
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            debug!(path = %dir.display(), error = %e, "cannot list local GGUF root");
            return Ok(None);
        }
    };
    for entry in entries.flatten() {
        let path = entry.path();
        // `metadata` follows links: Hugging Face's `snapshots/<hash>` point at
        // blobs that are not under the path being walked.
        let meta = match fs::metadata(&path) {
            Ok(meta) => meta,
            Err(e) => {
                debug!(path = %path.display(), error = %e, "cannot inspect local copy");
                continue;
            }
        };
        if meta.is_dir() {
            // The canonical path goes into `seen` too, to not follow a cycle of
            // directory links.
            let Ok(dir) = fs::canonicalize(&path) else {
                continue;
            };
            if seen.insert(dir.clone())
                && let Some(found) = search(&dir, file, depth + 1, seen, visit)?
            {
                return Ok(Some(found));
            }
            continue;
        }
        if is_part(&path) {
            debug!(path = %path.display(), "rejected a partial local copy");
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        if meta.len() != file.size {
            debug!(path = %path.display(), size = meta.len(), expected = file.size,
                "rejected a local GGUF of a different size");
            continue;
        }
        let Ok(path) = fs::canonicalize(&path) else {
            continue;
        };
        if !seen.insert(path.clone()) {
            continue;
        }
        if let Some(found) = visit(&path, &meta)? {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// A `.part` is a half-done download, never a usable copy. The extension is
/// `part` or starts with `part-` (`model.gguf.part-i7`); `x.partial.gguf` is a
/// legitimate name.
pub(crate) fn is_part(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext == "part" || ext.to_string_lossy().starts_with("part-"))
}

/// The modification time of a file in nanoseconds since the epoch.
pub(crate) fn modified_nanos(meta: &fs::Metadata) -> Option<u128> {
    Some(
        meta.modified()
            .ok()?
            .duration_since(UNIX_EPOCH)
            .ok()?
            .as_nanos(),
    )
}

/// Where the mark of a verified file is kept: beside it.
fn mark_path(path: &Path) -> PathBuf {
    let mut mark = path.as_os_str().to_owned();
    mark.push(".verified");
    mark.into()
}

/// The mark kept beside a verified file: size, modification time and SHA-256.
fn verified_mark(path: &Path, meta: &fs::Metadata, file: &ModelFile) -> Option<(PathBuf, String)> {
    let nanos = modified_nanos(meta)?;
    Some((
        mark_path(path),
        format!("{} {nanos} {}", meta.len(), file.sha256),
    ))
}

/// The marks that could not be written (a read-only folder), for this process only:
/// the path and what its mark would hold.
static UNWRITTEN_MARKS: LazyLock<Mutex<HashSet<(PathBuf, String)>>> = LazyLock::new(Mutex::default);

fn unwritten_marks() -> std::sync::MutexGuard<'static, HashSet<(PathBuf, String)>> {
    UNWRITTEN_MARKS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Whether the file is marked as `file` and untouched since.
fn marked(path: &Path, meta: &fs::Metadata, file: &ModelFile) -> bool {
    let Some((mark, content)) = verified_mark(path, meta, file) else {
        return false;
    };
    fs::read_to_string(mark).is_ok_and(|saved| saved == content)
        || unwritten_marks().contains(&(path.to_path_buf(), content))
}

/// Removes the mark of `path`: its bytes were found not to be the verified ones
/// (changed with the same size and modification time), so it is hashed again.
pub(crate) fn forget_verified(path: &Path) {
    let _ = fs::remove_file(mark_path(path));
    unwritten_marks().retain(|(marked, _)| marked != path);
}

/// Records that `path` was just verified as `file`, so `is_exact` need not hash
/// it again while it stays untouched. Best effort: without the mark it is hashed.
pub(crate) fn mark_verified(path: &Path, file: &ModelFile) {
    if let Ok(meta) = fs::metadata(path)
        && let Some((mark, content)) = verified_mark(path, &meta, file)
        && fs::write(mark, &content).is_err()
    {
        unwritten_marks().insert((path.to_path_buf(), content));
    }
}

/// Whether `path` carries the mark of `mark_verified` for `file` as it is now.
/// Never hashes.
pub(crate) fn is_marked(path: &Path, file: &ModelFile) -> bool {
    fs::metadata(path)
        .is_ok_and(|meta| meta.is_file() && meta.len() == file.size && marked(path, &meta, file))
}

/// Whether `path` is exactly `file`. The SHA-256 is computed only when the mark
/// of `mark_verified` is missing or no longer matches size and modification time.
pub(crate) fn is_exact(path: &Path, file: &ModelFile) -> bool {
    exact_on(path, file, &Shelf::nowhere(), &AtomicBool::new(false)).unwrap_or(false)
}

/// A named file up to this size (Whisper, an `mmproj`) is read in seconds: it does not
/// wait for the review of a model of tens of GB, which can take minutes.
const OUT_OF_TURN: u64 = 1 << 30;

/// [`is_exact`], counting what it reads on `shelf` and stopping once `cancel` is set.
pub(crate) fn exact_on(
    path: &Path,
    file: &ModelFile,
    shelf: &Shelf,
    cancel: &AtomicBool,
) -> Result<bool> {
    let Ok(meta) = fs::metadata(path) else {
        return Ok(false);
    };
    if !meta.is_file() || meta.len() != file.size {
        return Ok(false);
    }
    // Asked often: the usual answer needs nothing but the mark.
    if marked(path, &meta, file) {
        return Ok(true);
    }
    // The search, and so the rejected list, names files by their canonical path.
    let path = &fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if let Some(known) = known(path, &meta, file, shelf) {
        return Ok(known);
    }
    info!(path = %path.display(), "verifying the model file once");
    crate::local_import::phase(crate::local_import::Phase::Verifying, meta.len());
    check(
        path,
        &meta,
        file,
        shelf,
        cancel,
        file.size > OUT_OF_TURN,
        crate::local_import::advance,
    )
}

/// Copies or links the exact copy to `dir/<name>` through a verified temporary
/// file, so the destination is never left half done. Answers whether the copy
/// was available. A copy that is found shows as an import on the Downloads
/// screen, for `model` and `why`.
pub(crate) fn install(file: &ModelFile, dir: &Path, model: &str, why: &Why) -> Result<bool> {
    let dest = dir.join(file.name);
    if is_exact(&dest, file) {
        return Ok(true);
    }
    // `is_exact` already hashed a destination of the right size: not again.
    let Some(source) = find(file, Some(&dest)) else {
        return Ok(false);
    };
    let transfer = transfers::global().begin(Kind::Import, file.name, model, file.size, why);
    transfer.origin(Origin::LocalCopy, "");
    transfer.advance(0);
    match install_from(&source, file, dir, &dest, &transfer) {
        Ok(()) => {
            transfer.done();
            Ok(true)
        }
        Err(e) => {
            let (reason, status) = StopReason::of(&e, false);
            transfer.stopped(reason, status);
            Err(e)
        }
    }
}

fn install_from(
    source: &Path,
    file: &ModelFile,
    dir: &Path,
    dest: &Path,
    transfer: &Transfer,
) -> Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let temp = dir.join(format!(
        "{}.local.{}.{}.tmp",
        file.name,
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    // A hard link is free on the same volume; a copy is the fallback when the
    // library is on another disk.
    let linked = fs::hard_link(source, &temp).is_ok();
    if !linked {
        fs::copy(source, &temp)
            .with_context(|| format!("copying {} to {}", source.display(), temp.display()))?;
    }
    let result = (|| -> Result<()> {
        ensure!(
            fs::metadata(&temp)?.len() == file.size,
            "{} does not have the expected size",
            temp.display()
        );
        // `find` already verified the source's SHA, and a hard link points at the
        // same bytes: it is only recomputed after copying across volumes.
        if !linked {
            transfer.verifying();
            let hash = models::sha256_hex(&temp)?;
            ensure!(
                hash == file.sha256,
                "{} has SHA-256 {hash}, expected {}",
                temp.display(),
                file.sha256
            );
        }
        models::replace_file(&temp, dest)?;
        mark_verified(dest, file);
        Ok(())
    })();
    if let Err(e) = result {
        let _ = fs::remove_file(&temp);
        return Err(e)
            .with_context(|| format!("installing {} from {}", file.name, source.display()));
    }
    info!(from = %source.display(), to = %dest.display(), linked,
        "local GGUF installed without a download");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn hash_of(bytes: &[u8]) -> String {
        models::hex_of(Sha256::new().chain_update(bytes))
    }

    /// A small file, with its `ModelFile` pointing at the right SHA.
    fn sample() -> (Vec<u8>, String) {
        let bytes: Vec<u8> = (0..40_000u32).map(|i| (i % 251) as u8).collect();
        let hash = hash_of(&bytes);
        (bytes, hash)
    }

    fn declared<'a>(bytes: &[u8], hash: &'a str) -> ModelFile<'a> {
        ModelFile {
            name: "model.gguf",
            url: "http://127.0.0.1:1/model.gguf",
            size: bytes.len() as u64,
            sha256: hash,
        }
    }

    #[test]
    fn finds_an_exact_copy_in_a_subfolder_or_an_extensionless_blob() {
        let (bytes, hash) = sample();
        let root = tempfile::tempdir().unwrap();
        let nested = root.path().join("Models").join("Qwen");
        fs::create_dir_all(&nested).unwrap();
        fs::write(nested.join("model.gguf"), &bytes).unwrap();
        let file = declared(&bytes, &hash);
        let found = with_root(root.path(), || find(&file, None));
        assert_eq!(
            found,
            Some(fs::canonicalize(nested.join("model.gguf")).unwrap())
        );

        let blob_root = tempfile::tempdir().unwrap();
        fs::write(blob_root.path().join("sha256-abcdef"), &bytes).unwrap();
        let found = with_root(blob_root.path(), || find(&file, None));
        assert_eq!(
            found,
            Some(fs::canonicalize(blob_root.path().join("sha256-abcdef")).unwrap())
        );
    }

    #[test]
    fn a_found_copy_is_marked_so_it_is_not_hashed_again() {
        let (bytes, hash) = sample();
        let root = library_with(&bytes);
        let file = declared(&bytes, &hash);
        let found = with_root(root.path(), || find(&file, None)).unwrap();
        // Same size and modification time but other bytes: only a reread would notice.
        let modified = fs::metadata(&found).unwrap().modified().unwrap();
        let mut other = bytes.clone();
        other[5] ^= 0xFF;
        fs::write(&found, &other).unwrap();
        let handle = fs::File::options().write(true).open(&found).unwrap();
        handle.set_modified(modified).unwrap();
        drop(handle);
        assert!(
            is_exact(&found, &file),
            "the mark of the search vouches for it"
        );
        forget_verified(&found);
        assert!(!is_exact(&found, &file), "without the mark it is hashed");
    }

    #[test]
    fn rejects_same_size_with_a_different_hash() {
        let (bytes, hash) = sample();
        let root = tempfile::tempdir().unwrap();
        let mut other = bytes.clone();
        other[7] ^= 0xFF;
        fs::write(root.path().join("model.gguf"), &other).unwrap();
        let file = declared(&bytes, &hash);
        assert!(with_root(root.path(), || find(&file, None)).is_none());
    }

    #[test]
    fn rejects_the_same_name_with_a_different_size() {
        let (bytes, hash) = sample();
        let mut shorter = bytes.clone();
        shorter.pop();
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join("model.gguf"), &shorter).unwrap();
        // The declaration is still the full file's: the candidate is dropped by
        // size, before any SHA is computed.
        let file = declared(&bytes, &hash);
        assert!(with_root(root.path(), || find(&file, None)).is_none());
    }

    /// A directory link: a symlink or, on Windows without that privilege, a junction.
    fn link_dir(target: &Path, link: &Path) -> std::io::Result<()> {
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_dir(target, link).or_else(|_| {
                let status = std::process::Command::new("cmd")
                    .args(["/C", "mklink", "/J"])
                    .arg(link)
                    .arg(target)
                    .output()?
                    .status;
                status
                    .success()
                    .then_some(())
                    .ok_or_else(|| std::io::Error::other("mklink /J failed"))
            })
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(target, link)
        }
    }

    fn link_file(target: &Path, link: &Path) -> std::io::Result<()> {
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_file(target, link)
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(target, link)
        }
    }

    /// Hugging Face lays out `blobs/<sha>` plus `snapshots/<rev>/<name>` links. Both
    /// the file link and the directory link (or junction) are tried; the test fails
    /// if this machine can create neither, so the criterion is never green unproven.
    #[test]
    fn follows_the_links_of_a_hugging_face_snapshot() {
        let (bytes, hash) = sample();
        let file = declared(&bytes, &hash);
        let mut proven = 0;

        // `snapshots/abc/model.gguf` -> `blobs/sha256-abcdef`
        let library = tempfile::tempdir().unwrap();
        let blobs = library.path().join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let blob = blobs.join("sha256-abcdef");
        fs::write(&blob, &bytes).unwrap();
        let snapshot = library.path().join("snapshots").join("abc");
        fs::create_dir_all(&snapshot).unwrap();
        if link_file(&blob, &snapshot.join("model.gguf")).is_ok() {
            // Look only inside `snapshots` so the link, not the blob, is the way in.
            let found = with_root(&library.path().join("snapshots"), || find(&file, None));
            assert_eq!(found, Some(fs::canonicalize(&blob).unwrap()));
            proven += 1;
        }

        // `snapshots/abc` -> a directory elsewhere
        let library = tempfile::tempdir().unwrap();
        let real = library.path().join("real");
        fs::create_dir_all(&real).unwrap();
        fs::write(real.join("model.gguf"), &bytes).unwrap();
        let snapshots = library.path().join("snapshots");
        fs::create_dir_all(&snapshots).unwrap();
        if link_dir(&real, &snapshots.join("abc")).is_ok() {
            let found = with_root(&snapshots, || find(&file, None));
            assert_eq!(
                found,
                Some(fs::canonicalize(real.join("model.gguf")).unwrap())
            );
            proven += 1;
        }

        assert!(
            proven > 0,
            "this machine can create neither a file nor a directory link"
        );
    }

    #[test]
    fn rejects_ollama_library_models_even_at_the_manifest_size() {
        let (bytes, hash) = sample();
        let root = tempfile::tempdir().unwrap();
        let blobs = root.path().join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        // Two library blobs of the model's size but other bytes; neither may
        // stand in for the `hf.co/…` GGUF.
        let mut qwen4b = bytes.clone();
        qwen4b[0] = 0xAA;
        let mut qwen14b = bytes.clone();
        qwen14b[1] = 0xBB;
        fs::write(blobs.join("sha256-qwen3-4b"), qwen4b).unwrap();
        fs::write(blobs.join("sha256-qwen3-14b"), qwen14b).unwrap();
        let file = declared(&bytes, &hash);
        assert!(with_root(root.path(), || find(&file, None)).is_none());
    }

    #[test]
    fn ignores_partial_downloads() {
        let (bytes, hash) = sample();
        let root = tempfile::tempdir().unwrap();
        // Even with the exact bytes, a `.part` is still a temporary file.
        fs::write(root.path().join("model.gguf.part"), &bytes).unwrap();
        fs::write(root.path().join("model.gguf.part-i7"), &bytes).unwrap();
        let file = declared(&bytes, &hash);
        assert!(with_root(root.path(), || find(&file, None)).is_none());
        // `partial` is only part of a legitimate name.
        fs::write(root.path().join("x.partial.gguf"), &bytes).unwrap();
        assert!(with_root(root.path(), || find(&file, None)).is_some());
    }

    #[test]
    fn installs_an_exact_copy_and_verifies_the_destination() {
        let (bytes, hash) = sample();
        let root = tempfile::tempdir().unwrap();
        fs::create_dir_all(root.path().join("cache")).unwrap();
        fs::write(root.path().join("cache").join("sha256-1234"), &bytes).unwrap();
        let dest = tempfile::tempdir().unwrap();
        let file = declared(&bytes, &hash);
        let installed = with_root(root.path(), || {
            install(&file, dest.path(), "", &Why::client()).unwrap()
        });
        assert!(installed);
        assert_eq!(fs::read(dest.path().join(file.name)).unwrap(), bytes);
        assert!(is_exact(&dest.path().join(file.name), &file));
        assert_eq!(
            fs::read_dir(dest.path()).unwrap().count(),
            2,
            "only the file and its verified mark"
        );
    }

    #[test]
    fn a_file_installed_from_a_local_copy_is_an_import_row() {
        use crate::transfers::{Kind, Origin, Purpose, State};
        let (bytes, hash) = sample();
        let root = library_with(&bytes);
        let dest = tempfile::tempdir().unwrap();
        let file = declared(&bytes, &hash);
        let why = Why::new(Purpose::Serving, "layers 0..1");
        let installed = with_root(root.path(), || {
            install(&file, dest.path(), "import-row-test", &why).unwrap()
        });
        assert!(installed);
        let row = transfers::global()
            .rows()
            .into_iter()
            .find(|r| r.model == "import-row-test")
            .expect("an import row");
        assert_eq!((row.kind, row.origin), (Kind::Import, Origin::LocalCopy));
        assert_eq!(
            (row.purpose, row.detail.as_str()),
            (Purpose::Serving, "layers 0..1")
        );
        assert_eq!((row.state, row.done), (State::Done, row.total));
    }

    fn shelf(root: &Path, own: &Path) -> Shelf {
        Shelf {
            roots: vec![fs::canonicalize(root).unwrap()],
            own: Some(own.to_path_buf()),
            done: Arc::default(),
        }
    }

    fn search_on(shelf: &Shelf, file: &ModelFile) -> Result<Option<PathBuf>> {
        find_on(shelf, file, None, &AtomicBool::new(false))
    }

    /// Bytes of the files of the size of `file` that would have to be read.
    fn to_read(shelf: &Shelf, file: &ModelFile) -> u64 {
        shelf.look(file).unwrap_or(0)
    }

    fn read_so_far(shelf: &Shelf) -> u64 {
        shelf.done.load(Ordering::Relaxed)
    }

    #[test]
    fn a_good_copy_is_read_once() {
        let (bytes, hash) = sample();
        let (library, own) = (library_with(&bytes), tempfile::tempdir().unwrap());
        let shelf = shelf(library.path(), own.path());
        let file = declared(&bytes, &hash);
        assert_eq!(to_read(&shelf, &file), file.size);
        let found = search_on(&shelf, &file).unwrap().unwrap();
        assert_eq!(search_on(&shelf, &file).unwrap(), Some(found.clone()));
        assert!(is_exact(&found, &file));
        assert_eq!(read_so_far(&shelf), file.size);
        assert_eq!(to_read(&shelf, &file), 0);
    }

    #[test]
    fn a_different_copy_of_the_same_size_is_read_once_until_it_changes() {
        let (bytes, hash) = sample();
        let mut other = bytes.clone();
        other[5] ^= 0xFF;
        let (library, own) = (library_with(&other), tempfile::tempdir().unwrap());
        let shelf = shelf(library.path(), own.path());
        let file = declared(&bytes, &hash);
        assert_eq!(search_on(&shelf, &file).unwrap(), None);
        assert_eq!(search_on(&shelf, &file).unwrap(), None);
        assert_eq!(read_so_far(&shelf), file.size, "remembered as another file");
        assert_eq!(shelf.look(&file), None, "not a candidate any more");
        // Replaced by the good one: another modification time, so it is read again.
        let path = library.path().join("sha256-local");
        fs::write(&path, &bytes).unwrap();
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(later)
            .unwrap();
        assert!(search_on(&shelf, &file).unwrap().is_some());
    }

    #[test]
    fn a_stopped_search_is_not_a_missing_copy() {
        let (bytes, hash) = sample();
        let (library, own) = (library_with(&bytes), tempfile::tempdir().unwrap());
        let shelf = shelf(library.path(), own.path());
        let file = declared(&bytes, &hash);
        let stopped = find_on(&shelf, &file, None, &AtomicBool::new(true)).unwrap_err();
        assert!(stopped.downcast_ref::<Stopped>().is_some());
        assert_eq!(
            read_so_far(&shelf),
            0,
            "what was read and thrown away does not count"
        );
        assert!(
            search_on(&shelf, &file).unwrap().is_some(),
            "nothing was written down"
        );
    }

    #[test]
    fn two_searches_at_once_read_the_file_once() {
        let (bytes, hash) = sample();
        let (library, own) = (library_with(&bytes), tempfile::tempdir().unwrap());
        let shelf = shelf(library.path(), own.path());
        let lock = review_lock(own.path()).unwrap();
        lock.lock().unwrap();
        std::thread::scope(|threads| {
            let searches: Vec<_> = (0..2)
                .map(|_| threads.spawn(|| search_on(&shelf, &declared(&bytes, &hash)).unwrap()))
                .collect();
            std::thread::sleep(std::time::Duration::from_millis(300));
            assert_eq!(read_so_far(&shelf), 0, "both wait for the lock");
            lock.unlock().unwrap();
            for search in searches {
                assert!(search.join().unwrap().is_some());
            }
        });
        assert_eq!(read_so_far(&shelf), bytes.len() as u64);
    }

    #[test]
    fn a_search_waiting_for_the_lock_can_be_stopped() {
        let (bytes, hash) = sample();
        let (library, own) = (library_with(&bytes), tempfile::tempdir().unwrap());
        let shelf = shelf(library.path(), own.path());
        let lock = review_lock(own.path()).unwrap();
        lock.lock().unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        std::thread::scope(|threads| {
            let (shelf, file, cancel) = (&shelf, declared(&bytes, &hash), &cancel);
            let search = threads.spawn(move || find_on(shelf, &file, None, cancel));
            cancel.store(true, Ordering::Relaxed);
            assert!(search.join().unwrap().is_err());
        });
    }

    #[test]
    fn a_reading_stopped_halfway_leaves_nothing_behind() {
        let bytes = vec![7u8; 3 << 20];
        let hash = models::hex_of(Sha256::new().chain_update(&bytes));
        let (dir, own) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let shelf = shelf(dir.path(), own.path());
        let file = declared(&bytes, &hash);
        let path = dir.path().join("model.gguf");
        fs::write(&path, &bytes).unwrap();
        let meta = fs::metadata(&path).unwrap();
        let cancel = AtomicBool::new(false);
        let mut blocks = 0;
        let stopped = check(&path, &meta, &file, &shelf, &cancel, true, |_| {
            blocks += 1;
            cancel.store(true, Ordering::Relaxed);
        })
        .unwrap_err();
        assert!(stopped.is::<Stopped>());
        assert_eq!(blocks, 1, "cut after the first block");
        assert_eq!(read_so_far(&shelf), 0);
        assert!(!marked(&path, &meta, &file));
        assert_eq!(shelf.rejected(&path, &meta), None);
    }

    #[test]
    fn a_rejected_file_is_not_read_again_under_another_spelling() {
        let (bytes, hash) = sample();
        let mut other = bytes.clone();
        other[5] ^= 0xFF;
        let (library, own) = (library_with(&other), tempfile::tempdir().unwrap());
        let shelf = shelf(library.path(), own.path());
        let file = declared(&bytes, &hash);
        assert_eq!(search_on(&shelf, &file).unwrap(), None);
        // Not canonical, unlike the paths the search finds.
        let path = library.path().join("sha256-local");
        assert!(!exact_on(&path, &file, &shelf, &AtomicBool::new(false)).unwrap());
        assert_eq!(read_so_far(&shelf), file.size);
    }

    #[test]
    fn a_small_file_does_not_wait_for_the_review_of_another() {
        let (bytes, hash) = sample();
        let (library, own) = (library_with(&bytes), tempfile::tempdir().unwrap());
        let shelf = shelf(library.path(), own.path());
        let path = library.path().join("sha256-local");
        let lock = review_lock(own.path()).unwrap();
        lock.lock().unwrap();
        let (told, answer) = std::sync::mpsc::channel();
        let (asked, file_hash) = (shelf.clone(), hash.clone());
        let size = bytes.len() as u64;
        std::thread::spawn(move || {
            let file = ModelFile {
                size,
                ..declared(&[], &file_hash)
            };
            let _ = told.send(exact_on(&path, &file, &asked, &AtomicBool::new(false)).unwrap());
        });
        let answer = answer.recv_timeout(std::time::Duration::from_secs(10));
        assert_eq!(answer, Ok(true), "it waited for the lock");
        let largest = models::WHISPER_SMALL.iter().map(|file| file.size).max();
        assert!(largest.unwrap() <= OUT_OF_TURN);
    }

    #[test]
    fn a_second_check_does_not_read_the_file_again() {
        let (bytes, hash) = sample();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        fs::write(&path, &bytes).unwrap();
        let file = declared(&bytes, &hash);
        assert!(is_exact(&path, &file));
        // Same size and modification time but other bytes: only a reread would notice.
        let modified = fs::metadata(&path).unwrap().modified().unwrap();
        let mut other = bytes.clone();
        other[5] ^= 0xFF;
        fs::write(&path, &other).unwrap();
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(modified)
            .unwrap();
        assert!(is_exact(&path, &file), "the mark vouches for the file");
        // A changed modification time invalidates the mark and the hash is computed.
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(modified + std::time::Duration::from_secs(5))
            .unwrap();
        assert!(!is_exact(&path, &file));
    }
}
