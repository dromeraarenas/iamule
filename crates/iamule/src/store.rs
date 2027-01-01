//! Pieces of a model on disk, and the download of single pieces by HTTP byte ranges.
//! Every piece is checked against the manifest before it is stored and again when read.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, btree_map};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use candle_core::Device;
use candle_core::quantized::{GgmlDType, QTensor, ggml_file::qtensor_from_ggml, gguf_file};
use iamule_model::source::read_exact_at;
use iamule_model::{
    FileRows, Layout, NO_TENSOR, PLE_TABLE, PieceId, RowReader, RowTable, TensorSource,
};

use crate::local_gguf::{Shelf, Stopped};
use crate::manifest::{Manifest, RangeEntry};
use crate::models::{self, Failure, ModelFile, ModelId};
use crate::outward::Plain;
use crate::transfers::{
    self, BadChecksum, Exhausted, Kind, Origin, PeerRow, Purpose, StopReason, Transfer, Why,
};

/// Another source of pieces besides the HTTP mirrors: the nodes of the network. What
/// they announce only says whom to ask; every piece they give is checked against the
/// manifest like any other. Implementations never call back into the queue.
pub trait PeerPieces: Send + Sync {
    /// Whether some node that has not failed serves this model. Only guides the queue.
    fn any_offers(&self) -> bool;
    /// Whether some node that has not failed says it has the piece. Only guides the queue.
    fn offers(&self, id: &PieceId) -> bool;
    /// The `len` bytes of the piece, whole and from one node, unchecked. `stop` is asked
    /// between chunks. An error sets that node aside.
    fn fetch(&self, id: &PieceId, len: u64, stop: &dyn Fn() -> bool) -> Result<Vec<u8>>;
    /// The bytes `fetch` returned for `id` did not pass the manifest's SHA-256.
    fn rejected(&self, id: &PieceId);
    /// The bytes `fetch` gave passed the check and are stored.
    fn accepted(&self, _id: &PieceId, _bytes: u64) {}
    /// What each node has given in this download so far. Only for the Downloads screen.
    fn given(&self) -> Vec<PeerRow> {
        Vec::new()
    }
}

/// Fills the piece store of a model from a complete local copy, no network
/// (development and tests): `iamule seed --model-id qwen3-4b`. Without `--from`,
/// the exact GGUF is searched for in the PC's libraries and caches.
#[derive(clap::Args)]
pub struct SeedArgs {
    /// The complete GGUF. [default: look for an exact local copy]
    #[arg(long, value_name = "FILE")]
    from: Option<PathBuf>,
    /// The store to fill. [default: models/<model>/pieces]
    #[arg(long, value_name = "DIR")]
    pieces: Option<PathBuf>,
}

/// Fills the store of `model` (the global `--model-id`).
pub fn seed(args: SeedArgs, model: ModelId) -> Result<()> {
    let dir = args.pieces.unwrap_or_else(|| pieces_dir(model));
    let store = PieceStore::open(dir.clone(), Manifest::builtin(model))?;
    let imported = match args.from {
        Some(path) => store.import_file(&path)?,
        None => store.import_local(None)?,
    };
    ensure!(
        imported > 0 || store.has_node_pieces(),
        "no exact local GGUF of {model} was found; pass --from FILE"
    );
    println!(
        "{imported} pieces imported into {} ({} MB stored)",
        dir.display(),
        store.disk_bytes() >> 20
    );
    Ok(())
}

/// How much of a local copy is read at once, so a slow disk shows progress.
const READ_CHUNK: usize = 4 << 20;

/// Where the pieces of `model` live: `<models folder>/<file stem>/pieces`.
pub fn pieces_dir(model: ModelId) -> PathBuf {
    pieces_dir_among(crate::models_dir::folders(), model)
}

/// [`pieces_dir`] over the ordered `folders`: beside the GGUF in use (the first
/// folder that has it); without one, in the folder that already has pieces of the
/// model; otherwise in the first folder.
pub fn pieces_dir_among(folders: &[PathBuf], model: ModelId) -> PathBuf {
    let holds_gguf = |dir: &&PathBuf| dir.join(model.file().name).is_file();
    let holds_pieces = |dir: &&PathBuf| pieces_dir_in(dir, model).is_dir();
    let dir = (folders.iter().find(holds_gguf))
        .or_else(|| folders.iter().find(holds_pieces))
        .or(folders.first());
    let chosen = pieces_dir_in(dir.map_or(Path::new("models"), PathBuf::as_path), model);
    warn_orphan_pieces(folders, model, &chosen);
    chosen
}

/// Says, once per folder, which pieces of `model` are left unused in a folder other than
/// the one chosen: they are not moved or deleted.
fn warn_orphan_pieces(folders: &[PathBuf], model: ModelId, chosen: &Path) {
    static SAID: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    for dir in folders {
        let pieces = pieces_dir_in(dir, model);
        let orphan =
            pieces != chosen && std::fs::read_dir(&pieces).is_ok_and(|mut d| d.next().is_some());
        let mut said = SAID
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if orphan && !said.contains(&pieces) {
            tracing::warn!(
                "pieces of {model} in {} are not used: the model's pieces are kept in {}",
                pieces.display(),
                chosen.display()
            );
            said.push(pieces);
        }
    }
}

/// The same inside the models folder `dir`.
pub fn pieces_dir_in(dir: &Path, model: ModelId) -> PathBuf {
    dir.join(file_stem(model.file().name)).join("pieces")
}

/// The folder name a GGUF's pieces are kept under: its name without extension.
pub fn file_stem(name: &str) -> String {
    Path::new(name)
        .file_stem()
        .map_or_else(|| name.to_string(), |s| s.to_string_lossy().into_owned())
}

/// Whether a process is still running, for the pid in a part file's name. An
/// error we do not understand means it may be: only a process we know is gone
/// makes its part stale. A denied query (another user's elevated process) must
/// not let us delete a fetch that is still writing.
fn process_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{ERROR_INVALID_PARAMETER, ERROR_NOT_FOUND};
        use windows::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        match unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) } {
            Ok(handle) => {
                let mut code = 0;
                let alive =
                    unsafe { GetExitCodeProcess(handle, &mut code) }.is_ok_and(|_| code == 259); // STILL_ACTIVE
                let _ = unsafe { windows::Win32::Foundation::CloseHandle(handle) };
                alive
            }
            Err(err) => {
                use windows::core::HRESULT;
                let code = err.code();
                code != HRESULT::from_win32(ERROR_INVALID_PARAMETER.0)
                    && code != HRESULT::from_win32(ERROR_NOT_FOUND.0)
            }
        }
    }
    #[cfg(not(windows))]
    {
        // 0 and values above i32::MAX are no process: `kill` would read them as
        // this process group or another group.
        let Ok(pid) = i32::try_from(pid) else {
            return false;
        };
        if pid == 0 {
            return false;
        }
        if unsafe { libc::kill(pid, 0) } == 0 {
            true
        } else {
            std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
        }
    }
}

/// Whether `path` is a part no fetch can still be using: one of ours, one whose
/// process is gone, or one of the old name without a pid. A part of another live
/// process belongs to that fetch and must survive ours opening the store.
fn stale_part(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let mut right = stem.rsplit('.');
    let _counter = right.next();
    match right.next().and_then(|pid| pid.parse::<u32>().ok()) {
        Some(pid) if pid == std::process::id() => true,
        Some(pid) => !process_alive(pid),
        None => true,
    }
}

/// Name of the file in a store's folder that says which GGUFs back it.
const LINK: &str = "gguf-link.txt";

/// The GGUF files of a model a store reads its pieces from, instead of keeping a
/// second copy of them in its folder. They were verified whole (size and SHA-256,
/// see `local_gguf::is_exact`) when the store was linked to them, and each is
/// remembered with its size and modification time: while both still match, its
/// bytes are the verified ones, so no piece is hashed again to be served. One
/// listed in the link file per line: `<size> <modified nanos> <path>`, in the
/// order of the manifest's GGUF files.
struct Backing {
    files: Vec<BackedFile>,
}

struct BackedFile {
    path: PathBuf,
    len: u64,
    nanos: u128,
}

impl BackedFile {
    /// `meta` is of the file that was verified: its size and modification time.
    fn is(&self, meta: &fs::Metadata) -> bool {
        meta.is_file()
            && meta.len() == self.len
            && crate::local_gguf::modified_nanos(meta) == Some(self.nanos)
    }

    /// The file is there with the size and modification time that were verified.
    fn unchanged(&self) -> bool {
        fs::metadata(&self.path).is_ok_and(|meta| self.is(&meta))
    }

    /// The file opened for reading, if it is still the verified one. Checked on
    /// the open handle: the file that is read is the file that was checked, even
    /// if another takes its path meanwhile.
    fn open(&self) -> std::io::Result<File> {
        let file = File::open(&self.path)?;
        if !self.is(&file.metadata()?) {
            return Err(std::io::Error::other(format!(
                "{} changed since it was verified",
                self.path.display()
            )));
        }
        Ok(file)
    }
}

impl Backing {
    /// The link file of the store at `dir`, if it has one that parses and names
    /// the GGUFs of `manifest`: as many files, of the sizes it pins. A link left by
    /// a version that pinned other files for the model is not this manifest's.
    fn load(dir: &Path, manifest: &Manifest) -> Option<Self> {
        let text = fs::read_to_string(dir.join(LINK)).ok()?;
        let files = text
            .lines()
            .map(|line| {
                let mut parts = line.splitn(3, ' ');
                Some(BackedFile {
                    len: parts.next()?.parse().ok()?,
                    nanos: parts.next()?.parse().ok()?,
                    path: PathBuf::from(parts.next()?),
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let pinned = manifest.gguf_files().map(|f| f.size);
        (!files.is_empty() && files.iter().map(|f| f.len).eq(pinned)).then_some(Self { files })
    }

    /// The content of the link file. A path that would not read back the same
    /// (not Unicode, or with a line break) cannot be linked.
    fn text(&self) -> Result<String> {
        self.files
            .iter()
            .map(|f| {
                let path = f
                    .path
                    .to_str()
                    .filter(|path| !path.contains(['\n', '\r']))
                    .with_context(|| {
                        format!("{} cannot be written in a link file", f.path.display())
                    })?;
                Ok(format!("{} {} {path}\n", f.len, f.nanos))
            })
            .collect()
    }

    /// Whether every file `entry` is read from is one of these and `ok` accepts it
    /// (by its number; asked once per run of ranges in the same file).
    fn holds(&self, entry: &crate::manifest::PieceEntry, ok: impl Fn(usize) -> bool) -> bool {
        let mut last = None;
        !entry.ranges.is_empty()
            && entry.ranges.iter().all(|r| {
                let k = r.file as usize;
                last.replace(k) == Some(k) || (k < self.files.len() && ok(k))
            })
    }

    /// `entry` opened for reading: its ranges, in order, each in its file.
    fn open(&self, entry: &crate::manifest::PieceEntry) -> std::io::Result<PieceReader> {
        let mut opened: Vec<(u16, Arc<File>)> = Vec::new();
        let mut parts = Vec::with_capacity(entry.ranges.len());
        for r in &entry.ranges {
            let file = match opened.iter().find(|(k, _)| *k == r.file) {
                Some((_, file)) => file.clone(),
                None => {
                    let backed = self
                        .files
                        .get(r.file as usize)
                        .ok_or(std::io::ErrorKind::NotFound)?;
                    let file = Arc::new(backed.open()?);
                    opened.push((r.file, file.clone()));
                    file
                }
            };
            parts.push((file, r.offset, r.len));
        }
        if parts.is_empty() {
            return Err(std::io::ErrorKind::NotFound.into());
        }
        Ok(PieceReader { parts })
    }
}

/// A piece open for reading: the parts of one or more files that make it up, in order.
struct PieceReader {
    /// Each part: its file, where it starts there and how long it is.
    parts: Vec<(Arc<File>, u64, u64)>,
}

impl PieceReader {
    /// A piece stored whole in a file of its own.
    fn whole(file: File, len: u64) -> Self {
        Self {
            parts: vec![(Arc::new(file), 0, len)],
        }
    }

    /// Fill `dest` with the bytes of the piece from `offset` on.
    fn read_at(&self, dest: &mut [u8], offset: u64) -> std::io::Result<()> {
        let end = offset + dest.len() as u64;
        let mut start = 0;
        for (file, at, len) in &self.parts {
            let (from, to) = (offset.max(start), end.min(start + len));
            if from < to {
                let out = &mut dest[(from - offset) as usize..(to - offset) as usize];
                read_exact_at(file, out, at + (from - start))?;
            }
            start += len;
        }
        if end > start {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        Ok(())
    }
}

/// What a store holds, from one read of its folder and one look at each backing
/// GGUF: with [`PieceStore::has_in`] it answers for many pieces at once.
pub(crate) struct Stored {
    /// The size of every file in the folder, by name.
    sizes: HashMap<String, u64>,
    /// The store's link and, for each of its files, whether it is unchanged.
    backing: Option<(Arc<Backing>, Vec<bool>)>,
}

pub struct PieceStore {
    dir: PathBuf,
    manifest: &'static Manifest,
    /// The exact local GGUF, once searched for: `None` not searched yet,
    /// `Some(None)` searched and not found, `Some(Some(path))` verified copy. A node
    /// that grows at every memory sample must not hash the GGUFs again. The lock
    /// keeps other threads waiting while the copy is imported.
    local_copy: Arc<Mutex<Option<Option<PathBuf>>>>,
    /// The GGUF files whose bytes serve the pieces that have no `.bin` of their own
    /// (see [`Backing`]), shared by every handle on the directory.
    backing: Arc<Mutex<Option<Arc<Backing>>>>,
    /// Every piece `read`, in order: lets tests count reads.
    #[cfg(test)]
    reads: std::sync::Mutex<Vec<PieceId>>,
}

impl PieceStore {
    /// A store used only to look at what is already on disk: it creates no
    /// directory and removes no temporary file. For read-only status snapshots.
    pub(crate) fn inspect(dir: PathBuf, manifest: &'static Manifest) -> Self {
        Self {
            backing: Default::default(),
            dir,
            manifest,
            local_copy: Arc::new(Mutex::new(None)),
            #[cfg(test)]
            reads: Default::default(),
        }
    }

    pub fn open(dir: PathBuf, manifest: &'static Manifest) -> Result<Self> {
        fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        // Parts of attempts that died with their process; their names are unique, so they
        // would pile up. A part of a fetch still running in another process here is not
        // ours to remove. Opening a store is assumed to happen before our own fetches.
        for entry in fs::read_dir(&dir)?.flatten() {
            let path = entry.path();
            if crate::local_gguf::is_part(&path) && stale_part(&path) {
                let _ = fs::remove_file(path);
            }
        }
        Ok(Self {
            backing: Default::default(),
            dir,
            manifest,
            local_copy: Arc::new(Mutex::new(None)),
            #[cfg(test)]
            reads: Default::default(),
        })
    }

    /// The directory the pieces are stored in.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The manifest of the model whose pieces it stores.
    pub fn manifest(&self) -> &'static Manifest {
        self.manifest
    }

    fn bin(&self, id: &PieceId) -> PathBuf {
        self.dir.join(format!("{}.bin", id.key()))
    }

    /// The size of piece `id`, as the manifest gives it.
    pub(crate) fn piece_len(&self, id: &PieceId) -> Option<u64> {
        Some(self.manifest.piece(id)?.bytes())
    }

    /// The piece is stored, with the size the manifest gives, or the backing GGUFs
    /// hold it. Its content is checked on `read`.
    pub fn has(&self, id: &PieceId) -> bool {
        let Some(entry) = self.manifest.piece(id) else {
            return false;
        };
        fs::metadata(self.bin(id)).is_ok_and(|m| m.is_file() && m.len() == entry.bytes())
            || self.backed(entry)
    }

    /// What the store holds now, read once: see [`Stored`].
    pub(crate) fn stored_sizes(&self) -> Stored {
        let sizes: HashMap<String, u64> = fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| {
                let meta = entry.metadata().ok().filter(|m| m.is_file())?;
                Some((entry.file_name().into_string().ok()?, meta.len()))
            })
            .collect();
        let backing = sizes
            .contains_key(LINK)
            .then(|| self.with_backing(|backing| Some(backing.clone())))
            .flatten()
            .map(|backing| {
                let unchanged = backing.files.iter().map(BackedFile::unchanged).collect();
                (backing, unchanged)
            });
        Stored { sizes, backing }
    }

    /// [`PieceStore::has`], against what [`PieceStore::stored_sizes`] read.
    pub(crate) fn has_in(&self, stored: &Stored, id: &PieceId) -> bool {
        let Some(entry) = self.manifest.piece(id) else {
            return false;
        };
        stored.sizes.get(&format!("{}.bin", id.key())) == Some(&entry.bytes())
            || (stored.backing.as_ref())
                .is_some_and(|(backing, unchanged)| backing.holds(entry, |k| unchanged[k]))
    }

    fn lock_backing(&self) -> std::sync::MutexGuard<'_, Option<Arc<Backing>>> {
        self.backing
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// What `f` makes of the store's link to its GGUFs (see [`Backing`]). With no
    /// link, or one that `f` refuses, the link file is read again: another handle
    /// or process may have linked the store, or linked it to another GGUF, since
    /// this one looked.
    fn with_backing<T>(&self, f: impl Fn(&Arc<Backing>) -> Option<T>) -> Option<T> {
        let cached = self.lock_backing().clone();
        if let Some(found) = cached.as_ref().and_then(&f) {
            return Some(found);
        }
        let fresh = Backing::load(&self.dir, self.manifest).map(Arc::new);
        *self.lock_backing() = fresh.clone();
        fresh.as_ref().and_then(f)
    }

    /// Whether the backing GGUFs hold the piece `entry` and each one it is read
    /// from is still the file that was verified: the same size and modification
    /// time. A GGUF that was moved, deleted or changed makes its pieces absent,
    /// exactly as a missing `.bin` would.
    fn backed(&self, entry: &crate::manifest::PieceEntry) -> bool {
        self.with_backing(|backing| {
            backing
                .holds(entry, |k| backing.files[k].unchanged())
                .then_some(())
        })
        .is_some()
    }

    /// The piece `entry` opened in the backing GGUFs, each checked as it is opened.
    fn open_backed(
        &self,
        entry: &crate::manifest::PieceEntry,
    ) -> Option<(Arc<Backing>, PieceReader)> {
        self.with_backing(|backing| Some((backing.clone(), backing.open(entry).ok()?)))
    }

    /// Forgets the link to `backing`: the GGUFs behind `entry` no longer hold the
    /// verified bytes, although their size and modification time say they do. Their
    /// verified marks go too, so nothing trusts them again without hashing them.
    fn unlink(&self, backing: &Backing, entry: &crate::manifest::PieceEntry) {
        for r in &entry.ranges {
            if let Some(file) = backing.files.get(r.file as usize) {
                crate::local_gguf::forget_verified(&file.path);
            }
        }
        if let Ok(text) = backing.text() {
            remove_if_unchanged(&self.dir.join(LINK), text.as_bytes());
        }
        *self.lock_backing() = None;
    }

    /// The bytes of a piece, checked again against the manifest: its stored copy
    /// or else, from the backing GGUFs, its ranges. A stored piece that fails the
    /// check is deleted, so it is fetched afresh next time; a backing GGUF that
    /// fails it is unlinked.
    pub fn read(&self, id: &PieceId) -> Result<Vec<u8>> {
        self.read_telling(id, &mut |_| {})
    }

    /// [`PieceStore::read`], telling `tell` the bytes read so far.
    pub(crate) fn read_telling(&self, id: &PieceId, tell: &mut dyn FnMut(u64)) -> Result<Vec<u8>> {
        #[cfg(test)]
        self.reads.lock().unwrap().push(*id);
        let path = self.bin(id);
        let stored = read_file(&path, tell)
            .with_context(|| format!("piece {} is not stored", id.key()))
            .and_then(|bytes| {
                if let Err(e) = self.manifest.verify(id, &bytes) {
                    remove_if_unchanged(&path, &bytes);
                    // The local copy may have changed too: search for it again.
                    *self.local_copy() = None;
                    return Err(e.context("the stored piece is damaged and was deleted"));
                }
                Ok(bytes)
            });
        let not_stored = match stored {
            Ok(bytes) => {
                // Access time, kept in the mtime: the filesystem's own atime is often not updated.
                if let Ok(f) = fs::OpenOptions::new().write(true).open(&path) {
                    let _ = f.set_modified(SystemTime::now());
                }
                return Ok(bytes);
            }
            Err(e) => e,
        };
        // No good copy of its own (a damaged one must not hide the GGUF's).
        let entry = self.manifest.piece(id);
        let Some((entry, (backing, reader))) =
            entry.and_then(|entry| Some((entry, self.open_backed(entry)?)))
        else {
            return Err(not_stored);
        };
        // Hashed like a stored piece: the piece is read whole anyway.
        let mut bytes = vec![0; entry.bytes() as usize];
        let mut done = 0;
        for part in bytes.chunks_mut(READ_STEP) {
            reader
                .read_at(part, done)
                .with_context(|| format!("reading piece {} from the backing GGUF", id.key()))?;
            done += part.len() as u64;
            tell(done);
        }
        if let Err(e) = self.manifest.verify(id, &bytes) {
            self.unlink(&backing, entry);
            *self.local_copy() = None;
            return Err(e.context("the backing GGUF no longer holds this piece: unlinked"));
        }
        Ok(bytes)
    }

    /// A piece opened for reading, checked only by its size: its stored file, or
    /// else the backing GGUFs, checked by their size and modification time.
    fn open_trusted(&self, id: &PieceId) -> Result<PieceReader> {
        let entry = self
            .manifest
            .piece(id)
            .with_context(|| format!("piece {} is not in the manifest", id.key()))?;
        let want = entry.bytes();
        let stored = File::open(self.bin(id))
            .with_context(|| format!("piece {} is not stored", id.key()))
            .and_then(|file| {
                let len = file.metadata()?.len();
                ensure!(
                    len == want,
                    "piece {}: {len} bytes stored, the manifest says {want}",
                    id.key()
                );
                Ok(file)
            });
        match stored {
            Ok(file) => Ok(PieceReader::whole(file, want)),
            Err(e) => self.open_backed(entry).map(|(_, reader)| reader).ok_or(e),
        }
    }

    /// Bytes `range` of a stored piece, the piece checked only by its size: for the
    /// pieces of a disk tramo, read on every call, whose SHA-256 was checked when they
    /// were stored (recomputing it would cost a good part of the call). Only the range
    /// is read, so nothing more of the piece is in memory.
    pub fn read_trusted(&self, id: &PieceId, range: Range<u64>) -> Result<Vec<u8>> {
        let want = self
            .piece_len(id)
            .with_context(|| format!("piece {} is not in the manifest", id.key()))?;
        let file = self.open_trusted(id)?;
        // Plain: a peer that asks past the end is told so.
        ensure!(
            range.start <= range.end && range.end <= want,
            Plain(format!(
                "bytes {range:?} of piece {}, which has {want}",
                id.key()
            ))
        );
        let mut bytes = vec![0; (range.end - range.start) as usize];
        file.read_at(&mut bytes, range.start)
            .with_context(|| format!("reading piece {}", id.key()))?;
        Ok(bytes)
    }

    /// Download the piece range by range, verify it and store it atomically, trying each
    /// source of its files in order.
    /// Concurrent fetches of one piece are safe: each writes its own part file and the
    /// rename replaces the destination atomically with identical, verified bytes.
    pub fn fetch(&self, id: &PieceId) -> Result<()> {
        let entry = self
            .manifest
            .piece(id)
            .with_context(|| format!("piece {} is not in the manifest", id.key()))?;
        if self.has(id) {
            return Ok(());
        }
        let urls = self.urls();
        let sources = entry
            .ranges
            .iter()
            .map(|r| urls[r.file as usize].len())
            .min()
            .unwrap_or(1);
        models::first_ok(0..sources, format!("piece {}", id.key()), |&source| {
            self.fetch_piece(id, source, &urls, &Halt::NEVER)
        })
    }

    /// Store every piece of `ids` that is missing, downloading from all the sources at
    /// once (one thread per source, a common queue), or fail. A piece that fails on a
    /// source goes back to the queue for the others and the source rests before taking
    /// another; one that fails on every source that has it fails the call. With the queue
    /// empty, a free source repeats a piece another still fetches, so a slow source does
    /// not hold the end. `cancel` ends the call with a "cancelled" error.
    ///
    /// With `peers`, the nodes of the network are one more source, the last: a thread of
    /// its own that takes each piece whole from one node, only pieces nobody else fetches
    /// (it never races another source). A node that fails costs time, never the call:
    /// the piece goes on to the other sources.
    ///
    /// The threads are detached, not scoped: one stuck in a request that answers nothing
    /// cannot be interrupted, and must not hold the call. On a success they stop at their
    /// next chunk. On a cancel the pieces under way get a short grace to finish; on a
    /// failure they stop at their next chunk. Either way the call waits no longer than
    /// that grace and returns without them, and what they fetch later is not stored.
    pub fn fetch_all(
        &self,
        ids: &[PieceId],
        cancel: &Arc<AtomicBool>,
        peers: Option<Arc<dyn PeerPieces>>,
    ) -> Result<()> {
        self.fetch_all_for(ids, cancel, peers, &Why::client())
    }

    /// `fetch_all`, saying what the pieces are for, so the Downloads screen shows one row
    /// for the call: its bytes, the nodes that gave them and why it stopped, if it did.
    pub fn fetch_all_for(
        &self,
        ids: &[PieceId],
        cancel: &Arc<AtomicBool>,
        peers: Option<Arc<dyn PeerPieces>>,
        why: &Why,
    ) -> Result<()> {
        let mut left: Vec<PieceId> = Vec::new();
        let mut seen = HashSet::new();
        for id in ids {
            ensure!(
                self.manifest.piece(id).is_some(),
                "piece {} is not in the manifest",
                id.key()
            );
            if seen.insert(*id) && !self.has(id) {
                left.push(*id);
            }
        }
        if left.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        let bytes = left.iter().filter_map(|id| self.piece_len(id)).sum::<u64>();
        let mb = bytes >> 20;
        let transfer = transfers::global().begin(
            Kind::Pieces,
            &format!("{} pieces", left.len()),
            &self.manifest.model,
            bytes,
            why,
        );
        let queue = Arc::new(Queue::new(left, self, cancel.clone(), peers));
        let (total, hosts) = (queue.total, &queue.hosts);
        tracing::info!(pieces = total, mb, sources = hosts.len(), "fetching pieces");
        for (source, host) in hosts.iter().enumerate() {
            let (store, worker) = (self.handle(), queue.clone());
            let spawned = std::thread::Builder::new()
                .name(format!("fetch-{host}"))
                .spawn(move || worker.work(&store, source));
            if let Err(e) = spawned {
                tracing::warn!("no thread for source {host}: {e}");
                queue.leave();
            }
        }
        let outcome = queue.wait(&transfer);
        let (stats, left, reason) = {
            let state = queue.state.lock().unwrap();
            (
                state.per_source.clone(),
                state.left.len(),
                state.last_reason,
            )
        };
        let secs = started.elapsed().as_secs_f64().max(0.001);
        for (host, (pieces, bytes)) in hosts.iter().zip(stats) {
            let mb = bytes as f64 / (1 << 20) as f64;
            tracing::info!(
                source = host.as_str(),
                pieces,
                mb = mb as u64,
                mb_per_s = format!("{:.1}", mb / secs),
                "fetched from source"
            );
        }
        let done = total - left;
        match &outcome {
            Ok(()) => {
                tracing::info!(took = ?started.elapsed(), "pieces fetched");
                transfer.done();
            }
            Err(e) => {
                tracing::warn!(
                    took = ?started.elapsed(),
                    done,
                    of = total,
                    "fetching pieces ended early: {e:#}"
                );
                let (reason, status) = if cancel.load(Ordering::Relaxed) {
                    (StopReason::Cancelled, None)
                } else {
                    reason.unwrap_or_else(|| StopReason::of(e, false))
                };
                transfer.stopped(reason, status);
            }
        }
        outcome
    }

    /// Another handle on the same directory, for the threads of `fetch_all`. Unlike `open`
    /// it does not clear the part files, which belong to fetches in progress.
    fn handle(&self) -> PieceStore {
        PieceStore {
            dir: self.dir.clone(),
            manifest: self.manifest,
            local_copy: self.local_copy.clone(),
            backing: self.backing.clone(),
            #[cfg(test)]
            reads: Default::default(),
        }
    }

    /// The whole piece from source number `source` of each file of its ranges (`urls`, as
    /// `PieceStore::urls` gives them), verified and stored; an error if a file has no such
    /// source. `halt.stop` is asked between chunks and, once true, ends the fetch with a
    /// "stopped" error and nothing stored. Once `halt.no_retry` is true, a request that
    /// fails is not tried again (the fetch ends with a "cancelled" error), while the ones
    /// that succeed go on. Safe to call from several threads for one piece (see `fetch`).
    fn fetch_piece(
        &self,
        id: &PieceId,
        source: usize,
        urls: &[Vec<String>],
        halt: &Halt,
    ) -> Result<()> {
        let entry = self
            .manifest
            .piece(id)
            .with_context(|| format!("piece {} is not in the manifest", id.key()))?;
        // A thread that comes late to a call already over must not even reserve the buffer.
        ensure!(!(halt.stop)(), "stopped");
        let mut bytes = Vec::with_capacity(entry.bytes() as usize);
        for r in &entry.ranges {
            let url = urls
                .get(r.file as usize)
                .with_context(|| format!("piece {}: no file {}", entry.key, r.file))?
                .get(source)
                .with_context(|| {
                    format!(
                        "piece {}: file {} has no source {source}",
                        entry.key, r.file
                    )
                })?;
            fetch_range(url, r.offset, r.len, CHUNK, halt, &mut bytes)
                .with_context(|| format!("piece {}", entry.key))?;
        }
        self.verify_and_store(id, &bytes, halt, || {})
    }

    /// The whole piece from the nodes (`peers`), verified and stored: the only way their
    /// bytes reach the disk. Errors as `fetch_piece`'s do.
    fn fetch_piece_from_peers(
        &self,
        id: &PieceId,
        peers: &dyn PeerPieces,
        halt: &Halt,
    ) -> Result<()> {
        let len = self
            .piece_len(id)
            .with_context(|| format!("piece {} is not in the manifest", id.key()))?;
        ensure!(!(halt.stop)(), "stopped");
        let bytes = peers.fetch(id, len, halt.stop)?;
        self.verify_and_store(id, &bytes, halt, || peers.rejected(id))?;
        peers.accepted(id, len);
        Ok(())
    }

    /// Checks the bytes of a whole piece against the manifest and stores them. `on_bad`
    /// runs when the check fails.
    fn verify_and_store(
        &self,
        id: &PieceId,
        bytes: &[u8],
        halt: &Halt,
        on_bad: impl FnOnce(),
    ) -> Result<()> {
        // A copy that lost its race must not store (it may come after an eviction).
        ensure!(!(halt.stop)(), "stopped");
        self.manifest
            .verify(id, bytes)
            .inspect_err(|_| on_bad())
            .map_err(|e| e.context(BadChecksum))?;
        self.store_gated(&self.bin(id), bytes, halt)
    }

    /// Every source of every file of the manifest, in order of preference.
    fn urls(&self) -> Vec<Vec<String>> {
        self.manifest
            .files
            .iter()
            .map(|f| models::mirrors(&f.url))
            .collect()
    }

    /// Store a piece obtained some other way (a local copy of the model, say): it is
    /// verified against the manifest and stored atomically, exactly as `fetch` does.
    pub fn import(&self, id: &PieceId, bytes: &[u8]) -> Result<()> {
        self.manifest.verify(id, bytes)?;
        self.store(&self.bin(id), bytes)
    }

    /// The path of each GGUF of the model, given the one that `path` names: a split
    /// model's others sit beside it, named as the manifest's URLs say.
    fn gguf_paths(&self, path: &Path) -> Result<Vec<PathBuf>> {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let files: Vec<&crate::manifest::SourceFile> = self.manifest.gguf_files().collect();
        files
            .iter()
            .enumerate()
            .map(|(k, f)| {
                // A generated manifest in a test may pin no URL: then the one
                // file it has is the one `path` names.
                if files.len() == 1 {
                    // A single GGUF is the one the caller named, whatever its
                    // manifest URL says (tests and local copies rename it).
                    return Ok(path.to_path_buf());
                }
                let name = Some(f.local_name())
                    .filter(|n| !n.is_empty())
                    .with_context(|| format!("file {k} has no name in the manifest"))?;
                Ok(dir.join(name))
            })
            .collect()
    }

    /// Makes the pieces of the model readable from the GGUF at `path` (and, for a
    /// split model, its siblings) without copying them: every GGUF is verified whole
    /// (a verified mark makes that free after the first time), the headers are
    /// stored, and the link file that names the GGUFs is written last, so a start
    /// interrupted before it leaves nothing half done. Pieces already stored keep
    /// their own file.
    fn link_local(&self, path: &Path, shelf: &Shelf, cancel: &AtomicBool) -> Result<()> {
        let mut files = Vec::new();
        for (k, (file, gguf)) in self
            .manifest
            .gguf_files()
            .zip(self.gguf_paths(path)?)
            .enumerate()
        {
            ensure!(
                crate::local_gguf::exact_on(&gguf, &self.model_file(file), shelf, cancel)?,
                "{} is not the file the manifest pins",
                gguf.display()
            );
            let mut handle = File::open(&gguf)?;
            let meta = handle.metadata()?;
            let mut header = vec![0; file.header_len as usize];
            handle
                .read_exact(&mut header)
                .with_context(|| format!("reading the header of {}", gguf.display()))?;
            self.import_header(k, &header)?;
            files.push(BackedFile {
                // Absolute: the node may start from another folder next time.
                path: std::path::absolute(&gguf)?,
                len: meta.len(),
                nanos: crate::local_gguf::modified_nanos(&meta).context("no modification time")?,
            });
        }
        ensure!(!files.is_empty(), "the manifest has no GGUF");
        let backing = Backing { files };
        self.store(&self.dir.join(LINK), backing.text()?.as_bytes())?;
        *self.lock_backing() = Some(Arc::new(backing));
        Ok(())
    }

    /// Stores every piece and header of a complete local copy of the model, checked
    /// against the manifest as a download would be; pieces already stored are skipped.
    /// A model split into several GGUFs is read from all of them, beside `path` and
    /// named as the manifest's URLs say. The MTP's safetensors is not read: only a
    /// client fetches it. Returns how many pieces were imported. No network.
    pub fn import_file(&self, path: &Path) -> Result<usize> {
        self.import_file_for(path, None, None)
    }

    /// Like `import_file`, but only brings the pieces of `want`: a node that just
    /// made room must not refill the disk with pieces it does not need.
    /// With `why`, the pieces it brings show as one import row.
    fn import_file_for(
        &self,
        path: &Path,
        want: Option<&HashSet<PieceId>>,
        why: Option<&Why>,
    ) -> Result<usize> {
        let files: Vec<&crate::manifest::SourceFile> = self.manifest.gguf_files().collect();
        let paths = self.gguf_paths(path)?;
        let mut handles = paths
            .iter()
            .map(|p| File::open(p).with_context(|| format!("opening {}", p.display())))
            .collect::<Result<Vec<_>>>()?;
        let mut read_at = |file: u16, offset: u64, len: u64| -> Result<Vec<u8>> {
            let mut bytes = vec![0; len as usize];
            let handle = handles
                .get_mut(file as usize)
                .with_context(|| format!("no file {file} in the manifest"))?;
            handle.seek(SeekFrom::Start(offset))?;
            // In chunks, so the import can say how far it is on a slow disk.
            for chunk in bytes.chunks_mut(READ_CHUNK) {
                handle.read_exact(chunk).with_context(|| {
                    format!(
                        "reading {len} bytes at {offset} of {}",
                        paths[file as usize].display()
                    )
                })?;
                crate::local_import::advance(chunk.len() as u64);
            }
            Ok(bytes)
        };
        for (k, file) in files.iter().enumerate() {
            let header = read_at(k as u16, 0, file.header_len)?;
            self.import_header(k, &header).with_context(|| {
                format!("{} is not {}", paths[k].display(), self.manifest.model)
            })?;
        }
        let mut todo = Vec::new();
        for entry in &self.manifest.pieces {
            let id = PieceId::parse(&entry.key)
                .with_context(|| format!("piece key {:?} does not parse", entry.key))?;
            // The MTP lives in the safetensors, not in the GGUF: only a client asks for it.
            if id == PieceId::Mtp || self.has(&id) || want.is_some_and(|want| !want.contains(&id)) {
                continue;
            }
            todo.push((id, entry));
        }
        crate::local_import::phase(
            crate::local_import::Phase::Importing,
            todo.iter().map(|(_, entry)| entry.bytes()).sum(),
        );
        let transfer = why.filter(|_| !todo.is_empty()).map(|why| {
            let name = path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            let total = todo.iter().map(|(_, entry)| entry.bytes()).sum();
            let transfer =
                transfers::global().begin(Kind::Import, &name, &self.manifest.model, total, why);
            transfer.origin(Origin::LocalCopy, "");
            transfer.advance(0);
            transfer
        });
        let mut imported = 0;
        let mut bytes_done = 0;
        let result = (|| -> Result<()> {
            for (id, entry) in &todo {
                let len = entry.ranges.iter().map(|r| r.len).sum::<u64>() as usize;
                let mut bytes = Vec::with_capacity(len);
                for r in &entry.ranges {
                    bytes.extend(read_at(r.file, r.offset, r.len)?);
                }
                self.import(id, &bytes)
                    .with_context(|| format!("piece {} of {}", entry.key, path.display()))?;
                imported += 1;
                bytes_done += entry.bytes();
                if let Some(transfer) = &transfer {
                    transfer.advance(bytes_done);
                }
            }
            Ok(())
        })();
        if let Some(transfer) = transfer {
            match &result {
                Ok(()) => transfer.done(),
                Err(e) => transfer.failed(e),
            }
        }
        result.map(|()| imported)
    }

    /// Imports pieces of the model from an exact GGUF in the local libraries and
    /// caches, no network. `want` limits it to those pieces (a node that just made
    /// room must not refill the disk with pieces it will not serve); `None` takes
    /// them all, and an empty set takes only the header. The copy is searched for
    /// and hashed once per store: a node can ask to grow at every memory sample.
    /// Returns how many pieces were imported.
    pub fn import_local(&self, want: Option<&[PieceId]>) -> Result<usize> {
        self.import_local_for(want, &Why::client())
    }

    /// `import_local`, showing the pieces it brings as an import row for `why`.
    pub fn import_local_for(&self, want: Option<&[PieceId]>, why: &Why) -> Result<usize> {
        let shelf = Shelf::here();
        self.import_local_on(want, Some(why), &shelf, &AtomicBool::new(false))
    }

    /// `import_local_for`, looking on `shelf` and stopping once `cancel` is set.
    /// Without `why` the pieces are only linked to the GGUF, never copied from it.
    pub(crate) fn import_local_on(
        &self,
        want: Option<&[PieceId]>,
        why: Option<&Why>,
        shelf: &Shelf,
        cancel: &AtomicBool,
    ) -> Result<usize> {
        let want: Option<HashSet<PieceId>> = want.map(|ids| ids.iter().copied().collect());
        if !self.needs_local_import(want.as_ref()) || matches!(*self.local_copy(), Some(None)) {
            return Ok(0);
        }
        // With no file here that could be the copy there is nothing to read, and no
        // lock file is left in the store.
        let gguf = self.manifest.files.first().context("empty manifest")?;
        if self.local_copy().is_none() && shelf.look(&self.model_file(gguf)).is_none() {
            *self.local_copy() = Some(None);
            return Ok(0);
        }
        // One reader of the copy at a time, also across processes: a disk that
        // seeks between two readers is several times slower than either alone.
        // The wait is for the file lock only: `local_copy` is not held, so the
        // reads and fetches of this process go on while another one imports.
        let _import = crate::local_import::Import::begin(&self.dir, &self.manifest.model, cancel)?;
        // The other reader may have brought what this one wanted.
        if !self.needs_local_import(want.as_ref()) {
            return Ok(0);
        }
        // The search, which may hash for minutes, holds no lock of the store. A
        // stopped one leaves nothing behind.
        let known = self.local_copy().clone();
        let found = match known {
            Some(Some(path)) if path.exists() => Some(path),
            // Not searched yet, or the verified copy is gone: search again.
            _ => self.find_local_on(shelf, cancel)?,
        };
        // The lock keeps other threads from fetching over the network pieces that
        // this one is importing.
        let mut cached = self.local_copy();
        *cached = Some(found.clone());
        let Some(path) = found else {
            return Ok(0);
        };
        // Reading the pieces from the GGUF costs no disk, so nothing is copied; only
        // if it cannot be (a GGUF of a split model is not the pinned one, say) are
        // the pieces that still verify.
        let missing = self.lacking(want.as_ref()).count();
        match self.link_local(&path, shelf, cancel) {
            Ok(()) => return Ok(missing),
            Err(e) if e.is::<Stopped>() => return Err(e),
            Err(e) => tracing::warn!("could not read the pieces from {}: {e:#}", path.display()),
        }
        let Some(why) = why else {
            return Ok(0);
        };
        self.import_file_for(&path, want.as_ref(), Some(why))
            .with_context(|| format!("importing the local copy {}", path.display()))
            .inspect_err(|e| {
                tracing::warn!("could not import a local GGUF: {e:#}");
                // The copy changed under us: search (and hash) again next time.
                *cached = None;
            })
    }

    /// The exact local copy of the GGUF, searched for on `shelf`.
    fn find_local_on(&self, shelf: &Shelf, cancel: &AtomicBool) -> Result<Option<PathBuf>> {
        let gguf = self.manifest.files.first().context("empty manifest")?;
        crate::local_gguf::find_on(shelf, &self.model_file(gguf), None, cancel)
    }

    /// Reviews the local copy of the model, if any, and makes its pieces readable,
    /// copying none. Whether the store has all a node may serve afterwards.
    pub(crate) fn review(&self, shelf: &Shelf, cancel: &AtomicBool) -> Result<bool> {
        if self.has_node_pieces() {
            return Ok(true);
        }
        // Searched before any lock of the store is taken.
        let found = self.find_local_on(shelf, cancel)?;
        *self.local_copy() = Some(found);
        self.import_local_on(None, None, shelf, cancel)?;
        Ok(self.has_node_pieces())
    }

    /// What `review` has to go on: `None` if there is no local file it could use,
    /// and otherwise the bytes it would read (0 for a copy already verified).
    pub(crate) fn local_candidate(&self, shelf: &Shelf) -> Option<u64> {
        if self.has_node_pieces() {
            return None;
        }
        let mut files = self.manifest.gguf_files();
        let first = shelf.look(&self.model_file(files.next()?))?;
        let rest = files.filter_map(|file| shelf.look(&self.model_file(file)));
        Some(first + rest.sum::<u64>())
    }

    /// Whether the disk holds something of the model already verified: a piece a
    /// node may serve, or a local copy that needs no reading.
    pub(crate) fn holds_verified(&self, shelf: &Shelf) -> bool {
        self.manifest.node_pieces().any(|(id, _)| self.has(&id))
            || (self.manifest.gguf_files())
                .all(|file| shelf.look(&self.model_file(file)) == Some(0))
    }

    /// What the search for the local copy found, `None` before any.
    #[cfg(test)]
    pub(crate) fn found_copy(&self) -> Option<Option<PathBuf>> {
        self.local_copy().clone()
    }

    /// File `file` of the manifest, as the search for local copies names it.
    fn model_file<'a>(&'a self, file: &'a crate::manifest::SourceFile) -> ModelFile<'a> {
        ModelFile {
            name: &self.manifest.model,
            url: &file.url,
            size: file.size,
            sha256: &file.sha256,
        }
    }

    /// Makes the pieces of the model readable from an exact local GGUF in the store at
    /// `dir`, if there is one: nothing of it is copied (see `link_local`). A store that
    /// already serves its pieces, from its own files or from a GGUF, is left alone;
    /// one that an earlier start left without them (an old copy cut short, say) is
    /// completed. Unlike `open` plus `import_local`, it creates no folder for a model
    /// that has no local copy.
    fn adopt_local_on(
        dir: PathBuf,
        manifest: &'static Manifest,
        shelf: &Shelf,
        cancel: &AtomicBool,
    ) -> Result<usize> {
        let probe = Self::inspect(dir.clone(), manifest);
        if probe.has_node_pieces() {
            return Ok(0);
        }
        let Some(path) = probe.find_local_on(shelf, cancel)? else {
            return Ok(0);
        };
        let store = Self::open(dir, manifest)?;
        *store.local_copy() = Some(Some(path));
        store.import_local_on(None, Some(&Why::new(Purpose::Adopted, "")), shelf, cancel)
    }

    /// Imports the MTP piece and the headers of its safetensors shards from a
    /// local copy of each shard, no network. Each shard is searched for by size
    /// and SHA-256 ([`crate::local_gguf::find_with_extra`]), first in `extra`
    /// (the GGUF's folder, where the shards usually sit beside it) and then in
    /// the model libraries; the MTP piece is rebuilt by concatenating its
    /// ranges in order, exactly as `fetch` would download them, and verified
    /// against the manifest. Returns how many shards were imported (headers
    /// and the MTP piece count as one each). No network.
    #[cfg(test)]
    pub fn import_mtp_local(&self, extra: &Path) -> Result<usize> {
        let mtp_files = self.manifest.mtp_files();
        if mtp_files.is_empty() {
            return Ok(0);
        }
        // Find each local shard once; missing shards abort (the MTP piece spans
        // every shard, so a single missing one leaves the piece unreadable).
        // Indexed by manifest file, as the MTP ranges name them.
        let mut shard_paths = vec![PathBuf::new(); self.manifest.files.len()];
        for &k in &mtp_files {
            let file = &self.manifest.files[k];
            let Some(path) = crate::local_gguf::find_with_extra(
                &ModelFile {
                    name: file.local_name(),
                    url: &file.url,
                    size: file.size,
                    sha256: &file.sha256,
                },
                extra,
                None,
            ) else {
                return Ok(0);
            };
            shard_paths[k] = path;
        }
        let mut imported = 0;
        // Import each shard's header if it is missing or damaged.
        for &k in &mtp_files {
            let (file, path) = (&self.manifest.files[k], &shard_paths[k]);
            let cached = fs::read(self.header_bin(k))
                .map(|bytes| self.check_header(k, &bytes).is_ok())
                .unwrap_or(false);
            if cached {
                continue;
            }
            let mut handle = File::open(path)
                .with_context(|| format!("opening the local shard {}", path.display()))?;
            let mut header = vec![0; file.header_len as usize];
            handle
                .read_exact(&mut header)
                .with_context(|| format!("reading the header of {}", path.display()))?;
            self.import_header(k, &header)?;
            imported += 1;
        }
        if self.has(&PieceId::Mtp) {
            return Ok(imported);
        }
        // Rebuild the MTP piece from its ranges, in order, from the local shards.
        let entry = self
            .manifest
            .piece(&PieceId::Mtp)
            .context("the manifest has no MTP piece")?;
        let mut bytes = Vec::with_capacity(entry.ranges.iter().map(|r| r.len as usize).sum());
        for r in &entry.ranges {
            let path = &shard_paths[r.file as usize];
            let mut handle = File::open(path).with_context(|| "opening the local shard")?;
            handle.seek(SeekFrom::Start(r.offset))?;
            let mut buf = vec![0; r.len as usize];
            handle.read_exact(&mut buf)?;
            bytes.extend(buf);
        }
        self.import(&PieceId::Mtp, &bytes)?;
        Ok(imported + 1)
    }

    fn local_copy(&self) -> std::sync::MutexGuard<'_, Option<Option<PathBuf>>> {
        self.local_copy
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Whether a local GGUF can still bring a header or a piece. The header is
    /// checked on disk: `headers()` would download it, which is what is avoided.
    fn needs_local_import(&self, want: Option<&HashSet<PieceId>>) -> bool {
        let header = self.manifest.gguf_files().enumerate().any(|(k, _)| {
            match fs::read(self.header_bin(k)) {
                Ok(bytes) => self.check_header(k, &bytes).is_err(),
                Err(_) => true,
            }
        });
        header || self.lacking(want).next().is_some()
    }

    /// The pieces of `want` (all, without it) that a GGUF holds and the store
    /// lacks. The MTP lives in the safetensors: only a client asks for it.
    fn lacking<'a>(
        &'a self,
        want: Option<&'a HashSet<PieceId>>,
    ) -> impl Iterator<Item = PieceId> + 'a {
        (self.manifest.pieces.iter())
            .filter_map(|p| PieceId::parse(&p.key))
            .filter(move |id| {
                *id != PieceId::Mtp && want.is_none_or(|want| want.contains(id)) && !self.has(id)
            })
    }

    /// The first `header_len` bytes of every GGUF file, checked against `header_sha256`.
    /// Cached as `header-<file>.bin`. The safetensors file of the MTP is not fetched:
    /// only `mtp_header` does.
    pub fn headers(&self) -> Result<Vec<Vec<u8>>> {
        // A node needs the headers to read the layout before asking for any piece:
        // a local file of the right size saves that request too.
        self.headers_from_local();
        (0..self.manifest.gguf_files().count())
            .map(|k| self.header(k))
            .collect()
    }

    /// Takes each header the store lacks from a local file of its model's size, if
    /// one has it: only its first bytes are read, and they are checked. That says
    /// nothing about the rest of the file, so no piece is linked on it.
    fn headers_from_local(&self) {
        let mut shelf = None;
        for (k, file) in self.manifest.gguf_files().enumerate() {
            if fs::read(self.header_bin(k)).is_ok_and(|b| self.check_header(k, &b).is_ok()) {
                continue;
            }
            let shelf = shelf.get_or_insert_with(Shelf::here);
            shelf.any_of_size(&self.model_file(file), |path| {
                let mut bytes = vec![0; file.header_len as usize];
                File::open(path)
                    .and_then(|mut f| f.read_exact(&mut bytes))
                    .is_ok()
                    && self.import_header(k, &bytes).is_ok()
            });
        }
    }

    /// Where the header of GGUF file `k` is. If it is not here it is fetched as
    /// `headers` does, but only if `may_fetch`: else only a local copy of the
    /// model can bring it.
    pub fn header_file(&self, k: usize, may_fetch: bool) -> Result<PathBuf> {
        self.headers_from_local();
        let bin = self.header_bin(k);
        if may_fetch {
            self.header(k)?;
        } else {
            let here = fs::read(&bin).is_ok_and(|bytes| self.check_header(k, &bytes).is_ok());
            ensure!(here, "the model's header is not on this PC");
        }
        Ok(bin)
    }

    /// The header of the file with the MTP piece, as `headers` gives the others.
    /// A model whose MTP spans several safetensors shards (Qwen3.5/3.6) gives
    /// one header per shard, in the order the manifest lists them; the only
    /// shard of a single-file MTP (GLM) gives just one.
    pub fn mtp_headers(&self) -> Result<Vec<Vec<u8>>> {
        let files = self.manifest.mtp_files();
        ensure!(!files.is_empty(), "the model has no MTP piece");
        files.iter().map(|&k| self.header(k)).collect()
    }

    fn header(&self, k: usize) -> Result<Vec<u8>> {
        let file = &self.manifest.files[k];
        let bin = self.header_bin(k);
        if let Ok(bytes) = fs::read(&bin) {
            if self.check_header(k, &bytes).is_ok() {
                return Ok(bytes);
            }
            remove_if_unchanged(&bin, &bytes);
        }
        models::first_ok(models::mirrors(&file.url), format!("header {k}"), |url| {
            let mut bytes = Vec::with_capacity(file.header_len as usize);
            fetch_range(url, 0, file.header_len, CHUNK, &Halt::NEVER, &mut bytes)
                .with_context(|| format!("header {k}"))?;
            self.import_header(k, &bytes)?;
            Ok(bytes)
        })
    }

    /// Store the header of file `file` obtained some other way, checked as `headers` does.
    pub fn import_header(&self, file: usize, bytes: &[u8]) -> Result<()> {
        self.check_header(file, bytes)?;
        self.store(&self.header_bin(file), bytes)
    }

    fn header_bin(&self, file: usize) -> PathBuf {
        self.dir.join(format!("header-{file}.bin"))
    }

    fn check_header(&self, k: usize, bytes: &[u8]) -> Result<()> {
        self.manifest
            .files
            .get(k)
            .with_context(|| format!("the manifest has no file {k}"))?
            .check_header(k, bytes)
    }

    /// Write to a part file of its own (`<dest stem>.<pid>.<n>.part`), then rename it over
    /// `dest`, which replaces atomically: there is never a moment without `dest` and
    /// concurrent writers never share a file. Nothing is left behind on failure.
    fn store(&self, dest: &Path, bytes: &[u8]) -> Result<()> {
        self.store_gated(dest, bytes, &Halt::NEVER)
    }

    /// Like `store`, but the rename that makes the file visible is the `halt.commit` step:
    /// the bytes are written and synced to a part file first, which is deleted if the
    /// commit refuses.
    fn store_gated(&self, dest: &Path, bytes: &[u8], halt: &Halt) -> Result<()> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let stem = dest
            .file_stem()
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        let part = self.dir.join(format!(
            "{stem}.{}.{}.part",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let write = || -> Result<()> {
            let mut f = File::create(&part)?;
            f.write_all(bytes)?;
            f.sync_all()?;
            drop(f);
            (halt.commit)(&mut || Ok(fs::rename(&part, dest)?))
        };
        write().inspect_err(|_| {
            let _ = fs::remove_file(&part);
        })
    }

    /// The stored pieces with their size and last use, oldest use first.
    fn pieces(&self) -> Vec<(PieceId, u64, SystemTime)> {
        let Ok(dir) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut out: Vec<_> = dir
            .filter_map(|e| {
                let e = e.ok()?;
                let name = e.file_name().into_string().ok()?;
                let id = PieceId::parse(name.strip_suffix(".bin")?)?;
                let meta = e.metadata().ok()?;
                meta.is_file().then(|| {
                    (
                        id,
                        meta.len(),
                        meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                    )
                })
            })
            .collect();
        out.sort_by_key(|&(_, _, used)| used);
        out
    }

    /// Bytes taken by the stored pieces (headers not included).
    pub fn disk_bytes(&self) -> u64 {
        self.pieces().iter().map(|p| p.1).sum()
    }

    /// Delete the least recently used pieces, never one in `keep`, until the pieces fit in
    /// `max_bytes`. If the pinned ones alone exceed it, the rest is still deleted and
    /// that is not an error. Returns the bytes the pieces take then.
    pub fn evict_until(&self, max_bytes: u64, keep: &BTreeSet<PieceId>) -> Result<u64> {
        let pieces = self.pieces();
        let mut total: u64 = pieces.iter().map(|p| p.1).sum();
        for (id, size, _) in pieces {
            if total <= max_bytes {
                break;
            }
            if keep.contains(&id) {
                continue;
            }
            fs::remove_file(self.bin(&id))
                .with_context(|| format!("deleting piece {}", id.key()))?;
            total -= size;
        }
        Ok(total)
    }

    /// Whether every piece a node may serve is stored: all but the ends and the MTP,
    /// which only clients load.
    pub fn has_node_pieces(&self) -> bool {
        self.manifest.node_pieces().all(|(id, _)| self.has(&id))
    }
}

/// Whether `model` is whole on this PC: its GGUFs, or every piece a node and its
/// client part need. Nothing would be downloaded to serve it.
pub(crate) fn is_here(model: ModelId) -> bool {
    models::on_disk(model) || holds_whole(pieces_dir(model), Manifest::builtin(model))
}

/// Whether the store in `dir` has every node piece and the ends. It creates nothing.
fn holds_whole(dir: PathBuf, manifest: &'static Manifest) -> bool {
    let store = PieceStore::inspect(dir, manifest);
    store.has_node_pieces() && store.has(&PieceId::Ends)
}

/// Makes the models the person already has count as downloaded: every catalogue model
/// with an exact GGUF in the local folders (the chosen models folder included) gets its
/// pieces imported, no network. `serving` is skipped: the node imports its own model.
/// Slow (it hashes a GGUF the first time), so a node runs it off its main thread.
pub(crate) fn adopt_local_models(serving: Option<ModelId>, shelf: &Shelf, cancel: &AtomicBool) {
    let models = <ModelId as clap::ValueEnum>::value_variants().iter();
    let stores = models
        .filter(|&&model| Some(model) != serving)
        .map(|&model| (pieces_dir(model), Manifest::builtin(model)));
    adopt_on(stores, shelf, cancel);
}

/// The same for some stores only, each with its folder and manifest; looking on
/// `shelf` and stopping once `cancel` is set.
pub(crate) fn adopt_on(
    stores: impl IntoIterator<Item = (PathBuf, &'static Manifest)>,
    shelf: &Shelf,
    cancel: &AtomicBool,
) {
    for (dir, manifest) in stores {
        match PieceStore::adopt_local_on(dir, manifest, shelf, cancel) {
            Ok(_) => {}
            Err(e) if e.is::<Stopped>() => return,
            Err(e) => {
                let model = &manifest.model;
                tracing::warn!("could not adopt the local copy of {model}: {e:#}");
            }
        }
    }
}

/// What a client of a model keeps in its store besides the layers: the ends,
/// the MTP and the per-layer token table, which no store evicts.
fn client_pieces(manifest: &Manifest) -> BTreeSet<PieceId> {
    let mut keep: BTreeSet<PieceId> = [PieceId::Ends, PieceId::Mtp].into();
    keep.extend(manifest.ple_pieces());
    keep
}

/// Deletes pieces of the stores of other models than the one a node serves, until they
/// take no more than `max_bytes` between them: `others` in order (the least capable
/// model first), and in each the least recently used first. Returns the bytes they
/// take then. The model served keeps its pieces while the others have any. Their
/// ends, MTP and token table stay, as in any store: a client on this PC may use them.
pub fn evict_other_models(others: &[Arc<PieceStore>], max_bytes: u64) -> Result<u64> {
    let sizes: Vec<u64> = others.iter().map(|s| s.disk_bytes()).collect();
    let mut total: u64 = sizes.iter().sum();
    for (store, before) in others.iter().zip(sizes) {
        if total <= max_bytes {
            break;
        }
        let keep = client_pieces(store.manifest());
        let after = store.evict_until(before.saturating_sub(total - max_bytes), &keep)?;
        total = total - before + after;
    }
    Ok(total)
}

/// How much of a piece is read between two reports of how far it is.
const READ_STEP: usize = 8 << 20;

/// The bytes of the file at `path`, telling `tell` how many are read so far.
fn read_file(path: &Path, tell: &mut dyn FnMut(u64)) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut file = fs::File::open(path)?;
    let mut bytes = Vec::with_capacity(file.metadata()?.len() as usize);
    while (&mut file).take(READ_STEP as u64).read_to_end(&mut bytes)? > 0 {
        tell(bytes.len() as u64);
    }
    Ok(bytes)
}

/// The tensors of a model, read from the pieces of a store; every piece is verified as
/// it is read (by its size only, for a `trusted` source). `layout` is the one
/// `Manifest::layout` built for the store's manifest.
///
/// The last piece read is kept, so the tensors of one piece, asked for one after the
/// other (as `Stage::load` does), cost one read and one verification. It stays in
/// memory until another piece is read or the source is dropped.
pub struct StoreSource<'a> {
    /// Told the bytes read so far of the piece being read.
    tell: Option<&'a mut (dyn FnMut(u64) + Send)>,
    store: &'a PieceStore,
    layout: &'a Layout,
    last: Option<(PieceId, Vec<u8>)>,
    /// Pieces are checked by their size only, and only each slice is read
    /// (`PieceStore::read_trusted`): `last` stays empty.
    trusted: bool,
}

impl<'a> StoreSource<'a> {
    pub fn new(store: &'a PieceStore, layout: &'a Layout) -> Self {
        Self {
            store,
            layout,
            last: None,
            trusted: false,
            tell: None,
        }
    }

    /// This, telling `tell` the bytes read so far of each piece.
    pub(crate) fn telling(mut self, tell: &'a mut (dyn FnMut(u64) + Send)) -> Self {
        self.tell = Some(tell);
        self
    }

    /// A source that checks its pieces by their size only: a disk tramo's, which
    /// reads them on every call.
    pub fn trusted(store: &'a PieceStore, layout: &'a Layout) -> Self {
        Self {
            trusted: true,
            ..Self::new(store, layout)
        }
    }

    /// The verified bytes of piece `id`, read unless it is the last one read.
    fn piece(&mut self, id: PieceId) -> Result<&[u8]> {
        if self.last.as_ref().is_none_or(|(last, _)| *last != id) {
            // Drop the previous piece before reading the next one.
            self.last = None;
            let bytes = match &mut self.tell {
                Some(tell) => self.store.read_telling(&id, *tell)?,
                None => self.store.read(&id)?,
            };
            self.last = Some((id, bytes));
        }
        Ok(&self.last.as_ref().expect("just read").1)
    }

    /// Slice `index` of piece `id`. The piece's bytes are its slices back to back.
    fn slice(&mut self, id: PieceId, index: usize) -> Result<QTensor> {
        let slices = &self.layout.pieces[&id];
        let entry = self
            .store
            .manifest
            .piece(&id)
            .with_context(|| format!("piece {} is not in the manifest", id.key()))?;
        ensure!(
            entry
                .ranges
                .iter()
                .copied()
                .eq(slices.iter().map(|s| RangeEntry::from(s.range))),
            "piece {}: the layout does not match the store's manifest",
            id.key()
        );
        let start: u64 = slices[..index].iter().map(|s| s.range.len).sum();
        let s = &slices[index];
        let (name, dtype, dims) = (s.name.clone(), s.dtype, s.dims.clone());
        let range = start..start + s.range.len;
        // A copy of its own: a slice at an arbitrary offset of the piece may not be
        // aligned for the block type `qtensor_from_ggml` reads it as. A trusted source
        // reads only the slice, and keeps no piece.
        let raw = if self.trusted {
            self.store.read_trusted(&id, range)?
        } else {
            self.piece(id)?[range.start as usize..range.end as usize].to_vec()
        };
        qtensor_from_ggml(dtype, &raw, dims, &Device::Cpu)
            .with_context(|| format!("tensor {name} of piece {}", id.key()))
    }

    /// The first piece that `wanted` accepts holding a slice named `name`, and its index.
    fn find(&self, name: &str, wanted: impl Fn(&PieceId) -> bool) -> Option<(PieceId, usize)> {
        self.layout
            .pieces
            .iter()
            .filter(|(id, _)| wanted(id))
            .find_map(|(id, slices)| slices.iter().position(|s| s.name == name).map(|i| (*id, i)))
    }
}

impl TensorSource for StoreSource<'_> {
    fn tensor(&mut self, name: &str) -> Result<QTensor> {
        let (id, index) = self
            .find(name, |id| !matches!(id, PieceId::Expert { .. }))
            .with_context(|| format!("{NO_TENSOR} {name} outside the expert pieces"))?;
        self.slice(id, index)
    }

    fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
        let (id, index) = self
            .find(
                name,
                |id| matches!(id, PieceId::Expert { expert: e, .. } if *e == expert),
            )
            .with_context(|| format!("no expert {expert} of {name}"))?;
        self.slice(id, index)
    }

    fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
        &self.layout.metadata
    }

    fn has(&self, name: &str) -> bool {
        self.find(name, |_| true).is_some()
    }

    /// The rows of `name` read from the stored piece that holds it, which stays
    /// on disk: a piece's bytes are its slices back to back, so a row is at
    /// the slice's offset plus its own. `None` if the piece is not stored whole,
    /// and the tensor is then loaded (and verified) as any other.
    fn row_reader(&mut self, name: &str) -> Result<Option<Box<dyn RowReader>>> {
        let Some((id, index)) = self.find(name, |id| !matches!(id, PieceId::Expert { .. })) else {
            return Ok(None);
        };
        let slices = &self.layout.pieces[&id];
        let slice = &slices[index];
        let Ok(file) = File::open(self.store.bin(&id)) else {
            return Ok(None);
        };
        if self.store.piece_len(&id) != Some(file.metadata()?.len()) {
            return Ok(None);
        }
        Ok(Some(Box::new(FileRows::new(
            file,
            slices[..index].iter().map(|s| s.range.len).sum(),
            name,
            &slice.dims,
            slice.dtype,
        )?)))
    }

    fn row_table(&mut self, name: &str) -> Result<Arc<dyn RowTable>> {
        ensure!(
            name == PLE_TABLE,
            "{name} is not a table kept in row pieces"
        );
        Ok(Arc::new(StoreRows::new(self.store, self.layout)?))
    }
}

/// The per-layer token table of a model, read from its `Ple` pieces on disk,
/// the rows asked for and no more: the pieces are checked by their size only
/// (their SHA-256 was checked when they were stored), as for a disk tramo.
struct StoreRows {
    store: PieceStore,
    /// Each piece with the first row it holds and how many rows.
    pieces: Vec<(PieceId, usize, usize)>,
    width: usize,
    row_bytes: usize,
    dtype: GgmlDType,
    /// The pieces opened so far (each when first read): a token's rows fall in
    /// as many different pieces, so they stay open from token to token.
    open: Mutex<BTreeMap<PieceId, PieceReader>>,
}

impl StoreRows {
    fn new(store: &PieceStore, layout: &Layout) -> Result<Self> {
        let mut pieces = Vec::new();
        let (mut first, mut shape) = (0, None);
        for id in layout.ple_pieces() {
            let slice = &layout.pieces[&id][0];
            let &[rows, width] = slice.dims.as_slice() else {
                bail!(
                    "the PLE piece {} is not a table: {:?}",
                    id.key(),
                    slice.dims
                )
            };
            ensure!(
                shape.is_none_or(|(w, d)| w == width && d == slice.dtype),
                "the pieces of the PLE table disagree in their width or type"
            );
            shape = Some((width, slice.dtype));
            pieces.push((id, first, rows));
            first += rows;
        }
        let (width, dtype) = shape.context("the model has no PLE table pieces")?;
        Ok(Self {
            store: store.handle(),
            pieces,
            width,
            row_bytes: iamule_model::source::row_bytes(dtype, width)?,
            dtype,
            open: Mutex::default(),
        })
    }

    /// The piece holding `row` and where the row starts in it.
    fn locate(&self, row: usize) -> Option<(PieceId, u64)> {
        let at = self.pieces.partition_point(|&(_, first, _)| first <= row);
        let &(id, first, rows) = self.pieces.get(at.checked_sub(1)?)?;
        (row < first + rows).then(|| (id, ((row - first) * self.row_bytes) as u64))
    }
}

impl RowTable for StoreRows {
    fn read(&self, rows: &[u32]) -> Result<Vec<u8>> {
        let mut out = vec![0; rows.len() * self.row_bytes];
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        for (&row, dest) in rows.iter().zip(out.chunks_exact_mut(self.row_bytes)) {
            let (id, offset) = self.locate(row as usize).with_context(|| {
                format!("row {row} is past the table's {} rows", self.shape().0)
            })?;
            let file = match open.entry(id) {
                btree_map::Entry::Occupied(e) => e.into_mut(),
                btree_map::Entry::Vacant(e) => e.insert(self.store.open_trusted(&id)?),
            };
            file.read_at(dest, offset)
                .with_context(|| format!("reading row {row} of piece {}", id.key()))?;
        }
        Ok(out)
    }

    fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    fn shape(&self) -> (usize, usize) {
        let last = self
            .pieces
            .last()
            .map_or(0, |&(_, first, rows)| first + rows);
        (last, self.width)
    }
}

/// Delete `path` only if it still holds `bytes`: another fetch may have replaced a bad
/// file with a good one since it was read.
fn remove_if_unchanged(path: &Path, bytes: &[u8]) {
    if fs::read(path).is_ok_and(|now| now == bytes) {
        let _ = fs::remove_file(path);
    }
}

/// How long a source that failed a piece rests before taking another: this the first
/// time, twice as long each time in a row, up to `REST_MAX`; a success resets it.
#[cfg(not(test))]
const REST: Duration = Duration::from_secs(5);
/// Short in tests.
#[cfg(test)]
const REST: Duration = Duration::from_millis(100);
const REST_MAX: Duration = Duration::from_secs(60);
/// How often the thread of the nodes looks for a piece it can take.
const PEERS_POLL: Duration = Duration::from_millis(100);
/// Pieces in a row a source may fail before it rests `REST_MAX` between pieces.
const GIVE_UP: u32 = 3;
/// How long a call that ends in an error waits for its threads: on a cancel the pieces
/// under way get it to finish (enough for a healthy piece), on a failure to stop. Then the
/// threads are told to abort and left behind.
#[cfg(not(test))]
const CANCEL_GRACE: Duration = Duration::from_secs(5);
/// Short in tests.
#[cfg(test)]
const CANCEL_GRACE: Duration = Duration::from_secs(3);
/// The progress line of a long call.
const PROGRESS_EVERY: Duration = Duration::from_secs(30);

/// The queue of `PieceStore::fetch_all`, shared by the threads of its sources and the
/// call that waits for them.
struct Queue {
    state: Mutex<QueueState>,
    /// Woken when the state changes in a way the waiting call or a resting source cares for.
    changed: Condvar,
    /// Set when the call ends, for whatever reason: the threads stop at their next chunk.
    abort: AtomicBool,
    /// The caller's: set to end the call, which the threads see at once.
    cancel: Arc<AtomicBool>,
    /// The pieces the call started with.
    total: usize,
    /// Every source of every file of the manifest, from `PieceStore::urls`.
    urls: Vec<Vec<String>>,
    /// How many sources have each piece (all the files of its ranges have them).
    sources: HashMap<PieceId, usize>,
    /// The host of each source, which is a thread: as many as the most any piece has,
    /// and the nodes (labelled `peers`) after them.
    hosts: Vec<String>,
    /// The nodes of the network, as the source after the last HTTP one.
    peers: Option<Arc<dyn PeerPieces>>,
}

struct QueueState {
    /// The pieces not stored yet.
    left: Vec<PieceId>,
    /// The attempts in course: piece and source.
    active: Vec<(PieceId, usize)>,
    /// How many times the nodes failed each piece.
    peer_fails: HashMap<PieceId, u32>,
    /// The attempts that failed, which are not repeated.
    failed: HashSet<(PieceId, usize)>,
    error: Option<anyhow::Error>,
    /// The last error each piece had on some source.
    causes: HashMap<PieceId, String>,
    /// Pieces and bytes stored first by each source.
    per_source: Vec<(u32, u64)>,
    /// The threads still running.
    running: usize,
    /// Bytes of the pieces under way, as each attempt has fetched them so far.
    flying: HashMap<(PieceId, usize), u64>,
    /// Pieces an HTTP source stored after the nodes failed them.
    peer_fallbacks: u32,
    /// Failed attempts, for the number of the next one.
    failures: u32,
    /// The reason (and HTTP status) of the last error, for the row of the call.
    last_reason: Option<(StopReason, Option<u16>)>,
}

impl QueueState {
    /// Pieces stored first by some source.
    fn stored(&self) -> usize {
        self.per_source.iter().map(|s| s.0 as usize).sum()
    }

    /// Bytes stored plus the most any attempt has fetched of each piece left. The nodes
    /// give a piece whole, so only the HTTP sources show bytes under way.
    fn bytes_so_far(&self) -> u64 {
        let stored: u64 = self.per_source.iter().map(|s| s.1).sum();
        let flying: u64 = self
            .left
            .iter()
            .map(|id| {
                self.flying
                    .iter()
                    .filter(|((piece, _), _)| piece == id)
                    .map(|(_, bytes)| *bytes)
                    .max()
                    .unwrap_or(0)
            })
            .sum();
        stored + flying
    }
}

impl Queue {
    fn new(
        left: Vec<PieceId>,
        store: &PieceStore,
        cancel: Arc<AtomicBool>,
        peers: Option<Arc<dyn PeerPieces>>,
    ) -> Self {
        let urls = store.urls();
        let sources: HashMap<PieceId, usize> = left
            .iter()
            .map(|id| {
                let entry = store.manifest.piece(id).expect("checked by the caller");
                let n = entry
                    .ranges
                    .iter()
                    .map(|r| urls[r.file as usize].len())
                    .min()
                    .unwrap_or(1);
                (*id, n)
            })
            .collect();
        let most = sources.values().copied().max().unwrap_or(1);
        let mut hosts: Vec<String> = (0..most)
            .map(|k| {
                let url = left
                    .iter()
                    .find(|id| sources[*id] > k)
                    .and_then(|id| store.manifest.piece(id)?.ranges.first())
                    .map_or("", |r| urls[r.file as usize][k].as_str());
                host_of(url).to_string()
            })
            .collect();
        if peers.is_some() {
            hosts.push("peers".to_string());
        }
        Self {
            total: left.len(),
            state: Mutex::new(QueueState {
                left,
                active: Vec::new(),
                failed: HashSet::new(),
                peer_fails: HashMap::new(),
                error: None,
                causes: HashMap::new(),
                per_source: vec![(0, 0); hosts.len()],
                running: hosts.len(),
                flying: HashMap::new(),
                peer_fallbacks: 0,
                failures: 0,
                last_reason: None,
            }),
            changed: Condvar::new(),
            abort: AtomicBool::new(false),
            cancel,
            urls,
            sources,
            hosts,
            peers,
        }
    }

    /// The index of the nodes source.
    fn peers_k(&self) -> usize {
        self.hosts.len() - 1
    }

    /// The nodes, if source `k` is them.
    fn peers_of(&self, k: usize) -> Option<&Arc<dyn PeerPieces>> {
        self.peers.as_ref().filter(|_| k == self.peers_k())
    }

    /// Whether source `k` can fetch `id`: the HTTP sources are a prefix of the ones a
    /// piece has; the nodes are whoever announces it now.
    fn reaches(&self, k: usize, id: &PieceId) -> bool {
        self.peers_of(k)
            .map_or_else(|| self.sources[id] > k, |peers| peers.offers(id))
    }

    /// Waits until every piece is stored (`Ok`), one cannot be (its error) or `cancel`.
    /// `transfer` shows the bytes, the nodes and the retries as they come.
    fn wait(&self, transfer: &Transfer) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let mut cancelled = false;
        let mut last_progress = Instant::now();
        let mut last_peers = Instant::now();
        let mut shown_failures = 0;
        let mut origin = None;
        let outcome = loop {
            if let Some(e) = state.error.take() {
                break Err(e);
            }
            if state.left.is_empty() {
                break Ok(());
            }
            // Before `running`: threads that gave up because of the cancel are not sources
            // that cannot fetch.
            if self.cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break Err(anyhow::anyhow!("cancelled"));
            }
            if state.running == 0 {
                let cause = state.left.iter().find_map(|id| state.causes.get(id));
                break Err(anyhow::anyhow!(
                    "no source can fetch the {} pieces left{}",
                    state.left.len(),
                    cause.map_or(String::new(), |c| format!(" (last error: {c})"))
                ));
            }
            self.show(&state, transfer, &mut origin);
            if state.failures != shown_failures {
                shown_failures = state.failures;
                transfer.retrying(shown_failures + 1);
            }
            if last_peers.elapsed() >= Duration::from_secs(1)
                && let Some(peers) = &self.peers
            {
                last_peers = Instant::now();
                transfer.peers(peers.given(), state.peer_fallbacks);
            }
            if last_progress.elapsed() >= PROGRESS_EVERY {
                last_progress = Instant::now();
                let mb = state.per_source.iter().map(|s| s.1).sum::<u64>() >> 20;
                tracing::info!(
                    done = state.stored(),
                    of = self.total,
                    mb,
                    "fetching pieces"
                );
            }
            state = self
                .changed
                .wait_timeout(state, Duration::from_millis(50))
                .unwrap()
                .0;
        };
        // The last state, whatever ended the call.
        self.show(&state, transfer, &mut origin);
        if let Some(peers) = &self.peers {
            transfer.peers(peers.given(), state.peer_fallbacks);
        }
        // On a failure the threads stop at their next chunk. On a cancel they take no more
        // pieces (`cancel` is set) but get `CANCEL_GRACE` to finish the ones under way,
        // which stay stored for the next call instead of being fetched again.
        if !cancelled {
            self.abort.store(true, Ordering::Relaxed);
        }
        self.changed.notify_all();
        // The threads are waited for only that long: one stuck in a slow or held request
        // must not hold the caller (a retarget, the next take of disk). After a success
        // they are not waited for at all: a source that lost its race.
        if outcome.is_err() {
            let deadline = Instant::now() + CANCEL_GRACE;
            while state.running > 0 {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                state = self.changed.wait_timeout(state, left).unwrap().0;
            }
        }
        // Whatever is left of them cannot store after this: the commit of a piece asks
        // `stop` under the lock held here.
        self.abort.store(true, Ordering::Relaxed);
        self.changed.notify_all();
        outcome
    }

    /// Shows the bytes so far and where they come from: the nodes once they have given
    /// more than the HTTP sources.
    fn show(&self, state: &QueueState, transfer: &Transfer, shown: &mut Option<Origin>) {
        transfer.advance(state.bytes_so_far());
        let http = state.per_source[..self.peers_k_or_all()]
            .iter()
            .map(|s| s.1)
            .sum::<u64>();
        let peers = state.per_source[self.peers_k_or_all()..]
            .iter()
            .map(|s| s.1)
            .sum::<u64>();
        let (origin, host) = if peers > http {
            (Origin::Peers, "")
        } else {
            let url = self
                .urls
                .first()
                .and_then(|u| u.first())
                .map_or("", |u| u.as_str());
            (models::origin_of(url).0, host_of(url))
        };
        if shown.replace(origin) != Some(origin) {
            transfer.origin(origin, host);
        }
    }

    /// How many sources are HTTP ones: the nodes, if there are, come after them.
    fn peers_k_or_all(&self) -> usize {
        if self.peers.is_some() {
            self.peers_k()
        } else {
            self.hosts.len()
        }
    }

    /// Source `k` has `bytes` of `id` so far.
    fn flying(&self, id: &PieceId, k: usize, bytes: u64) {
        self.state.lock().unwrap().flying.insert((*id, k), bytes);
    }

    /// The call is over, or cancelled: no more pieces are taken.
    fn ended(&self) -> bool {
        self.abort.load(Ordering::Relaxed) || self.cancel.load(Ordering::Relaxed)
    }

    /// The thread of source `k`: takes pieces until there is none it can still fetch.
    fn work(&self, store: &PieceStore, k: usize) {
        let _exit = Exit(self);
        let mut streak = 0u32;
        while let Some(id) = self.next(k) {
            // Another fetch (of a call of its own, say) stored it since the queue was made.
            if store.has(&id) {
                self.already_stored(&id, k);
                continue;
            }
            // `abort` (a failure, the end of the call, a lost race) stops a piece at its next
            // chunk or retry. `cancel` alone lets a healthy piece under way finish, but a
            // request that fails is not retried.
            let stop = || self.abort.load(Ordering::Relaxed) || store.has(&id);
            let no_retry = || self.cancel.load(Ordering::Relaxed);
            let commit = |step: &mut Step| {
                let _state = self.state.lock().unwrap();
                ensure!(!stop(), "stopped");
                step()
            };
            let got = |bytes| self.flying(&id, k, bytes);
            let halt = Halt {
                stop: &stop,
                no_retry: &no_retry,
                commit: &commit,
                got: &got,
            };
            let fetched = match self.peers_of(k) {
                Some(peers) => store.fetch_piece_from_peers(&id, peers.as_ref(), &halt),
                None => store.fetch_piece(&id, k, &self.urls, &halt),
            };
            match fetched {
                Ok(()) => {
                    streak = 0;
                    self.stored(&id, k, store.piece_len(&id).unwrap_or(0));
                }
                Err(_) if stop() || no_retry() => self.give_up(&id, k),
                Err(e) => {
                    streak += 1;
                    // A source that keeps failing is never dropped: it rests longer, and
                    // comes back in case it recovers.
                    let rest = if streak >= GIVE_UP {
                        REST_MAX
                    } else {
                        REST * (1 << (streak - 1))
                    };
                    let host = &self.hosts[k];
                    if streak == GIVE_UP {
                        tracing::warn!(
                            "source {k} ({host}) failed {GIVE_UP} pieces in a row, the last {}: {e:#}; it rests {REST_MAX:?} between pieces from now on",
                            id.key()
                        );
                    } else if streak < GIVE_UP {
                        tracing::warn!(
                            "source {k} ({host}) set aside for {rest:?} after piece {}: {e:#}",
                            id.key()
                        );
                    }
                    self.failed(&id, k, e);
                    self.rest(rest);
                }
            }
        }
    }

    /// `take`, except that the thread of the nodes waits for a piece to come within its
    /// reach (a node announcing it, or a piece an HTTP source gave up) while another
    /// thread is still running, instead of leaving for good.
    fn next(&self, k: usize) -> Option<PieceId> {
        loop {
            // No node of this model is answering: do not walk `state.left` calling
            // `offers` for every piece on every wake-up, nor dispute `PeerTable`
            // with the node's own loop while the HTTP sources are working.
            if let Some(peers) = self.peers_of(k)
                && !peers.any_offers()
            {
                return None;
            }
            if let Some(id) = self.take(k) {
                return Some(id);
            }
            self.peers_of(k)?;
            let state = self.state.lock().unwrap();
            if self.ended() || state.left.is_empty() || state.running <= 1 {
                return None;
            }
            drop(self.changed.wait_timeout(state, PEERS_POLL).unwrap());
        }
    }

    /// The next piece for source `k`: one nobody fetches, or else, to race it, one only
    /// other sources fetch (the nodes never race: they would spend a peer's upload on a
    /// copy that may be thrown away). `None` when every piece left is out of its reach.
    fn take(&self, k: usize) -> Option<PieceId> {
        let mut state = self.state.lock().unwrap();
        if self.ended() {
            return None;
        }
        let mine = |id: &&PieceId| !state.failed.contains(&(**id, k)) && self.reaches(k, id);
        let may_race = self.peers_of(k).is_none();
        let busy = |id: &PieceId| state.active.iter().any(|(a, _)| a == id);
        let mut racing = None;
        let free = state.left.iter().find(|id| {
            if busy(id) {
                if may_race && mine(id) {
                    racing.get_or_insert(*id);
                }
                return false;
            }
            mine(id)
        });
        let id = *free.or(racing)?;
        state.active.push((id, k));
        Some(id)
    }

    /// Source `k` is done with `id`: it is no longer under way, `update` changes the rest
    /// of the state, and whoever waits is woken.
    fn finish(&self, id: &PieceId, k: usize, update: impl FnOnce(&mut QueueState)) {
        let mut state = self.state.lock().unwrap();
        state.active.retain(|a| a != &(*id, k));
        state.flying.remove(&(*id, k));
        update(&mut state);
        self.changed.notify_all();
    }

    /// Source `k` stored `id`, whole, which is `bytes` long.
    fn stored(&self, id: &PieceId, k: usize, bytes: u64) {
        self.finish(id, k, |state| {
            // The copy that came second was a race lost: its bytes are not counted.
            if let Some(i) = state.left.iter().position(|l| l == id) {
                state.left.remove(i);
                if self.peers_of(k).is_none() && state.peer_fails.contains_key(id) {
                    state.peer_fallbacks += 1;
                }
                state.per_source[k].0 += 1;
                state.per_source[k].1 += bytes;
                let done = state.stored();
                if done.is_multiple_of(100) {
                    tracing::info!(done, of = self.total, "fetching pieces");
                }
            }
        });
    }

    /// `id` was found stored when source `k` was about to fetch it: nothing to count.
    fn already_stored(&self, id: &PieceId, k: usize) {
        self.finish(id, k, |state| state.left.retain(|l| l != id));
    }

    /// Source `k` stopped fetching `id` because it is not needed any more.
    fn give_up(&self, id: &PieceId, k: usize) {
        self.finish(id, k, |_| {});
    }

    /// Source `k` failed `id`: it goes back to the queue for the other sources, and if
    /// there is none left that has it, the whole call fails. A failing node is set aside
    /// by the peers' side, so the nodes are out for this piece only once none offers it.
    fn failed(&self, id: &PieceId, k: usize, error: anyhow::Error) {
        self.finish(id, k, |state| {
            // A node that fails is set aside by the peers' side; a failure that is not the
            // node's (the disk, say) never sets it aside, so it counts here.
            let gave_up = self.peers_of(k).is_none_or(|peers| {
                let fails = state.peer_fails.entry(*id).or_default();
                *fails += 1;
                !peers.offers(id) || *fails >= GIVE_UP
            });
            if gave_up {
                state.failed.insert((*id, k));
            }
            state.causes.insert(*id, format!("{error:#}"));
            state.failures += 1;
            let reason = StopReason::of(&error, false);
            if reason.0 != StopReason::Other || state.last_reason.is_none() {
                state.last_reason = Some(reason);
            }
            let http = (0..self.sources[id]).all(|s| state.failed.contains(&(*id, s)));
            let peers = self.peers.as_ref().is_none_or(|peers| {
                state.failed.contains(&(*id, self.peers_k())) || !peers.offers(id)
            });
            if http && peers && state.left.contains(id) && state.error.is_none() {
                state.error = Some(error.context(format!(
                    "piece {} failed on every source that has it",
                    id.key()
                )));
            }
        });
    }

    /// A thread of the queue ended: it no longer counts as running. Even after a panic.
    fn leave(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.running -= 1;
        self.changed.notify_all();
    }

    /// Sleeps `rest`, or less if the call ends or is cancelled (`wait` wakes it).
    fn rest(&self, rest: Duration) {
        let deadline = Instant::now() + rest;
        let mut state = self.state.lock().unwrap();
        while !self.ended() {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return;
            };
            state = self.changed.wait_timeout(state, left).unwrap().0;
        }
    }
}

/// Counts its thread out of the queue when it ends, even by a panic.
struct Exit<'a>(&'a Queue);

impl Drop for Exit<'_> {
    fn drop(&mut self) {
        self.0.leave();
    }
}

/// The largest range asked for in one request. A long range is fetched in pieces of
/// this size, so a failure costs one chunk and not the whole range.
const CHUNK: u64 = 16 << 20;

/// Attempts per chunk: the first one and four retries.
const ATTEMPTS: u32 = 5;

/// The wait before the first retry; each retry waits twice as long (1 s, 2 s, 4 s, 8 s).
#[cfg(not(test))]
const BACKOFF: std::time::Duration = std::time::Duration::from_secs(1);
/// Short in tests.
#[cfg(test)]
const BACKOFF: std::time::Duration = std::time::Duration::from_millis(20);

/// The host of `url`, as the label of its source.
fn host_of(url: &str) -> &str {
    url.split("//")
        .nth(1)
        .and_then(|s| s.split('/').next())
        .unwrap_or(url)
}

/// The step a commit runs: the rename of a piece.
type Step<'a> = dyn FnMut() -> Result<()> + 'a;

/// When a fetch gives up on its own, asked while it runs.
struct Halt<'a> {
    /// Asked before each chunk and after each retry's wait; once true the fetch ends with
    /// a "stopped" error.
    stop: &'a dyn Fn() -> bool,
    /// Once true, a request that fails is not retried (a "cancelled" error), while the
    /// ones that succeed go on.
    no_retry: &'a dyn Fn() -> bool,
    /// Runs the step that makes a finished piece visible (the rename), or refuses it with a
    /// "stopped" error without running it. The queue does it under the lock its call takes
    /// to end, so once the call has returned nothing is stored.
    commit: &'a dyn Fn(&mut Step) -> Result<()>,
    /// Told the bytes of the piece fetched so far, after each chunk (they are not stored
    /// until the piece is whole and verified).
    got: &'a dyn Fn(u64),
}

impl Halt<'static> {
    /// Never stops and always retries.
    const NEVER: Self = Halt {
        stop: &|| false,
        no_retry: &|| false,
        commit: &|step| step(),
        got: &|_| {},
    };
}

/// Appends to `out` `len` bytes of `url` from `offset`, in chunks of at most `chunk`
/// (`out` may hold part of them if it fails). Each chunk is retried with a growing wait
/// when the network fails or the server answers 5xx or 429; any other answer is final.
/// See `Halt` for what ends it.
fn fetch_range(
    url: &str,
    offset: u64,
    len: u64,
    chunk: u64,
    halt: &Halt,
    out: &mut Vec<u8>,
) -> Result<()> {
    ensure!(len > 0, "empty range");
    let mut at = offset;
    while at < offset + len {
        ensure!(!(halt.stop)(), "stopped");
        let n = chunk.min(offset + len - at);
        let mut attempt = 1;
        loop {
            match fetch_chunk(url, at, n, out) {
                Ok(()) => break,
                Err(Failure::Retry(_)) if (halt.no_retry)() => anyhow::bail!("cancelled"),
                Err(Failure::Retry(e)) if attempt < ATTEMPTS => {
                    let wait = BACKOFF * (1 << (attempt - 1));
                    tracing::warn!(
                        "download of bytes {at}-{} of {url} failed (attempt {attempt} of {ATTEMPTS}), retrying in {wait:?}: {e:#}",
                        at + n - 1
                    );
                    std::thread::sleep(wait);
                    ensure!(!(halt.stop)(), "stopped");
                    ensure!(!(halt.no_retry)(), "cancelled");
                    attempt += 1;
                }
                Err(Failure::Retry(e)) => return Err(e.context(Exhausted(ATTEMPTS))),
                Err(Failure::Fatal(e)) => return Err(e),
            }
        }
        at += n;
        (halt.got)(out.len() as u64);
    }
    Ok(())
}

/// `len` bytes of `url` from `offset`, as one request, appended to `out` (which keeps its
/// old length if the request fails). Only a 206 whose `Content-Range` is the one asked
/// for is accepted, and anything else aborts before the body is read.
fn fetch_chunk(
    url: &str,
    offset: u64,
    len: u64,
    out: &mut Vec<u8>,
) -> std::result::Result<(), Failure> {
    let last = offset + len - 1;
    let mut response = models::http()
        .get(url)
        .header("Range", format!("bytes={offset}-{last}"))
        .call()
        .map_err(|e| {
            let retry = models::is_retryable(&e);
            let e = anyhow::Error::new(e).context(format!("GET {url} bytes={offset}-{last}"));
            if retry {
                Failure::Retry(e)
            } else {
                Failure::Fatal(e)
            }
        })?;
    let status = response.status().as_u16();
    if status != 206 {
        return Err(Failure::Fatal(anyhow::anyhow!(
            "the server answered {status} to a range request, not 206; refusing to read the body"
        )));
    }
    let content_range = response
        .headers()
        .get("content-range")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let wanted = format!("bytes {offset}-{last}/");
    if !content_range.starts_with(&wanted) {
        return Err(Failure::Fatal(anyhow::anyhow!(
            "the server answered Content-Range {content_range:?}, expected {wanted}*"
        )));
    }
    let before = out.len();
    let read = response
        .body_mut()
        .with_config()
        .limit(len + 1)
        .reader()
        .take(len + 1)
        .read_to_end(out);
    let got = (out.len() - before) as u64;
    if let Err(e) = read {
        out.truncate(before);
        return Err(Failure::Retry(
            anyhow::Error::new(ureq::Error::Io(e)).context("the body was cut short"),
        ));
    }
    if got != len {
        out.truncate(before);
        return Err(Failure::Retry(anyhow::anyhow!(
            "the server sent {got} bytes, expected {len}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{SourceFormat, SourceSpec, generate};
    use crate::testserver::{Mode, Server, split_gguf, synthetic_gguf};
    use sha2::{Digest, Sha256};
    use std::time::Duration;

    #[test]
    fn a_header_that_is_not_here_is_not_fetched_without_leave() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = Manifest::builtin(crate::models::ModelId::Qwen35_397bA17b);
        let store = PieceStore::open(dir.path().into(), manifest).unwrap();
        assert!(store.header_file(0, false).is_err());
    }

    #[test]
    fn pieces_go_beside_the_gguf_in_use() {
        let (first, second) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let folders = [first.path().to_path_buf(), second.path().to_path_buf()];
        let model = ModelId::Qwen3_4b;
        // Nothing anywhere: the first folder.
        assert_eq!(
            pieces_dir_among(&folders, model),
            pieces_dir_in(first.path(), model)
        );
        // Only pieces already in the second folder: they stay there.
        std::fs::create_dir_all(pieces_dir_in(second.path(), model)).unwrap();
        assert_eq!(
            pieces_dir_among(&folders, model),
            pieces_dir_in(second.path(), model)
        );
        // The GGUF in the second folder wins over a pieces folder in the first.
        std::fs::create_dir_all(pieces_dir_in(first.path(), model)).unwrap();
        std::fs::write(second.path().join(model.file().name), b"x").unwrap();
        assert_eq!(
            pieces_dir_among(&folders, model),
            pieces_dir_in(second.path(), model)
        );
        // With the GGUF in both, the first folder.
        std::fs::write(first.path().join(model.file().name), b"x").unwrap();
        assert_eq!(
            pieces_dir_among(&folders, model),
            pieces_dir_in(first.path(), model)
        );
    }

    /// `adopt_local_on` over the local libraries, never stopped.
    fn adopt_local(dir: PathBuf, manifest: &'static Manifest) -> Result<usize> {
        let cancel = AtomicBool::new(false);
        PieceStore::adopt_local_on(dir, manifest, &Shelf::here(), &cancel)
    }

    fn adopt(stores: impl IntoIterator<Item = (PathBuf, &'static Manifest)>) {
        adopt_on(stores, &Shelf::here(), &AtomicBool::new(false));
    }

    /// Bytes `review` would read.
    fn to_review(store: &PieceStore, shelf: &Shelf) -> u64 {
        store.local_candidate(shelf).unwrap_or(0)
    }

    struct Fixture {
        server: Server,
        file: Vec<u8>,
        manifest: &'static Manifest,
        dir: tempfile::TempDir,
        /// The extra sources set for the file, removed with the fixture.
        mirrors: std::cell::RefCell<Vec<models::MirrorGuard>>,
    }

    /// `padding` extra bytes after the GGUF, which no piece covers.
    fn fixture(padding: usize) -> Fixture {
        let file = synthetic_gguf();
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("m.gguf");
        std::fs::write(&path, &file).unwrap();
        let sha: String = Sha256::digest(&file)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let mut manifest = generate(
            "synthetic",
            &[SourceSpec {
                path: &path,
                format: SourceFormat::Gguf,
                url: String::new(),
                name: String::new(),
                sha256: sha,
            }],
        )
        .unwrap();
        let mut served = file.clone();
        served.resize(file.len() + padding, 0);
        let server = Server::start(served);
        manifest.files[0].url = server.url.clone();
        Fixture {
            server,
            file,
            manifest: Box::leak(Box::new(manifest)),
            dir: tempfile::tempdir().unwrap(),
            mirrors: Default::default(),
        }
    }

    impl Fixture {
        fn store(&self) -> PieceStore {
            PieceStore::open(self.dir.path().join("pieces"), self.manifest).unwrap()
        }
        fn expected(&self, id: &PieceId) -> Vec<u8> {
            let mut out = Vec::new();
            for r in &self.manifest.piece(id).unwrap().ranges {
                out.extend_from_slice(&self.file[r.offset as usize..(r.offset + r.len) as usize]);
            }
            out
        }
        fn bin(&self, id: &PieceId) -> PathBuf {
            self.dir
                .path()
                .join("pieces")
                .join(format!("{}.bin", id.key()))
        }
    }

    /// `fetch_range` into a new vector.
    fn range(url: &str, offset: u64, len: u64, chunk: u64, halt: &Halt) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        fetch_range(url, offset, len, chunk, halt, &mut out)?;
        Ok(out)
    }

    const EXPERT: PieceId = PieceId::Expert {
        layer: 1,
        expert: 2,
    };

    #[test]
    fn imports_the_exact_local_copy_without_the_network() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        let imported =
            crate::local_gguf::with_root(root.path(), || store.import_local(None).unwrap());
        assert!(imported > 0);
        assert_all_stored(&fx, &store, &all_pieces(&fx));
        assert_eq!(
            store.headers().unwrap(),
            vec![fx.file[..fx.manifest.files[0].header_len as usize].to_vec()]
        );
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    #[test]
    fn a_second_import_waits_for_the_reader_and_finds_the_pieces_there() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let (first, second) = (fx.store(), fx.store());
        let ids = all_pieces(&fx);
        let wanted = ids.len();
        let (a, b) = (root.path().to_path_buf(), root.path().to_path_buf());
        // Two readers racing for the same copy: whoever gets the lock imports
        // everything, the other waits and has nothing left to read.
        let one = std::thread::spawn(move || {
            crate::local_gguf::with_root(&a, || first.import_local(None).unwrap())
        });
        let two = std::thread::spawn(move || {
            crate::local_gguf::with_root(&b, || second.import_local(None).unwrap())
        });
        let counts = [one.join().unwrap(), two.join().unwrap()];
        assert_eq!(counts.iter().sum::<usize>(), wanted, "{counts:?}");
        assert!(counts.contains(&0), "{counts:?}");
        assert_all_stored(&fx, &fx.store(), &ids);
    }

    #[test]
    fn an_import_waits_while_another_reader_holds_the_store() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let (holder, waiter) = (fx.store(), fx.store());
        let held = crate::local_import::Import::begin(
            holder.dir(),
            "other reader",
            &AtomicBool::new(false),
        )
        .unwrap();
        let a = root.path().to_path_buf();
        let waiting = std::thread::spawn(move || {
            crate::local_gguf::with_root(&a, || waiter.import_local(None).unwrap())
        });
        std::thread::sleep(Duration::from_millis(600));
        assert!(
            !waiting.is_finished(),
            "it read the copy while another held it"
        );
        drop(held);
        assert!(waiting.join().unwrap() > 0);
    }

    #[test]
    fn waiting_for_another_reader_does_not_hold_the_local_copy_lock() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let holder = fx.store();
        let waiter = Arc::new(holder.handle());
        let held = crate::local_import::Import::begin(
            holder.dir(),
            "other reader",
            &AtomicBool::new(false),
        )
        .unwrap();
        let (a, w) = (root.path().to_path_buf(), waiter.clone());
        let waiting = std::thread::spawn(move || {
            crate::local_gguf::with_root(&a, || w.import_local(None).unwrap())
        });
        std::thread::sleep(Duration::from_millis(600));
        assert!(
            !waiting.is_finished(),
            "it did not wait for the other reader"
        );
        // A read that finds a damaged piece takes this lock: it must not wait.
        let started = Instant::now();
        drop(waiter.local_copy());
        assert!(started.elapsed() < Duration::from_millis(300));
        drop(held);
        assert!(waiting.join().unwrap() > 0);
    }

    #[test]
    fn an_import_leaves_no_progress_behind_and_shows_it_while_it_runs() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        crate::local_gguf::with_root(root.path(), || store.import_local(None).unwrap());
        assert!(crate::local_import::running(store.dir()).is_none());
        let import =
            crate::local_import::Import::begin(store.dir(), "synthetic", &AtomicBool::new(false))
                .unwrap();
        crate::local_import::phase(crate::local_import::Phase::Importing, 1000);
        crate::local_import::advance(10);
        let shown = crate::local_import::running(store.dir()).unwrap();
        assert_eq!(
            (shown.model.as_str(), shown.phase.as_str()),
            ("synthetic", "importing")
        );
        assert_eq!(shown.total, 1000);
        drop(import);
        assert!(crate::local_import::running(store.dir()).is_none());
    }

    /// The names of the files in the fixture's pieces folder.
    fn stored_names(fx: &Fixture) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(fx.dir.path().join("pieces"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.retain(|name| name != "import.lock");
        names.sort();
        names
    }

    /// The fixture's GGUF in the library `root`.
    fn library_file(root: &tempfile::TempDir) -> PathBuf {
        root.path().join("sha256-local")
    }

    #[test]
    fn adopting_only_the_given_models_links_their_local_copies() {
        let fx = fixture(0);
        let given = fx.dir.path().join("pieces");
        let root = crate::local_gguf::library_with(&fx.file);
        crate::local_gguf::with_root(root.path(), || adopt([(given.clone(), fx.manifest)]));
        assert_all_stored(&fx, &fx.store(), &all_pieces(&fx));
        assert!(
            fx.store().has_node_pieces(),
            "the node may serve it without -y"
        );
    }

    #[test]
    fn adopting_links_a_local_copy_and_leaves_a_model_without_one_alone() {
        let fx = fixture(0);
        let pieces = fx.dir.path().join("pieces");

        let none = tempfile::tempdir().unwrap();
        let imported = crate::local_gguf::with_root(none.path(), || {
            adopt_local(pieces.clone(), fx.manifest).unwrap()
        });
        assert_eq!(imported, 0);
        assert!(!pieces.exists(), "no local copy: no folder is created");

        let root = crate::local_gguf::library_with(&fx.file);
        let imported = crate::local_gguf::with_root(root.path(), || {
            adopt_local(pieces.clone(), fx.manifest).unwrap()
        });
        assert!(imported > 0);
        assert_all_stored(&fx, &fx.store(), &all_pieces(&fx));
        assert_eq!(
            stored_names(&fx),
            ["gguf-link.txt", "header-0.bin"],
            "the layers are not written: only the header and the link"
        );

        let again = crate::local_gguf::with_root(root.path(), || {
            adopt_local(pieces.clone(), fx.manifest).unwrap()
        });
        assert_eq!(again, 0, "a linked store adopts nothing more");
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    #[test]
    fn a_linked_store_serves_the_ranges_of_the_gguf_without_writing_them() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        crate::local_gguf::with_root(root.path(), || store.import_local(None).unwrap());
        assert_eq!(stored_names(&fx), ["gguf-link.txt", "header-0.bin"]);
        assert_eq!(store.disk_bytes(), 0, "linked pieces take no disk");
        assert!(store.has_node_pieces());
        for id in all_pieces(&fx) {
            let whole = fx.expected(&id);
            assert!(store.has(&id));
            assert_eq!(store.read(&id).unwrap(), whole);
            let len = whole.len() as u64;
            assert_eq!(store.read_trusted(&id, 0..len).unwrap(), whole);
            let (from, to) = (len / 3, len);
            assert_eq!(
                store.read_trusted(&id, from..to).unwrap(),
                whole[from as usize..to as usize]
            );
            assert!(store.read_trusted(&id, 0..len + 1).is_err());
        }
        // A new process sees the link.
        let reopened = fx.store();
        assert!(all_pieces(&fx).iter().all(|id| reopened.has(id)));
        let rows = PieceStore::inspect(fx.dir.path().join("pieces"), fx.manifest);
        let sizes = rows.stored_sizes();
        assert!(all_pieces(&fx).iter().all(|id| rows.has_in(&sizes, id)));
    }

    #[test]
    fn a_linked_gguf_that_disappears_or_changes_leaves_the_pieces_absent() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        crate::local_gguf::with_root(root.path(), || store.import_local(None).unwrap());
        let id = *all_pieces(&fx).first().unwrap();
        let file = library_file(&root);

        // Same size, other time: it is not the verified file any more.
        let handle = fs::OpenOptions::new().write(true).open(&file).unwrap();
        handle
            .set_modified(SystemTime::now() + Duration::from_secs(5))
            .unwrap();
        drop(handle);
        assert!(!store.has(&id));
        assert!(store.read(&id).is_err());
        assert!(store.read_trusted(&id, 0..1).is_err());

        fs::remove_file(&file).unwrap();
        assert!(!store.has(&id));
        assert!(store.read(&id).is_err());
        assert!(!store.has_node_pieces());
        assert!(!fx.store().has(&id), "a new process finds it absent too");
        let rows = PieceStore::inspect(fx.dir.path().join("pieces"), fx.manifest);
        assert!(!rows.has_in(&rows.stored_sizes(), &id));
    }

    /// Links the fixture's store to the GGUF of a new library and returns both.
    fn linked(fx: &Fixture) -> (tempfile::TempDir, PieceStore) {
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        crate::local_gguf::with_root(root.path(), || store.import_local(None).unwrap());
        assert!(store.dir().join(LINK).exists());
        (root, store)
    }

    #[test]
    fn a_damaged_stored_copy_does_not_hide_the_linked_gguf() {
        let fx = fixture(0);
        let (_root, store) = linked(&fx);
        let ids = all_pieces(&fx);
        // The right size, other bytes: `read` notices, deletes it and reads the GGUF.
        let whole = fx.expected(&ids[0]);
        fs::write(fx.bin(&ids[0]), vec![0u8; whole.len()]).unwrap();
        assert_eq!(store.read(&ids[0]).unwrap(), whole);
        assert!(!fx.bin(&ids[0]).exists(), "the damaged copy is deleted");
        // Another size: it is not the piece, for any reader.
        let whole = fx.expected(&ids[1]);
        fs::write(fx.bin(&ids[1]), b"cut short").unwrap();
        assert!(store.has(&ids[1]));
        let len = whole.len() as u64;
        assert_eq!(store.read_trusted(&ids[1], 0..len).unwrap(), whole);
        assert_eq!(store.read(&ids[1]).unwrap(), whole);
    }

    #[test]
    fn a_linked_gguf_with_other_bytes_under_the_same_size_and_time_is_unlinked() {
        let fx = fixture(0);
        let (root, store) = linked(&fx);
        let id = all_pieces(&fx)[0];
        let file = fs::canonicalize(library_file(&root)).unwrap();
        let mark = PathBuf::from(format!("{}.verified", file.display()));
        assert!(mark.exists());
        let modified = fs::metadata(&file).unwrap().modified().unwrap();
        let mut changed = fx.file.clone();
        changed[fx.manifest.piece(&id).unwrap().ranges[0].offset as usize] ^= 0xFF;
        fs::write(&file, changed).unwrap();
        let handle = fs::OpenOptions::new().write(true).open(&file).unwrap();
        handle.set_modified(modified).unwrap();
        drop(handle);

        // Nothing but a hash can tell; `read` computes one.
        assert!(store.has(&id));
        assert!(store.read(&id).is_err());
        assert!(!store.dir().join(LINK).exists(), "the link is gone");
        assert!(
            !mark.exists(),
            "and so is the mark that vouched for the file"
        );
        assert!(!store.has(&id), "so the piece can be fetched");
        assert!(store.read_trusted(&id, 0..1).is_err());
        assert!(!fx.store().has(&id));
        // The copy is hashed again, and rejected: it is not linked back.
        let again = crate::local_gguf::with_root(root.path(), || store.import_local(None).unwrap());
        assert_eq!(again, 0);
        assert!(!store.has(&id));
    }

    #[test]
    fn a_link_to_files_of_other_sizes_is_not_this_manifests() {
        let fx = fixture(0);
        let store = fx.store();
        let id = all_pieces(&fx)[0];
        // What a version that pinned another GGUF for the model would have left.
        let other = fx.dir.path().join("other.gguf");
        let mut longer = fx.file.clone();
        longer.extend_from_slice(b"another file");
        fs::write(&other, &longer).unwrap();
        let meta = fs::metadata(&other).unwrap();
        let nanos = crate::local_gguf::modified_nanos(&meta).unwrap();
        let line = |len: usize| format!("{len} {nanos} {}\n", other.display());
        fs::write(store.dir().join(LINK), line(longer.len())).unwrap();
        assert!(!store.has(&id));
        assert!(store.read_trusted(&id, 0..1).is_err());
        let rows = PieceStore::inspect(store.dir().to_path_buf(), fx.manifest);
        assert!(!rows.has_in(&rows.stored_sizes(), &id));
        // Two files where the manifest has one.
        fs::write(store.dir().join(LINK), line(fx.file.len()).repeat(2)).unwrap();
        assert!(!store.has(&id));
    }

    #[test]
    fn a_link_keeps_a_path_with_spaces_and_other_alphabets() {
        let fx = fixture(0);
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("mis modelos  ñ 模型");
        fs::create_dir(&root).unwrap();
        fs::write(root.join("el modelo é.gguf"), &fx.file).unwrap();
        crate::local_gguf::with_root(&root, || fx.store().import_local(None).unwrap());
        assert_eq!(stored_names(&fx), ["gguf-link.txt", "header-0.bin"]);
        // Read back by a new process.
        let store = fx.store();
        for id in all_pieces(&fx) {
            assert_eq!(store.read(&id).unwrap(), fx.expected(&id));
        }

        // A path that a line of the link file cannot hold is not linked.
        let broken = Backing {
            files: vec![BackedFile {
                path: PathBuf::from("two\nlines.gguf"),
                len: 1,
                nanos: 1,
            }],
        };
        assert!(broken.text().is_err());
    }

    #[test]
    fn a_piece_across_two_ggufs_is_read_from_both_and_needs_both_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let backed = |name: &str, bytes: &[u8]| {
            let path = dir.path().join(name);
            fs::write(&path, bytes).unwrap();
            let meta = fs::metadata(&path).unwrap();
            BackedFile {
                len: meta.len(),
                nanos: crate::local_gguf::modified_nanos(&meta).unwrap(),
                path,
            }
        };
        let backing = Backing {
            files: vec![
                backed("a.gguf", b"0123456789"),
                backed("b.gguf", b"abcdefghij"),
            ],
        };
        let range = |file, offset, len| RangeEntry { file, offset, len };
        let piece = |ranges| crate::manifest::PieceEntry {
            key: String::new(),
            sha256: String::new(),
            ranges,
        };
        let across = piece(vec![range(0, 6, 4), range(1, 0, 3), range(1, 5, 2)]);
        let unchanged = |k: usize| backing.files[k].unchanged();
        assert!(backing.holds(&across, unchanged));
        let reader = backing.open(&across).unwrap();
        let mut whole = [0; 9];
        reader.read_at(&mut whole, 0).unwrap();
        assert_eq!(&whole, b"6789abcfg");
        // A range that starts in one file and ends in the other.
        let mut middle = [0; 5];
        reader.read_at(&mut middle, 2).unwrap();
        assert_eq!(&middle, b"89abc");
        assert!(reader.read_at(&mut [0; 4], 6).is_err(), "past the end");

        let only_first = piece(vec![range(0, 0, 4)]);
        assert!(!backing.holds(&piece(vec![range(2, 0, 1)]), unchanged));
        assert!(!backing.holds(&piece(Vec::new()), unchanged));
        // The second file changes: what the first holds alone is still served.
        let handle = fs::OpenOptions::new()
            .write(true)
            .open(&backing.files[1].path)
            .unwrap();
        handle
            .set_modified(SystemTime::now() + Duration::from_secs(5))
            .unwrap();
        drop(handle);
        assert!(!backing.holds(&across, unchanged));
        assert!(backing.open(&across).is_err());
        assert!(backing.holds(&only_first, unchanged));
        assert!(backing.open(&only_first).is_ok());
    }

    #[test]
    fn a_stored_copy_is_preferred_and_completes_an_unfinished_adoption() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        let first = *all_pieces(&fx).first().unwrap();
        store.import(&first, &fx.expected(&first)).unwrap();
        // The copy on disk is read while the GGUF is gone.
        assert_eq!(store.read(&first).unwrap(), fx.expected(&first));
        assert!(!store.has_node_pieces(), "one piece is a half adoption");
        crate::local_gguf::with_root(root.path(), || {
            adopt_local(fx.dir.path().join("pieces"), fx.manifest).unwrap()
        });
        assert_all_stored(&fx, &store, &all_pieces(&fx));
        fs::remove_file(library_file(&root)).unwrap();
        assert_eq!(store.read(&first).unwrap(), fx.expected(&first));
        assert!(!store.has_node_pieces());
    }

    #[test]
    fn reading_the_headers_imports_the_local_copy_before_the_network() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        // A node reads the layout from the headers before asking for any piece.
        let headers = crate::local_gguf::with_root(root.path(), || store.headers().unwrap());
        assert_eq!(
            headers,
            vec![fx.file[..fx.manifest.files[0].header_len as usize].to_vec()]
        );
        // Only the header: the pieces must go through `make_room` first.
        assert_eq!(store.disk_bytes(), 0);
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    #[test]
    fn a_client_gets_its_piece_from_the_local_copy_without_the_network() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        let ready = crate::local_gguf::with_root(root.path(), || {
            crate::client::ensure_piece(&store, PieceId::Ends, "the first and last step", true)
                .unwrap()
        });
        assert!(ready);
        assert!(store.has(&PieceId::Ends));
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    #[test]
    fn a_second_import_does_not_read_or_hash_the_copy_again() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        let imported =
            crate::local_gguf::with_root(root.path(), || store.import_local(None).unwrap());
        assert!(imported > 0);
        let link = store.dir().join(LINK);
        let before = fs::metadata(&link).unwrap().modified().unwrap();
        // Another handle shares the cached copy: no search, no overwritten pieces.
        assert_eq!(
            crate::local_gguf::with_root(root.path(), || store
                .handle()
                .import_local(None)
                .unwrap()),
            0
        );
        let after = fs::metadata(&link).unwrap().modified().unwrap();
        assert_eq!(before, after, "the link is not written again");
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    #[test]
    fn successive_imports_of_different_pieces_all_use_the_local_copy() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        let ids = all_pieces(&fx);
        crate::local_gguf::with_root(root.path(), || {
            assert_eq!(store.import_local(Some(&ids[..1])).unwrap(), 1);
            // The first call linked the GGUF: every piece is there already.
            assert_eq!(store.import_local(Some(&ids[1..2])).unwrap(), 0);
        });
        assert!(store.has(&ids[0]) && store.has(&ids[1]));
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    #[test]
    fn an_eviction_allows_importing_the_local_copy_again() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        let ids = all_pieces(&fx);
        // Copied pieces (an older node's) are evicted; the GGUF brings them back.
        assert!(store.import_file(&library_file(&root)).unwrap() > 0);
        assert!(store.disk_bytes() > 0);
        store.evict_until(0, &BTreeSet::new()).unwrap();
        assert!(!store.has(&ids[0]));
        let again = crate::local_gguf::with_root(root.path(), || store.import_local(None).unwrap());
        assert!(again > 0);
        assert_all_stored(&fx, &store, &ids);
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    #[test]
    fn a_local_copy_with_another_hash_is_not_imported() {
        let fx = fixture(0);
        let mut wrong = fx.file.clone();
        wrong[11] ^= 0xFF;
        let root = crate::local_gguf::library_with(&wrong);
        let store = fx.store();
        let imported =
            crate::local_gguf::with_root(root.path(), || store.import_local(None).unwrap());
        assert_eq!(imported, 0);
        assert_eq!(store.disk_bytes(), 0);
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    #[test]
    fn a_deleted_local_copy_is_searched_again_without_error() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        crate::local_gguf::with_root(root.path(), || {
            assert!(store.import_local(None).unwrap() > 0);
            store.evict_until(0, &BTreeSet::new()).unwrap();
            fs::remove_file(root.path().join("sha256-local")).unwrap();
            assert_eq!(store.import_local(None).unwrap(), 0);
        });
        assert_eq!(store.disk_bytes(), 0);
    }

    #[test]
    fn a_modified_local_copy_is_rejected_and_not_retried() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        let ids = all_pieces(&fx);
        crate::local_gguf::with_root(root.path(), || {
            assert_eq!(store.import_local(Some(&ids[..1])).unwrap(), 1);
            // Same size, other bytes inside the next piece: it fails midway.
            let mut changed = fx.file.clone();
            changed[fx.manifest.piece(&ids[1]).unwrap().ranges[0].offset as usize] ^= 0xFF;
            let copy = root.path().join("sha256-local");
            fs::write(&copy, changed).unwrap();
            // The clock of the files may not have moved since the copy was first written.
            (fs::OpenOptions::new().write(true).open(&copy).unwrap())
                .set_modified(SystemTime::now() + Duration::from_secs(5))
                .unwrap();
            assert!(store.import_local(Some(&ids[1..2])).is_err());
            // The next call searches again, rejects it by hash and remembers that.
            assert_eq!(store.import_local(Some(&ids[1..2])).unwrap(), 0);
            assert_eq!(*store.local_copy(), Some(None));
            assert_eq!(store.import_local(Some(&ids[1..2])).unwrap(), 0);
        });
        assert!(!store.has(&ids[1]));
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    #[test]
    fn reading_a_damaged_piece_rearms_the_local_search() {
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        let id = all_pieces(&fx)[0];
        crate::local_gguf::with_root(root.path(), || {
            assert!(store.import_file(&library_file(&root)).unwrap() > 0);
            let len = fs::metadata(store.bin(&id)).unwrap().len() as usize;
            fs::write(store.bin(&id), vec![0u8; len]).unwrap();
            assert!(store.read(&id).is_err());
            assert!(store.local_copy().is_none(), "the search is armed again");
            assert_eq!(store.import_local(Some(&[id])).unwrap(), 1);
        });
        assert!(store.read(&id).is_ok());
    }

    /// A shelf over `library` alone, with no rejected list nor lock.
    fn shelf_of(library: &tempfile::TempDir) -> Shelf {
        Shelf {
            roots: vec![fs::canonicalize(library.path()).unwrap()],
            own: None,
            done: Arc::default(),
        }
    }

    /// A model split into two GGUFs, both in a library under their names.
    struct Split {
        library: tempfile::TempDir,
        dir: tempfile::TempDir,
        manifest: &'static Manifest,
        files: [Vec<u8>; 2],
    }

    impl Split {
        fn new() -> Self {
            let (library, dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
            let files = split_gguf();
            let names = ["split-00001-of-00002.gguf", "split-00002-of-00002.gguf"];
            let paths = names.map(|name| library.path().join(name));
            for (path, file) in paths.iter().zip(&files) {
                fs::write(path, file).unwrap();
            }
            let specs: Vec<SourceSpec> = (paths.iter().zip(names).zip(&files))
                .map(|((path, name), file)| SourceSpec {
                    path,
                    format: SourceFormat::Gguf,
                    url: format!("http://127.0.0.1:1/{name}"),
                    name: String::new(),
                    sha256: models::hex_of(Sha256::new().chain_update(file)),
                })
                .collect();
            let manifest = Box::leak(Box::new(generate("split", &specs).unwrap()));
            Self {
                library,
                dir,
                manifest,
                files,
            }
        }

        fn store(&self) -> PieceStore {
            PieceStore::open(self.dir.path().join("pieces"), self.manifest).unwrap()
        }

        fn shelf(&self) -> Shelf {
            Shelf {
                roots: vec![fs::canonicalize(self.library.path()).unwrap()],
                own: Some(self.dir.path().join("own")),
                done: Arc::default(),
            }
        }

        fn stores_nothing(&self, store: &PieceStore) -> bool {
            self.manifest.node_pieces().all(|(id, _)| !store.has(&id))
        }
    }

    #[test]
    fn a_split_model_is_counted_whole() {
        let split = Split::new();
        let (store, shelf) = (split.store(), split.shelf());
        let whole = split.files.iter().map(|f| f.len() as u64).sum::<u64>();
        assert_eq!(to_review(&store, &shelf), whole);
        assert!(!store.holds_verified(&shelf), "nothing of it is read");
        assert!(store.review(&shelf, &AtomicBool::new(false)).unwrap());
        assert_eq!(shelf.done.load(Ordering::Relaxed), whole);
        assert!(store.holds_verified(&shelf));
    }

    #[test]
    fn a_copy_not_read_yet_does_not_count_as_verified() {
        let split = Split::new();
        let (store, shelf) = (split.store(), split.shelf());
        let name = split.manifest.files[0].local_name();
        let first = split.library.path().join(name);
        let file = store.model_file(&split.manifest.files[0]);
        crate::local_gguf::mark_verified(&first, &file);
        assert!(!store.holds_verified(&shelf), "the second is not read");
        let name = split.manifest.files[1].local_name();
        let second = split.library.path().join(name);
        let file = store.model_file(&split.manifest.files[1]);
        crate::local_gguf::mark_verified(&second, &file);
        assert!(store.holds_verified(&shelf));
        // Another file in its place, once rejected, is no second half.
        let mut other = split.files[1].clone();
        *other.last_mut().unwrap() ^= 0xFF;
        fs::remove_file(&second).unwrap();
        fs::remove_file(second.with_extension("gguf.verified")).unwrap();
        fs::write(&second, other).unwrap();
        assert!(!store.review(&shelf, &AtomicBool::new(false)).unwrap());
        assert!(!store.holds_verified(&shelf));
    }

    #[test]
    fn a_stop_at_a_later_gguf_copies_nothing() {
        let split = Split::new();
        let (store, shelf) = (split.store(), split.shelf());
        let name = split.manifest.files[0].local_name();
        let file = store.model_file(&split.manifest.files[0]);
        crate::local_gguf::mark_verified(&split.library.path().join(name), &file);
        // The first needs no reading: the stop is met reading the second.
        let why = Why::client();
        let stopped = store
            .import_local_on(None, Some(&why), &shelf, &AtomicBool::new(true))
            .unwrap_err();
        assert!(stopped.is::<Stopped>(), "{stopped:#}");
        assert!(split.stores_nothing(&store));
    }

    #[test]
    fn the_review_copies_nothing_it_cannot_link() {
        let split = Split::new();
        let (store, shelf) = (split.store(), split.shelf());
        let mut other = split.files[1].clone();
        *other.last_mut().unwrap() ^= 0xFF;
        let name = split.manifest.files[1].local_name();
        fs::write(split.library.path().join(name), other).unwrap();
        assert!(!store.review(&shelf, &AtomicBool::new(false)).unwrap());
        assert!(split.stores_nothing(&store));
    }

    #[test]
    fn the_wait_for_another_importer_can_be_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let never = AtomicBool::new(false);
        let held = crate::local_import::Import::begin(dir.path(), "first", &never).unwrap();
        std::thread::scope(|threads| {
            let (said, hear) = std::sync::mpsc::channel();
            let path = dir.path();
            threads.spawn(move || {
                let cancel = AtomicBool::new(true);
                let second = crate::local_import::Import::begin(path, "second", &cancel);
                said.send(second.is_err()).unwrap();
            });
            let stopped = hear.recv_timeout(Duration::from_secs(5));
            drop(held);
            assert_eq!(stopped, Ok(true));
        });
    }

    #[test]
    fn adopting_a_copy_reads_it_once() {
        let fx = fixture(0);
        let library = crate::local_gguf::library_with(&fx.file);
        let shelf = shelf_of(&library);
        let store = fx.store();
        let cancel = AtomicBool::new(false);
        assert_eq!(to_review(&store, &shelf), fx.file.len() as u64);
        assert!(store.review(&shelf, &cancel).unwrap());
        assert!(store.review(&shelf, &cancel).unwrap());
        assert_eq!(shelf.done.load(Ordering::Relaxed), fx.file.len() as u64);
        assert_eq!(to_review(&store, &shelf), 0);
        assert_all_stored(&fx, &store, &all_pieces(&fx));
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    /// The same through `adopt_on`, into a folder that does not exist yet.
    #[test]
    fn adopting_into_a_new_folder_reads_the_copy_once() {
        let fx = fixture(0);
        let library = crate::local_gguf::library_with(&fx.file);
        let shelf = shelf_of(&library);
        let pieces = fx.dir.path().join("pieces");
        let cancel = AtomicBool::new(false);
        assert!(!pieces.exists());
        adopt_on([(pieces, fx.manifest)], &shelf, &cancel);
        assert_eq!(shelf.done.load(Ordering::Relaxed), fx.file.len() as u64);
        assert_all_stored(&fx, &fx.store(), &all_pieces(&fx));
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    #[test]
    fn a_stopped_review_leaves_the_search_to_be_done_again() {
        let fx = fixture(0);
        let library = crate::local_gguf::library_with(&fx.file);
        let shelf = shelf_of(&library);
        let store = fx.store();
        let stopped = store.review(&shelf, &AtomicBool::new(true)).unwrap_err();
        assert!(stopped.is::<Stopped>());
        assert_eq!(*store.local_copy(), None);
        assert!(store.review(&shelf, &AtomicBool::new(false)).unwrap());
    }

    #[test]
    fn the_header_comes_from_a_local_file_without_reading_it_whole() {
        let fx = fixture(0);
        let mut other = fx.file.clone();
        *other.last_mut().unwrap() ^= 0xFF; // same header, another file
        let library = crate::local_gguf::library_with(&other);
        let store = fx.store();
        crate::local_gguf::with_root(library.path(), || store.headers().unwrap());
        assert_eq!(fx.server.starts.try_iter().count(), 0, "no request");
        assert!(store.local_copy().is_none(), "no copy was searched for");
        assert!(!store.has(&all_pieces(&fx)[0]));
    }

    #[test]
    fn fetches_a_piece_from_its_ranges() {
        let fx = fixture(0);
        let store = fx.store();
        assert!(!store.has(&EXPERT));
        store.fetch(&EXPERT).unwrap();
        assert!(store.has(&EXPERT));
        let want = fx.expected(&EXPERT);
        let n = fx.manifest.piece(&EXPERT).unwrap().ranges.len();
        assert!(n > 1, "an expert is several ranges");
        assert_eq!(store.read(&EXPERT).unwrap(), want);
        assert_eq!(store.disk_bytes(), want.len() as u64);
        // One request per range, none of them touching the header.
        let starts: Vec<u64> = fx.server.starts.try_iter().collect();
        assert_eq!(starts.len(), n);
        assert!(starts.iter().all(|&s| s >= fx.manifest.files[0].header_len));
    }

    #[test]
    fn a_piece_falls_to_the_other_source() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::Gone);
        let _b = with_mirror(&fx);
        let store = fx.store();
        store.fetch(&EXPERT).unwrap();
        assert_eq!(store.read(&EXPERT).unwrap(), fx.expected(&EXPERT));
    }

    #[test]
    fn a_header_falls_to_the_other_source() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::Gone);
        let _b = with_mirror(&fx);
        let heads = fx.store().headers().unwrap();
        let hl = fx.manifest.files[0].header_len as usize;
        assert_eq!(heads, vec![fx.file[..hl].to_vec()]);
    }

    fn all_pieces(fx: &Fixture) -> Vec<PieceId> {
        fx.manifest
            .pieces
            .iter()
            .filter_map(|p| PieceId::parse(&p.key))
            .collect()
    }

    /// A second server with the same body, set as the second source of the fixture's file.
    fn with_mirror(fx: &Fixture) -> Server {
        let b = Server::start(fx.file.clone());
        let guard = models::set_mirrors(&fx.manifest.files[0].url, vec![b.url.clone()]);
        fx.mirrors.borrow_mut().push(guard);
        b
    }

    fn assert_all_stored(fx: &Fixture, store: &PieceStore, ids: &[PieceId]) {
        for id in ids {
            assert_eq!(store.read(id).unwrap(), fx.expected(id));
        }
    }

    #[test]
    fn both_sources_fetch_pieces() {
        let fx = fixture(0);
        let b = with_mirror(&fx);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), None)
            .unwrap();
        assert_all_stored(&fx, &store, &ids);
        assert!(
            fx.server.starts.try_iter().count() > 0,
            "A asked for nothing"
        );
        assert!(b.starts.try_iter().count() > 0, "B asked for nothing");
    }

    #[test]
    fn a_held_source_does_not_hold_the_download() {
        let fx = fixture(0);
        let b = with_mirror(&fx);
        fx.server.hold();
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let started = Instant::now();
        let result = store.fetch_all(&ids, &Arc::new(AtomicBool::new(false)), None);
        let took = started.elapsed();
        fx.server.release();
        result.unwrap();
        assert!(took < Duration::from_secs(10), "took {took:?}");
        assert_all_stored(&fx, &store, &ids);
        assert!(b.starts.try_iter().count() > 0);
    }

    #[test]
    fn a_corrupt_source_never_gets_a_piece_in() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::Corrupt);
        let _b = with_mirror(&fx);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), None)
            .unwrap();
        assert_all_stored(&fx, &store, &ids);
        let starts: BTreeSet<u64> = fx.server.starts.try_iter().collect();
        let asked = ids
            .iter()
            .filter(|id| {
                let ranges = &fx.manifest.piece(id).unwrap().ranges;
                ranges.iter().any(|r| starts.contains(&r.offset))
            })
            .count();
        assert!(
            asked < ids.len(),
            "A was asked for {asked} of {} pieces",
            ids.len()
        );
    }

    /// What the fake nodes do with the pieces they are asked for.
    #[derive(Clone, Copy, PartialEq)]
    enum Peer {
        /// Give the right bytes.
        Good,
        /// Give the right bytes with one flipped.
        Bad,
        /// Fail every fetch.
        Fails,
        /// Wait until told to stop.
        Hangs,
        /// Announce nothing.
        Absent,
    }

    /// A stand-in for the network: has every piece of the fixture and behaves as `mode`
    /// says. As the real one does, it sets a node aside after it fails or is rejected.
    struct FakePeers {
        pieces: HashMap<PieceId, Vec<u8>>,
        mode: Peer,
        aside: Mutex<HashSet<PieceId>>,
        fetched: Mutex<Vec<PieceId>>,
        rejected: Mutex<Vec<PieceId>>,
        accepted: Mutex<Vec<(PieceId, u64)>>,
        /// What `given` reports.
        report: Vec<PeerRow>,
    }

    impl FakePeers {
        fn new(fx: &Fixture, mode: Peer) -> Arc<Self> {
            Arc::new(Self {
                pieces: all_pieces(fx)
                    .into_iter()
                    .map(|id| (id, fx.expected(&id)))
                    .collect(),
                mode,
                aside: Default::default(),
                fetched: Default::default(),
                rejected: Default::default(),
                accepted: Default::default(),
                report: Vec::new(),
            })
        }
        fn reporting(fx: &Fixture, mode: Peer, report: Vec<PeerRow>) -> Arc<Self> {
            let mut peers = Arc::try_unwrap(Self::new(fx, mode)).ok().unwrap();
            peers.report = report;
            Arc::new(peers)
        }
        fn fetched(&self) -> Vec<PieceId> {
            self.fetched.lock().unwrap().clone()
        }
    }

    impl PeerPieces for FakePeers {
        fn any_offers(&self) -> bool {
            self.mode != Peer::Absent
        }
        fn offers(&self, id: &PieceId) -> bool {
            self.mode != Peer::Absent && !self.aside.lock().unwrap().contains(id)
        }
        fn fetch(&self, id: &PieceId, len: u64, stop: &dyn Fn() -> bool) -> Result<Vec<u8>> {
            self.fetched.lock().unwrap().push(*id);
            let mut bytes = self.pieces[id].clone();
            assert_eq!(bytes.len() as u64, len);
            match self.mode {
                Peer::Good | Peer::Absent => Ok(bytes),
                Peer::Bad => {
                    bytes[0] ^= 1;
                    Ok(bytes)
                }
                Peer::Fails => {
                    self.aside.lock().unwrap().insert(*id);
                    anyhow::bail!("the node does not answer")
                }
                Peer::Hangs => {
                    while !stop() {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    anyhow::bail!("stopped")
                }
            }
        }
        fn rejected(&self, id: &PieceId) {
            self.aside.lock().unwrap().insert(*id);
            self.rejected.lock().unwrap().push(*id);
        }
        fn accepted(&self, id: &PieceId, bytes: u64) {
            self.accepted.lock().unwrap().push((*id, bytes));
        }
        fn given(&self) -> Vec<PeerRow> {
            self.report.clone()
        }
    }

    /// `fetch_all` of every piece of the fixture with `peers`, the server of the fixture
    /// held until `until` is true (so the nodes get pieces to themselves) or 10 s pass.
    fn fetch_all_holding_http(
        fx: &Fixture,
        store: &PieceStore,
        peers: &Arc<FakePeers>,
        until: impl Fn() -> bool + Send,
    ) -> Result<()> {
        fx.server.hold();
        let release = fx.server.releaser();
        let ids = all_pieces(fx);
        std::thread::scope(|s| {
            s.spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(10);
                while !until() && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
                release();
            });
            store.fetch_all(&ids, &Arc::new(AtomicBool::new(false)), Some(peers.clone()))
        })
    }

    #[test]
    fn pieces_come_from_peers_when_http_is_gone() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::Gone);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let peers = FakePeers::new(&fx, Peer::Good);
        store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), Some(peers.clone()))
            .unwrap();
        assert_all_stored(&fx, &store, &ids);
        assert_eq!(peers.fetched().len(), ids.len());
    }

    #[test]
    fn a_piece_from_a_peer_is_accepted_only_once_it_verifies() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::Gone);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let good = FakePeers::new(&fx, Peer::Good);
        store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), Some(good.clone()))
            .unwrap();
        let mut accepted = good.accepted.lock().unwrap().clone();
        let mut wanted: Vec<_> = (ids.iter())
            .map(|id| (*id, fx.expected(id).len() as u64))
            .collect();
        accepted.sort_by_key(|(id, _)| id.key());
        wanted.sort_by_key(|(id, _)| id.key());
        assert_eq!(accepted, wanted);

        let fx = fixture(0);
        let store = fx.store();
        let bad = FakePeers::new(&fx, Peer::Bad);
        fetch_all_holding_http(&fx, &store, &bad, || {
            !bad.rejected.lock().unwrap().is_empty()
        })
        .unwrap();
        assert!(bad.accepted.lock().unwrap().is_empty());
    }

    #[test]
    fn peers_and_http_share_the_queue() {
        let fx = fixture(0);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let peers = FakePeers::new(&fx, Peer::Good);
        store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), Some(peers.clone()))
            .unwrap();
        assert_all_stored(&fx, &store, &ids);
        // The nodes never fetch a piece twice, nor a piece another source is fetching.
        let fetched = peers.fetched();
        let distinct: HashSet<_> = fetched.iter().collect();
        assert_eq!(distinct.len(), fetched.len(), "a piece asked twice");
    }

    #[test]
    fn a_peer_that_sends_bad_bytes_stores_nothing_and_http_fills_in() {
        let fx = fixture(0);
        let store = fx.store();
        let peers = FakePeers::new(&fx, Peer::Bad);
        fetch_all_holding_http(&fx, &store, &peers, || {
            !peers.rejected.lock().unwrap().is_empty()
        })
        .unwrap();
        assert!(!peers.rejected.lock().unwrap().is_empty(), "never asked");
        assert_all_stored(&fx, &store, &all_pieces(&fx));
    }

    #[test]
    fn a_peer_that_fails_does_not_fail_the_call() {
        let fx = fixture(0);
        let store = fx.store();
        let peers = FakePeers::new(&fx, Peer::Fails);
        fetch_all_holding_http(&fx, &store, &peers, || !peers.fetched().is_empty()).unwrap();
        assert!(!peers.fetched().is_empty(), "never asked");
        assert_all_stored(&fx, &store, &all_pieces(&fx));
    }

    #[test]
    fn a_peer_that_announces_and_never_answers_does_not_hold_the_call() {
        let fx = fixture(0);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let peers = FakePeers::new(&fx, Peer::Hangs);
        let started = Instant::now();
        store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), Some(peers.clone()))
            .unwrap();
        assert!(started.elapsed() < Duration::from_secs(10));
        assert_all_stored(&fx, &store, &ids);
    }

    #[test]
    fn the_peers_never_race_a_piece_under_way() {
        let fx = fixture(0);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let peers = FakePeers::new(&fx, Peer::Good);
        let queue = Queue::new(
            ids[..1].to_vec(),
            &store,
            Arc::new(AtomicBool::new(false)),
            Some(peers),
        );
        let nodes = queue.hosts.len() - 1;
        queue.state.lock().unwrap().active.push((ids[0], 0));
        assert_eq!(queue.take(nodes), None, "the nodes raced HTTP");
        assert_eq!(queue.take(0), Some(ids[0]), "HTTP may race itself");
    }

    #[test]
    fn a_piece_no_peer_offers_goes_to_http_only() {
        let fx = fixture(0);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let peers = FakePeers::new(&fx, Peer::Absent);
        store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), Some(peers.clone()))
            .unwrap();
        assert_all_stored(&fx, &store, &ids);
        assert!(peers.fetched().is_empty());
    }

    #[test]
    fn a_piece_fails_only_when_http_and_the_peers_fail() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::Gone);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let peers = FakePeers::new(&fx, Peer::Fails);
        let err = store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), Some(peers))
            .unwrap_err();
        assert!(format!("{err:#}").contains("every source"), "{err:#}");
    }

    #[test]
    fn a_cancel_stops_the_peers_too() {
        let fx = fixture(0);
        fx.server.hold();
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let peers = FakePeers::new(&fx, Peer::Hangs);
        let cancel = Arc::new(AtomicBool::new(false));
        let started = Instant::now();
        let result = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(200));
                cancel.store(true, Ordering::Relaxed);
            });
            store.fetch_all(&ids, &cancel, Some(peers.clone()))
        });
        assert!(format!("{:#}", result.unwrap_err()).contains("cancelled"));
        assert!(started.elapsed() < CANCEL_GRACE + Duration::from_secs(1));
        assert!(!peers.fetched().is_empty(), "the nodes were never asked");
        fx.server.release();
        std::thread::sleep(Duration::from_millis(500));
        assert!(
            ids.iter().all(|id| !store.has(id)),
            "stored after the cancel"
        );
    }

    #[test]
    fn without_peers_nothing_changes() {
        let fx = fixture(0);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), None)
            .unwrap();
        assert_all_stored(&fx, &store, &ids);
        let ranges: usize = ids
            .iter()
            .map(|id| fx.manifest.piece(id).unwrap().ranges.len())
            .sum();
        assert_eq!(fx.server.starts.try_iter().count(), ranges);
    }

    #[test]
    fn a_piece_bad_everywhere_fails_the_download() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::Corrupt);
        let b = with_mirror(&fx);
        b.set_mode(Mode::Corrupt);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let err = store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), None)
            .unwrap_err();
        assert!(format!("{err:#}").contains("every source"), "{err:#}");
        assert!(ids.iter().all(|id| !store.has(id)));
    }

    #[test]
    fn cancel_stops_every_source() {
        // Relies on the fixture having more pieces than the sources have in flight.
        let fx = fixture(0);
        let b = with_mirror(&fx);
        fx.server.hold();
        b.hold();
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let cancel = Arc::new(AtomicBool::new(false));
        let started = Instant::now();
        let (release_a, release_b) = (fx.server.releaser(), b.releaser());
        let result = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(200));
                cancel.store(true, Ordering::Relaxed);
                release_a();
                release_b();
            });
            store.fetch_all(&ids, &cancel, None)
        });
        assert!(format!("{:#}", result.unwrap_err()).contains("cancelled"));
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn a_cancel_does_not_wait_for_a_held_source_and_stores_nothing_late() {
        let fx = fixture(0);
        let b = with_mirror(&fx);
        fx.server.hold();
        b.hold();
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let cancel = Arc::new(AtomicBool::new(false));
        let started = Instant::now();
        let result = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(200));
                cancel.store(true, Ordering::Relaxed);
            });
            store.fetch_all(&ids, &cancel, None)
        });
        let took = started.elapsed();
        assert!(format!("{:#}", result.unwrap_err()).contains("cancelled"));
        assert!(
            took < CANCEL_GRACE + Duration::from_secs(1),
            "took {took:?}"
        );
        fx.server.release();
        b.release();
        std::thread::sleep(Duration::from_millis(500));
        assert!(
            ids.iter().all(|id| !store.has(id)),
            "stored after the cancel"
        );
    }

    #[test]
    fn a_source_that_keeps_failing_rests_for_the_download() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::Gone);
        let _b = with_mirror(&fx);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        assert!(ids.len() > GIVE_UP as usize + 1, "needs more pieces");
        store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), None)
            .unwrap();
        assert_all_stored(&fx, &store, &ids);
        // A 404 is final: one request per piece attempt, and after `GIVE_UP` it rests.
        let asked = fx.server.starts.try_iter().count();
        assert!(asked <= GIVE_UP as usize, "asked {asked} times");
    }

    #[test]
    fn a_source_that_keeps_failing_stays_in_the_queue() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::Gone);
        let _b = with_mirror(&fx);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        assert!(ids.len() > GIVE_UP as usize, "needs more pieces");
        let cancel = Arc::new(AtomicBool::new(false));
        let queue = Arc::new(Queue::new(ids, &store, cancel.clone(), None));
        let worker = {
            let (queue, store) = (queue.clone(), store.handle());
            std::thread::spawn(move || queue.work(&store, 0))
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while queue.state.lock().unwrap().failed.len() < GIVE_UP as usize {
            assert!(Instant::now() < deadline, "the source never failed");
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(queue.state.lock().unwrap().running, 2, "the source left");
        cancel.store(true, Ordering::Relaxed);
        queue.changed.notify_all();
        worker.join().unwrap();
    }

    #[test]
    fn the_error_of_a_queue_with_no_sources_says_why() {
        let fx = fixture(0);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let queue = Queue::new(ids.clone(), &store, Arc::new(AtomicBool::new(false)), None);
        {
            let mut state = queue.state.lock().unwrap();
            state.causes.insert(ids[0], "boom".to_string());
        }
        queue.leave();
        let err = queue.wait(&untracked()).unwrap_err();
        assert!(format!("{err:#}").contains("last error: boom"), "{err:#}");
    }

    #[test]
    fn a_piece_refused_at_the_commit_is_not_stored() {
        let fx = fixture(0);
        let store = fx.store();
        let err = store
            .fetch_piece(
                &EXPERT,
                0,
                &store.urls(),
                &Halt {
                    commit: &|_| anyhow::bail!("stopped"),
                    ..Halt::NEVER
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("stopped"), "{err:#}");
        assert!(!store.has(&EXPERT));
        let parts = fs::read_dir(&store.dir)
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .path()
                    .extension()
                    .is_some_and(|x| x == "part")
            })
            .count();
        assert_eq!(parts, 0, "a part file was left");
    }

    #[test]
    fn a_stopped_thread_does_not_ask_for_the_piece() {
        let fx = fixture(0);
        let store = fx.store();
        let err = store
            .fetch_piece(
                &EXPERT,
                0,
                &store.urls(),
                &Halt {
                    stop: &|| true,
                    ..Halt::NEVER
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("stopped"), "{err:#}");
        assert_eq!(fx.server.starts.try_iter().count(), 0);
    }

    #[test]
    fn a_resting_source_does_not_hold_a_cancel() {
        let fx = fixture(0);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let cancel = Arc::new(AtomicBool::new(false));
        let queue = Arc::new(Queue::new(ids, &store, cancel.clone(), None));
        let resting = {
            let queue = queue.clone();
            std::thread::spawn(move || {
                let _exit = Exit(&queue);
                queue.rest(Duration::from_secs(30));
            })
        };
        std::thread::sleep(Duration::from_millis(100));
        cancel.store(true, Ordering::Relaxed);
        let started = Instant::now();
        let err = queue.wait(&untracked()).unwrap_err();
        assert!(format!("{err:#}").contains("cancelled"));
        assert!(started.elapsed() < Duration::from_secs(2));
        resting.join().unwrap();
    }

    #[test]
    fn a_failed_request_is_not_retried_after_a_cancel() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::CutHalf);
        let err = range(
            &fx.manifest.files[0].url,
            0,
            100,
            1000,
            &Halt {
                no_retry: &|| true,
                ..Halt::NEVER
            },
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("cancelled"), "{err:#}");
        assert_eq!(fx.server.starts.try_iter().count(), 1);
    }

    #[test]
    fn cancel_during_the_retries_of_failing_sources_returns_at_once() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::CutHalf);
        let b = with_mirror(&fx);
        b.set_mode(Mode::CutHalf);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let cancel = Arc::new(AtomicBool::new(true));
        let started = Instant::now();
        let err = store.fetch_all(&ids, &cancel, None).unwrap_err();
        assert!(format!("{err:#}").contains("cancelled"), "{err:#}");
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(ids.iter().all(|id| !store.has(id)));
    }

    #[test]
    fn one_source_fetches_everything() {
        let fx = fixture(0);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        store
            .fetch_all(&ids, &Arc::new(AtomicBool::new(false)), None)
            .unwrap();
        assert_all_stored(&fx, &store, &ids);
    }

    #[test]
    fn a_piece_from_a_source_that_does_not_exist_is_an_error() {
        let fx = fixture(0);
        let store = fx.store();
        assert!(
            store
                .fetch_piece(&EXPERT, 1, &store.urls(), &Halt::NEVER)
                .is_err()
        );
        assert!(!store.has(&EXPERT));
    }

    #[test]
    fn a_stopped_fetch_does_not_retry() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::CutHalf);
        let asked = std::cell::Cell::new(0);
        let stop = || {
            asked.set(asked.get() + 1);
            asked.get() > 1
        };
        let url = &fx.manifest.files[0].url;
        let err = range(
            url,
            0,
            100,
            1000,
            &Halt {
                stop: &stop,
                ..Halt::NEVER
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("stopped"), "{err:#}");
        assert_eq!(fx.server.starts.try_iter().count(), 1);
    }

    #[test]
    fn a_copy_stopped_after_its_last_chunk_stores_nothing() {
        let fx = fixture(0);
        let store = fx.store();
        let ranges = fx.manifest.piece(&EXPERT).unwrap().ranges.len();
        let asked = std::cell::Cell::new(0);
        // False for every chunk, true for the check before storing.
        let stop = || {
            asked.set(asked.get() + 1);
            asked.get() > ranges
        };
        let halt = Halt {
            stop: &stop,
            ..Halt::NEVER
        };
        assert!(store.fetch_piece(&EXPERT, 0, &store.urls(), &halt).is_err());
        assert!(!store.has(&EXPERT));
    }

    #[test]
    fn a_stopped_piece_stores_nothing() {
        let fx = fixture(0);
        let store = fx.store();
        let err = store
            .fetch_piece(
                &EXPERT,
                0,
                &store.urls(),
                &Halt {
                    stop: &|| true,
                    ..Halt::NEVER
                },
            )
            .unwrap_err();
        assert!(format!("{err:#}").contains("stopped"), "{err:#}");
        assert!(!store.has(&EXPERT));
    }

    #[test]
    fn headers_are_fetched_verified_and_cached() {
        let fx = fixture(0);
        let store = fx.store();
        let heads = store.headers().unwrap();
        let hl = fx.manifest.files[0].header_len as usize;
        assert_eq!(heads, vec![fx.file[..hl].to_vec()]);
        assert_eq!(fx.server.starts.try_iter().count(), 1);
        assert_eq!(store.headers().unwrap(), heads);
        assert_eq!(
            fx.server.starts.try_iter().count(),
            0,
            "second call is cached"
        );
        fx.manifest.layout(&heads).unwrap();
        // Headers are not pieces.
        assert_eq!(store.disk_bytes(), 0);
        // A corrupt header is refused and leaves nothing behind.
        let fx = fixture(0);
        fx.server.set_mode(Mode::Corrupt);
        assert!(fx.store().headers().is_err());
        assert!(!fx.dir.path().join("pieces/header-0.bin").exists());
    }

    #[test]
    fn a_corrupt_piece_is_discarded() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::Corrupt);
        let store = fx.store();
        assert!(store.fetch(&PieceId::Trunk(0)).is_err());
        assert!(!fx.bin(&PieceId::Trunk(0)).exists());
        assert!(!store.has(&PieceId::Trunk(0)));
        assert!(!fx.dir.path().join("pieces/t0.part").exists());
    }

    #[test]
    fn a_piece_that_rots_on_disk_is_refused_when_read() {
        let fx = fixture(0);
        let store = fx.store();
        store.fetch(&PieceId::Trunk(0)).unwrap();
        let path = fx.bin(&PieceId::Trunk(0));
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[0] ^= 1;
        std::fs::write(&path, bytes).unwrap();
        assert!(store.read(&PieceId::Trunk(0)).is_err());
        assert!(!store.has(&PieceId::Trunk(0)), "a bad piece is dropped");
    }

    /// The pieces of a disk tramo are read on every call: only their size is checked
    /// then, not their SHA-256 (they were verified when stored).
    #[test]
    fn disk_reads_skip_the_hash() {
        let fx = fixture(0);
        let store = fx.store();
        let layout = fx.manifest.layout(&store.headers().unwrap()).unwrap();
        let id = PieceId::Trunk(0);
        store.fetch(&id).unwrap();
        let path = fx.bin(&id);
        let mut changed = std::fs::read(&path).unwrap();
        let last = changed.len() - 1;
        changed[last] ^= 1;
        std::fs::write(&path, &changed).unwrap();
        let len = changed.len() as u64;
        assert_eq!(store.read_trusted(&id, 0..len).unwrap(), changed);
        assert_eq!(store.read_trusted(&id, 2..5).unwrap(), &changed[2..5]);
        assert!(store.read_trusted(&id, 0..len + 1).is_err());
        let name = &layout.pieces[&id][0].name;
        let mut trusted = StoreSource::trusted(&store, &layout);
        assert!(trusted.tensor(name).is_ok());
        assert!(trusted.last.is_none(), "it keeps no piece");
        // The usual read finds it damaged by its hash, and deletes it.
        assert!(StoreSource::new(&store, &layout).tensor(name).is_err());
        assert!(!store.has(&id), "the damaged piece was deleted");
        std::fs::write(&path, &changed).unwrap();
        let err = store.read(&id).unwrap_err();
        assert!(!store.has(&id), "{err:#}");
        // A piece of another size is refused even without the hash.
        std::fs::write(&path, &changed[..last]).unwrap();
        assert!(store.read_trusted(&id, 0..1).is_err());
    }

    #[test]
    fn refuses_a_server_that_ignores_range() {
        let fx = fixture(8 << 20);
        fx.server.set_mode(Mode::IgnoreRange);
        let store = fx.store();
        let err = store.fetch(&PieceId::Trunk(0)).unwrap_err();
        assert!(format!("{err:#}").contains("200"), "{err:#}");
        assert!(!fx.bin(&PieceId::Trunk(0)).exists());
        // A client that read the body would make the server push all 8 MiB once its
        // one-second wait for a hang-up ends; one that hung up makes it stop. Wait it out.
        std::thread::sleep(Duration::from_millis(2500));
        assert!(
            fx.server.sent() < 64 * 1024,
            "the body was read: {} bytes sent",
            fx.server.sent()
        );
    }

    #[test]
    fn a_stalled_connection_is_retried() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::StallFirst);
        let store = fx.store();
        let started = std::time::Instant::now();
        models::with_short_idle(|| store.fetch(&EXPERT)).unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(store.read(&EXPERT).unwrap(), fx.expected(&EXPERT));
    }

    #[test]
    fn a_long_range_is_fetched_in_chunks() {
        let fx = fixture(0);
        let (len, chunk) = (fx.file.len() as u64, 1000);
        let url = &fx.manifest.files[0].url;
        let bytes = range(url, 0, len, chunk, &Halt::NEVER).unwrap();
        assert_eq!(bytes, fx.file);
        let starts: Vec<u64> = fx.server.starts.try_iter().collect();
        let want: Vec<u64> = (0..len).step_by(chunk as usize).collect();
        assert_eq!(starts, want);
    }

    #[test]
    fn a_busy_server_is_retried() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::BusyFirst);
        let url = &fx.manifest.files[0].url;
        assert_eq!(
            range(url, 0, 100, 1000, &Halt::NEVER).unwrap(),
            fx.file[..100]
        );
        assert_eq!(
            fx.server.starts.try_iter().count(),
            2,
            "a 503, then the answer"
        );
    }

    #[test]
    fn it_gives_up_after_the_attempts() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::CutHalf);
        assert!(range(&fx.manifest.files[0].url, 0, 100, 1000, &Halt::NEVER).is_err());
        assert_eq!(fx.server.starts.try_iter().count(), ATTEMPTS as usize);
    }

    #[test]
    fn a_wrong_answer_is_not_retried() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::IgnoreRange);
        assert!(range(&fx.manifest.files[0].url, 0, 100, 1000, &Halt::NEVER).is_err());
        assert_eq!(
            fx.server.starts.try_iter().count(),
            1,
            "one request, no retry"
        );
    }

    #[test]
    fn an_interrupted_fetch_leaves_no_piece() {
        let fx = fixture(0);
        fx.server.set_mode(Mode::CutHalf);
        let store = fx.store();
        assert!(store.fetch(&EXPERT).is_err());
        assert!(!fx.bin(&EXPERT).exists());
        assert!(!store.has(&EXPERT));
        fx.server.set_mode(Mode::Normal);
        store.fetch(&EXPERT).unwrap();
        assert_eq!(store.read(&EXPERT).unwrap(), fx.expected(&EXPERT));
        let leftovers: Vec<_> = std::fs::read_dir(fx.dir.path().join("pieces"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(leftovers, vec!["x1.2.bin".to_string()]);
    }

    #[test]
    fn a_stale_part_file_is_discarded() {
        let fx = fixture(0);
        let pieces = fx.dir.path().join("pieces");
        std::fs::create_dir_all(&pieces).unwrap();
        std::fs::write(pieces.join("t1.part"), b"junk").unwrap();
        // A process that has ended: a fixed pid such as 99 may be a live system
        // process (it is on GitHub's Linux runners).
        let mut ended = if cfg!(windows) {
            std::process::Command::new("cmd")
                .args(["/c", "exit"])
                .spawn()
        } else {
            std::process::Command::new("true").spawn()
        }
        .unwrap();
        ended.wait().unwrap();
        let dead = format!("t1.{}.7.part", ended.id());
        std::fs::write(pieces.join(&dead), b"junk").unwrap();
        // One of ours and one of a dead process go; a part of another live process
        // on this PC is still being fetched and must survive.
        std::fs::write(
            pieces.join(format!("t1.{}.7.part", std::process::id())),
            b"junk",
        )
        .unwrap();
        let mut other = if cfg!(windows) {
            std::process::Command::new("ping")
                .args(["-n", "30", "127.0.0.1"])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
        } else {
            std::process::Command::new("sleep")
                .arg("30")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
        }
        .unwrap();
        let alive = format!("t1.{}.7.part", other.id());
        std::fs::write(pieces.join(&alive), b"junk").unwrap();
        let store = fx.store();
        let _ = other.kill();
        let _ = other.wait();
        store.fetch(&PieceId::Trunk(1)).unwrap();
        assert_eq!(
            store.read(&PieceId::Trunk(1)).unwrap(),
            fx.expected(&PieceId::Trunk(1))
        );
        let names: Vec<_> = std::fs::read_dir(&pieces)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names.len(), 2, "{names:?}");
        assert!(names.contains(&"t1.bin".to_string()), "{names:?}");
        assert!(names.contains(&alive), "{names:?}");
    }

    #[test]
    fn concurrent_fetches_of_one_piece_both_succeed() {
        let fx = fixture(0);
        let store = fx.store();
        let want = fx.expected(&EXPERT);
        for _ in 0..4 {
            let _ = std::fs::remove_file(fx.bin(&EXPERT));
            let barrier = std::sync::Barrier::new(4);
            std::thread::scope(|s| {
                for _ in 0..4 {
                    s.spawn(|| {
                        barrier.wait();
                        store.fetch(&EXPERT).unwrap();
                        store.headers().unwrap();
                        assert_eq!(store.read(&EXPERT).unwrap(), want);
                    });
                }
            });
            assert_eq!(store.read(&EXPERT).unwrap(), want);
        }
        let parts = std::fs::read_dir(fx.dir.path().join("pieces"))
            .unwrap()
            .filter(|e| e.as_ref().unwrap().path().extension().unwrap() == "part")
            .count();
        assert_eq!(parts, 0);
    }

    #[test]
    fn a_piece_not_in_the_manifest_is_refused() {
        let fx = fixture(0);
        assert!(fx.store().fetch(&PieceId::Trunk(99)).is_err());
        assert!(fx.store().read(&PieceId::Trunk(99)).is_err());
    }

    #[test]
    fn eviction_keeps_the_pinned_pieces() {
        let fx = fixture(0);
        let store = fx.store();
        let ids = [PieceId::Trunk(0), PieceId::Trunk(1), EXPERT, PieceId::Ends];
        for id in &ids {
            store.fetch(id).unwrap();
            std::thread::sleep(Duration::from_millis(30));
        }
        let size = |id: &PieceId| fx.expected(id).len() as u64;
        let total: u64 = ids.iter().map(size).sum();
        assert_eq!(store.disk_bytes(), total);

        // Reading t0 makes it the most recently used one.
        store.read(&PieceId::Trunk(0)).unwrap();
        std::thread::sleep(Duration::from_millis(30));

        // The ends piece is pinned: the oldest unpinned one (t1) goes first.
        let keep: BTreeSet<PieceId> = [PieceId::Ends].into();
        store.evict_until(total - 1, &keep).unwrap();
        assert!(!store.has(&PieceId::Trunk(1)));
        assert!(store.has(&PieceId::Trunk(0)) && store.has(&EXPERT));
        store.evict_until(0, &keep).unwrap();
        assert!(
            store.has(&PieceId::Ends),
            "pinned pieces survive any budget"
        );
        assert!(!store.has(&PieceId::Trunk(0)) && !store.has(&EXPERT));
        assert_eq!(store.disk_bytes(), size(&PieceId::Ends));
    }

    /// Short of disk, a node lets the pieces of the other models of the ladder go
    /// before any of the model it serves: the least capable model's first.
    #[test]
    fn other_models_are_evicted_before_the_current_one() {
        let fx = fixture(0);
        let open =
            |name: &str| Arc::new(PieceStore::open(fx.dir.path().join(name), fx.manifest).unwrap());
        let (current, upper, lower) = (open("current"), open("upper"), open("lower"));
        let ids = [PieceId::Trunk(0), PieceId::Trunk(1), EXPERT];
        for store in [&current, &upper, &lower] {
            for id in &ids {
                store.fetch(id).unwrap();
            }
        }
        let each = current.disk_bytes();
        let others = [lower.clone(), upper.clone()];

        // Room for one of them: the lower one goes whole, the upper one stays.
        assert_eq!(evict_other_models(&others, each).unwrap(), each);
        assert_eq!((lower.disk_bytes(), upper.disk_bytes()), (0, each));
        // A byte less: the upper one gives some pieces, not all.
        let left = evict_other_models(&others, each - 1).unwrap();
        assert!(0 < left && left < each);
        assert_eq!(left, upper.disk_bytes());
        assert_eq!(
            current.disk_bytes(),
            each,
            "the model served keeps its pieces"
        );

        // No room at all: every other piece goes, and none of the model served.
        assert_eq!(evict_other_models(&others, 0).unwrap(), 0);
        assert_eq!(upper.disk_bytes(), 0);
        assert_eq!(current.disk_bytes(), each);

        // But the ends, which a client on this PC may use.
        upper.fetch(&PieceId::Ends).unwrap();
        let ends = upper.disk_bytes();
        assert_eq!(evict_other_models(&others, 0).unwrap(), ends);
        assert!(upper.has(&PieceId::Ends));
    }

    /// Copy the header and every piece of the manifest out of a local file into `store`,
    /// one piece at a time and without the network.
    fn fill_from_file(store: &PieceStore, manifest: &Manifest, path: &Path) {
        use std::io::{Seek, SeekFrom};
        let mut file = File::open(path).unwrap();
        let mut read = |offset: u64, len: u64| {
            let mut buf = vec![0u8; len as usize];
            file.seek(SeekFrom::Start(offset)).unwrap();
            file.read_exact(&mut buf).unwrap();
            buf
        };
        let header = read(0, manifest.files[0].header_len);
        store.import_header(0, &header).unwrap();
        for entry in &manifest.pieces {
            let id = PieceId::parse(&entry.key).unwrap();
            let mut bytes = Vec::new();
            for r in &entry.ranges {
                bytes.extend(read(r.offset, r.len));
            }
            store.import(&id, &bytes).unwrap();
        }
    }

    #[test]
    fn import_verifies_and_stores_like_fetch() {
        let fx = fixture(0);
        let store = fx.store();
        let mut bad = fx.expected(&EXPERT);
        bad[0] ^= 1;
        assert!(store.import(&EXPERT, &bad).is_err());
        assert!(!fx.bin(&EXPERT).exists());
        store.import(&EXPERT, &fx.expected(&EXPERT)).unwrap();
        assert_eq!(store.read(&EXPERT).unwrap(), fx.expected(&EXPERT));

        let hl = fx.manifest.files[0].header_len as usize;
        assert!(store.import_header(0, &fx.file[..hl - 1]).is_err());
        assert!(store.import_header(1, &fx.file[..hl]).is_err());
        store.import_header(0, &fx.file[..hl]).unwrap();
        assert_eq!(store.headers().unwrap(), vec![fx.file[..hl].to_vec()]);
        assert_eq!(
            fx.server.starts.try_iter().count(),
            0,
            "nothing was fetched"
        );
    }

    /// Every tensor, and every expert slice, read through the store is the one the
    /// file holds, byte for byte.
    #[test]
    fn store_source_reads_the_same_tensors_as_the_file() {
        use candle_core::quantized::QTensor;
        use iamule_model::{GgufFile, TensorSource};

        let fx = fixture(0);
        let path = fx.dir.path().join("m.gguf");
        std::fs::write(&path, &fx.file).unwrap();
        let store = fx.store();
        fill_from_file(&store, fx.manifest, &path);
        let layout = fx.manifest.layout(&store.headers().unwrap()).unwrap();
        let mut from_store = StoreSource::new(&store, &layout);
        let mut from_file = GgufFile::open(&path).unwrap();
        assert_eq!(from_store.metadata().len(), from_file.metadata().len());

        let same = |a: QTensor, b: QTensor| {
            assert_eq!(a.dtype(), b.dtype());
            assert_eq!(a.shape(), b.shape());
            assert_eq!(a.data().unwrap(), b.data().unwrap());
        };
        let mut experts = 0;
        for (id, slices) in &layout.pieces {
            for s in slices {
                match *id {
                    PieceId::Expert { expert, .. } => {
                        let t = from_store.expert(&s.name, expert).unwrap();
                        assert_eq!(t.shape().dims(), s.dims.as_slice());
                        same(t, from_file.expert(&s.name, expert).unwrap());
                        experts += 1;
                    }
                    _ => same(
                        from_store.tensor(&s.name).unwrap(),
                        from_file.tensor(&s.name).unwrap(),
                    ),
                }
            }
        }
        assert!(experts > 0);
        assert!(from_store.tensor("no.such.tensor").is_err());
        assert!(from_store.expert("blk.0.ffn_up_exps.weight", 99).is_err());
    }

    /// The per-layer table of a gemma4 model is read row by row from the stored
    /// `ends` piece, and each row is the dequantized row of the tensor read whole.
    #[test]
    fn a_store_reads_per_layer_rows_without_loading_the_table() {
        use iamule_model::{GgufFile, TensorSource, testing};

        const TABLE: &str = "per_layer_token_embd.weight";
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("g.gguf");
        let bytes = testing::tiny_gemma4_dense_gguf();
        std::fs::write(&path, &bytes).unwrap();
        let sha: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let manifest: &'static Manifest = Box::leak(Box::new(
            generate(
                "g",
                &[SourceSpec {
                    path: &path,
                    format: SourceFormat::Gguf,
                    url: String::new(),
                    name: String::new(),
                    sha256: sha,
                }],
            )
            .unwrap(),
        ));
        let store = PieceStore::open(tmp.path().join("pieces"), manifest).unwrap();
        fill_from_file(&store, manifest, &path);
        let layout = manifest.layout(&store.headers().unwrap()).unwrap();

        let mut source = StoreSource::new(&store, &layout);
        let reader = source.row_reader(TABLE).unwrap().expect("a row reader");
        let whole = GgufFile::open(&path).unwrap().tensor(TABLE).unwrap();
        let whole = whole
            .dequantize(&candle_core::Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(reader.rows() as usize, whole.len());
        assert_eq!(reader.row(7).unwrap(), whole[7]);
        assert!(reader.row(reader.rows()).is_err());

        // A piece that is not stored whole is not read in place.
        std::fs::write(store.bin(&PieceId::Ends), b"short").unwrap();
        assert!(source.row_reader(TABLE).unwrap().is_none());
    }

    /// A stage loaded from the pieces of the 4B computes, to the last bit, what one
    /// loaded from the whole file computes. The pieces are copied from the local file.
    #[test]
    #[ignore = "needs models/Qwen3-4B-Q4_K_M.gguf"]
    fn store_source_loads_the_same_tensors_as_the_file() {
        use candle_core::Device;
        use iamule_model::{GgufFile, ModelConfig, NoExperts, Stage, StageSpec, TensorSource};

        let manifest = Manifest::builtin(ModelId::Qwen3_4b);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models")
            .join(ModelId::Qwen3_4b.file().name);
        let tmp = tempfile::tempdir().unwrap();
        let store = PieceStore::open(tmp.path().join("pieces"), manifest).unwrap();
        fill_from_file(&store, manifest, &path);
        let layout = manifest.layout(&store.headers().unwrap()).unwrap();
        let spec = StageSpec::full(&ModelConfig::read(&path).unwrap());

        // One stage at a time: two whole 4B models do not fit next to each other.
        let run = |source: &mut dyn TensorSource| -> (Vec<u32>, Vec<u32>) {
            let stage = Stage::load(source, spec.clone(), &Device::Cpu).unwrap();
            let mut cache = stage.new_cache();
            let bits = |t: &candle_core::Tensor| -> Vec<u32> {
                let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                v.iter().map(|x| x.to_bits()).collect()
            };
            // A prefill, then one position alone (the other attention and matmul paths).
            let prompt = [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315];
            let h = stage.embed(&prompt).unwrap();
            let h = stage.forward(&h, 0, &mut cache, &NoExperts).unwrap();
            let mut out = bits(&h);
            let mut tokens = stage.predict(&h).unwrap();
            let h = stage.embed(&[9856]).unwrap();
            let h = stage
                .forward(&h, prompt.len(), &mut cache, &NoExperts)
                .unwrap();
            out.extend(bits(&h));
            tokens.extend(stage.predict(&h).unwrap());
            (out, tokens)
        };
        let from_file = run(&mut GgufFile::open(&path).unwrap());
        let from_store = run(&mut StoreSource::new(&store, &layout));
        assert!(from_file == from_store, "the outputs differ");
    }

    /// Loading a stage reads (and verifies) every piece it needs exactly once, though
    /// a piece holds several tensors and the stage asks for them one by one.
    #[test]
    fn loading_a_stage_reads_each_piece_once() {
        use candle_core::Device;
        use iamule_model::{ModelConfig, NoExperts, Stage, StageSpec, testing};

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("tiny.gguf");
        let bytes = testing::tiny_moe_gguf();
        std::fs::write(&path, &bytes).unwrap();
        let sha: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let spec = SourceSpec {
            path: &path,
            format: SourceFormat::Gguf,
            url: String::new(),
            name: String::new(),
            sha256: sha,
        };
        let manifest: &'static Manifest = Box::leak(Box::new(generate("tiny", &[spec]).unwrap()));
        let store = PieceStore::open(tmp.path().join("pieces"), manifest).unwrap();
        fill_from_file(&store, manifest, &path);
        let layout = manifest.layout(&store.headers().unwrap()).unwrap();
        store.reads.lock().unwrap().clear();

        let cfg = ModelConfig::read(&path).unwrap();
        let stage = Stage::load(
            &mut StoreSource::new(&store, &layout),
            StageSpec::full(&cfg),
            &Device::Cpu,
        )
        .unwrap();
        let mut reads = store.reads.lock().unwrap().clone();
        let n = reads.len();
        reads.sort();
        reads.dedup();
        assert_eq!(n, reads.len(), "a piece was read twice");
        let all: Vec<PieceId> = layout.pieces.keys().copied().collect();
        assert_eq!(reads, all, "a whole stage reads every piece");

        // And it computes what a stage loaded from the file computes.
        let from_file = Stage::load(
            &mut iamule_model::GgufFile::open(&path).unwrap(),
            StageSpec::full(&cfg),
            &Device::Cpu,
        )
        .unwrap();
        let run = |stage: &Stage| {
            let mut cache = stage.new_cache();
            let h = stage.embed(&[1, 2, 3, 4]).unwrap();
            let h = stage.forward(&h, 0, &mut cache, &NoExperts).unwrap();
            h.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        };
        assert!(run(&stage) == run(&from_file));
    }

    #[test]
    fn a_local_copy_fills_the_store_without_the_network() {
        let fx = fixture(0);
        let path = fx.dir.path().join("copy.gguf");
        std::fs::write(&path, &fx.file).unwrap();
        let store = fx.store();
        let n = fx.manifest.pieces.len();
        assert_eq!(store.import_file(&path).unwrap(), n);
        for entry in &fx.manifest.pieces {
            let id = PieceId::parse(&entry.key).unwrap();
            assert_eq!(store.read(&id).unwrap(), fx.expected(&id));
        }
        assert!(store.headers().is_ok());
        assert_eq!(
            fx.server.starts.try_iter().count(),
            0,
            "nothing was downloaded"
        );
        // A second time there is nothing left to import.
        assert_eq!(store.import_file(&path).unwrap(), 0);
        // A damaged copy is refused.
        let other = fx.dir.path().join("other.gguf");
        let mut bad = fx.file.clone();
        bad[fx.manifest.files[0].header_len as usize] ^= 1;
        std::fs::write(&other, &bad).unwrap();
        let fresh = PieceStore::open(fx.dir.path().join("fresh"), fx.manifest).unwrap();
        assert!(fresh.import_file(&other).is_err());
    }

    /// A store of the tiny PLE model, its pieces filled (or not) from the file.
    fn ple_store(fill: bool) -> (tempfile::TempDir, PieceStore, Layout) {
        use iamule_model::testing;

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("tiny.gguf");
        let bytes = testing::tiny_qwen4exp_ple_gguf();
        std::fs::write(&path, &bytes).unwrap();
        let sha: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let spec = SourceSpec {
            path: &path,
            format: SourceFormat::Gguf,
            url: String::new(),
            name: String::new(),
            sha256: sha,
        };
        let manifest: &'static Manifest = Box::leak(Box::new(generate("tiny", &[spec]).unwrap()));
        let store = PieceStore::open(tmp.path().join("pieces"), manifest).unwrap();
        if fill {
            fill_from_file(&store, manifest, &path);
        } else {
            // The header is kept, the pieces are not.
            let header = &bytes[..manifest.files[0].header_len as usize];
            store.import_header(0, header).unwrap();
        }
        let layout = manifest.layout(&store.headers().unwrap()).unwrap();
        (tmp, store, layout)
    }

    #[test]
    fn a_row_table_reads_rows_across_piece_boundaries() {
        let (_tmp, store, layout) = ple_store(true);
        let rows = StoreRows::new(&store, &layout).unwrap();
        let whole = store.read(&PieceId::Ple(0)).unwrap();
        let n = rows.pieces[0].2;
        // Rows in the order asked for, repeated ones included.
        let got = rows.read(&[3, 0, 3, (n - 1) as u32]).unwrap();
        let at = |r: usize| &whole[r * rows.row_bytes..(r + 1) * rows.row_bytes];
        let want: Vec<u8> = [3, 0, 3, n - 1]
            .iter()
            .flat_map(|&r| at(r).to_vec())
            .collect();
        assert_eq!(got, want);
        assert!(rows.read(&[n as u32]).is_err(), "past the last row");

        // The pieces of a long table meet at their first and last rows.
        let split = |pieces: Vec<(PieceId, usize, usize)>| StoreRows {
            pieces,
            ..rows_like(&rows)
        };
        let cut = split(vec![
            (PieceId::Ple(0), 0, 4),
            (PieceId::Ple(1), 4, 4),
            (PieceId::Ple(2), 8, 2),
        ]);
        let row = cut.row_bytes as u64;
        assert_eq!(cut.locate(0), Some((PieceId::Ple(0), 0)));
        assert_eq!(cut.locate(3), Some((PieceId::Ple(0), 3 * row)));
        assert_eq!(cut.locate(4), Some((PieceId::Ple(1), 0)));
        assert_eq!(cut.locate(7), Some((PieceId::Ple(1), 3 * row)));
        assert_eq!(cut.locate(8), Some((PieceId::Ple(2), 0)));
        assert_eq!(cut.locate(9), Some((PieceId::Ple(2), row)));
        assert_eq!(cut.locate(10), None);
    }

    fn rows_like(rows: &StoreRows) -> StoreRows {
        StoreRows {
            store: rows.store.handle(),
            pieces: Vec::new(),
            width: rows.width,
            row_bytes: rows.row_bytes,
            dtype: rows.dtype,
            open: Mutex::default(),
        }
    }

    #[test]
    fn a_row_table_names_the_missing_piece() {
        let (_tmp, store, layout) = ple_store(false);
        let rows = StoreRows::new(&store, &layout).unwrap();
        let err = rows.read(&[0]).unwrap_err();
        assert!(format!("{err:#}").contains("p0"), "{err:#}");
    }

    // The Downloads screen's rows. The registry is shared by every test, so each one
    // names its rows with a `detail` of its own.

    /// A transfer nobody looks at.
    fn untracked() -> Transfer {
        transfers::global().begin(Kind::Pieces, "untracked", "", 0, &Why::client())
    }

    fn serving(detail: &str) -> Why {
        Why::new(crate::transfers::Purpose::Serving, detail)
    }

    fn row_with(detail: &str) -> crate::transfers::Row {
        transfers::global()
            .rows()
            .into_iter()
            .find(|r| r.detail == detail)
            .unwrap_or_else(|| panic!("no row for {detail}"))
    }

    #[test]
    fn fetching_pieces_shows_one_row_that_ends_done() {
        use crate::transfers::{Purpose, State};
        let fx = fixture(0);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let cancel = Arc::new(AtomicBool::new(false));
        store
            .fetch_all_for(&ids, &cancel, None, &serving("layers 0..2"))
            .unwrap();
        let row = row_with("layers 0..2");
        assert_eq!((row.kind, row.purpose), (Kind::Pieces, Purpose::Serving));
        assert_eq!(row.model, fx.manifest.model);
        assert_eq!(row.state, State::Done);
        assert_eq!(row.done, row.total);
        assert!(row.total > 0);
    }

    #[test]
    fn bytes_under_way_count_before_the_piece_is_stored() {
        let fx = fixture(0);
        let seen = Mutex::new(Vec::new());
        let got = |n| seen.lock().unwrap().push(n);
        let halt = Halt {
            got: &got,
            ..Halt::NEVER
        };
        range(&fx.manifest.files[0].url, 0, 3000, 1000, &halt).unwrap();
        assert_eq!(*seen.lock().unwrap(), [1000, 2000, 3000]);
        // The queue adds them to what is stored, once per piece (the most any source has).
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let queue = Queue::new(
            ids[..1].to_vec(),
            &store,
            Arc::new(AtomicBool::new(false)),
            None,
        );
        queue.flying(&ids[0], 0, 700);
        queue.flying(&ids[0], 1, 300);
        assert_eq!(queue.state.lock().unwrap().bytes_so_far(), 700);
    }

    #[test]
    fn pieces_from_nodes_name_each_peer() {
        use crate::transfers::Origin;
        let fx = fixture(0);
        let (store, _) = (fx.store(), ());
        let report = |peer: &str, failed| PeerRow {
            peer: peer.to_string(),
            pieces: 1,
            bytes: 10,
            bytes_per_s: 5,
            failed,
        };
        let peers = FakePeers::reporting(
            &fx,
            Peer::Good,
            vec![report("aaaa1111", false), report("bbbb2222", true)],
        );
        let why = serving("via two peers");
        let ids = all_pieces(&fx);
        fx.server.hold();
        let release = fx.server.releaser();
        std::thread::scope(|s| {
            let watched = peers.clone();
            s.spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(10);
                while watched.fetched().len() < ids.len() && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
                release();
            });
            store
                .fetch_all_for(
                    &all_pieces(&fx),
                    &Arc::new(AtomicBool::new(false)),
                    Some(peers.clone()),
                    &why,
                )
                .unwrap();
        });
        let row = row_with("via two peers");
        assert_eq!(row.peers.len(), 2);
        assert!(row.peers.iter().any(|p| p.peer == "bbbb2222" && p.failed));
        assert_eq!(row.origin, Origin::Peers);
    }

    #[test]
    fn a_peer_that_fails_is_counted_as_a_fallback_to_http() {
        let fx = fixture(0);
        let store = fx.store();
        let peers = FakePeers::new(&fx, Peer::Fails);
        fx.server.hold();
        let release = fx.server.releaser();
        let ids = all_pieces(&fx);
        std::thread::scope(|s| {
            let watched = peers.clone();
            s.spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(10);
                while watched.fetched().is_empty() && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
                release();
            });
            store
                .fetch_all_for(
                    &ids,
                    &Arc::new(AtomicBool::new(false)),
                    Some(peers.clone()),
                    &serving("fallback"),
                )
                .unwrap();
        });
        let row = row_with("fallback");
        assert!(row.peer_fallbacks >= 1, "{}", row.peer_fallbacks);
        assert_eq!(row.state, crate::transfers::State::Done);
    }

    #[test]
    fn a_cancelled_fetch_is_a_stopped_row_that_says_cancelled() {
        use crate::transfers::{State, StopReason};
        let fx = fixture(0);
        fx.server.hold();
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let cancel = Arc::new(AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(200));
                cancel.store(true, Ordering::Relaxed);
            });
            store
                .fetch_all_for(&ids, &cancel, None, &serving("to cancel"))
                .unwrap_err();
        });
        let row = row_with("to cancel");
        assert_eq!(row.state, State::Stopped);
        assert_eq!(row.reason, Some(StopReason::Cancelled));
        fx.server.release();
    }

    #[test]
    fn pieces_no_source_can_fetch_say_why() {
        use crate::transfers::{State, StopReason};
        let fx = fixture(0);
        fx.server.set_mode(Mode::Gone);
        let (store, ids) = (fx.store(), all_pieces(&fx));
        let cancel = Arc::new(AtomicBool::new(false));
        store
            .fetch_all_for(&ids, &cancel, None, &serving("gone everywhere"))
            .unwrap_err();
        let row = row_with("gone everywhere");
        assert_eq!(row.state, State::Stopped);
        assert_eq!(row.reason, Some(StopReason::Server));
        assert_eq!(row.http_status, Some(404));
    }

    #[test]
    fn importing_from_a_local_gguf_is_a_row_of_its_own() {
        use crate::transfers::{Origin, State};
        let fx = fixture(0);
        let root = crate::local_gguf::library_with(&fx.file);
        let store = fx.store();
        let imported = store
            .import_file_for(&library_file(&root), None, Some(&serving("from a copy")))
            .unwrap();
        assert!(imported > 0);
        let row = row_with("from a copy");
        assert_eq!((row.kind, row.origin), (Kind::Import, Origin::LocalCopy));
        assert_eq!(row.state, State::Done);
        assert_eq!(row.done, row.total);
    }

    #[test]
    fn a_failed_import_leaves_its_cause_on_the_row_without_a_path() {
        use crate::transfers::{State, StopReason};
        let fx = fixture(0);
        let store = fx.store();
        // A copy that ends right after the header: the pieces cannot be read.
        let dir = tempfile::tempdir().unwrap();
        let cut = dir.path().join("cut-copy.gguf");
        fs::write(
            &cut,
            &fx.file[..fx.manifest.files[0].header_len as usize + 1],
        )
        .unwrap();
        let err = store
            .import_file_for(&cut, None, Some(&serving("a cut copy")))
            .unwrap_err();
        assert!(format!("{err:#}").contains("cut-copy.gguf"), "{err:#}");
        let row = row_with("a cut copy");
        assert_eq!(row.state, State::Stopped);
        assert_eq!(row.reason, Some(StopReason::Other));
        assert!(!row.error.is_empty());
        assert!(!row.error.contains("cut-copy"), "{}", row.error);
    }

    /// Importing the pieces a client keeps from a real GGUF shows every byte on the
    /// Downloads screen: one import row, from a local copy, done, as long as the pieces.
    #[test]
    #[ignore = "needs IAMULE_TEST_MODEL (Qwen3-4B-Q4_K_M.gguf)"]
    fn importing_the_client_pieces_of_a_real_gguf_reports_every_byte() {
        use crate::transfers::{Origin, State};
        let manifest = Manifest::builtin(ModelId::Qwen3_4b);
        let gguf = models::test_model_path(ModelId::Qwen3_4b);
        let library = gguf.parent().expect("the model has a folder").to_path_buf();
        let tmp = tempfile::tempdir().unwrap();
        let store = PieceStore::open(tmp.path().join("pieces"), manifest).unwrap();
        let ids = crate::client::embedding_pieces(manifest);
        let total: u64 = ids.iter().filter_map(|id| store.piece_len(id)).sum();
        let why = serving("real gguf import");
        let started = Instant::now();
        let imported = crate::local_gguf::with_root(&library, || {
            store.import_local_for(Some(&ids), &why).unwrap()
        });
        eprintln!(
            "imported {imported} pieces, {total} bytes, in {:?}",
            started.elapsed()
        );
        assert_eq!(imported, ids.len());
        let row = row_with("real gguf import");
        assert_eq!((row.kind, row.origin), (Kind::Import, Origin::LocalCopy));
        assert_eq!(row.state, State::Done);
        assert_eq!((row.done, row.total), (total, total));
        assert!(ids.iter().all(|id| store.has(id)));
    }

    #[test]
    fn a_model_is_whole_here_only_with_every_node_piece_and_the_ends() {
        let fx = fixture(0);
        let dir = fx.dir.path().join("pieces");
        assert!(!holds_whole(dir.clone(), fx.manifest));
        assert!(!dir.exists(), "looking creates nothing");
        let store = fx.store();
        for id in all_pieces(&fx) {
            store.fetch(&id).unwrap();
        }
        store.fetch(&PieceId::Ends).unwrap();
        assert!(holds_whole(dir.clone(), fx.manifest));
        std::fs::remove_file(fx.bin(&PieceId::Ends)).unwrap();
        assert!(!holds_whole(dir, fx.manifest));
    }

    #[test]
    fn a_store_with_no_local_copy_leaves_no_lock_behind() {
        let f = fixture(0);
        let store = f.store();
        let library = tempfile::tempdir().unwrap();
        let shelf = shelf_of(&library);
        let cancel = AtomicBool::new(false);
        let brought = store.import_local_on(None, None, &shelf, &cancel).unwrap();
        assert_eq!(brought, 0);
        assert!(!f.dir.path().join("pieces").join("import.lock").exists());
    }
}
