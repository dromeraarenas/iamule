//! What turns a picture into the rows a model reads, behind one method, and
//! the rows already computed. The real encoder is `mtmd` ([`MtmdEncoder`]),
//! loaded at the first picture.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use iamule_model::EncodedImage;
use sha2::{Digest, Sha256};

use crate::backends::{self, VISION};
use crate::client::{CannotSee, Downloads};
use crate::images::{self, MAX_IMAGE_ROWS, Pixels};
use crate::models::{self, ModelFile, ModelId};
use crate::transfers::Why;
use crate::vision::{ImageRows, RgbImage, Vision};

/// Encoded pictures a reader keeps, so a conversation does not pay for them
/// again at every turn.
const KEPT_BYTES: u64 = 128 << 20;

/// Turns a picture into the rows a model reads. One call at a time: the caller
/// ([`ImageReader`]) holds a lock. It may load itself on the first call.
pub trait ImageEncoder: Send + Sync {
    fn encode(&self, image: &Pixels) -> Result<EncodedImage>;

    /// RAM it takes, or has reserved, now. Answered at once, also while encoding.
    fn bytes(&self) -> u64 {
        0
    }
}

/// Where the encoder's libraries and `mmproj` are looked for.
pub(crate) struct Places {
    pub(crate) libs: PathBuf,
    models: Vec<PathBuf>,
}

impl Places {
    pub(crate) fn here() -> Self {
        Self {
            libs: backends::vision_dir(),
            models: crate::models_dir::folders().to_vec(),
        }
    }

    /// A verified copy of `file`. Never hashes: this is asked at every announcement.
    fn verified(&self, file: &ModelFile) -> Option<PathBuf> {
        (self.models.iter())
            .map(|dir| dir.join(file.name))
            .find(|path| crate::local_gguf::is_marked(path, file))
    }
}

/// How long what failed to get or load an encoder is not tried again.
pub(crate) const RETRY: Duration = Duration::from_secs(300);

/// Models whose encoder failed, each with when it may be tried again.
static FAILED: Mutex<Vec<(ModelId, Instant)>> = Mutex::new(Vec::new());
/// Models whose files are being downloaded.
static DOWNLOADING: Mutex<Vec<ModelId>> = Mutex::new(Vec::new());
/// One download at a time: the archive of the libraries is the same for all.
static ONE_DOWNLOAD: Mutex<()> = Mutex::new(());

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn failed(model: ModelId) {
    let mut failed = locked(&FAILED);
    failed.retain(|(of, _)| *of != model);
    failed.push((model, Instant::now() + RETRY));
}

/// The files of this node's encoder are being downloaded: not an error of the
/// picture, nor one that lasts.
#[derive(Debug)]
pub struct Preparing(pub ModelId);

impl std::fmt::Display for Preparing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} for {}: try again in a while",
            iamule_control::PREPARING_IMAGES,
            self.0
        )
    }
}

impl std::error::Error for Preparing {}

/// Whether this node could read images for `model` now: there is a library for
/// this system, and either `downloads` lets it fetch what is missing or the
/// libraries and the verified `mmproj` are here.
pub fn available(model: ModelId, downloads: Downloads) -> bool {
    // Not looking around for a model that reads no pictures.
    model.sees_images() && available_at(model, downloads, &Places::here())
}

pub(crate) fn available_at(model: ModelId, downloads: Downloads, at: &Places) -> bool {
    available_when(model, downloads, at, Instant::now())
}

fn available_when(model: ModelId, downloads: Downloads, at: &Places, now: Instant) -> bool {
    let (Some(archive), Some(mmproj)) = (VISION, model.mmproj()) else {
        return false;
    };
    let waiting = (locked(&FAILED).iter()).any(|(of, until)| *of == model && *until > now);
    !waiting
        && (downloads == Downloads::Yes
            || (archive.dlls.iter()).all(|dll| !crate::cuda_libs::dll_missing(&at.libs, dll))
                && at.verified(&mmproj).is_some())
}

/// The file `model` needs to read pictures, where this system can read them: it is
/// downloaded with the model.
pub(crate) fn file_to_fetch(model: ModelId) -> Option<ModelFile<'static>> {
    VISION.and(model.mmproj())
}

/// What reading a picture takes over the weights: ggml's compute buffers, which
/// grow with the rows of the picture and the width of the projector. Measured on
/// the smallest one (Qwen3.5-0.8B, 196 MiB) with a picture of `MAX_IMAGE_ROWS`:
/// the process peaked at 437 MiB, some 240 over the file. The widest projectors
/// are half as wide again and not measured: twice the measure.
const COMPUTE_MARGIN: u64 = 512 << 20;

/// RAM the encoder of an `mmproj` of `size` bytes takes.
pub(crate) fn encoder_memory(size: u64) -> u64 {
    size + COMPUTE_MARGIN
}

/// The header of the text model's first GGUF: all `mtmd` needs for the vocabulary.
type Header = Box<dyn Fn() -> Result<PathBuf> + Send + Sync>;

/// Downloads the libraries and the `mmproj`.
type Fetch = Arc<dyn Fn() -> Result<()> + Send + Sync>;

/// The download of what the encoder of `model` needs, its libraries into `libs`.
pub(crate) fn fetch_from_the_internet(model: ModelId, libs: PathBuf) -> Fetch {
    Arc::new(move || {
        backends::fetch_vision(&libs).context("downloading the vision libraries")?;
        let file = model.mmproj().context("the model reads no images")?;
        let dir = models::default_dir();
        models::ensure_for(&dir, &[file], true, &model.to_string(), &Why::client())?;
        Ok(())
    })
}

/// The encoder of `model` on the CPU, its files fetched and loaded at the first
/// picture. What it cannot do is told apart here and nowhere else: the asker
/// hears only that this node cannot read the picture, the log here says why.
pub(crate) struct MtmdEncoder {
    model: ModelId,
    downloads: Downloads,
    at: Places,
    header: Header,
    fetch: Fetch,
    vision: OnceLock<Vision>,
    /// RAM reserved for it, from before its download on.
    memory: Arc<AtomicU64>,
}

impl MtmdEncoder {
    pub(crate) fn new(
        model: ModelId,
        downloads: Downloads,
        at: Places,
        header: Header,
        fetch: Fetch,
    ) -> Self {
        // A copy put there by hand has no mark, and nothing marks it without
        // leave to download: say why it is not used.
        if downloads != Downloads::Yes
            && let Some(file) = model.mmproj()
            && at.verified(&file).is_none()
            && at.models.iter().any(|dir| dir.join(file.name).is_file())
        {
            tracing::warn!(
                "{} is here but not verified, so it is not used: let this node download to verify it",
                file.name
            );
        }
        Self {
            model,
            downloads,
            at,
            header,
            fetch,
            vision: OnceLock::new(),
            memory: Arc::default(),
        }
    }

    fn vision(&self) -> Result<&Vision> {
        if let Some(vision) = self.vision.get() {
            return Ok(vision);
        }
        let model = self.model;
        ensure!(
            available_at(model, self.downloads, &self.at),
            "it cannot be tried now"
        );
        let file = model.mmproj().context("the model reads no images")?;
        // Reserved before the download: the node must not offer it meanwhile.
        self.memory
            .store(encoder_memory(file.size), Ordering::Relaxed);
        if self.downloads == Downloads::Yes && !self.here(&file) {
            self.download();
            return Err(Preparing(model).into());
        }
        match self.open(&file) {
            Ok(vision) => Ok(self.vision.get_or_init(|| vision)),
            Err(e) => {
                self.memory.store(0, Ordering::Relaxed);
                failed(model);
                Err(e)
            }
        }
    }

    fn here(&self, mmproj: &ModelFile) -> bool {
        (VISION.iter().flat_map(|archive| archive.dlls))
            .all(|dll| !crate::cuda_libs::dll_missing(&self.at.libs, dll))
            && self.at.verified(mmproj).is_some()
    }

    fn open(&self, file: &ModelFile) -> Result<Vision> {
        let mmproj = (self.at.verified(file))
            .with_context(|| format!("{} is not here, or not verified", file.name))?;
        let header = (self.header)()?;
        Vision::open(&self.at.libs, &header, &mmproj, MAX_IMAGE_ROWS as u32)
    }

    /// Downloads on a thread of its own, once: no question waits for it.
    fn download(&self) {
        let model = self.model;
        {
            let mut downloading = locked(&DOWNLOADING);
            if downloading.contains(&model) {
                return;
            }
            downloading.push(model);
        }
        let (fetch, memory) = (self.fetch.clone(), self.memory.clone());
        std::thread::spawn(move || {
            let _one = locked(&ONE_DOWNLOAD);
            if let Err(e) = fetch() {
                tracing::warn!("cannot get what reads images for {model}: {e:#}");
                failed(model);
                memory.store(0, Ordering::Relaxed);
            }
            locked(&DOWNLOADING).retain(|of| *of != model);
        });
    }

    /// `e` as the asker may hear it: nothing of this PC.
    fn told(&self, e: anyhow::Error) -> anyhow::Error {
        if e.is::<Preparing>() || e.is::<BadImage>() {
            return e;
        }
        tracing::warn!("cannot read images for {}: {e:#}", self.model);
        CannotSee(self.model).into()
    }
}

impl ImageEncoder for MtmdEncoder {
    fn encode(&self, image: &Pixels) -> Result<EncodedImage> {
        let rows = self.vision().and_then(|vision| {
            vision.encode(&RgbImage {
                width: image.width,
                height: image.height,
                pixels: &image.rgb,
            })
        });
        rows.map(encoded).map_err(|e| self.told(e))
    }

    fn bytes(&self) -> u64 {
        self.memory.load(Ordering::Relaxed)
    }
}

/// Freeing it waits for whoever computes with ggml: not on the thread that lets
/// go of it, which holds the node's locks.
impl Drop for MtmdEncoder {
    fn drop(&mut self) {
        drop_aside(self.vision.take());
    }
}

/// Drops `value` on a thread of its own.
fn drop_aside<T: Send + 'static>(value: Option<T>) {
    if let Some(value) = value {
        std::thread::spawn(move || drop(value));
    }
}

/// `mtmd` places a row at `(t, x, y)`; a model reads `[t, h, w]`.
fn encoded(image: ImageRows) -> EncodedImage {
    EncodedImage {
        width: image.width,
        rows: image.rows,
        positions: (image.positions.into_iter())
            .map(|[t, x, y]| [t, y, x])
            .collect(),
        advance: image.n_pos,
    }
}

/// `images::decode` or the encoder's limits refused it: the request's fault.
#[derive(Debug)]
pub struct BadImage(pub String);

impl std::fmt::Display for BadImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BadImage {}

/// Pictures by their SHA-256, the least recently used first.
type Kept = Vec<([u8; 32], Arc<EncodedImage>)>;

/// A model's encoder, its input checked and its last results kept.
pub struct ImageReader {
    encoder: Box<dyn ImageEncoder>,
    /// Only one large picture per model is in memory.
    encoding: Mutex<()>,
    /// Apart, so a picture read before does not wait for one being encoded.
    kept: Mutex<Kept>,
    width: usize,
    kept_bytes: u64,
    /// RAM the kept rows take.
    held: AtomicU64,
}

impl ImageReader {
    pub fn new(encoder: Box<dyn ImageEncoder>, width: usize) -> Self {
        Self {
            encoder,
            encoding: Mutex::new(()),
            kept: Mutex::new(Vec::new()),
            width,
            // Never less than the pictures of one request: the next one read
            // would push out the one needed after it.
            kept_bytes: KEPT_BYTES
                .max((images::MAX_IMAGES * MAX_IMAGE_ROWS * (width * 4 + 12)) as u64),
            held: AtomicU64::new(0),
        }
    }

    /// RAM its encoder and the kept rows take now.
    pub(crate) fn bytes(&self) -> u64 {
        self.encoder.bytes() + self.held.load(Ordering::Relaxed)
    }

    /// The same, keeping at most `bytes` of encoded pictures.
    #[cfg(test)]
    pub(crate) fn keeping(self, bytes: u64) -> Self {
        Self {
            kept_bytes: bytes,
            ..self
        }
    }

    /// Whether the rows of the picture of `bytes` are kept: reading it costs nothing.
    pub fn has(&self, bytes: &[u8]) -> bool {
        let hash: [u8; 32] = Sha256::digest(bytes).into();
        locked(&self.kept).iter().any(|(of, _)| *of == hash)
    }

    /// The picture of `bytes`: its SHA-256 and its rows. Blocks: not on the
    /// runtime's threads.
    pub fn read(&self, bytes: &[u8]) -> Result<([u8; 32], Arc<EncodedImage>)> {
        let hash: [u8; 32] = Sha256::digest(bytes).into();
        if let Some(image) = self.kept_of(&hash) {
            return Ok((hash, image));
        }
        let _one = locked(&self.encoding);
        // Encoded while this one waited.
        if let Some(image) = self.kept_of(&hash) {
            return Ok((hash, image));
        }
        let pixels = images::decode(bytes).map_err(BadImage)?;
        let image = self.encoder.encode(&pixels)?;
        image.check(self.width, MAX_IMAGE_ROWS)?;
        let image = Arc::new(image);
        let mut kept = locked(&self.kept);
        kept.push((hash, image.clone()));
        let mut held: u64 = kept.iter().map(|(_, image)| image.bytes()).sum();
        while held > self.kept_bytes && !kept.is_empty() {
            held -= kept.remove(0).1.bytes();
        }
        self.held.store(held, Ordering::Relaxed);
        Ok((hash, image))
    }

    /// The kept rows of the picture of `hash`, now the last used.
    fn kept_of(&self, hash: &[u8; 32]) -> Option<Arc<EncodedImage>> {
        let mut kept = locked(&self.kept);
        let at = kept.iter().position(|(of, _)| of == hash)?;
        let used = kept.remove(at);
        let image = used.1.clone();
        kept.push(used);
        Some(image)
    }
}

/// A grid of one row per 32×32 pixels, its values telling what is in each cell.
#[cfg(test)]
pub struct FakeEncoder {
    pub width: usize,
    pub calls: Arc<std::sync::atomic::AtomicUsize>,
}

#[cfg(test)]
impl ImageEncoder for FakeEncoder {
    fn encode(&self, image: &Pixels) -> Result<EncodedImage> {
        self.calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (w, h) = (image.width as usize, image.height as usize);
        let (columns, lines) = ((w / 32).max(1), (h / 32).max(1));
        let mut rows = Vec::with_capacity(lines * columns * self.width);
        let mut positions = Vec::with_capacity(lines * columns);
        for line in 0..lines {
            for column in 0..columns {
                let mut sum = 0u64;
                for y in line * h / lines..(line + 1) * h / lines {
                    let across = column * w / columns..(column + 1) * w / columns;
                    let cell = &image.rgb[(y * w + across.start) * 3..(y * w + across.end) * 3];
                    sum += cell.iter().map(|&v| u64::from(v)).sum::<u64>();
                }
                let sum = sum % 9973;
                rows.extend(
                    (0..self.width as u64)
                        .map(|j| ((sum * 31 + j * 17 + 1) % 251) as f32 / 251.0 - 0.5),
                );
                positions.push([0, line as u32, column as u32]);
            }
        }
        Ok(EncodedImage {
            width: self.width,
            rows,
            positions,
            advance: columns.max(lines) as u32,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Cursor;
    use std::path::Path;
    use std::sync::atomic::AtomicUsize;

    use super::*;

    /// A PNG of one colour.
    pub(crate) fn png(width: u32, height: u32, shade: u8) -> Vec<u8> {
        let image = image::RgbImage::from_pixel(width, height, image::Rgb([shade, 10, 20]));
        let mut out = Cursor::new(Vec::new());
        image.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    /// What `mtmd` gives for a grid of `columns` by `lines`: `(t, x, y)`.
    fn grid(columns: u32, lines: u32) -> ImageRows {
        let positions: Vec<_> = (0..lines)
            .flat_map(|y| (0..columns).map(move |x| [0, x, y]))
            .collect();
        ImageRows {
            rows: vec![0.0; positions.len() * 2],
            width: 2,
            n_pos: columns.max(lines),
            positions,
        }
    }

    #[test]
    fn mtmd_positions_become_t_h_w() {
        let image = encoded(grid(20, 14));
        assert_eq!(image.positions[21], [0, 1, 1]);
        assert_eq!(image.positions[19], [0, 0, 19]);
        assert_eq!(image.advance, 20);
        image.check(2, MAX_IMAGE_ROWS).unwrap();
    }

    #[test]
    fn the_models_that_see_are_those_with_an_mmproj() {
        for &model in <ModelId as clap::ValueEnum>::value_variants() {
            assert_eq!(model.sees_images(), model.mmproj().is_some(), "{model}");
        }
    }

    /// A folder with a file of the right size for every vision library.
    fn fake_libraries(dir: &Path) {
        for dll in VISION.iter().flat_map(|archive| archive.dlls) {
            std::fs::File::create(dir.join(dll.name()))
                .and_then(|file| file.set_len(dll.size))
                .unwrap();
        }
    }

    /// The `mmproj` of `model` in `dir`, marked as verified: not its real bytes.
    fn fake_mmproj(dir: &Path, model: ModelId) {
        let file = model.mmproj().unwrap();
        let path = dir.join(file.name);
        std::fs::File::create(&path)
            .and_then(|out| out.set_len(file.size))
            .unwrap();
        crate::local_gguf::mark_verified(&path, &file);
    }

    fn places(dir: &Path) -> Places {
        Places {
            libs: dir.to_owned(),
            models: vec![dir.to_owned()],
        }
    }

    #[test]
    fn without_leave_to_download_everything_must_be_here() {
        let dir = tempfile::tempdir().unwrap();
        let model = ModelId::Qwen35_0_8b;
        let at = places(dir.path());
        let supported = VISION.is_some();
        assert_eq!(available_at(model, Downloads::Yes, &at), supported);
        assert!(!available_at(ModelId::Qwen3_4b, Downloads::Yes, &at));
        assert!(!available_at(model, Downloads::No, &at));
        assert!(!available_at(model, Downloads::Ask, &at));
        fake_libraries(dir.path());
        assert!(!available_at(model, Downloads::No, &at), "no mmproj yet");
        fake_mmproj(dir.path(), model);
        assert_eq!(available_at(model, Downloads::No, &at), supported);
    }

    /// The libraries are there and the `mmproj` is not one: an error, and the node
    /// stops saying it reads pictures for that model.
    #[test]
    fn an_encoder_that_does_not_load_is_an_error_and_not_available_again() {
        let dir = tempfile::tempdir().unwrap();
        // Its own model: what does not load is remembered for the whole process.
        let model = ModelId::Qwen35_2b;
        fake_libraries(dir.path());
        fake_mmproj(dir.path(), model);
        let header = dir.path().join("header.gguf");
        std::fs::write(&header, b"not a header").unwrap();
        let encoder = local_encoder(model, dir.path(), move || Ok(header.clone()));
        let err = encoder.encode(&small()).unwrap_err();
        told_nothing_local(&err, dir.path());
        assert_eq!(encoder.bytes(), 0);
        let at = places(dir.path());
        assert!(!available_at(model, Downloads::Yes, &at));
        // It was a while: what failed may work now.
        let later = Instant::now() + RETRY;
        assert!(available_when(model, Downloads::No, &at, later) == VISION.is_some());
    }

    /// An encoder of `model` that downloads nothing, its files in `dir`.
    fn local_encoder(
        model: ModelId,
        dir: &Path,
        header: impl Fn() -> Result<PathBuf> + Send + Sync + 'static,
    ) -> MtmdEncoder {
        let fetch: Fetch = Arc::new(|| panic!("no leave to download"));
        MtmdEncoder::new(model, Downloads::No, places(dir), Box::new(header), fetch)
    }

    fn small() -> Pixels {
        Pixels {
            width: 32,
            height: 32,
            rgb: vec![0; 32 * 32 * 3],
        }
    }

    /// Whoever asked hears that this node cannot read pictures, and no path of it.
    fn told_nothing_local(err: &anyhow::Error, dir: &Path) {
        assert!(err.downcast_ref::<CannotSee>().is_some(), "{err:#}");
        let said = format!("{err:#}");
        let folder = dir.file_name().unwrap().to_str().unwrap();
        assert!(!said.contains(folder), "{said}");
    }

    #[test]
    fn a_failure_before_loading_is_remembered_too() {
        let dir = tempfile::tempdir().unwrap();
        let model = ModelId::Qwen35_9b;
        fake_libraries(dir.path());
        fake_mmproj(dir.path(), model);
        let gone = dir.path().join("gone");
        let encoder = local_encoder(model, dir.path(), move || {
            anyhow::bail!("cannot read {}", gone.display())
        });
        let err = encoder.encode(&small()).unwrap_err();
        told_nothing_local(&err, dir.path());
        assert!(!available_at(model, Downloads::No, &places(dir.path())));
    }

    #[test]
    fn a_download_is_waited_for_apart_and_reserves_its_memory_from_the_start() {
        if VISION.is_none() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let model = ModelId::Qwen35_4b;
        let (finish, finished) = std::sync::mpsc::channel::<()>();
        let finished = Mutex::new(finished);
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let fetch: Fetch = Arc::new(move || {
            count.fetch_add(1, Ordering::Relaxed);
            let _ = locked(&finished).recv_timeout(Duration::from_secs(30));
            anyhow::bail!("no network")
        });
        let header: Header = Box::new(|| anyhow::bail!("not reached"));
        let encoder = Arc::new(MtmdEncoder::new(
            model,
            Downloads::Yes,
            places(dir.path()),
            header,
            fetch,
        ));
        let asked = encoder.clone();
        let (answer, answered) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = answer.send(asked.encode(&small()).map(drop));
        });
        let err = (answered.recv_timeout(Duration::from_secs(5)))
            .expect("the question does not wait for the download")
            .unwrap_err();
        assert!(err.downcast_ref::<Preparing>().is_some(), "{err:#}");
        let reserved = encoder_memory(model.mmproj().unwrap().size);
        assert_eq!(encoder.bytes(), reserved);
        let again = encoder.encode(&small()).unwrap_err();
        assert!(again.downcast_ref::<Preparing>().is_some(), "{again:#}");
        finish.send(()).unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        while encoder.bytes() > 0 {
            assert!(Instant::now() < until, "the reservation stays");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!available_at(model, Downloads::Yes, &places(dir.path())));
    }

    #[test]
    fn freeing_an_encoder_does_not_wait() {
        struct Slow(std::sync::mpsc::Receiver<()>);
        impl Drop for Slow {
            fn drop(&mut self) {
                let _ = self.0.recv_timeout(Duration::from_secs(10));
            }
        }
        let (release, held) = std::sync::mpsc::channel();
        let started = Instant::now();
        drop_aside(Some(Slow(held)));
        assert!(started.elapsed() < Duration::from_secs(5));
        let _ = release.send(());
    }

    /// The whole way of a question's picture: nothing downloaded, the text model's
    /// header alone, then the encoder, the check and the kept rows.
    #[test]
    #[ignore = "needs IAMULE_GGML_DIR with the vision libraries, IAMULE_TEST_MODEL (Qwen3.5-0.8B, its header is enough) and IAMULE_TEST_MMPROJ"]
    fn reads_a_real_picture_with_the_header_alone() {
        let env = |name: &str| PathBuf::from(std::env::var_os(name).expect(name));
        let model = ModelId::Qwen35_0_8b;
        let file = model.mmproj().unwrap();
        // Linked aside: its mark is written beside it.
        let dir = tempfile::tempdir().unwrap();
        let mmproj = dir.path().join(file.name);
        std::fs::hard_link(env("IAMULE_TEST_MMPROJ"), &mmproj).unwrap();
        assert!(crate::local_gguf::is_exact(&mmproj, &file));
        let at = Places {
            libs: env("IAMULE_GGML_DIR"),
            models: vec![dir.path().to_owned()],
        };
        let header = env("IAMULE_TEST_MODEL");
        let fetch: Fetch = Arc::new(|| panic!("no leave to download"));
        let encoder = MtmdEncoder::new(
            model,
            Downloads::No,
            at,
            Box::new(move || Ok(header.clone())),
            fetch,
        );
        let reader = ImageReader::new(Box::new(encoder), 1024);
        assert_eq!(reader.bytes(), 0, "nothing loaded before the first picture");
        let started = std::time::Instant::now();
        let (_, image) = reader.read(&png(640, 448, 128)).unwrap();
        eprintln!("first picture: {:.2}s", started.elapsed().as_secs_f32());
        assert_eq!((image.positions.len(), image.advance), (280, 20));
        assert_eq!(image.positions[21], [0, 1, 1]);
        assert_eq!(image.positions[19], [0, 0, 19]);
        assert_eq!(reader.bytes(), encoder_memory(file.size) + image.bytes());
        // The most rows a picture gives: where the memory peaks.
        let (_, large) = reader.read(&png(2048, 2048, 7)).unwrap();
        eprintln!("largest picture: {} rows", large.positions.len());
    }

    /// A fake encoder that says it takes these bytes.
    pub(crate) struct Weighing(pub FakeEncoder, pub u64);

    impl ImageEncoder for Weighing {
        fn encode(&self, image: &Pixels) -> Result<EncodedImage> {
            self.0.encode(image)
        }

        fn bytes(&self) -> u64 {
            self.1
        }
    }

    fn reader(width: usize) -> (ImageReader, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let encoder = FakeEncoder {
            width: 8,
            calls: calls.clone(),
        };
        (ImageReader::new(Box::new(encoder), width), calls)
    }

    #[test]
    fn the_memory_of_a_reader_is_its_encoder_and_the_rows_it_keeps() {
        let calls = Default::default();
        let weighing = Weighing(FakeEncoder { width: 8, calls }, 1000);
        let reader = ImageReader::new(Box::new(weighing), 8);
        assert_eq!(reader.bytes(), 1000);
        let (_, image) = reader.read(&png(64, 64, 1)).unwrap();
        assert_eq!(reader.bytes(), 1000 + image.bytes());
    }

    #[test]
    fn a_picture_seen_again_is_not_encoded_again() {
        let (reader, calls) = reader(8);
        let picture = png(64, 96, 1);
        let first = reader.read(&picture).unwrap();
        let again = reader.read(&picture).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(first.0, again.0);
        assert!(Arc::ptr_eq(&first.1, &again.1));
        assert_eq!((first.1.positions.len(), first.1.advance), (6, 3));
    }

    #[test]
    fn two_pictures_of_one_size_give_other_rows() {
        let (reader, _) = reader(8);
        let a = reader.read(&png(64, 64, 1)).unwrap();
        let b = reader.read(&png(64, 64, 2)).unwrap();
        assert_ne!(a.0, b.0);
        assert_ne!(a.1.rows, b.1.rows);
    }

    #[test]
    fn the_oldest_rows_go_when_the_kept_ones_are_too_many() {
        let (mut reader, calls) = reader(8);
        let pictures: Vec<_> = (1..=3).map(|shade| png(64, 64, shade)).collect();
        // Room for two pictures of 4 rows of 8 values and their positions.
        reader.kept_bytes = 2 * (4 * 8 * 4 + 4 * 12);
        let read = |i: usize| reader.read(&pictures[i]).map(drop).unwrap();
        read(0);
        read(1);
        // The first is used again: the second is now the oldest.
        read(0);
        read(2);
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        read(0);
        read(2);
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        read(1);
        assert_eq!(calls.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn an_encoder_that_gives_a_wrong_width_is_an_error() {
        let (reader, _) = reader(16);
        let err = reader.read(&png(64, 64, 1)).unwrap_err();
        // Our fault, not the picture's.
        assert!(err.downcast_ref::<BadImage>().is_none(), "{err:#}");
    }

    #[test]
    fn a_broken_picture_is_a_bad_image() {
        let (reader, calls) = reader(8);
        let err = reader.read(b"not a picture").unwrap_err();
        assert!(err.downcast_ref::<BadImage>().is_some(), "{err:#}");
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn every_picture_of_a_request_is_kept_however_wide_its_rows() {
        let width = 8192;
        let calls = Default::default();
        let reader = ImageReader::new(Box::new(FakeEncoder { width, calls }), width);
        let largest = MAX_IMAGE_ROWS * (width * 4 + 12);
        assert!(reader.kept_bytes >= (images::MAX_IMAGES * largest) as u64);
    }
}
