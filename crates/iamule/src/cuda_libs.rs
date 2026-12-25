//! NVIDIA's CUDA libraries, fetched on first use.
//!
//! A build with the `cuda` feature computes on an NVIDIA GPU when the driver has one and
//! three CUDA libraries load (`iamule_model::cuda`). The driver comes with the GPU; the
//! libraries do not, so a PC that lacks them gets them from NVIDIA's redistributable
//! archives, after asking. Archives and libraries are pinned by size and SHA-256 like
//! every model file, and only the libraries are kept, in [`libs_dir`].

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use iamule_model::cuda::{self, Gpu};
use sha2::{Digest, Sha256};
use tracing::warn;

use crate::models::{self, ModelFile, human};
use crate::transfers::{Purpose, Why};

/// One library inside a redistributable archive.
#[derive(Debug, Clone, Copy)]
pub struct Dll<'a> {
    /// Its path inside the archive; the file name is the library's.
    pub entry: &'a str,
    pub size: u64,
    pub sha256: &'a str,
}

impl Dll<'_> {
    pub(crate) fn name(&self) -> &str {
        self.entry.rsplit('/').next().unwrap_or(self.entry)
    }
}

/// An archive (a zip) and the libraries IAMule takes from it.
#[derive(Debug, Clone, Copy)]
pub struct Archive<'a> {
    pub archive: ModelFile<'a>,
    pub dlls: &'a [Dll<'a>],
}

/// The libraries the build loads (`cuda::LIBS`: `cublas64_12`, `cublasLt64_12` and
/// `curand64_10` on Windows), from CUDA 12.8.1's redistributables for Windows x64
/// (`developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json`): the same
/// files as that CUDA Toolkit's. CUDA 12.8 and not 13: what it builds runs with any
/// driver from 570 on, CUDA 13's needs 580.
#[cfg(windows)]
pub const LIBS: &[Archive<'static>] = &[
    Archive {
        archive: ModelFile {
            name: "libcublas-windows-x86_64-12.8.4.1-archive.zip",
            url: "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-12.8.4.1-archive.zip",
            size: 563_660_944,
            sha256: "57a470112cec7e112c95253dde8b3c7184d795dbd92b0bde77a4cb7f8c94c8aa",
        },
        dlls: &[
            Dll {
                entry: "libcublas-windows-x86_64-12.8.4.1-archive/bin/cublas64_12.dll",
                size: 113_716_224,
                sha256: "9513540e4ec4c51ee9e7304138c2cc255c29a8c181f9e80c38efa25738becd99",
            },
            Dll {
                entry: "libcublas-windows-x86_64-12.8.4.1-archive/bin/cublasLt64_12.dll",
                size: 674_667_520,
                sha256: "b199d1ff892a81b7fd3d57ba1781549609b41500b36008fef326038393ad46c7",
            },
        ],
    },
    Archive {
        archive: ModelFile {
            name: "libcurand-windows-x86_64-10.3.9.90-archive.zip",
            url: "https://developer.download.nvidia.com/compute/cuda/redist/libcurand/windows-x86_64/libcurand-windows-x86_64-10.3.9.90-archive.zip",
            size: 61_958_747,
            sha256: "46eba36c20748b21a5927b569b943337dd18485132119dfb39a5bcda4edb12e2",
        },
        dlls: &[Dll {
            entry: "libcurand-windows-x86_64-10.3.9.90-archive/bin/curand64_10.dll",
            size: 71_955_968,
            sha256: "3465fd1b46e551339b8f44c455756a0f2cba8bd846562eb659040d48edb7aaac",
        }],
    },
];

/// Nothing is pinned outside Windows yet (Linux: the NVIDIA wheels or redistributables
/// still have to be chosen and pinned by size and SHA-256, see `docs/plataformas.md`),
/// so there only the warning of [`prepare`] is given.
#[cfg(not(windows))]
pub const LIBS: &[Archive<'static>] = &[];

/// `cuda` next to the executable: where the libraries are kept.
pub fn libs_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("cuda")))
        .unwrap_or_else(|| PathBuf::from("cuda"))
}

/// Lets the process load libraries from [`libs_dir`], before cudarc loads any: on
/// Windows, `SetDllDirectoryW`, which `LoadLibrary` honours for the library it is asked
/// for and for the libraries that one needs (`cublas64_12` needs `cublasLt64_12`).
pub fn use_libs_dir() {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetDllDirectoryW(path: *const u16) -> i32;
        }
        let path: Vec<u16> = libs_dir()
            .as_os_str()
            .encode_wide()
            .chain(Some(0))
            .collect();
        // SAFETY: `path` is a NUL-terminated wide string that outlives the call.
        if unsafe { SetDllDirectoryW(path.as_ptr()) } == 0 {
            warn!(
                "could not add {} to the DLL search path",
                libs_dir().display()
            );
        }
    }
    #[cfg(target_os = "linux")]
    preload_linux(&libs_dir());
}

/// The libraries `libs_dir` carries on Linux, in load order (`libcublas` needs `libcublasLt`).
#[cfg(target_os = "linux")]
const LINUX_LIBS: [&str; 3] = ["libcublasLt.so.12", "libcublas.so.12", "libcurand.so.10"];

/// Linux has no DLL search path to add: the libraries of `dir` are opened by absolute path
/// and kept, so that the later `dlopen("libcublas.so.12")` of cudarc finds them already
/// loaded under that name. A missing folder or library is skipped (the system's are then
/// used, if there are any).
#[cfg(target_os = "linux")]
fn preload_linux(dir: &Path) -> usize {
    use std::sync::Mutex;

    static KEPT: Mutex<Vec<libloading::Library>> = Mutex::new(Vec::new());
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let before = kept.len();
    for name in LINUX_LIBS {
        let path = dir.join(name);
        if path.is_file()
            // SAFETY: loading runs the library's initialisation; NVIDIA's are sound.
            && let Ok(lib) = unsafe { libloading::Library::new(&path) }
        {
            kept.push(lib);
        }
    }
    kept.len() - before
}

/// What to tell someone about to compute, maybe without [`prepare`] having run
/// (a light client that answers itself): its NVIDIA GPU stays idle if the CUDA
/// libraries are not here. `None` if there is nothing to say.
pub fn unprepared_notice() -> Option<String> {
    if std::env::var("IAMULE_DEVICE").as_deref() == Ok("cpu") {
        return None;
    }
    match cuda::detect() {
        Gpu::Missing { gpu, .. } => Some(format!(
            "{gpu}: its CUDA libraries are not here, so this machine computes on the CPU \
             (`--local` offers to download them)"
        )),
        _ => None,
    }
}

/// Before a command that computes: if there is an NVIDIA GPU but not its CUDA libraries,
/// gets them (asking first, unless `assume_yes`). Otherwise, or if the owner says no or
/// the download fails, the command computes on the CPU, said once here. Nothing happens
/// with `IAMULE_DEVICE=cpu`, or without an NVIDIA GPU; nothing is offered for a GPU
/// older than the kernels need.
pub fn prepare(assume_yes: bool) {
    if std::env::var("IAMULE_DEVICE").as_deref() == Ok("cpu") {
        return;
    }
    let gpu = match cuda::detect() {
        Gpu::Missing { gpu, .. } => gpu,
        Gpu::Old { gpu, capability } => {
            warn!("{}; computing on the CPU", cuda::too_old(&gpu, capability));
            return;
        }
        Gpu::None | Gpu::Ready(_) => return,
    };
    // Only Windows has pinned libraries so far (see `LIBS`).
    if !cfg!(windows) {
        warn!(
            "{gpu}: the CUDA libraries are missing (install CUDA 12.8 or later); computing on the CPU"
        );
        return;
    }
    let dir = libs_dir();
    let failed = match ensure_libs(&dir, LIBS, &gpu, "NVIDIA's CUDA libraries", assume_yes) {
        Ok(true) if matches!(cuda::detect(), Gpu::Ready(_)) => return,
        Ok(true) => format!("the CUDA libraries in {} do not load", dir.display()),
        Ok(false) => "without the CUDA libraries".into(),
        Err(e) => format!("getting the CUDA libraries failed ({e:#})"),
    };
    warn!("{failed}; computing on the CPU");
}

/// Whether `dll` is absent from `dir` or does not have its pinned size.
pub(crate) fn dll_missing(dir: &Path, dll: &Dll) -> bool {
    fs::metadata(dir.join(dll.name())).map_or(true, |m| m.len() != dll.size)
}

/// The libraries of `libs` not yet in `dir` (absent, or not the expected size), by the
/// archive they come in.
pub(crate) fn missing<'a>(dir: &Path, libs: &[Archive<'a>]) -> Vec<Archive<'a>> {
    libs.iter()
        .filter(|lib| lib.dlls.iter().any(|dll| dll_missing(dir, dll)))
        .copied()
        .collect()
}

/// Makes sure the libraries of `libs` are in `dir`: asks once (unless `assume_yes`),
/// downloads the archives of those missing, extracts and verifies them, and deletes the
/// archives. Returns false if the owner declined.
pub fn ensure_libs(
    dir: &Path,
    libs: &[Archive],
    gpu: &str,
    owner: &str,
    assume_yes: bool,
) -> Result<bool> {
    let todo = missing(dir, libs);
    if todo.is_empty() {
        return Ok(true);
    }
    let total: u64 = todo.iter().map(|lib| lib.archive.size).sum();
    eprintln!(
        "IAMule can use your {gpu}; it needs {} of {owner}, into {}.",
        human(total),
        dir.display()
    );
    if !assume_yes && !models::confirm("Download now? [Y/n] ")? {
        return Ok(false);
    }
    let why = Why::new(Purpose::Libraries, gpu);
    fetch(dir, &todo, |file| {
        models::download_shown(file, dir, "", &why)
    })?;
    Ok(true)
}

/// Downloads (with `download`), extracts and verifies the archives of `todo` into `dir`,
/// deleting each archive. Asks nothing: whoever calls has the owner's word.
pub(crate) fn fetch(
    dir: &Path,
    todo: &[Archive],
    mut download: impl FnMut(&ModelFile) -> Result<()>,
) -> Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    for lib in todo {
        download(&lib.archive)?;
        let archive = dir.join(lib.archive.name);
        let extracted = extract(&archive, lib.dlls, dir);
        fs::remove_file(&archive)?;
        extracted.with_context(|| format!("extracting {}", lib.archive.name))?;
    }
    Ok(())
}

/// Extracts `dlls` from the zip at `archive` into `dir`, each kept only if its size
/// and SHA-256 match.
fn extract(archive: &Path, dlls: &[Dll], dir: &Path) -> Result<()> {
    let mut zip = zip::ZipArchive::new(File::open(archive)?)?;
    for dll in dlls {
        let mut entry = zip
            .by_name(dll.entry)
            .with_context(|| format!("{} is not in the archive", dll.entry))?;
        let part = dir.join(format!("{}.part", dll.name()));
        let copied = copy_hashed(&mut entry, &part);
        let ok = copied
            .as_ref()
            .is_ok_and(|(size, sha)| *size == dll.size && sha == dll.sha256);
        if !ok {
            let _ = fs::remove_file(&part);
            let (size, sha) = copied?;
            bail!(
                "{}: expected {} bytes and SHA-256 {}, got {size} and {sha}",
                dll.name(),
                dll.size,
                dll.sha256
            );
        }
        fs::rename(&part, dir.join(dll.name()))?;
    }
    Ok(())
}

/// Copies `from` into a new file at `to`: its size and SHA-256.
fn copy_hashed(from: &mut impl Read, to: &Path) -> Result<(u64, String)> {
    let mut out = File::create(to)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut size = 0u64;
    loop {
        let n = from.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])?;
        size += n as u64;
    }
    out.flush()?;
    Ok((size, models::hex_of(hasher)))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use zip::write::SimpleFileOptions;

    use super::*;
    use crate::testserver::Server;

    const ENTRY: &str = "lib-archive/bin/fake64_1.dll";

    fn dll_bytes() -> Vec<u8> {
        (0..200_000u32).map(|i| (i % 253) as u8).collect()
    }

    fn sha(bytes: &[u8]) -> String {
        models::hex_of(Sha256::new_with_prefix(bytes))
    }

    /// A zip with the fake library and a file IAMule does not take.
    fn archive() -> Vec<u8> {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let options =
            SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        zip.start_file(ENTRY, options).unwrap();
        zip.write_all(&dll_bytes()).unwrap();
        zip.start_file("lib-archive/LICENSE.txt", options).unwrap();
        zip.write_all(b"license").unwrap();
        zip.finish().unwrap().into_inner()
    }

    /// Runs `check` with the pins of [`archive`] served from loopback: the library's
    /// SHA-256 is `dll_sha`.
    fn with_lib(dll_sha: &str, check: impl FnOnce(&[Archive], &Server)) {
        let zip = archive();
        let server = Server::start(zip.clone());
        let zip_sha = sha(&zip);
        let dlls = [Dll {
            entry: ENTRY,
            size: dll_bytes().len() as u64,
            sha256: dll_sha,
        }];
        // A name of its own: the transfer registry is shared and replaces a row of the same name.
        let name: &'static str =
            Box::leak(format!("lib-archive-{}.zip", unique()).into_boxed_str());
        let libs = [Archive {
            archive: ModelFile {
                name,
                url: &server.url,
                size: zip.len() as u64,
                sha256: &zip_sha,
            },
            dlls: &dlls,
        }];
        check(&libs, &server);
    }

    fn unique() -> usize {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    fn files_in(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn downloads_extracts_and_verifies_the_libraries() {
        let dir = tempfile::tempdir().unwrap();
        with_lib(&sha(&dll_bytes()), |libs, _| {
            assert!(ensure_libs(dir.path(), libs, "a GPU", "fake libraries", true).unwrap());
        });
        // Only the library is left: not the archive, nor the other files in it.
        assert_eq!(files_in(dir.path()), ["fake64_1.dll"]);
        assert_eq!(
            fs::read(dir.path().join("fake64_1.dll")).unwrap(),
            dll_bytes()
        );
    }

    /// The row of the archive downloaded from `server`.
    fn row_of(server: &Server) -> crate::transfers::Row {
        let host = server
            .url
            .trim_start_matches("http://")
            .split('/')
            .next()
            .unwrap();
        crate::transfers::global()
            .rows()
            .into_iter()
            .find(|r| r.name.starts_with("lib-archive-") && r.host == host)
            .expect("a row for this server")
    }

    #[test]
    fn a_downloaded_file_ends_as_a_done_row_with_its_origin_and_purpose() {
        use crate::transfers::{Kind, Origin, Purpose, State};
        let dir = tempfile::tempdir().unwrap();
        with_lib(&sha(&dll_bytes()), |libs, server| {
            ensure_libs(dir.path(), libs, "a GPU", "fake libraries", true).unwrap();
            let row = row_of(server);
            assert_eq!((row.kind, row.purpose), (Kind::Library, Purpose::Libraries));
            assert_eq!(row.origin, Origin::Mirror);
            assert_eq!(row.detail, "a GPU");
            assert_eq!(row.state, State::Done);
            assert_eq!(row.done, row.total);
        });
    }

    #[test]
    fn a_server_error_leaves_a_stopped_row_with_the_status() {
        use crate::transfers::{State, StopReason};
        let dir = tempfile::tempdir().unwrap();
        with_lib(&sha(&dll_bytes()), |libs, server| {
            server.set_mode(crate::testserver::Mode::Gone);
            ensure_libs(dir.path(), libs, "a GPU", "fake libraries", true).unwrap_err();
            let row = row_of(server);
            assert_eq!(row.state, State::Stopped);
            assert_eq!(row.reason, Some(StopReason::Server));
            assert_eq!(row.http_status, Some(404));
        });
    }

    #[test]
    fn a_library_with_the_wrong_checksum_is_rejected_and_nothing_is_left() {
        let dir = tempfile::tempdir().unwrap();
        with_lib(&"0".repeat(64), |libs, _| {
            let err = ensure_libs(dir.path(), libs, "a GPU", "fake libraries", true).unwrap_err();
            assert!(format!("{err:#}").contains("expected"), "{err:#}");
        });
        assert!(files_in(dir.path()).is_empty());
    }

    #[test]
    fn present_libraries_are_not_downloaded() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("fake64_1.dll"), dll_bytes()).unwrap();
        with_lib(&sha(&dll_bytes()), |libs, server| {
            assert!(ensure_libs(dir.path(), libs, "a GPU", "fake libraries", false).unwrap());
            assert!(server.starts.try_recv().is_err(), "nothing was requested");
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_linux_preload_ignores_a_missing_folder() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(preload_linux(&dir.path().join("nope")), 0);
        // A file that is not a library is skipped, not an error.
        std::fs::write(dir.path().join(LINUX_LIBS[0]), b"not elf").unwrap();
        assert_eq!(preload_linux(dir.path()), 0);
    }
}
