//! The desktop app's side of llama.cpp's CUDA libraries (`iamule cuda-libs`): whether
//! this PC could use them and does not have them yet, fetching them without a console
//! to answer, and removing them. A node started by the app has no console, so it cannot
//! ask (`models::confirm` says no): the app asks the person and runs this instead.
//!
//! The answer and the progress are JSON lines on stdout, for the app to read.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use clap::{Args, ValueEnum};
use iamule_model::cuda::{self, Gpu};
use serde::{Deserialize, Serialize};

use crate::backends::{CUDA_PACKAGE, cuda_dir};
use crate::cuda_libs::{self, Archive};
use crate::models;

#[derive(Args)]
pub struct CudaLibsArgs {
    /// What to do: `check` says if they are offered, `get` downloads them, `remove` deletes them.
    #[arg(value_enum, default_value = "check")]
    action: Action,
}

#[derive(Clone, Copy, ValueEnum)]
enum Action {
    Check,
    Get,
    Remove,
}

/// What `check` prints (and the app reads).
#[derive(Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Offer {
    /// The NVIDIA GPU that would use them; empty when this PC cannot (no GPU, `cpu` forced,
    /// the user's own llama build, or nothing pinned for this system).
    pub gpu: String,
    /// What is still to download (0 once they are here).
    pub bytes: u64,
    /// They are all here.
    pub installed: bool,
}

/// Whether llama.cpp's CUDA libraries are useful on this PC and how many are missing.
pub fn offer() -> Offer {
    let usable = !CUDA_PACKAGE.is_empty()
        && std::env::var_os("IAMULE_LLAMA_DLL").is_none()
        && std::env::var("IAMULE_DEVICE").as_deref() != Ok("cpu");
    match cuda::detect() {
        Gpu::Ready(gpu) if usable => offer_for(gpu, &cuda_dir(), CUDA_PACKAGE),
        _ => Offer::default(),
    }
}

fn offer_for(gpu: String, dir: &Path, package: &[Archive]) -> Offer {
    let bytes = cuda_libs::missing(dir, package)
        .iter()
        .map(|lib| lib.archive.size)
        .sum();
    Offer {
        gpu,
        bytes,
        installed: bytes == 0,
    }
}

/// Downloads what is missing of `package`, printing `{"done":N,"total":M}` as it goes.
fn get(dir: &Path, package: &[Archive], out: &mut impl Write) -> Result<()> {
    let todo = cuda_libs::missing(dir, package);
    let total: u64 = todo.iter().map(|lib| lib.archive.size).sum();
    let mut finished = 0u64;
    let mut last = Instant::now() - Duration::from_secs(1);
    let mut say = |done: u64| {
        let _ = writeln!(out, "{{\"done\":{done},\"total\":{total}}}");
        let _ = out.flush();
    };
    cuda_libs::fetch(dir, &todo, |file| {
        models::download_steps(file, dir, &mut |step| {
            if let models::Step::Bytes(done) = step
                && last.elapsed() >= Duration::from_millis(400)
            {
                last = Instant::now();
                say(finished + done);
            }
        })?;
        finished += file.size;
        say(finished);
        Ok(())
    })
}

/// Deletes the libraries of `package` that are in `dir`, and nothing else in it. One that
/// cannot be deleted (a process still has it loaded) does not stop the others; the error
/// names each one that stayed.
fn remove(dir: &Path, package: &[Archive]) -> Result<()> {
    let mut stayed = Vec::new();
    for dll in package.iter().flat_map(|lib| lib.dlls) {
        let file = dir.join(dll.name());
        if file.exists()
            && let Err(e) = fs::remove_file(&file)
        {
            stayed.push(format!("{} ({e})", file.display()));
        }
    }
    ensure!(stayed.is_empty(), "could not remove {}", stayed.join(", "));
    Ok(())
}

pub fn run(args: CudaLibsArgs) -> Result<()> {
    let mut out = std::io::stdout();
    match args.action {
        Action::Check => writeln!(out, "{}", serde_json::to_string(&offer())?)?,
        Action::Get => {
            ensure!(!offer().gpu.is_empty(), "this PC has no use for them");
            get(&cuda_dir(), CUDA_PACKAGE, &mut out)?;
        }
        Action::Remove => remove(&cuda_dir(), CUDA_PACKAGE)?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_libs::Dll;
    use crate::models::ModelFile;
    use crate::testserver::Server;
    use sha2::{Digest, Sha256};
    use std::io::Cursor;
    use zip::write::SimpleFileOptions;

    const ENTRY: &str = "lib/fake_cuda.dll";

    fn dll() -> Vec<u8> {
        (0..300_000u32).map(|i| (i % 251) as u8).collect()
    }

    fn sha(bytes: &[u8]) -> String {
        models::hex_of(Sha256::new_with_prefix(bytes))
    }

    fn zip() -> Vec<u8> {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        zip.start_file(ENTRY, SimpleFileOptions::default()).unwrap();
        zip.write_all(&dll()).unwrap();
        zip.finish().unwrap().into_inner()
    }

    /// Runs `check` with a fake package served from loopback.
    fn with_package(check: impl FnOnce(&[Archive])) {
        let zip = zip();
        let server = Server::start(zip.clone());
        let (zip_sha, dll_sha) = (sha(&zip), sha(&dll()));
        let dlls = [Dll {
            entry: ENTRY,
            size: dll().len() as u64,
            sha256: &dll_sha,
        }];
        let package = [Archive {
            archive: ModelFile {
                name: "fake.zip",
                url: &server.url,
                size: zip.len() as u64,
                sha256: &zip_sha,
            },
            dlls: &dlls,
        }];
        check(&package);
    }

    #[test]
    fn it_offers_what_is_missing_and_nothing_once_it_is_here() {
        let dir = tempfile::tempdir().unwrap();
        with_package(|package| {
            let offer = offer_for("GPU".into(), dir.path(), package);
            assert_eq!(offer.bytes, package[0].archive.size);
            assert!(!offer.installed);
            fs::write(dir.path().join("fake_cuda.dll"), dll()).unwrap();
            let offer = offer_for("GPU".into(), dir.path(), package);
            assert_eq!((offer.bytes, offer.installed), (0, true));
        });
    }

    #[test]
    fn getting_reports_progress_up_to_the_total_and_leaves_the_library() {
        let dir = tempfile::tempdir().unwrap();
        with_package(|package| {
            let mut out = Vec::new();
            get(dir.path(), package, &mut out).unwrap();
            let lines: Vec<serde_json::Value> = String::from_utf8(out)
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
            let last = lines.last().unwrap();
            assert_eq!(last["done"], last["total"]);
            assert_eq!(last["total"], package[0].archive.size);
            assert_eq!(fs::read(dir.path().join("fake_cuda.dll")).unwrap(), dll());
            assert!(!dir.path().join("fake.zip").exists());
        });
    }

    #[test]
    fn removing_deletes_only_the_libraries_of_the_package() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("fake_cuda.dll"), dll()).unwrap();
        fs::write(dir.path().join("mine.dll"), b"x").unwrap();
        with_package(|package| remove(dir.path(), package).unwrap());
        assert!(!dir.path().join("fake_cuda.dll").exists());
        assert!(dir.path().join("mine.dll").exists());
    }

    #[test]
    fn a_library_that_cannot_be_deleted_is_named_and_the_others_still_go() {
        let dir = tempfile::tempdir().unwrap();
        // A folder where the library should be: deleting it as a file fails.
        fs::create_dir(dir.path().join("fake_cuda.dll")).unwrap();
        with_package(|package| {
            let err = remove(dir.path(), package).unwrap_err();
            assert!(format!("{err:#}").contains("fake_cuda.dll"), "{err:#}");
        });
    }
}
