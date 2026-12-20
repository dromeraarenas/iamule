//! The ggml backends that the core `iamule.exe` loads into its own process.
//!
//! The GPU engines are the unmodified DLLs of llama.cpp's official releases, pinned by size
//! and SHA-256 like every model file. Vulkan lives in [`libs_dir`], where the release
//! archive puts it. Without `IAMULE_DEVICE` it is tried on its own when this process does
//! not compute in CUDA, the folder is complete and the PC has a GPU: a child process
//! (`iamule vulkan-probe`) starts the driver first, and if it dies, hangs, or finds an
//! integrated or software GPU, the CPU computes, with a warning. Nothing is downloaded
//! without being asked. `IAMULE_DEVICE=vulkan` forces it (downloading the package if it is
//! missing, and failing if it cannot be had); `IAMULE_DEVICE=cpu` forces the CPU. The CUDA
//! package (`llama.dll` plus the ggml CUDA backend) lives in [`cuda_dir`] and is offered on
//! NVIDIA PCs by `bench` and by a node (to answer its whole turns with llama.dll), or
//! whenever `IAMULE_ENGINE` asks for `llama` or `ggml`.
//! `iamule_model::ggml` loads the backends.

use std::ffi::{OsStr, OsString};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use iamule_model::ggml::Kind;
use tracing::{info, warn};

use crate::cuda_libs::{Archive, ensure_libs, missing};
use crate::engine::Asked;
#[cfg(all(windows, target_arch = "x86_64"))]
use crate::{cuda_libs::Dll, models::ModelFile};

/// DLLs that both packages of release `b12835` carry, byte for byte.
#[cfg(all(windows, target_arch = "x86_64"))]
const LIBOMP: Dll = Dll {
    entry: "libomp.dll",
    size: 856_064,
    sha256: "1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40",
};
#[cfg(all(windows, target_arch = "x86_64"))]
const GGML_BASE: Dll = Dll {
    entry: "ggml-base.dll",
    size: 855_040,
    sha256: "96480ad0f9e0177b9ec422fc7056c1ab14242000bf9a62adc036b1d9058caff3",
};
#[cfg(all(windows, target_arch = "x86_64"))]
const GGML: Dll = Dll {
    entry: "ggml.dll",
    size: 78_848,
    sha256: "c6eb638047bcadb045ae4583b2f53031197156409e4cf77872cb0cb584a3cab4",
};
#[cfg(all(windows, target_arch = "x86_64"))]
const CPU_HASWELL: Dll = Dll {
    entry: "ggml-cpu-haswell.dll",
    size: 1_515_008,
    sha256: "1c856d1e110da50aeca3b911e0222c384871f100447448fdc1e8e7098e3a8e4c",
};
#[cfg(all(windows, target_arch = "x86_64"))]
const CPU_X64: Dll = Dll {
    entry: "ggml-cpu-x64.dll",
    size: 968_192,
    sha256: "15c57b368774c37906263088c1f68882ae4eba08afda9ae81f57622b61966e4a",
};

/// llama.cpp's Windows x64 Vulkan release `b12835` (the one `IAMULE_ENGINE=llama` is
/// measured with). Its DLLs are in the root of the zip. Not taken on purpose: `ggml-rpc.dll`
/// (opens the network), the other CPU variants (the CPU of ggml only backs up the scheduler)
/// and `llama.dll`.
#[cfg(all(windows, target_arch = "x86_64"))]
pub const PACKAGE: &[Archive<'static>] = &[Archive {
    archive: ModelFile {
        name: "llama-b12835-bin-win-vulkan-x64.zip",
        url: "https://github.com/ggml-org/llama.cpp/releases/download/b12835/llama-b12835-bin-win-vulkan-x64.zip",
        size: 39_357_347,
        sha256: "f6ed9c1f7ad2595047291fd71b895ce0a23103a0f24c4780ddfb2a31269139ec",
    },
    dlls: &[
        LIBOMP,
        GGML_BASE,
        GGML,
        Dll {
            entry: "ggml-vulkan.dll",
            size: 45_309_440,
            sha256: "d383f47c586562b01c1bb9a9e641b424a708a06a8b419b1492cafa9afdde6cef",
        },
        CPU_HASWELL,
        CPU_X64,
    ],
}];

/// No package is pinned for the other systems yet (Linux and ARM have their own archives
/// in the same release, see the design), so there `prepare` does nothing.
#[cfg(not(all(windows, target_arch = "x86_64")))]
pub const PACKAGE: &[Archive<'static>] = &[];

/// llama.cpp's Windows x64 CUDA 12.4 release `b12835`: `llama.dll` (the whole-model engine of
/// `bench`) with the CUDA backend of ggml, and the CUDA runtime that backend imports and
/// the NVIDIA libraries of `cuda_libs::LIBS` do not carry (`cudart64_12.dll`, from CUDA
/// 12.8.1's redistributables). `cublas64_12` and `cublasLt64_12` come from `cuda_libs`.
/// Not taken, as in [`PACKAGE`]: `ggml-rpc.dll` (opens the network), the other CPU variants.
#[cfg(all(windows, target_arch = "x86_64"))]
pub const CUDA_PACKAGE: &[Archive<'static>] = &[
    Archive {
        archive: ModelFile {
            name: "llama-b12835-bin-win-cuda-12.4-x64.zip",
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b12835/llama-b12835-bin-win-cuda-12.4-x64.zip",
            size: 370_266_071,
            sha256: "8876727d558ac10bf73c46a0da08d2051d358de9aa273560dde6df72d89ed65e",
        },
        dlls: &[
            LIBOMP,
            GGML_BASE,
            GGML,
            Dll {
                entry: "ggml-cuda.dll",
                size: 797_804_032,
                sha256: "4f05d32c4ab5df9fa6babc21be20acdfc626aba09d0976eda779cffb6a16e778",
            },
            CPU_HASWELL,
            CPU_X64,
            Dll {
                entry: "llama.dll",
                size: 4_263_424,
                sha256: "b3716bb3215b7e27d11a30b5819b2aa591c75a8770f9255d50bcd91140eef01b",
            },
        ],
    },
    Archive {
        archive: ModelFile {
            name: "cuda_cudart-windows-x86_64-12.8.90-archive.zip",
            url: "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.8.90-archive.zip",
            size: 3_037_735,
            sha256: "4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b",
        },
        dlls: &[Dll {
            entry: "cuda_cudart-windows-x86_64-12.8.90-archive/bin/cudart64_12.dll",
            size: 573_952,
            sha256: "c2c9a9c22a9bcba90e261825968836787b331038047a26770cffb7a583c28344",
        }],
    },
];

#[cfg(not(all(windows, target_arch = "x86_64")))]
pub const CUDA_PACKAGE: &[Archive<'static>] = &[];

/// The folder of `IAMULE_LLAMA_DLL`, or `llama-cuda` next to the executable.
pub fn cuda_dir() -> PathBuf {
    cuda_dir_from(std::env::var_os("IAMULE_LLAMA_DLL"), &exe_dir())
}

/// The folder of the running executable, where the DLL packages are kept.
fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        .unwrap_or_default()
}

fn cuda_dir_from(llama_dll: Option<OsString>, exe_dir: &Path) -> PathBuf {
    match llama_dll {
        Some(dll) => Path::new(&dll)
            .parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf),
        None => exe_dir.join("llama-cuda"),
    }
}

/// Gets llama.cpp's CUDA package when this process computes through CUDA and the engine may
/// use it (asking first, unless `assume_yes`), and loads its ggml trunk when
/// `IAMULE_ENGINE=ggml` asks for it. A declined or failed download only warns and candle
/// goes on; asking for the trunk explicitly and not getting it is an error.
pub fn prepare_cuda(assume_yes: bool, asked: Asked) -> Result<()> {
    if asked == Asked::Candle || CUDA_PACKAGE.is_empty() {
        return Ok(());
    }
    // A trunk already loaded (Vulkan) needs no package.
    if iamule_model::ggml::get().is_some() {
        return Ok(());
    }
    // Asking for the ggml trunk and not being able to have it is an error, not candle.
    let unavailable = |why: &str| {
        if asked == Asked::Ggml {
            Err(anyhow!("IAMULE_ENGINE is ggml: {why}"))
        } else {
            Ok(())
        }
    };
    if requested().as_deref() == Some("cpu") {
        return unavailable("IAMULE_DEVICE is cpu");
    }
    let iamule_model::cuda::Gpu::Ready(name) = iamule_model::cuda::detect() else {
        return unavailable("no CUDA GPU is ready");
    };
    let dir = cuda_dir();
    // The user's own llama build is never overwritten, so it needs no package.
    let own_build = std::env::var_os("IAMULE_LLAMA_DLL").is_some();
    let failed = if own_build {
        None
    } else {
        match ensure_libs(
            &dir,
            CUDA_PACKAGE,
            &name,
            "llama.cpp's CUDA libraries",
            assume_yes,
        ) {
            Ok(true) => None,
            Ok(false) => Some("without llama.cpp's CUDA libraries".to_string()),
            Err(e) => Some(format!("getting llama.cpp's CUDA libraries failed ({e:#})")),
        }
    };
    if asked == Asked::Ggml {
        let loaded = match failed {
            Some(failed) => Err(anyhow!(failed)),
            None => iamule_model::ggml::load(&dir, iamule_model::ggml::Kind::Cuda).map(|gpu| {
                info!(
                    "CUDA trunk: {} ({} MiB free)",
                    gpu.name(),
                    gpu.memory().0 >> 20
                );
            }),
        };
        return loaded.map_err(|e| {
            anyhow!(
                "IAMULE_ENGINE is ggml: {e:#} (it needs the CUDA backend, ggml-cuda, in the folder; \
                 with IAMULE_LLAMA_DLL that is the folder of your llama.dll)"
            )
        });
    }
    // With `llama` asked, `engine::choose` (bench) and `main` (a node) report the missing
    // library themselves.
    if let (Some(failed), false) = (failed, asked == Asked::Llama) {
        warn!("{failed}; computing with candle");
    }
    Ok(())
}

/// `IAMULE_GGML_DIR`, or `ggml` next to the executable: where the DLLs are kept.
pub fn libs_dir() -> PathBuf {
    libs_dir_from(std::env::var_os("IAMULE_GGML_DIR"), &exe_dir())
}

/// The folder of `IAMULE_GGML_DIR`, or `ggml` next to `exe_dir`.
pub(crate) fn libs_dir_from(ggml_dir: Option<OsString>, exe_dir: &Path) -> PathBuf {
    ggml_dir.map_or_else(|| exe_dir.join("ggml"), PathBuf::from)
}

/// Whether `IAMULE_DEVICE` asks for Vulkan.
fn asks_for_vulkan(device: Option<&str>) -> bool {
    device.is_some_and(|d| d.eq_ignore_ascii_case("vulkan"))
}

/// What `IAMULE_DEVICE` asks for, lowercase. None if it is not set.
pub(crate) fn requested() -> Option<String> {
    std::env::var("IAMULE_DEVICE")
        .ok()
        .map(|d| d.to_ascii_lowercase())
}

/// Whether the folder holds what the release archive puts there, so that nothing has to
/// be downloaded. Where the package is pinned (Windows x64) that is every DLL at its pinned
/// size; elsewhere, the Vulkan backend's library.
fn bundled(dir: &Path) -> bool {
    if PACKAGE.is_empty() {
        dir.join(Kind::Vulkan.library()).is_file()
    } else {
        missing(dir, PACKAGE).is_empty()
    }
}

/// How long the Vulkan probe may take before the CPU computes instead.
const PROBE_TIMEOUT: Duration = Duration::from_secs(60);

/// Whether to try Vulkan without being asked: only when the package is in the folder and
/// there is a GPU.
fn should_probe(bundled: bool, has_gpu: bool) -> bool {
    bundled && has_gpu
}

/// Whether the PC has a GPU for Vulkan to try. The CUDA build does not look (it has no
/// `variant` module, and a PC it is relayed to has an NVIDIA GPU that CUDA takes).
fn has_vulkan_gpu() -> bool {
    // The same condition as `mod variant` in `main.rs`, written once here.
    cfg_select! {
        all(any(windows, target_os = "linux"), target_arch = "x86_64", not(feature = "cuda")) => {
            crate::variant::has_vulkan_gpu()
        }
        _ => false,
    }
}

/// What the probe child found.
#[derive(Debug, PartialEq, Eq)]
struct Probe {
    integrated: bool,
    name: String,
}

/// Reads the line `vulkan-probe` prints: `vulkan<TAB>integrated<TAB>name`.
fn parse_probe(stdout: &str) -> Option<Probe> {
    let mut fields = stdout.lines().next()?.splitn(3, '\t');
    if fields.next()? != "vulkan" {
        return None;
    }
    let integrated = match fields.next()? {
        "true" => true,
        "false" => false,
        _ => return None,
    };
    Some(Probe {
        integrated,
        name: fields.next()?.to_string(),
    })
}

/// Whether the probe's GPU is one to compute on; else why not, for the warning.
fn accept(probe: Option<&Probe>) -> Result<(), String> {
    let Some(probe) = probe else {
        return Err("the Vulkan driver did not start (it failed, hung or is missing)".into());
    };
    let name = probe.name.to_ascii_lowercase();
    if ["llvmpipe", "lavapipe", "swiftshader", "software"]
        .iter()
        .any(|soft| name.contains(soft))
    {
        return Err(format!("{} is a software renderer", probe.name));
    }
    if probe.integrated {
        return Err(format!(
            "{} is an integrated GPU, not measured to beat the CPU (set IAMULE_DEVICE=vulkan to use it)",
            probe.name
        ));
    }
    Ok(())
}

/// Runs `exe vulkan-probe` and reads what it found. None if it cannot be run, fails, hangs
/// past `timeout` or prints something else.
fn probe(exe: &Path, timeout: Duration) -> Option<Probe> {
    probe_with(exe, ["vulkan-probe"], timeout)
}

/// [`probe`] with the arguments given: the child has no window and its output is read once it
/// exits; a child that outlives `timeout` is killed.
fn probe_with<I, S>(exe: &Path, args: I, timeout: Duration) -> Option<Probe>
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let mut command = Command::new(exe);
    command
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = command.spawn().ok()?;
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() < timeout => {
                std::thread::sleep(Duration::from_millis(50));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    let mut stdout = String::new();
    child.stdout.take()?.read_to_string(&mut stdout).ok()?;
    status.success().then(|| parse_probe(&stdout)).flatten()
}

/// What the hidden `vulkan-probe` command runs: loads the Vulkan backend of [`libs_dir`] and
/// prints what it found. Any failure is an error (a non-zero exit); a crash of the driver
/// ends this process, which is the point of running it apart.
pub fn print_probe() -> Result<()> {
    let gpu = iamule_model::ggml::load(&libs_dir(), Kind::Vulkan)?;
    println!("vulkan\t{}\t{}", gpu.is_integrated(), gpu.name());
    Ok(())
}

/// Loads the Vulkan backend of `dir` in this process and says which GPU it is.
fn load_vulkan(dir: &Path) -> Result<()> {
    let gpu = iamule_model::ggml::load(dir, Kind::Vulkan)?;
    let (free, total) = gpu.memory();
    let integrated = if gpu.is_integrated() {
        ", integrated"
    } else {
        ""
    };
    info!(
        "Vulkan: {} ({} MiB free of {} MiB{})",
        gpu.name(),
        free / (1 << 20),
        total / (1 << 20),
        integrated
    );
    Ok(())
}

/// Before a command that computes: gets Vulkan ready when this process is going to use it.
/// Returns whether it is. With `IAMULE_DEVICE=vulkan` the DLLs are fetched into [`libs_dir`]
/// if they are not there (asking first, unless `assume_yes`) and any failure is an error.
/// Without the variable it is tried only when the release's own copy is there and a probe
/// says it works (see the module documentation); anything else is the CPU, with a warning,
/// never an error.
pub fn prepare(assume_yes: bool) -> Result<bool> {
    let device = requested();
    let dir = libs_dir();
    if asks_for_vulkan(device.as_deref()) {
        return prepare_forced(&dir, assume_yes)
            .map(|()| true)
            .map_err(|e| anyhow!("IAMULE_DEVICE is vulkan: {e:#}"));
    }
    if device.is_some() {
        return Ok(false);
    }
    let (bundled, has_gpu) = (bundled(&dir), has_vulkan_gpu());
    if !should_probe(bundled, has_gpu) {
        if has_gpu && !bundled {
            warn!(
                "this PC has a GPU, but the Vulkan libraries are not in {}; computing on the CPU",
                dir.display()
            );
        }
        return Ok(false);
    }
    let found = std::env::current_exe()
        .ok()
        .and_then(|exe| probe(&exe, PROBE_TIMEOUT));
    if let Err(why) = accept(found.as_ref()) {
        warn!("{why}; computing on the CPU");
        return Ok(false);
    }
    match load_vulkan(&dir) {
        Ok(()) => Ok(true),
        Err(e) => {
            warn!("Vulkan failed to load ({e:#}); computing on the CPU");
            Ok(false)
        }
    }
}

fn prepare_forced(dir: &Path, assume_yes: bool) -> Result<()> {
    if PACKAGE.is_empty() && !bundled(dir) {
        bail!(
            "no ggml package is pinned for this platform and {} has none",
            dir.display()
        );
    }
    if !ensure_libs(
        dir,
        PACKAGE,
        "GPU",
        "llama.cpp's Vulkan libraries",
        assume_yes,
    )? {
        bail!("without llama.cpp's Vulkan libraries");
    }
    load_vulkan(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_explicit_request_asks_for_vulkan() {
        assert!(asks_for_vulkan(Some("vulkan")));
        assert!(asks_for_vulkan(Some("Vulkan")));
        assert!(asks_for_vulkan(Some("VULKAN")));
        // Unset is the CPU (or the CUDA relay), whatever GPU the PC has.
        assert!(!asks_for_vulkan(None));
        for other in ["", "cpu", "cuda", "gpu", "vulkan "] {
            assert!(!asks_for_vulkan(Some(other)), "{other:?}");
        }
    }

    #[test]
    fn the_cuda_package_is_pinned_and_never_takes_the_rpc_backend() {
        let mut names = Vec::new();
        for archive in CUDA_PACKAGE {
            assert_eq!(archive.archive.sha256.len(), 64);
            assert!(archive.archive.url.starts_with("https://"));
            for dll in archive.dlls {
                assert_eq!(dll.sha256.len(), 64, "{}", dll.entry);
                assert!(dll.size > 0, "{}", dll.entry);
                assert!(!names.contains(&dll.entry), "{} twice", dll.entry);
                names.push(dll.entry);
            }
        }
        if cfg!(all(windows, target_arch = "x86_64")) {
            assert_eq!(CUDA_PACKAGE[0].archive.size, 370_266_071);
            assert_eq!(
                CUDA_PACKAGE[0].archive.sha256,
                "8876727d558ac10bf73c46a0da08d2051d358de9aa273560dde6df72d89ed65e"
            );
            for needed in ["llama.dll", "ggml.dll", "ggml-base.dll", "ggml-cuda.dll"] {
                assert!(names.contains(&needed), "{needed}");
            }
            assert!(!names.iter().any(|n| n.ends_with("ggml-rpc.dll")));
        }
    }

    #[test]
    fn the_cuda_folder_follows_the_llama_dll_variable() {
        // Pure helper so the test does not touch the environment.
        let dll = Path::new("somewhere").join("x").join("llama.dll");
        assert_eq!(
            cuda_dir_from(Some(dll.into_os_string()), Path::new("app")),
            Path::new("somewhere").join("x")
        );
        assert_eq!(
            cuda_dir_from(None, Path::new("app")),
            Path::new("app").join("llama-cuda")
        );
    }

    #[test]
    fn the_package_is_pinned_without_duplicates() {
        let mut names = Vec::new();
        for archive in PACKAGE {
            assert_eq!(archive.archive.sha256.len(), 64);
            assert!(archive.archive.url.starts_with("https://"));
            for dll in archive.dlls {
                assert_eq!(dll.sha256.len(), 64, "{}", dll.entry);
                assert!(dll.size > 0 && !dll.entry.contains('/'), "{}", dll.entry);
                assert!(!names.contains(&dll.entry), "{} twice", dll.entry);
                names.push(dll.entry);
            }
        }
        if cfg!(all(windows, target_arch = "x86_64")) {
            assert_eq!(names.len(), 6);
            // `ggml-rpc.dll` opens the network: it is never taken.
            assert!(!names.contains(&"ggml-rpc.dll"));
        }
    }

    #[test]
    fn vulkan_is_tried_only_with_the_bundle_and_a_gpu() {
        assert!(should_probe(true, true));
        assert!(!should_probe(false, true)); // nothing bundled
        assert!(!should_probe(true, false)); // no GPU
    }

    #[test]
    fn auto_vulkan_never_downloads() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!bundled(dir.path()));
        std::fs::write(dir.path().join(Kind::Vulkan.library()), b"short").unwrap();
        // Where the package is pinned, a partial or wrong-sized folder is not a bundle;
        // elsewhere the backend library being there is all that can be checked.
        assert_eq!(
            bundled(dir.path()),
            !cfg!(all(windows, target_arch = "x86_64"))
        );
    }

    #[test]
    fn the_probe_line_is_read_back() {
        let p = parse_probe(
            "vulkan	false	AMD Radeon RX 7600
",
        )
        .unwrap();
        assert!(!p.integrated && p.name == "AMD Radeon RX 7600");
        assert!(
            parse_probe("vulkan	true	Intel(R) Iris(R) Xe")
                .unwrap()
                .integrated
        );
        for bad in ["", "vulkan", "cuda	false	x", "vulkan	maybe	x"] {
            assert!(parse_probe(bad).is_none(), "{bad:?}");
        }
    }

    #[test]
    fn integrated_and_software_gpus_stay_on_the_cpu() {
        let gpu = |integrated, name: &str| Probe {
            integrated,
            name: name.into(),
        };
        assert!(accept(Some(&gpu(false, "AMD Radeon RX 7600"))).is_ok());
        let why = accept(Some(&gpu(true, "Intel(R) UHD Graphics"))).unwrap_err();
        assert!(
            why.contains("integrated") && why.contains("IAMULE_DEVICE=vulkan"),
            "{why}"
        );
        assert!(accept(Some(&gpu(false, "llvmpipe (LLVM 19.1, 256 bits)"))).is_err());
        assert!(accept(None).unwrap_err().contains("did not start"));
    }

    #[test]
    fn a_probe_that_dies_or_hangs_means_the_cpu() {
        // A program that is not iamule: the test binary prints no probe line.
        let exe = std::env::current_exe().unwrap();
        assert!(probe(&exe, Duration::from_secs(20)).is_none());
        // A missing program, then one that outlives the deadline.
        assert!(probe(Path::new("no-such-program"), Duration::from_secs(1)).is_none());
        // A child that prints a valid probe line but exits with an error still counts as a miss.
        let failing = if cfg!(windows) {
            (
                Path::new("cmd"),
                vec!["/c", "echo vulkan\tfalse\tX& exit 3"],
            )
        } else {
            (
                Path::new("sh"),
                vec!["-c", "printf \"vulkan\tfalse\tX\\n\"; exit 3"],
            )
        };
        assert!(probe_with(failing.0, failing.1, Duration::from_secs(1)).is_none());
        let (sleeper, args) = if cfg!(windows) {
            ("ping", vec!["-n", "30", "127.0.0.1"])
        } else {
            ("sleep", vec!["30"])
        };
        let started = Instant::now();
        assert!(probe_with(Path::new(sleeper), args, Duration::from_secs(1)).is_none());
        assert!(started.elapsed() < Duration::from_secs(10));
    }
}
