//! Decides which build should compute (CPU or the CUDA 12 build) and relays to it.
//!
//! The decision and the pinned file are pure and portable. Detecting the GPUs and
//! running the variant depend on the system and live in a module per system.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::Result;
use tracing::{info, warn};

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use self::linux::{adapters, nvidia_driver, run};
#[cfg(windows)]
mod windows;
#[cfg(windows)]
use self::windows::{adapters, nvidia_driver, run};

use crate::models::{self, ModelFile};

/// Lowest `cuDriverGetVersion` value the CUDA 12 build runs on (CUDA 12.8, driver 570).
const MIN_DRIVER: i32 = 12080;

/// Who made a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vendor {
    Nvidia,
    Amd,
    Intel,
    Other(u32),
}

impl Vendor {
    /// The vendor for a PCI vendor id.
    pub fn from_id(id: u32) -> Vendor {
        match id {
            0x10DE => Vendor::Nvidia,
            0x1002 => Vendor::Amd,
            0x8086 => Vendor::Intel,
            other => Vendor::Other(other),
        }
    }
}

/// A GPU found on the PC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Adapter {
    pub vendor: Vendor,
    pub name: String,
    /// Dedicated video memory in bytes (small for an integrated GPU, which shares the RAM).
    pub dedicated_memory: u64,
}

/// What the CPU build should do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Choice {
    /// Compute on the CPU, silently.
    Cpu,
    /// Compute on the CPU and tell the user why.
    Warn(String),
    /// Relay to the CUDA 12 build.
    Cuda12,
}

/// Whether this platform has a Vulkan backend to offer (see `backends`).
pub const HAS_VULKAN: bool = cfg!(any(
    all(windows, target_arch = "x86_64"),
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
));

/// Whether the PC has a GPU that the Vulkan backend may try: an NVIDIA, AMD or Intel one.
pub fn has_vulkan_gpu() -> bool {
    #[cfg(any(windows, target_os = "linux"))]
    return adapters()
        .iter()
        .any(|a| matches!(a.vendor, Vendor::Nvidia | Vendor::Amd | Vendor::Intel));
    #[cfg(not(any(windows, target_os = "linux")))]
    false
}

/// Decides the build from the GPUs and the NVIDIA driver's CUDA version. Vulkan is never
/// chosen here: `backends::prepare` tries it on its own, behind a probe, when this says
/// `Cpu` for an AMD or Intel GPU.
pub fn decide(adapters: &[Adapter], nvidia_driver: Option<i32>) -> Choice {
    if let Some(nvidia) = adapters.iter().find(|a| a.vendor == Vendor::Nvidia) {
        return match nvidia_driver {
            Some(v) if v >= MIN_DRIVER => Choice::Cuda12,
            Some(v) => Choice::Warn(format!(
                "{} found, but its driver only supports CUDA {}.{}. Update it to version 570 or newer to use the GPU. Computing on the CPU.",
                nvidia.name,
                v / 1000,
                (v % 1000) / 10
            )),
            None => Choice::Warn(format!(
                "{} found, but its NVIDIA driver is missing. Install driver 570 or newer to use the GPU. Computing on the CPU.",
                nvidia.name
            )),
        };
    }
    // With several, the one with the most dedicated memory (the discrete one).
    let Some(gpu) = adapters
        .iter()
        .filter(|a| matches!(a.vendor, Vendor::Amd | Vendor::Intel))
        .max_by_key(|a| a.dedicated_memory)
    else {
        return Choice::Cpu;
    };
    if HAS_VULKAN {
        // `backends::prepare` takes it from here, and says why if it stays on the CPU.
        return Choice::Cpu;
    }
    Choice::Warn(format!(
        "{} found, but there is no GPU backend for it on this platform yet. Computing on the CPU.",
        gpu.name
    ))
}

/// File name of the CUDA 12 build, next to the CPU one.
pub const NAME: &str = if cfg!(windows) {
    "iamule-cuda12.exe"
} else {
    "iamule-cuda12"
};

/// The CUDA 12 build this release was published with, from the build variables.
/// None in a plain build. Its url is empty without `IAMULE_RELEASE_URL` (no download then).
pub fn pinned() -> Option<ModelFile<'static>> {
    static URL: OnceLock<String> = OnceLock::new();
    let size = option_env!("IAMULE_CUDA12_SIZE")?
        .parse()
        .ok()
        .or_else(|| {
            warn!("IAMULE_CUDA12_SIZE is not a number: the GPU build will not be used");
            None
        })?;
    let sha256 = option_env!("IAMULE_CUDA12_SHA256")?;
    let url = URL.get_or_init(|| {
        option_env!("IAMULE_RELEASE_URL")
            .map(|base| format!("{base}/{NAME}"))
            .unwrap_or_default()
    });
    Some(ModelFile {
        name: NAME,
        url,
        size,
        sha256,
    })
}

/// Whether the file has exactly this size and SHA-256.
pub fn verified(path: &Path, size: u64, sha256: &str) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.len() == size)
        && models::sha256_hex(path).is_ok_and(|h| h == sha256)
}

/// A downloaded file has no execute bit on Unix: gives it one (best effort; running it
/// fails later with its own message if this does).
fn make_executable(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755));
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// The CUDA 12 build in `dir`, downloaded first if it is missing or not the pinned one.
/// Declining, or failing to download, is a warning and `None`, never an error.
pub fn find(dir: &Path, file: &ModelFile, assume_yes: bool) -> Result<Option<PathBuf>> {
    let path = dir.join(NAME);
    if verified(&path, file.size, file.sha256) {
        return Ok(Some(path));
    }
    if file.url.is_empty() {
        warn!(
            "cannot get the GPU build ({NAME} is missing or not this version, and this build has no download address); computing on the CPU"
        );
        return Ok(None);
    }
    // A different file with our name would pass for downloaded: replace it.
    if path.exists() {
        let _ = std::fs::remove_file(&path);
    }
    match models::ensure(dir, &[*file], assume_yes) {
        Ok(true) if verified(&path, file.size, file.sha256) => {
            make_executable(&path);
            Ok(Some(path))
        }
        Ok(true) => {
            warn!(
                "cannot get the GPU build (the file next to it is not this version); computing on the CPU"
            );
            Ok(None)
        }
        Ok(false) => {
            warn!("cannot get the GPU build (declined); computing on the CPU");
            Ok(None)
        }
        Err(e) => {
            warn!("cannot get the GPU build ({e:#}); computing on the CPU");
            Ok(None)
        }
    }
}

/// On a PC whose NVIDIA GPU the CUDA 12 build can use, runs that build in this build's
/// place and exits with its code. Otherwise returns (warning if a GPU is left unused).
pub fn relay_if_any(assume_yes: bool) {
    // An explicit value other than `cuda` (`cpu`, `vulkan`) fixes the device: no relay, no warning.
    if std::env::var("IAMULE_DEVICE").is_ok_and(|d| !d.eq_ignore_ascii_case("cuda")) {
        return;
    }
    let Some(file) = pinned() else {
        return;
    };
    match decide(&adapters(), nvidia_driver()) {
        Choice::Cpu => {}
        Choice::Warn(message) => warn!("{message}"),
        Choice::Cuda12 => {
            let Some(dir) = std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(Path::to_path_buf))
            else {
                return;
            };
            let Ok(Some(path)) = find(&dir, &file, assume_yes) else {
                return;
            };
            let gpu = adapters()
                .into_iter()
                .find(|a| a.vendor == Vendor::Nvidia)
                .map_or_else(|| "GPU".to_string(), |a| a.name);
            info!("this PC's {gpu} computes with {NAME}");
            match run(&path, std::env::args_os().skip(1)) {
                Ok(code) => std::process::exit(code),
                Err(e) => warn!("cannot run the GPU build ({e:#}); computing on the CPU"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(vendor: Vendor, name: &str) -> Adapter {
        Adapter {
            vendor,
            name: name.to_string(),
            dedicated_memory: 0,
        }
    }

    #[test]
    fn an_nvidia_with_a_new_driver_takes_cuda12() {
        let g = [gpu(Vendor::Nvidia, "RTX 4050")];
        assert_eq!(decide(&g, Some(12080)), Choice::Cuda12);
        assert_eq!(decide(&g, Some(13000)), Choice::Cuda12);
    }

    #[test]
    fn an_nvidia_with_an_old_driver_warns() {
        let g = [gpu(Vendor::Nvidia, "RTX 4050")];
        let Choice::Warn(m) = decide(&g, Some(12060)) else {
            panic!("expected a warning");
        };
        assert!(
            m.contains("RTX 4050") && m.contains("570") && m.contains("12.6"),
            "{m}"
        );
        assert!(!m.contains("IAMULE_DEVICE"), "{m}");
    }

    #[test]
    fn an_nvidia_without_its_driver_warns() {
        let g = [gpu(Vendor::Nvidia, "RTX 4050")];
        let Choice::Warn(m) = decide(&g, None) else {
            panic!("expected a warning");
        };
        assert!(m.contains("570"), "{m}");
    }

    #[test]
    fn amd_and_intel_are_left_to_the_vulkan_backend_where_there_is_one() {
        for vendor in [Vendor::Amd, Vendor::Intel] {
            let g = [gpu(vendor, "Radeon 780M")];
            let choice = decide(&g, None);
            // Where there is a Vulkan backend it takes over silently; elsewhere, a warning.
            assert_eq!(choice == Choice::Cpu, HAS_VULKAN, "{choice:?}");
            if let Choice::Warn(m) = choice {
                assert!(
                    m.contains("Radeon 780M") && m.contains("Computing on the CPU"),
                    "{m}"
                );
            }
        }
    }

    #[test]
    fn with_several_non_nvidia_the_warning_names_the_discrete_one() {
        let discrete = Adapter {
            dedicated_memory: 8 << 30,
            ..gpu(Vendor::Amd, "Radeon RX 7600")
        };
        let g = [gpu(Vendor::Intel, "Iris Xe"), discrete];
        match decide(&g, None) {
            Choice::Warn(m) => assert!(
                m.contains("Radeon RX 7600") && !m.contains("Iris Xe"),
                "{m}"
            ),
            // Where Vulkan exists, the backend (not a warning) deals with them.
            other => assert_eq!(other == Choice::Cpu, HAS_VULKAN, "{other:?}"),
        }
    }

    #[test]
    fn no_gpu_is_the_cpu_without_a_word() {
        assert_eq!(decide(&[], None), Choice::Cpu);
        let soft = [gpu(Vendor::Other(0x1414), "Microsoft Basic Render Driver")];
        assert_eq!(decide(&soft, None), Choice::Cpu);
    }

    #[test]
    fn the_nvidia_wins_over_an_integrated_gpu() {
        let g = [
            gpu(Vendor::Intel, "Iris Xe"),
            gpu(Vendor::Nvidia, "RTX 3060"),
        ];
        assert_eq!(decide(&g, Some(12080)), Choice::Cuda12);
    }

    #[test]
    fn vendor_ids() {
        assert_eq!(Vendor::from_id(0x10DE), Vendor::Nvidia);
        assert_eq!(Vendor::from_id(0x1002), Vendor::Amd);
        assert_eq!(Vendor::from_id(0x8086), Vendor::Intel);
        assert_eq!(Vendor::from_id(0x1414), Vendor::Other(0x1414));
    }

    fn file_of(dir: &Path, bytes: &[u8]) -> (u64, String) {
        std::fs::write(dir.join(NAME), bytes).unwrap();
        (bytes.len() as u64, hex_of_bytes(bytes))
    }

    fn hex_of_bytes(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        models::hex_of(Sha256::new_with_prefix(bytes))
    }

    fn model<'a>(url: &'a str, size: u64, sha: &'a str) -> ModelFile<'a> {
        ModelFile {
            name: NAME,
            url,
            size,
            sha256: sha,
        }
    }

    #[test]
    fn a_variant_with_its_bytes_is_verified() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = vec![7u8; 1000];
        let (size, sha) = file_of(dir.path(), &bytes);
        assert!(verified(&dir.path().join(NAME), size, &sha));
    }

    #[test]
    fn a_variant_with_a_changed_byte_is_not() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = vec![7u8; 1000];
        let (size, sha) = file_of(dir.path(), &bytes);
        let mut changed = bytes.clone();
        changed[500] = 8;
        std::fs::write(dir.path().join(NAME), &changed).unwrap();
        assert!(!verified(&dir.path().join(NAME), size, &sha));
        assert!(!verified(&dir.path().join(NAME), size + 1, &sha));
        assert!(!verified(&dir.path().join("absent.exe"), size, &sha));
    }

    #[test]
    fn find_takes_the_variant_next_to_it() {
        let dir = tempfile::tempdir().unwrap();
        let (size, sha) = file_of(dir.path(), &[1u8; 1000]);
        let found = find(dir.path(), &model("", size, &sha), false).unwrap();
        assert_eq!(found, Some(dir.path().join(NAME)));
    }

    #[test]
    fn find_without_a_url_gives_none() {
        let dir = tempfile::tempdir().unwrap();
        let (size, sha) = file_of(dir.path(), &[1u8; 1000]);
        std::fs::write(dir.path().join(NAME), [2u8; 1000]).unwrap();
        assert_eq!(
            find(dir.path(), &model("", size, &sha), false).unwrap(),
            None
        );
        // A file that is not ours is not deleted without a url to replace it.
        assert!(dir.path().join(NAME).exists());
        std::fs::remove_file(dir.path().join(NAME)).unwrap();
        assert_eq!(
            find(dir.path(), &model("", size, &sha), false).unwrap(),
            None
        );
    }

    #[test]
    fn find_with_an_unreachable_url_gives_none() {
        let dir = tempfile::tempdir().unwrap();
        let sha = hex_of_bytes(&[1u8; 1000]);
        let file = model("http://127.0.0.1:9/iamule-cuda12.exe", 1000, &sha);
        assert_eq!(find(dir.path(), &file, true).unwrap(), None);
    }

    #[test]
    fn the_variant_name_follows_the_system() {
        if cfg!(windows) {
            assert_eq!(NAME, "iamule-cuda12.exe");
        } else {
            assert_eq!(NAME, "iamule-cuda12");
        }
    }

    #[test]
    fn nothing_is_pinned_in_a_plain_build() {
        if option_env!("IAMULE_CUDA12_SIZE").is_none() {
            assert_eq!(pinned(), None);
        }
    }
}
