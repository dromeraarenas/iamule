//! Linux: detects the GPUs (sysfs PCI) and the NVIDIA driver, and runs the CUDA 12 build.
//!
//! Not compiled or run yet on a Linux machine: see `docs/plataformas.md`.

use std::ffi::OsString;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result};
use libloading::Library;

use super::{Adapter, Vendor};

/// PCI class of display controllers (VGA, 3D, other): the top byte of the class code.
const DISPLAY_CLASS: u32 = 0x03;

/// The GPUs on the PCI bus, from `/sys/bus/pci/devices`. The name is the vendor and
/// the id (no PCI database is shipped). Under WSL2 there is no PCI bus: if the NVIDIA
/// driver loads and nothing else is found, one unnamed NVIDIA GPU is reported so that
/// `decide` takes the same path as on Windows.
pub fn adapters() -> Vec<Adapter> {
    let mut found = Vec::new();
    if let Ok(devices) = std::fs::read_dir("/sys/bus/pci/devices") {
        for device in devices.flatten() {
            let read = |file: &str| std::fs::read_to_string(device.path().join(file)).ok();
            let (Some(class), Some(vendor), Some(id)) = (
                read("class").and_then(|c| parse_hex(&c)),
                read("vendor").and_then(|v| parse_hex(&v)),
                read("device").and_then(|d| parse_hex(&d)),
            ) else {
                continue;
            };
            if class >> 16 == DISPLAY_CLASS {
                found.push(Adapter {
                    vendor: Vendor::from_id(vendor),
                    name: format!("{} GPU ({vendor:04x}:{id:04x})", vendor_name(vendor)),
                    dedicated_memory: 0,
                });
            }
        }
    }
    if found.is_empty() && nvidia_driver().is_some() {
        found.push(Adapter {
            vendor: Vendor::Nvidia,
            name: "NVIDIA GPU".to_string(),
            dedicated_memory: 0,
        });
    }
    found
}

/// `0x10de\n` (a sysfs attribute) as a number.
fn parse_hex(text: &str) -> Option<u32> {
    u32::from_str_radix(text.trim().strip_prefix("0x")?, 16).ok()
}

fn vendor_name(id: u32) -> &'static str {
    match Vendor::from_id(id) {
        Vendor::Nvidia => "NVIDIA",
        Vendor::Amd => "AMD",
        Vendor::Intel => "Intel",
        Vendor::Other(_) => "Unknown",
    }
}

/// Loads the NVIDIA driver library by its soname (searched in the system's library
/// paths, never relative to the working directory), and under WSL2 by its fixed path.
fn driver_library() -> Option<Library> {
    ["libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1"]
        .into_iter()
        // SAFETY: NVIDIA's driver library; its initialization is the driver's own.
        .find_map(|name| unsafe { Library::new(name).ok() })
}

/// The CUDA version the NVIDIA driver supports (`12080` is 12.8). None without a driver.
pub fn nvidia_driver() -> Option<i32> {
    let lib = driver_library()?;
    // SAFETY: calls one function of NVIDIA's driver with a valid pointer.
    unsafe {
        let get: libloading::Symbol<unsafe extern "C" fn(*mut i32) -> i32> =
            lib.get(b"cuDriverGetVersion\0").ok()?;
        let mut version = 0;
        (get(&mut version) == 0).then_some(version)
    }
}

/// Replaces this process with `program` (same pid, console and signals, so there is no
/// Ctrl+C handling to do). Only returns if that fails, with the error.
pub fn run(program: &Path, args: impl IntoIterator<Item = OsString>) -> Result<i32> {
    let error = Command::new(program).args(args).exec();
    Err(error).with_context(|| format!("starting {}", program.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapters_and_driver_never_panic() {
        let _ = adapters();
        let _ = nvidia_driver();
    }

    #[test]
    fn sysfs_hex_attributes() {
        assert_eq!(parse_hex("0x10de\n"), Some(0x10de));
        assert_eq!(parse_hex("0x030000\n"), Some(0x03_0000));
        assert_eq!(parse_hex("10de"), None);
        assert_eq!(parse_hex(""), None);
    }

    #[test]
    fn run_fails_with_the_error_for_a_missing_program() {
        let err = run(Path::new("/nonexistent/iamule-cuda12"), []).unwrap_err();
        assert!(format!("{err:#}").contains("starting"), "{err:#}");
    }
}
