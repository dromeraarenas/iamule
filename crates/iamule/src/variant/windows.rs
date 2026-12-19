//! Windows: detects the GPUs (DXGI) and the NVIDIA driver, and runs the CUDA 12 build.

use std::ffi::OsString;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command};

use anyhow::{Context, Result};
use libloading::Library;
use tracing::warn;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
};
use windows::Win32::System::Console::{GetConsoleWindow, SetConsoleCtrlHandler};
use windows::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject,
};
use windows::core::PCWSTR;

use super::{Adapter, Vendor};

/// The hardware GPUs, through DXGI. Empty if DXGI fails.
pub fn adapters() -> Vec<Adapter> {
    // SAFETY: plain DXGI calls on objects owned by this function.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return Vec::new();
        };
        let mut found = Vec::new();
        let mut i = 0;
        while let Ok(adapter) = factory.EnumAdapters1(i) {
            i += 1;
            let Ok(desc) = adapter.GetDesc1() else {
                continue;
            };
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let len = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            found.push(Adapter {
                vendor: Vendor::from_id(desc.VendorId),
                name: String::from_utf16_lossy(&desc.Description[..len]),
                dedicated_memory: desc.DedicatedVideoMemory as u64,
            });
        }
        found
    }
}

/// Loads a driver library from System32 only, so a planted copy next to the exe is not used.
fn system32_library(name: &str) -> Option<Library> {
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    // SAFETY: a System32 driver library; its initialization is the driver's own.
    unsafe {
        libloading::os::windows::Library::load_with_flags(name, LOAD_LIBRARY_SEARCH_SYSTEM32)
            .ok()
            .map(Library::from)
    }
}

/// The CUDA version the NVIDIA driver supports (`12080` is 12.8). None without a driver.
pub fn nvidia_driver() -> Option<i32> {
    // SAFETY: loads NVIDIA's own driver library and calls one function with a valid pointer.
    unsafe {
        let lib = system32_library("nvcuda.dll")?;
        let get: libloading::Symbol<unsafe extern "system" fn(*mut i32) -> i32> =
            lib.get(b"cuDriverGetVersion\0").ok()?;
        let mut version = 0;
        (get(&mut version) == 0).then_some(version)
    }
}

/// Runs `program` with the console shared and waits. Returns its exit code (-1 if none).
/// If this process has no console window (the desktop app starts it hidden), the
/// program gets none either: a console program would otherwise open a black window.
pub fn run(program: &Path, args: impl IntoIterator<Item = OsString>) -> Result<i32> {
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let mut command = Command::new(program);
    command.args(args);
    // SAFETY: a plain query of this process's console window; it takes no arguments.
    if unsafe { GetConsoleWindow() }.is_invalid() {
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command
        .spawn()
        .with_context(|| format!("starting {}", program.display()))?;
    kill_with_parent(&child);
    // The console sends Ctrl+C to both processes: only the variant handles it.
    // After spawning: children inherit the ignore flag.
    // SAFETY: `None` with `true` just makes this process ignore Ctrl+C.
    unsafe {
        let _ = SetConsoleCtrlHandler(None, true);
    }
    let status = child.wait();
    // Whatever happened, this process handles Ctrl+C again.
    // SAFETY: `None` with `false` restores the default handling.
    unsafe {
        let _ = SetConsoleCtrlHandler(None, false);
    }
    Ok(status?.code().unwrap_or(-1))
}

/// Puts the child in a job that kills it when this process dies (even if killed by PID).
/// The job handle is never closed: it lives as long as this process. Best effort.
fn kill_with_parent(child: &Child) {
    let tie = || -> windows::core::Result<()> {
        // SAFETY: plain Win32 calls; the structure outlives the call that reads it.
        unsafe {
            let job = CreateJobObjectW(None, PCWSTR::null())?;
            let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                std::ptr::from_ref(&limits).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )?;
            AssignProcessToJobObject(job, HANDLE(child.as_raw_handle()))
        }
    };
    if let Err(e) = tie() {
        warn!("cannot tie the GPU build to this process ({e}); killing this one will not stop it");
    }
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
    fn run_returns_the_exit_code() {
        let code = run(Path::new("cmd"), ["/c", "exit 3"].map(OsString::from)).unwrap();
        assert_eq!(code, 3);
    }
}
