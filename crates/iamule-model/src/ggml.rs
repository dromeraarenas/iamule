//! A graphics device computed on through ggml (Vulkan or CUDA), loaded into this process.
//!
//! The backends are the DLLs of llama.cpp's release, fetched by `iamule` into one folder
//! (`backends.rs` there) and loaded from it. Everything fails softly: a missing file, a
//! missing Microsoft runtime or a PC without a graphics device is an error with a text
//! that says what to do, never a panic, and the caller falls back to the CPU.

mod graph;
mod sys;
pub mod trunk;

use std::ffi::{CStr, c_char};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use anyhow::{Result, bail};

use self::sys::{BACKEND_CPU, Backend, Device, Ggml};
// What `llama.dll`'s loader shares with this one: the libraries it preloads and which
// backends register by absolute path.
#[cfg(windows)]
pub use self::sys::backend_libs;
pub use self::sys::{open as open_library, preload};

/// Which ggml backend computes: the one whose library is in the folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Vulkan,
    Cuda,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Vulkan => "Vulkan",
            Self::Cuda => "CUDA",
        }
    }

    /// The backend's library, as it is called on this system.
    pub fn library(self) -> &'static str {
        match (self, cfg!(windows)) {
            (Self::Vulkan, true) => "ggml-vulkan.dll",
            (Self::Cuda, true) => "ggml-cuda.dll",
            (Self::Vulkan, false) => "libggml-vulkan.so",
            (Self::Cuda, false) => "libggml-cuda.so",
        }
    }

    /// The backend whose library is in `dir`: CUDA if `ggml-cuda` is there.
    pub fn in_dir(dir: &Path) -> Self {
        if dir.join(Self::Cuda.library()).exists() {
            Self::Cuda
        } else {
            Self::Vulkan
        }
    }
}

/// The graphics device of this process: its backend, ready to build graphs on.
///
/// One per process (see [`load`]); [`Gpu::lock`] serializes the calls into ggml, so two
/// threads never run on the device at once.
pub struct Gpu {
    kind: Kind,
    name: String,
    integrated: bool,
    device: Device,
    backend: Backend,
    /// ggml's CPU backend: the scheduler sends it the operations this device rejects.
    cpu: Backend,
    compute: Mutex<()>,
    // Last field: the backends live in the libraries, which unload after them in `drop`.
    ggml: Ggml,
}

/// The one device of this process, set by [`load`] and read by [`get`].
static GPU: Mutex<Option<&'static Gpu>> = Mutex::new(None);

// SAFETY: the raw pointers are ggml handles that stay valid until `drop`; every use of them
// goes through `lock`, which allows one thread at a time, and the function table is read-only.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// Text of a C string that ggml owns.
fn text_of(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: ggml returns NUL-terminated strings that live as long as the device.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

impl Gpu {
    fn open(dir: &Path, kind: Kind) -> Result<Self> {
        let ggml = Ggml::load(dir, kind)?;
        let api = &ggml.api;
        // SAFETY: plain queries to the registry the libraries just filled.
        let devices: Vec<Device> =
            unsafe { (0..(api.dev_count)()).map(|i| (api.dev_get)(i)).collect() };
        // SAFETY: the handles come from the registry. As in `variant.rs`, the discrete
        // graphics with the most memory wins when the PC has several.
        let of_type = |t| {
            devices
                .iter()
                .copied()
                .filter(move |&d| unsafe { (api.dev_type)(d) } == t)
        };
        let total = |d| {
            let (mut free, mut total) = (0usize, 0usize);
            // SAFETY: a live handle and two valid pointers.
            unsafe { (api.dev_memory)(d, &mut free, &mut total) };
            total
        };
        let (device, integrated) = match of_type(sys::DEVICE_GPU).max_by_key(|&d| total(d)) {
            Some(d) => (d, false),
            None => match of_type(sys::DEVICE_IGPU).next() {
                Some(d) => (d, true),
                None => bail!(
                    "ggml found no graphics device in {} (is there a Vulkan driver?)",
                    dir.display()
                ),
            },
        };
        // SAFETY: `device` is a live handle of the registry; a null parameter string is allowed.
        let (name, backend) = unsafe {
            (
                text_of((api.dev_description)(device)),
                (api.dev_init)(device, std::ptr::null()),
            )
        };
        if backend.is_null() {
            bail!("ggml could not start {name}");
        }
        // SAFETY: the registry has just loaded ggml's CPU backend from the same folder.
        let cpu = unsafe { (api.init_by_type)(BACKEND_CPU, std::ptr::null()) };
        if cpu.is_null() {
            // SAFETY: `backend` was initialized above and `Self` will not take ownership.
            unsafe { (api.backend_free)(backend) };
            bail!("ggml could not start its CPU fallback backend");
        }
        Ok(Self {
            kind,
            name,
            integrated,
            device,
            backend,
            cpu,
            compute: Mutex::new(()),
            ggml,
        })
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// The device's description (`NVIDIA GeForce RTX 3060 Ti`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether it is an integrated GPU, which shares the RAM with the CPU.
    pub fn is_integrated(&self) -> bool {
        self.integrated
    }

    /// The device's `(free, total)` memory in bytes.
    pub fn memory(&self) -> (u64, u64) {
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: a live device and two valid pointers.
        unsafe { (self.ggml.api.dev_memory)(self.device, &mut free, &mut total) };
        (free as u64, total as u64)
    }

    /// Held for as long as a call builds and runs a graph on the device.
    pub fn lock(&self) -> MutexGuard<'_, ()> {
        self.compute.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let api = &self.ggml.api;
        // SAFETY: both backends came from the registry and are freed once, while the libraries
        // are still loaded (`ggml` is the last field, so it is dropped after this).
        unsafe {
            (api.backend_free)(self.cpu);
            (api.backend_free)(self.backend);
        }
    }
}

/// The graphics device this process already loaded, if any. Never loads anything.
pub fn get() -> Option<&'static Gpu> {
    *GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// The graphics device of this process, loading the `kind` backend from `dir` the first
/// time. Later calls give the same device whatever the arguments are.
pub fn load(dir: &Path, kind: Kind) -> Result<&'static Gpu> {
    let mut slot = GPU.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(gpu) = *slot {
        return Ok(gpu);
    }
    let gpu: &'static Gpu = Box::leak(Box::new(Gpu::open(dir, kind)?));
    *slot = Some(gpu);
    Ok(gpu)
}

/// The device of the real package in `IAMULE_GGML_DIR`, for the tests that need one.
#[cfg(test)]
pub(crate) fn test_gpu() -> &'static Gpu {
    let dir = std::env::var("IAMULE_GGML_DIR").expect("IAMULE_GGML_DIR");
    let dir = Path::new(&dir);
    load(dir, Kind::in_dir(dir)).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_without_the_libraries_names_the_missing_file() {
        let dir = std::env::temp_dir().join(format!("iamule-ggml-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let err = Gpu::open(&dir, Kind::Vulkan)
            .err()
            .expect("nothing to load");
        let message = format!("{err:#}");
        assert!(message.contains(sys::LIBS[0]), "{message}");
        assert!(message.contains("missing"), "{message}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_kind_follows_the_backend_library_in_the_folder() {
        let dir = std::env::temp_dir().join(format!("iamule-kind-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(Kind::in_dir(&dir), Kind::Vulkan);
        std::fs::write(dir.join(Kind::Cuda.library()), b"").unwrap();
        assert_eq!(Kind::in_dir(&dir), Kind::Cuda);
        assert_eq!(Kind::Cuda.name(), "CUDA");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// With the real package (`IAMULE_GGML_DIR`): a device with memory, the same one twice.
    #[test]
    #[ignore = "needs the ggml DLLs and a ggml graphics device (IAMULE_GGML_DIR)"]
    fn loads_a_device_with_memory() {
        let first = test_gpu();
        assert!(first.memory().1 > 0, "{}", first.name());
        assert!(std::ptr::eq(first, test_gpu()));
    }
}
