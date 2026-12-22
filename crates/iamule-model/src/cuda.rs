//! Whether this PC has an NVIDIA GPU that IAMule can compute on.
//!
//! A build with the `cuda` feature loads NVIDIA's DLLs on first use (cudarc's dynamic
//! loading), so it starts on any PC; but cudarc panics when one of them is missing.
//! [`detect`] looks for them first: the GPU is only used when all of them load.

/// What [`detect`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Gpu {
    /// No NVIDIA driver, no GPU, or a build without the `cuda` feature: the CPU.
    None,
    /// An NVIDIA GPU (its name), but these CUDA libraries (of [`LIBS`]) do not load.
    Missing {
        gpu: String,
        libs: Vec<&'static str>,
    },
    /// An NVIDIA GPU (its name) older than the kernels need (its compute capability,
    /// under [`MIN_CAPABILITY`]): the CPU, whatever libraries there are.
    Old { gpu: String, capability: (i32, i32) },
    /// An NVIDIA GPU ready to compute on: its name.
    Ready(String),
}

/// The oldest compute capability the kernels run on: they are PTX for 8.6 (RTX 30 and
/// later), as `CUDA_COMPUTE_CAP` in `build-cuda.bat` builds them.
pub const MIN_CAPABILITY: (i32, i32) = (8, 6);

/// Whether a GPU of compute `capability` runs the kernels.
pub fn runs_kernels(capability: (i32, i32)) -> bool {
    capability >= MIN_CAPABILITY
}

/// Why `gpu`, of compute `capability`, does not compute (a [`Gpu::Old`]), in words.
pub fn too_old(gpu: &str, (major, minor): (i32, i32)) -> String {
    let (need_major, need_minor) = MIN_CAPABILITY;
    format!(
        "the {gpu} has compute capability {major}.{minor}, and IAMule's GPU kernels need \
         {need_major}.{need_minor}"
    )
}

/// The CUDA libraries candle uses besides the driver, by cudarc's library name (cudarc
/// adds the version: `cublas` is `cublas64_12.dll`). The kernels are PTX inside the
/// executable, which the driver compiles: NVRTC and the CUDA runtime are not needed.
pub const LIBS: &[&str] = &["cublas", "cublasLt", "curand"];

/// The driver's library by cudarc's name: `nvcuda.dll` on Windows, `libcuda.so.1` on Linux.
pub const DRIVER: &str = if cfg!(windows) { "nvcuda" } else { "cuda" };

/// Whether an NVIDIA GPU is usable now: the driver (`nvcuda.dll`) loads and has a device
/// recent enough for the kernels, and the CUDA libraries load. Never panics.
pub fn detect() -> Gpu {
    #[cfg(feature = "cuda")]
    return imp::detect_with(&[DRIVER], LIBS);
    #[cfg(not(feature = "cuda"))]
    Gpu::None
}

/// Gives the GPU's default memory pool back to the driver: the memory candle freed
/// during a turn stays reserved by the pool (so nvidia-smi and other programs see it as
/// taken) until it is trimmed. A no-op without the `cuda` feature; failures are only
/// logged, never a panic.
pub fn trim_memory_pool() {
    #[cfg(feature = "cuda")]
    imp::trim_memory_pool();
}

#[cfg(feature = "cuda")]
mod imp {
    use super::{Gpu, runs_kernels};
    use candle_core::cuda_backend::cudarc::{
        self,
        driver::{DriverError, result, sys::CUdevice_attribute},
    };

    /// [`super::detect`] with the driver's and the libraries' names given.
    pub(super) fn detect_with(driver: &[&str], libs: &[&'static str]) -> Gpu {
        // cudarc looks the driver up under these names too, and only uses it then.
        if !driver.iter().any(|name| loads(name)) {
            return Gpu::None;
        }
        let Some((name, capability)) = first_gpu() else {
            return Gpu::None;
        };
        if let Some(capability) = capability
            && !runs_kernels(capability)
        {
            return Gpu::Old {
                gpu: name,
                capability,
            };
        }
        let missing: Vec<_> = libs.iter().copied().filter(|lib| !loads(lib)).collect();
        match missing.is_empty() {
            true => Gpu::Ready(name),
            false => Gpu::Missing {
                gpu: name,
                libs: missing,
            },
        }
    }

    /// [`super::trim_memory_pool`] for the first GPU.
    pub(super) fn trim_memory_pool() {
        // cudarc panics when the driver is missing: look for it first, as `detect` does.
        if !loads(super::DRIVER) {
            return;
        }
        if let Err(error) = trim_default_pool() {
            tracing::debug!("could not trim the GPU memory pool: {error:?}");
        }
    }

    fn trim_default_pool() -> Result<(), DriverError> {
        use cudarc::driver::sys;
        result::init()?;
        let device = result::device::get(0)?;
        let mut pool = std::mem::MaybeUninit::uninit();
        // SAFETY: `device` is valid for the initialised driver; `pool` is written on success.
        unsafe { sys::cuDeviceGetDefaultMemPool(pool.as_mut_ptr(), device) }.result()?;
        // SAFETY: the call succeeded, so `pool` is the device's default pool.
        unsafe { sys::cuMemPoolTrimTo(pool.assume_init(), 0) }.result()
    }

    /// Whether library `name` loads under one of the file names cudarc tries.
    pub(super) fn loads(name: &str) -> bool {
        cudarc::get_lib_name_candidates(name)
            .into_iter()
            .any(|file| {
                // SAFETY: loading runs the library's initialisation; NVIDIA's are sound.
                unsafe { libloading::Library::new(file) }.is_ok()
            })
    }

    /// The name and compute capability of the first GPU, if the driver starts and has
    /// one. A capability that cannot be read is unknown (`None`): the GPU is tried.
    fn first_gpu() -> Option<(String, Option<(i32, i32)>)> {
        result::init().ok()?;
        if result::device::get_count().ok()? < 1 {
            return None;
        }
        let device = result::device::get(0).ok()?;
        // SAFETY: `device` is a valid device of the initialised driver.
        let attribute = |which| unsafe { result::device::get_attribute(device, which) }.ok();
        let capability =
            attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).zip(
                attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
            );
        let name = result::device::get_name(device).ok()?;
        // `detect` runs more than once: said once.
        static UNREAD: std::sync::Once = std::sync::Once::new();
        if capability.is_none() {
            UNREAD.call_once(|| {
                tracing::warn!("{name}: could not read its compute capability; trying it")
            });
        }
        Some((name, capability))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn without_the_driver_there_is_no_gpu() {
            assert_eq!(
                detect_with(&["iamule-no-such-driver"], super::super::LIBS),
                Gpu::None
            );
        }

        #[test]
        fn a_missing_library_is_named_and_does_not_panic() {
            assert!(!loads("iamule-no-such-lib"));
            // Without a GPU this is `None`; with one, the library is missing.
            match detect_with(&[super::super::DRIVER], &["iamule-no-such-lib"]) {
                Gpu::None => {}
                Gpu::Missing { libs, .. } => assert_eq!(libs, ["iamule-no-such-lib"]),
                Gpu::Old { .. } => {}
                Gpu::Ready(name) => panic!("ready on {name} without its library"),
            }
        }

        #[test]
        #[ignore = "needs an NVIDIA GPU and the CUDA libraries"]
        fn the_gpu_is_ready_and_computes() {
            let Gpu::Ready(name) = detect_with(&[super::super::DRIVER], super::super::LIBS) else {
                panic!("no ready GPU");
            };
            assert!(!name.is_empty());
            // A CUDA device, unless IAMULE_DEVICE says otherwise.
            if std::env::var_os("IAMULE_DEVICE").is_none() {
                assert!(crate::stage_device().unwrap().is_cuda());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_driver_library_is_named_as_the_system_does() {
        // cudarc adds the prefix and suffix: `nvcuda.dll` on Windows, `libcuda.so` on Linux.
        // `libnvcuda.so` does not exist, so asking for it hid every NVIDIA GPU on Linux.
        assert_eq!(DRIVER, if cfg!(windows) { "nvcuda" } else { "cuda" });
    }

    /// The kernels are PTX for 8.6, which the driver also compiles for newer GPUs.
    #[test]
    fn the_kernels_run_from_compute_capability_8_6() {
        assert!(!runs_kernels((7, 5)));
        assert!(!runs_kernels((8, 0)));
        assert!(runs_kernels((8, 6)));
        assert!(runs_kernels((8, 9)));
        assert!(runs_kernels((12, 0)));
        let why = too_old("GTX 1080", (6, 1));
        assert!(why.contains("GTX 1080") && why.contains("6.1") && why.contains("8.6"));
    }

    #[test]
    fn trim_memory_pool_is_a_noop_without_cuda() {
        // Never panics, with or without a GPU.
        trim_memory_pool();
    }

    #[test]
    fn detect_never_panics() {
        let gpu = detect();
        if cfg!(not(feature = "cuda")) {
            assert_eq!(gpu, Gpu::None);
        }
    }
}
