//! The C API of ggml, loaded from its DLLs with `libloading`: all the FFI `unsafe` is here.
//!
//! The DLLs are the unmodified ones of llama.cpp's release `b12835` (see `ggml.rs`). Types
//! are opaque pointers; the signatures are those of that release's headers (`ggml.h`,
//! `ggml-backend.h`). No field of a ggml structure is ever read from Rust.

use std::ffi::{CString, c_char, c_int, c_void};
use std::path::Path;

use anyhow::{Context as AnyhowContext, Result};
use libloading::Library;
use tracing::debug;

/// `ggml_backend_dev_t`.
pub type Device = *mut c_void;
/// `ggml_backend_t`.
pub type Backend = *mut c_void;
/// `ggml_context_t`.
pub type Context = *mut c_void;
/// `ggml_tensor_t`.
pub type Tensor = *mut c_void;
/// `ggml_cgraph_t`.
pub type Graph = *mut c_void;
/// `ggml_backend_sched_t`.
pub type Scheduler = *mut c_void;
/// `ggml_backend_buffer_t`.
pub type Buffer = *mut c_void;

/// `enum ggml_backend_dev_type`: only the two kinds of graphics device matter.
pub const DEVICE_GPU: c_int = 1;
pub const DEVICE_IGPU: c_int = 2;
/// `enum ggml_backend_type` (the CPU backend of the scheduler's fallback).
pub const BACKEND_CPU: c_int = 0;

/// `enum ggml_type`, from `ggml.h` of the pinned release.
pub const TYPE_F32: c_int = 0;
pub const TYPE_F16: c_int = 1;
pub const TYPE_Q8_0: c_int = 8;
pub const TYPE_Q2_K: c_int = 10;
pub const TYPE_Q3_K: c_int = 11;
pub const TYPE_Q4_K: c_int = 12;
pub const TYPE_Q5_K: c_int = 13;
pub const TYPE_Q6_K: c_int = 14;
pub const TYPE_I32: c_int = 26;
pub const TYPE_I64: c_int = 27;

/// `GGML_ROPE_TYPE_NEOX`, the rotary layout of Qwen3.
pub const ROPE_NEOX: c_int = 2;

/// `struct ggml_init_params`; the only ggml structure passed by value.
#[repr(C)]
pub struct InitParams {
    pub mem_size: usize,
    pub mem_buffer: *mut c_void,
    pub no_alloc: bool,
}

/// `ggml_log_callback`.
pub type LogCallback = unsafe extern "C" fn(level: c_int, text: *const c_char, user: *mut c_void);

/// The libraries, in load order: `ggml-base` (the API) and `ggml` (the registry of backends)
/// are the last two. `libomp` comes with the Windows package, and `ggml-base` imports it.
pub const LIBS: &[&str] = if cfg!(windows) {
    &["libomp.dll", "ggml-base.dll", "ggml.dll"]
} else if cfg!(target_os = "macos") {
    &["libggml-base.dylib", "libggml.dylib"]
} else {
    &["libggml-base.so", "libggml.so"]
};

/// The CUDA runtime library of the pinned package (`backends::CUDA_PACKAGE`).
pub const CUDA_RUNTIME: &str = "cudart64_12.dll";

/// Backends registered one by one, by absolute path. Unlike `load_all_from_path`, this
/// ignores `GGML_BACKEND_PATH`: only the DLLs pinned by SHA-256 in `backends.rs` register.
#[cfg(windows)]
pub fn backend_libs(kind: super::Kind) -> [&'static str; 3] {
    [kind.library(), "ggml-cpu-haswell.dll", "ggml-cpu-x64.dll"]
}

/// Which library exports a function.
#[derive(Clone, Copy)]
enum In {
    Base,
    Registry,
}

macro_rules! api {
    ($( $field:ident : $name:literal in $lib:ident = $ty:ty ),* $(,)?) => {
        /// Pointers to the functions used, looked up once. Some are read only on
        /// one platform (Windows registers the pinned backends one by one).
        #[allow(dead_code)]
        pub struct Api {
            $( pub $field: $ty, )*
        }

        impl Api {
            fn resolve(base: &Library, registry: &Library) -> Result<Self> {
                Ok(Self {
                    $( $field: {
                        let lib = match In::$lib {
                            In::Base => base,
                            In::Registry => registry,
                        };
                        // SAFETY: the field's type is the signature in the headers of the pinned
                        // release; the pointer is only used while the libraries are loaded.
                        let symbol: libloading::Symbol<'_, $ty> =
                            unsafe { lib.get(concat!($name, "\0").as_bytes()) }
                                .with_context(|| format!("{} is not in the ggml libraries", $name))?;
                        *symbol
                    }, )*
                })
            }
        }
    };
}

api! {
    load: "ggml_backend_load" in Registry = unsafe extern "C" fn(*const c_char) -> bool,
    load_all_from_path: "ggml_backend_load_all_from_path" in Registry = unsafe extern "C" fn(*const c_char),
    dev_count: "ggml_backend_dev_count" in Registry = unsafe extern "C" fn() -> usize,
    dev_get: "ggml_backend_dev_get" in Registry = unsafe extern "C" fn(usize) -> Device,
    dev_type: "ggml_backend_dev_type" in Base = unsafe extern "C" fn(Device) -> c_int,
    dev_description: "ggml_backend_dev_description" in Base = unsafe extern "C" fn(Device) -> *const c_char,
    dev_memory: "ggml_backend_dev_memory" in Base = unsafe extern "C" fn(Device, *mut usize, *mut usize),
    dev_init: "ggml_backend_dev_init" in Base = unsafe extern "C" fn(Device, *const c_char) -> Backend,
    backend_free: "ggml_backend_free" in Base = unsafe extern "C" fn(Backend),
    log_set: "ggml_log_set" in Base = unsafe extern "C" fn(Option<LogCallback>, *mut c_void),

    // Context, tensors and graph, from `ggml.h` of the pinned release.
    init: "ggml_init" in Base = unsafe extern "C" fn(InitParams) -> Context,
    free: "ggml_free" in Base = unsafe extern "C" fn(Context),
    tensor_overhead: "ggml_tensor_overhead" in Base = unsafe extern "C" fn() -> usize,
    graph_overhead_custom: "ggml_graph_overhead_custom" in Base = unsafe extern "C" fn(usize, bool) -> usize,
    new_tensor_1d: "ggml_new_tensor_1d" in Base = unsafe extern "C" fn(Context, c_int, i64) -> Tensor,
    new_tensor_2d: "ggml_new_tensor_2d" in Base = unsafe extern "C" fn(Context, c_int, i64, i64) -> Tensor,
    new_tensor_3d: "ggml_new_tensor_3d" in Base = unsafe extern "C" fn(Context, c_int, i64, i64, i64) -> Tensor,
    new_tensor_4d: "ggml_new_tensor_4d" in Base = unsafe extern "C" fn(Context, c_int, i64, i64, i64, i64) -> Tensor,
    set_name: "ggml_set_name" in Base = unsafe extern "C" fn(Tensor, *const c_char) -> Tensor,
    set_input: "ggml_set_input" in Base = unsafe extern "C" fn(Tensor),
    set_output: "ggml_set_output" in Base = unsafe extern "C" fn(Tensor),
    get_name: "ggml_get_name" in Base = unsafe extern "C" fn(Tensor) -> *const c_char,
    add: "ggml_add" in Base = unsafe extern "C" fn(Context, Tensor, Tensor) -> Tensor,
    mul: "ggml_mul" in Base = unsafe extern "C" fn(Context, Tensor, Tensor) -> Tensor,
    silu: "ggml_silu" in Base = unsafe extern "C" fn(Context, Tensor) -> Tensor,
    rms_norm: "ggml_rms_norm" in Base = unsafe extern "C" fn(Context, Tensor, f32) -> Tensor,
    mul_mat: "ggml_mul_mat" in Base = unsafe extern "C" fn(Context, Tensor, Tensor) -> Tensor,
    set_rows: "ggml_set_rows" in Base = unsafe extern "C" fn(Context, Tensor, Tensor, Tensor) -> Tensor,
    cpy: "ggml_cpy" in Base = unsafe extern "C" fn(Context, Tensor, Tensor) -> Tensor,
    cast: "ggml_cast" in Base = unsafe extern "C" fn(Context, Tensor, c_int) -> Tensor,
    cont: "ggml_cont" in Base = unsafe extern "C" fn(Context, Tensor) -> Tensor,
    reshape_2d: "ggml_reshape_2d" in Base = unsafe extern "C" fn(Context, Tensor, i64, i64) -> Tensor,
    view_3d: "ggml_view_3d" in Base = unsafe extern "C" fn(Context, Tensor, i64, i64, i64, usize, usize, usize) -> Tensor,
    view_4d: "ggml_view_4d" in Base = unsafe extern "C" fn(Context, Tensor, i64, i64, i64, i64, usize, usize, usize, usize) -> Tensor,
    permute: "ggml_permute" in Base = unsafe extern "C" fn(Context, Tensor, c_int, c_int, c_int, c_int) -> Tensor,
    rope_ext: "ggml_rope_ext" in Base = unsafe extern "C" fn(
        Context, Tensor, Tensor, Tensor, c_int, c_int, c_int, f32, f32, f32, f32, f32, f32,
    ) -> Tensor,
    flash_attn_ext: "ggml_flash_attn_ext" in Base = unsafe extern "C" fn(
        Context, Tensor, Tensor, Tensor, Tensor, f32, f32, f32,
    ) -> Tensor,
    flash_attn_ext_add_sinks: "ggml_flash_attn_ext_add_sinks" in Base = unsafe extern "C" fn(
        Tensor, Tensor,
    ),
    new_graph_custom: "ggml_new_graph_custom" in Base = unsafe extern "C" fn(Context, usize, bool) -> Graph,
    build_forward_expand: "ggml_build_forward_expand" in Base = unsafe extern "C" fn(Graph, Tensor),
    graph_n_nodes: "ggml_graph_n_nodes" in Base = unsafe extern "C" fn(Graph) -> c_int,
    graph_node: "ggml_graph_node" in Base = unsafe extern "C" fn(Graph, c_int) -> Tensor,

    // Backend buffers, scheduler and data transfers, from `ggml-backend.h`/`ggml-alloc.h`.
    alloc_ctx_tensors: "ggml_backend_alloc_ctx_tensors" in Base = unsafe extern "C" fn(Context, Backend) -> Buffer,
    buffer_free: "ggml_backend_buffer_free" in Base = unsafe extern "C" fn(Buffer),
    tensor_set: "ggml_backend_tensor_set" in Base = unsafe extern "C" fn(Tensor, *const c_void, usize, usize),
    tensor_get: "ggml_backend_tensor_get" in Base = unsafe extern "C" fn(Tensor, *mut c_void, usize, usize),
    backend_name: "ggml_backend_name" in Base = unsafe extern "C" fn(Backend) -> *const c_char,
    init_by_type: "ggml_backend_init_by_type" in Registry = unsafe extern "C" fn(c_int, *const c_char) -> Backend,
    sched_new: "ggml_backend_sched_new" in Base = unsafe extern "C" fn(*const Backend, *const c_void, c_int, usize, bool, bool) -> Scheduler,
    sched_free: "ggml_backend_sched_free" in Base = unsafe extern "C" fn(Scheduler),
    sched_reset: "ggml_backend_sched_reset" in Base = unsafe extern "C" fn(Scheduler),
    sched_alloc_graph: "ggml_backend_sched_alloc_graph" in Base = unsafe extern "C" fn(Scheduler, Graph) -> bool,
    sched_graph_compute: "ggml_backend_sched_graph_compute" in Base = unsafe extern "C" fn(Scheduler, Graph) -> c_int,
    sched_n_splits: "ggml_backend_sched_get_n_splits" in Base = unsafe extern "C" fn(Scheduler) -> c_int,
    sched_tensor_backend: "ggml_backend_sched_get_tensor_backend" in Base = unsafe extern "C" fn(Scheduler, Tensor) -> Backend,
}

/// The loaded libraries and the functions looked up in them.
pub struct Ggml {
    pub api: Api,
    // Last field: the pointers of `api` die with the libraries, which unload after it.
    _libs: Vec<Library>,
}

impl Ggml {
    /// Loads the libraries from `dir` by absolute path (never from the search path, so a
    /// planted copy elsewhere is not used) and asks ggml to register the backends there.
    pub fn load(dir: &Path, kind: super::Kind) -> Result<Self> {
        let libs = preload(dir, kind)?;
        let n = libs.len();
        let api = Api::resolve(&libs[n - 2], &libs[n - 1])?;
        // SAFETY: the callback lives as long as the libraries; a null `user` is allowed.
        unsafe { (api.log_set)(Some(forward_log), std::ptr::null_mut()) };
        #[cfg(windows)]
        for name in backend_libs(kind) {
            let path = dir.join(name);
            let c = CString::new(path.to_string_lossy().as_bytes())
                .context("a ggml backend's path has a NUL")?;
            // SAFETY: the absolute path of a pinned DLL, with its dependencies already loaded.
            // A CPU variant this machine cannot run simply does not register; `Gpu::open`
            // fails below if no graphics device is left.
            let ok = unsafe { (api.load)(c.as_ptr()) };
            debug!(
                "ggml backend {name}: {}",
                if ok { "registered" } else { "not registered" }
            );
        }
        #[cfg(not(windows))]
        {
            let _ = kind;
            let dir_c = CString::new(dir.to_string_lossy().as_bytes())
                .context("the ggml folder's path has a NUL")?;
            // SAFETY: valid C string for the whole call.
            unsafe { (api.load_all_from_path)(dir_c.as_ptr()) };
            debug!("ggml registered the backends in {}", dir.display());
        }
        Ok(Self { api, _libs: libs })
    }
}

/// Loads from `dir`, by absolute path (never from the search path, so a planted copy
/// elsewhere is not used), what the ggml libraries need: the CUDA runtime if the package
/// carries one, then [`LIBS`]; `ggml-base` and `ggml` are the last two.
///
/// ggml loads its backends by absolute path, so the loader would not look for their imports
/// next to them: the CUDA runtime that comes with the package goes first. A build of the
/// user's own may not carry it: the system's is used then.
pub fn preload(dir: &Path, kind: super::Kind) -> Result<Vec<Library>> {
    let runtime = (kind == super::Kind::Cuda && cfg!(windows))
        .then_some(CUDA_RUNTIME)
        .filter(|name| dir.join(name).is_file());
    runtime
        .into_iter()
        .chain(LIBS.iter().copied())
        .map(|name| {
            let path = dir.join(name);
            // SAFETY: ggml's own libraries, pinned by SHA-256; their initialization is theirs.
            unsafe { open(&path) }.with_context(|| load_failure(&path))
        })
        .collect()
}

/// Opens a library so that the ones it imports are found next to it (Windows).
///
/// # Safety
/// Runs the library's initialization code.
pub unsafe fn open(path: &Path) -> Result<Library, libloading::Error> {
    #[cfg(windows)]
    {
        const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
        // SAFETY: as the caller promises.
        unsafe {
            libloading::os::windows::Library::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH)
                .map(Library::from)
        }
    }
    #[cfg(not(windows))]
    {
        // SAFETY: as the caller promises.
        unsafe { Library::new(path) }
    }
}

/// Why a library did not load: missing (the package was not fetched) or present but not
/// loadable (on Windows, usually its Microsoft runtime is not installed).
fn load_failure(path: &Path) -> String {
    if path.exists() {
        format!(
            "cannot load {}: install the Microsoft Visual C++ Redistributable (or repair the file)",
            path.display()
        )
    } else {
        format!("cannot load {}: the file is missing", path.display())
    }
}

/// ggml writes its messages to stderr by default: they go to `tracing` at debug level instead.
unsafe extern "C" fn forward_log(_level: c_int, text: *const c_char, _user: *mut c_void) {
    if text.is_null() {
        return;
    }
    // SAFETY: ggml passes a NUL-terminated string valid for the call.
    let text = unsafe { std::ffi::CStr::from_ptr(text) }.to_string_lossy();
    tracing::debug!("ggml: {}", text.trim_end());
}
