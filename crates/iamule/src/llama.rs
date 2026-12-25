//! The `llama.cpp` engine of `iamule bench`, for a whole model in one process.
//!
//! It loads the same GGUF through the C API of `llama.cpp` and implements `GreedyLm` on
//! top of `llama_decode`, so the bench loops (plain and lookup) measure the same text
//! with the other engine. `engine::choose` picks it by default on a ready CUDA GPU
//! when the package of `backends::CUDA_PACKAGE` is on disk.

use std::ffi::{CString, c_char, c_void};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use anyhow::{Context, Result, bail, ensure};
use iamule_model::ggml::{Kind, open_library, preload};
use iamule_model::{GreedyLm, ROWWISE_MAX};

use crate::conversation::common_prefix;

/// File name of the `llama.cpp` library on this system.
const LLAMA_LIB: &str = if cfg!(windows) {
    "llama.dll"
} else if cfg!(target_os = "macos") {
    "libllama.dylib"
} else {
    "libllama.so"
};

/// `IAMULE_LLAMA_DLL`, or the library in the package folder ([`crate::backends::cuda_dir`]).
pub fn dll_path() -> PathBuf {
    std::env::var_os("IAMULE_LLAMA_DLL")
        .map_or_else(|| crate::backends::cuda_dir().join(LLAMA_LIB), Into::into)
}

/// Layers llama.cpp puts on the GPU unless `IAMULE_GPU_LAYERS` says fewer: all of them.
const ALL_LAYERS: i32 = 99;

/// The layers to put on the GPU: `IAMULE_GPU_LAYERS` (its value `var`) or all of them.
/// A model bigger than the card's memory (Qwen3.5-35B-A3B on 8 GiB) needs fewer; the
/// rest stay in RAM and run on the CPU.
fn gpu_layers(var: Option<&str>) -> Result<i32> {
    match var {
        None => Ok(ALL_LAYERS),
        Some(text) => text
            .trim()
            .parse::<i32>()
            .ok()
            .filter(|layers| *layers >= 0)
            .with_context(|| {
                format!("IAMULE_GPU_LAYERS is {text:?}: expected a number of layers, 0 or more")
            }),
    }
}

/// Whether the library of [`dll_path`] is on disk.
pub fn available() -> bool {
    dll_path().is_file()
}

/// Positions a bench run needs: the longest prompt, the answer and the lookup rows, plus
/// a second batch of lookup rows as slack so a run that ends exactly on a padding boundary
/// still fits.
pub fn context_for(longest_prompt: usize, tokens: usize, lookup: usize) -> u32 {
    (longest_prompt + tokens + 2 * lookup) as u32
}

#[repr(C)]
pub(crate) struct LlamaModelParams {
    devices: *mut *mut c_void,
    tensor_buft_overrides: *const c_void,
    pub(crate) n_gpu_layers: i32,
    split_mode: i32,
    load_mode: i32,
    lazy_mode: i32,
    main_gpu: i32,
    tensor_split: *const f32,
    progress_callback: *const c_void,
    progress_callback_user_data: *mut c_void,
    kv_overrides: *const c_void,
    pub(crate) vocab_only: bool,
    check_tensors: bool,
    use_extra_bufts: bool,
    no_host: bool,
    no_alloc: bool,
    load_mtp: bool,
}

/// Fails if `len` tokens at `offset` pass `n_ctx`: llama.cpp would abort the
/// whole process on a `GGML_ASSERT` instead of returning an error.
fn ensure_fits(n_ctx: u32, offset: usize, len: usize) -> Result<()> {
    ensure!(
        offset + len <= n_ctx as usize,
        "llama.cpp context holds {n_ctx} tokens, got {len} at position {offset}"
    );
    Ok(())
}

#[repr(C)]
struct LlamaContextParams {
    n_ctx: u32,
    n_batch: u32,
    n_ubatch: u32,
    n_seq_max: u32,
    n_rs_seq: u32,
    n_outputs_max: u32,
    n_outputs_max_per_seq: u32,
    n_threads: i32,
    n_threads_batch: i32,
    ctx_type: i32,
    rope_scaling_type: i32,
    pooling_type: i32,
    attention_type: i32,
    flash_attn_type: i32,
    rope_freq_base: f32,
    rope_freq_scale: f32,
    yarn_ext_factor: f32,
    yarn_attn_factor: f32,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,
    yarn_orig_ctx: u32,
    cb_eval: *const c_void,
    cb_eval_user_data: *mut c_void,
    type_k: i32,
    type_v: i32,
    moe_cache_size: usize,
    moe_cache_cpu_share: f32,
    abort_callback: *const c_void,
    abort_callback_data: *mut c_void,
    embeddings: bool,
    offload_kqv: bool,
    no_perf: bool,
    op_offload: bool,
    swa_full: bool,
    kv_unified: bool,
    samplers: *mut c_void,
    n_samplers: usize,
    ctx_other: *mut c_void,
}

#[repr(C)]
struct LlamaBatch {
    n_tokens: i32,
    token: *mut i32,
    embd: *mut f32,
    pos: *mut i32,
    n_seq_id: *mut i32,
    seq_id: *mut *mut i32,
    logits: *mut i8,
}

#[repr(C)]
struct LlamaSamplerChainParams {
    no_perf: bool,
}

#[repr(C)]
struct LlamaSamplerSeqConfig {
    seq_id: i32,
    sampler: *mut c_void,
}

type ModelParamsFn = unsafe extern "C" fn() -> LlamaModelParams;
type ContextParamsFn = unsafe extern "C" fn() -> LlamaContextParams;
type LoadFn = unsafe extern "C" fn(*const c_char, LlamaModelParams) -> *mut c_void;
type InitFn = unsafe extern "C" fn(*mut c_void, LlamaContextParams) -> *mut c_void;
type BatchFn = unsafe extern "C" fn(*mut i32, i32) -> LlamaBatch;
type DecodeFn = unsafe extern "C" fn(*mut c_void, LlamaBatch) -> i32;
type SamplerChainParamsFn = unsafe extern "C" fn() -> LlamaSamplerChainParams;
type SamplerChainInitFn = unsafe extern "C" fn(LlamaSamplerChainParams) -> *mut c_void;
type SamplerInitFn = unsafe extern "C" fn() -> *mut c_void;
type SamplerChainAddFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
type SamplerFreeFn = unsafe extern "C" fn(*mut c_void);
type SampledTokenFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;

struct Symbols {
    #[cfg(windows)]
    backend_load: unsafe extern "C" fn(*const c_char) -> bool,
    #[cfg(not(windows))]
    backend_load_all_from_path: unsafe extern "C" fn(*const c_char),
    backend_init: unsafe extern "C" fn(),
    model_default_params: ModelParamsFn,
    model_load: LoadFn,
    model_free: unsafe extern "C" fn(*mut c_void),
    context_default_params: ContextParamsFn,
    init: InitFn,
    free: unsafe extern "C" fn(*mut c_void),
    batch_one: BatchFn,
    decode: DecodeFn,
    sampler_chain_default_params: SamplerChainParamsFn,
    sampler_chain_init: SamplerChainInitFn,
    sampler_chain_add: SamplerChainAddFn,
    sampler_init_greedy: SamplerInitFn,
    sampler_free: SamplerFreeFn,
    sampled_token: SampledTokenFn,
    memory: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    seq_rm: unsafe extern "C" fn(*mut c_void, i32, i32, i32) -> bool,
    // Last field: the pointers above die with the libraries, which unload after them.
    _libs: Vec<libloading::Library>,
}

unsafe impl Send for Symbols {}
unsafe impl Sync for Symbols {}

impl Symbols {
    /// Loads `dll` and the ggml libraries next to it, in `dir`.
    fn load(dll: &Path, dir: &Path, kind: Kind) -> Result<Self> {
        // SAFETY: the libraries are kept alive by `Self::_libs` for every symbol below.
        unsafe {
            // The same preload as the ggml trunk's: the CUDA runtime if the package carries
            // one, `ggml-base` and `ggml`. `llama` goes last, as it imports them.
            let mut libs = preload(dir, kind)?;
            libs.push(open_library(dll).with_context(|| format!("loading {}", dll.display()))?);
            let n = libs.len();
            let (ggml, lib) = (&libs[n - 2], &libs[n - 1]);
            Ok(Self {
                #[cfg(windows)]
                backend_load: sym(ggml, b"ggml_backend_load\0")?,
                #[cfg(not(windows))]
                backend_load_all_from_path: sym(ggml, b"ggml_backend_load_all_from_path\0")?,
                backend_init: sym(lib, b"llama_backend_init\0")?,
                model_default_params: sym(lib, b"llama_model_default_params\0")?,
                model_load: sym(lib, b"llama_model_load_from_file\0")?,
                model_free: sym(lib, b"llama_model_free\0")?,
                context_default_params: sym(lib, b"llama_context_default_params\0")?,
                init: sym(lib, b"llama_init_from_model\0")?,
                free: sym(lib, b"llama_free\0")?,
                batch_one: sym(lib, b"llama_batch_get_one\0")?,
                decode: sym(lib, b"llama_decode\0")?,
                sampler_chain_default_params: sym(lib, b"llama_sampler_chain_default_params\0")?,
                sampler_chain_init: sym(lib, b"llama_sampler_chain_init\0")?,
                sampler_chain_add: sym(lib, b"llama_sampler_chain_add\0")?,
                sampler_init_greedy: sym(lib, b"llama_sampler_init_greedy\0")?,
                sampler_free: sym(lib, b"llama_sampler_free\0")?,
                sampled_token: sym(lib, b"llama_get_sampled_token_ith\0")?,
                memory: sym(lib, b"llama_get_memory\0")?,
                seq_rm: sym(lib, b"llama_memory_seq_rm\0")?,
                _libs: libs,
            })
        }
    }
}

/// Loads the library and binds its symbols, so a package that is on disk but does not
/// link (a missing CUDA DLL) is an error now, not at the first turn.
pub fn check() -> Result<()> {
    symbols().map(drop)
}

/// Looks up `name` in `lib`.
///
/// # Safety
/// `T` is the symbol's signature, and the pointer is not used after `lib` is unloaded.
pub(crate) unsafe fn sym<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Result<T> {
    let s: libloading::Symbol<'_, T> = unsafe { lib.get(name) }
        .with_context(|| format!("llama.cpp lacks {}", String::from_utf8_lossy(name)))?;
    Ok(*s)
}

pub(crate) fn c_path(path: &Path) -> Result<CString> {
    CString::new(path.to_string_lossy().as_bytes()).context("path contains a NUL byte")
}

static SYMBOLS: OnceLock<Arc<Symbols>> = OnceLock::new();

fn symbols() -> Result<Arc<Symbols>> {
    if let Some(lib) = SYMBOLS.get() {
        return Ok(lib.clone());
    }
    let dll = dll_path();
    let dir = crate::backends::cuda_dir();
    let kind = Kind::in_dir(&dir);
    let lib = Arc::new(Symbols::load(&dll, &dir, kind)?);
    // SAFETY: the libraries are alive (held by `lib`) and every path is a valid C string.
    unsafe {
        register_backends(&lib, &dir, kind)?;
        (lib.backend_init)();
    }
    let _ = SYMBOLS.set(lib.clone());
    Ok(lib)
}

/// Registers the ggml backends of `dir`. On Windows only the pinned ones, by absolute path
/// (as the ggml trunk does): `load_all_from_path` would obey `GGML_BACKEND_PATH` and take
/// whatever DLL is in the folder, such as the `ggml-rpc` of a build of the user's own.
///
/// # Safety
/// The libraries of `lib` are loaded.
#[cfg_attr(not(windows), allow(unused_variables))]
unsafe fn register_backends(lib: &Symbols, dir: &Path, kind: Kind) -> Result<()> {
    #[cfg(windows)]
    {
        // The first is the graphics backend of the package in `dir`: without it the model
        // would be computed on the CPU and reported as llama.cpp's speed.
        for (i, name) in iamule_model::ggml::backend_libs(kind)
            .into_iter()
            .enumerate()
        {
            let path = c_path(&dir.join(name))?;
            let registered = unsafe { (lib.backend_load)(path.as_ptr()) };
            // A CPU variant this machine cannot run simply does not register.
            ensure!(
                registered || i != 0,
                "llama.cpp could not register its {} backend ({name} in {}): it would compute on the CPU",
                kind.name(),
                dir.display()
            );
        }
    }
    #[cfg(not(windows))]
    {
        unsafe { (lib.backend_load_all_from_path)(c_path(dir)?.as_ptr()) };
    }
    Ok(())
}

/// Tokens one `llama_decode` call takes (`n_batch`): more aborts the whole process.
const N_BATCH: usize = 2048;

/// Tokens one `llama_decode` call computes at a time (`n_ubatch`) in a bench run: the most
/// the compute buffer takes of the GPU, and the fastest prefill.
const BENCH_UBATCH: u32 = 512;

/// The same for the sessions of a node that answers whole turns: its GPU holds candle's copy of
/// the weights too, and a session takes ~600 MiB of compute buffer at 512 (~4B) against a
/// fraction at 128. Decoding one token at a time is the same; a long prompt goes in more steps.
pub const SERVED_UBATCH: u32 = 128;

/// Positions of a context are padded to this many by llama.cpp.
const CONTEXT_STEP: usize = 256;

/// Positions a turn's context grows by.
const TURN_STEP: usize = 1024;

/// One GPU, one ggml CUDA backend: creating, freeing and decoding with contexts never
/// run from two threads at once.
static DECODING: Mutex<()> = Mutex::new(());

fn decoding() -> MutexGuard<'static, ()> {
    DECODING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Positions the context of a served turn gets: the turn's `until` and the lookup slack,
/// in steps of 1024, and never past what the model holds (`max_positions`).
pub fn context_for_turn(until: usize, lookup: usize, max_positions: usize) -> u32 {
    let wanted = (until + 2 * lookup).div_ceil(TURN_STEP) * TURN_STEP;
    wanted.min(max_positions.div_ceil(CONTEXT_STEP) * CONTEXT_STEP) as u32
}

/// The consecutive ranges of at most `most` items that cover `len` items.
fn batches(len: usize, most: usize) -> Vec<Range<usize>> {
    (0..len)
        .step_by(most)
        .map(|start| start..(start + most).min(len))
        .collect()
}

/// The weights of one model in llama.cpp, shared by its sessions.
pub struct LlamaModel {
    lib: Arc<Symbols>,
    model: *mut c_void,
}

// SAFETY: llama.cpp models are read-only once loaded; every call that touches the GPU
// goes through `DECODING`.
unsafe impl Send for LlamaModel {}
unsafe impl Sync for LlamaModel {}

impl LlamaModel {
    pub fn load(path: &Path) -> Result<Arc<Self>> {
        let lib = symbols()?;
        let name = CString::new(path.to_string_lossy().as_bytes())
            .context("model path contains a NUL byte")?;
        let _gpu = decoding();
        // SAFETY: `name` is a valid C string and `lib` is loaded.
        let model = unsafe {
            let mut mparams = (lib.model_default_params)();
            mparams.n_gpu_layers = gpu_layers(std::env::var("IAMULE_GPU_LAYERS").ok().as_deref())?;
            (lib.model_load)(name.as_ptr(), mparams)
        };
        ensure!(
            !model.is_null(),
            "llama.cpp could not load {}",
            path.display()
        );
        Ok(Arc::new(Self { lib, model }))
    }

    /// A conversation of its own, with room for `n_ctx` positions, computing `n_ubatch`
    /// tokens at a time.
    pub fn session(self: &Arc<Self>, n_ctx: u32, n_ubatch: u32) -> Result<LlamaSession> {
        Ok(LlamaSession {
            ctx: LlamaContext::new(self, n_ctx, n_ubatch)?,
            model: self.clone(),
            n_ctx,
            n_ubatch,
            held: Vec::new(),
        })
    }
}

impl Drop for LlamaModel {
    fn drop(&mut self) {
        let _gpu = decoding();
        // SAFETY: the sessions (and their contexts) hold an `Arc` of this model, so none is left.
        unsafe { (self.lib.model_free)(self.model) };
    }
}

/// A llama.cpp context with its greedy sampler.
struct LlamaContext {
    lib: Arc<Symbols>,
    ctx: *mut c_void,
    _sampler_config: Box<LlamaSamplerSeqConfig>,
    sampler: *mut c_void,
}

impl LlamaContext {
    fn new(model: &LlamaModel, n_ctx: u32, n_ubatch: u32) -> Result<Self> {
        let lib = model.lib.clone();
        let _gpu = decoding();
        // SAFETY: the model is loaded; the sampler config is boxed, so the pointer the
        // context keeps stays valid as long as `Self`.
        unsafe {
            // A greedy chain attached to the context lets llama.cpp put the
            // argmax inside the CUDA graph, so each step returns the token
            // instead of copying 150k logits back to the CPU.
            let sampler = (lib.sampler_chain_init)((lib.sampler_chain_default_params)());
            ensure!(!sampler.is_null(), "llama.cpp could not create a sampler");
            let greedy = (lib.sampler_init_greedy)();
            if greedy.is_null() {
                (lib.sampler_free)(sampler);
                bail!("llama.cpp could not create a greedy sampler");
            }
            (lib.sampler_chain_add)(sampler, greedy);
            let mut config = Box::new(LlamaSamplerSeqConfig { seq_id: 0, sampler });
            let mut cparams = (lib.context_default_params)();
            // llama.cpp pads the requested context to a multiple of 256.
            cparams.n_ctx = n_ctx;
            cparams.n_batch = N_BATCH as u32;
            cparams.n_ubatch = n_ubatch;
            // A verification call asks for one sampled output per draft row,
            // and the backend sampler only allows one per sequence by default.
            // `ROWWISE_MAX` is the largest call the shared generate loops send.
            cparams.n_outputs_max_per_seq = ROWWISE_MAX as u32;
            cparams.no_perf = true;
            cparams.samplers = (&mut *config) as *mut LlamaSamplerSeqConfig as *mut c_void;
            cparams.n_samplers = 1;
            let ctx = (lib.init)(model.model, cparams);
            if ctx.is_null() {
                drop(config);
                (lib.sampler_free)(sampler);
                bail!("llama.cpp could not create a context of {n_ctx} positions");
            }
            Ok(Self {
                lib,
                ctx,
                _sampler_config: config,
                sampler,
            })
        }
    }
}

impl Drop for LlamaContext {
    fn drop(&mut self) {
        let _gpu = decoding();
        // SAFETY: both pointers are live and owned by `self`.
        unsafe {
            (self.lib.free)(self.ctx);
            (self.lib.sampler_free)(self.sampler);
        }
    }
}

/// A greedy decoder for one conversation: a context and KV cache over shared weights.
/// `held` are the tokens its KV cache has, in position order.
pub struct LlamaSession {
    // Before `model`: the context goes first.
    ctx: LlamaContext,
    model: Arc<LlamaModel>,
    n_ctx: u32,
    n_ubatch: u32,
    held: Vec<u32>,
}

// SAFETY: a session is used by one thread at a time; GPU calls go through `DECODING`.
unsafe impl Send for LlamaSession {}

impl LlamaSession {
    /// Loads the model at `path` and opens a session of `n_ctx` positions on it.
    pub fn new(path: &Path, n_ctx: u32) -> Result<Self> {
        LlamaModel::load(path)?.session(n_ctx, BENCH_UBATCH)
    }

    pub fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    /// Makes room for `positions`: a bigger context, and the tokens it held decoded again.
    pub fn reserve(&mut self, positions: usize) -> Result<()> {
        if positions <= self.n_ctx as usize {
            return Ok(());
        }
        let n_ctx = u32::try_from(positions).context("too many positions for llama.cpp")?;
        self.ctx = LlamaContext::new(&self.model, n_ctx, self.n_ubatch)?;
        self.n_ctx = n_ctx;
        let held = std::mem::take(&mut self.held);
        self.feed(&held, 0, false)?;
        Ok(())
    }

    /// `GreedyLm::argmax` for a conversation whose tokens before `offset` are `before`:
    /// what the KV cache lacks of `before` is decoded first.
    pub fn argmax_after(
        &mut self,
        before: &[u32],
        tokens: &[u32],
        offset: usize,
    ) -> Result<Vec<u32>> {
        ensure!(
            before.len() == offset,
            "llama.cpp got {} tokens before position {offset}",
            before.len()
        );
        let shared = common_prefix(&self.held, before);
        self.roll_back(shared)?;
        if shared < offset {
            self.feed(&before[shared..], shared, false)?;
        }
        self.decode(tokens, offset)
    }

    /// Drops the KV cache from position `to` on. A model that cannot undo part of its cache
    /// loses all of it and gets the first `to` tokens again.
    fn roll_back(&mut self, to: usize) -> Result<()> {
        if to >= self.held.len() {
            return Ok(());
        }
        let gpu = decoding();
        // SAFETY: the context is live.
        let undone = unsafe {
            let mem = (self.model.lib.memory)(self.ctx.ctx);
            ensure!(!mem.is_null(), "llama.cpp context has no KV cache");
            let undone = (self.model.lib.seq_rm)(mem, 0, to as i32, -1);
            if !undone {
                ensure!(
                    (self.model.lib.seq_rm)(mem, 0, -1, -1),
                    "llama.cpp could not roll back its KV cache"
                );
            }
            undone
        };
        drop(gpu);
        if undone {
            self.held.truncate(to);
        } else {
            let keep = self.held[..to].to_vec();
            self.held.clear();
            self.feed(&keep, 0, false)?;
        }
        Ok(())
    }

    fn decode(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
        ensure!(!tokens.is_empty(), "llama.cpp needs at least one token");
        ensure_fits(self.n_ctx, offset, tokens.len())?;
        // A new generation (offset 0) replays its prompt from scratch, as the candle
        // stages do, and a lookup call that rejects rows rolls back to the last accepted
        // one: drop the KV cache from `offset` on.
        self.roll_back(offset)?;
        ensure!(
            offset == self.held.len(),
            "llama.cpp got position {offset} with {cached} cached",
            cached = self.held.len()
        );
        // Only the caller of a verification batch reads every row; a prompt or a
        // single-token step needs just the last one. Computing fewer logits saves a
        // matmul per skipped token.
        let all_rows = offset != 0 && tokens.len() > 1;
        self.feed(tokens, offset, all_rows)
    }

    /// Decodes `tokens` at `offset` (the end of the cache), in batches, and returns the
    /// sampled token after each: of every row if `all_rows` and the call is a short one,
    /// else of the last only, after zeros.
    fn feed(&mut self, tokens: &[u32], offset: usize, all_rows: bool) -> Result<Vec<u32>> {
        let all_rows = all_rows && tokens.len() <= ROWWISE_MAX;
        let mut out = vec![0; tokens.len()];
        let _gpu = decoding();
        for range in batches(tokens.len(), N_BATCH) {
            let last = range.end == tokens.len();
            let mut ids: Vec<i32> = tokens[range.clone()].iter().map(|&t| t as i32).collect();
            // Every batch computes its last row, so the backend sampler always has output.
            let mut logits: Vec<i8> = (0..ids.len())
                .map(|i| i8::from((all_rows && last) || i + 1 == ids.len()))
                .collect();
            // SAFETY: `ids` and `logits` outlive the call; the context is live.
            unsafe {
                let mut batch = (self.model.lib.batch_one)(ids.as_mut_ptr(), ids.len() as i32);
                batch.logits = logits.as_mut_ptr();
                let status = (self.model.lib.decode)(self.ctx.ctx, batch);
                ensure!(status == 0, "llama_decode failed with status {status}");
                if last {
                    for (i, wanted) in logits.iter().enumerate() {
                        if *wanted == 0 {
                            continue;
                        }
                        let token = (self.model.lib.sampled_token)(self.ctx.ctx, i as i32);
                        let row = range.start + i;
                        ensure!(token >= 0, "llama.cpp could not sample output {row}");
                        out[row] = token as u32;
                    }
                }
            }
            self.held.truncate(offset + range.start);
            self.held.extend_from_slice(&tokens[range]);
        }
        Ok(out)
    }
}

impl GreedyLm for LlamaSession {
    async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
        self.decode(tokens, offset)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{D, Device};
    use iamule_model::{GenStats, GgufFile, ModelConfig, NoExperts, Stage, StageSpec, generate};
    use tokenizers::Tokenizer;

    use super::*;
    use crate::client::tokenize;
    use crate::models::{ModelId, test_models_dir};

    #[test]
    fn gpu_layers_default_to_all_and_come_from_the_variable() {
        assert_eq!(gpu_layers(None).unwrap(), 99);
        assert_eq!(gpu_layers(Some(" 12 ")).unwrap(), 12);
        assert_eq!(gpu_layers(Some("0")).unwrap(), 0);
        for bad in ["", "all", "-1", "1.5"] {
            let err = gpu_layers(Some(bad)).unwrap_err().to_string();
            assert!(err.contains("IAMULE_GPU_LAYERS"), "{err}");
        }
    }

    #[test]
    fn the_context_covers_prompt_and_answer() {
        // The canonical run: 6 prompt tokens, 48 generated, no lookup.
        assert_eq!(context_for(6, 48, 0), 54);
        // A lookup call checks up to `lookup` drafted rows past the answer, and as many
        // again are kept as slack.
        assert_eq!(context_for(100, 300, 15), 430);
    }

    #[test]
    fn a_library_that_does_not_load_is_an_error() {
        let dir = std::env::temp_dir().join("iamule-no-llama-package");
        let kind = Kind::in_dir(&dir);
        assert!(Symbols::load(&dir.join(LLAMA_LIB), &dir, kind).is_err());
    }

    /// The pinned `llama.dll` (`IAMULE_LLAMA_DLL`) exports every symbol this
    /// module binds.
    #[test]
    #[ignore = "needs IAMULE_LLAMA_DLL"]
    fn the_pinned_llama_dll_binds_every_symbol() {
        symbols().expect("every bound llama_* symbol resolves");
    }

    /// GLM-4.5-Air cut to its first four blocks (`make_glm45_air_fixture`)
    /// against llama.cpp b12835 on the same file: both read the grouped-query
    /// attention with its biases, the partial RoPE (64 of 128) and the norm after
    /// the attention residual, and must pick the same greedy tokens. Run with
    /// `IAMULE_LLAMA_DLL` pointing at the `llama.dll` of the verified b12835 zip.
    /// Four blocks are very sensitive to rounding (and to a router near-tie),
    /// so the bounds are loose: the first token agrees in at least five of the
    /// six prompts and two prompts agree on all eight tokens. Measured on
    /// 3-dic-2026: first token 5/6, prefixes of 0, 5, 7, 1, 8 and 8 tokens. A
    /// misread RoPE, bias or norm moves every prompt, not one (see
    /// `glm_first4_matches_llama_cpp`).
    #[test]
    #[ignore = "needs GLM-4.5-Air-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn glm45_air_first4_matches_llama_cpp() {
        agree_with_llama_cpp("GLM-4.5-Air-first4.gguf", ModelId::Glm45Air, GLM_PROMPTS);
    }

    /// The six prompts the GLM family shares against llama.cpp (chat turns in
    /// the GLM template, one bare sentence, one code fragment).
    const GLM_PROMPTS: [&str; 6] = [
        "[gMASK]<sop><|user|>Hola<|assistant|>
<think></think>",
        "[gMASK]<sop><|user|>What is the capital of France?<|assistant|>
<think></think>",
        "The quick brown fox jumps over the lazy dog and",
        "[gMASK]<sop><|user|>Write one sentence about the sea.<|assistant|>
<think></think>",
        "[gMASK]<sop><|user|>2+2=<|assistant|>
<think></think>",
        "def fib(n):
    if n < 2:
        return n
    return",
    ];

    /// Prompts of at least 24 tokens, so the sparse (DSA) selection of the
    /// top-k 8 cut picks among more pools than it keeps.
    const GLM53_LONG_PROMPTS: [&str; 6] = [
        "[gMASK]<sop><|user|>Write a short paragraph about the history of the Roman empire, its legions and its long stone roads across Europe.<|assistant|>
<think></think>",
        "[gMASK]<sop><|user|>Explain in simple words how a refrigerator keeps all the food inside it cold during the hot summer.<|assistant|>
<think></think>",
        "The quick brown fox jumps over the lazy dog while the cat sleeps on the warm windowsill near the old wooden door and",
        "[gMASK]<sop><|user|>List three reasons why people should read books every day, and give one example each.<|assistant|>
<think></think>",
        "[gMASK]<sop><|user|>Translate to Spanish: the weather is very nice today and we are going to the beach.<|assistant|>
<think></think>",
        "def fib(n):
    # return the n-th Fibonacci number using a loop and two accumulators
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return",
    ];

    /// GLM-5.3-Flash cut to its first four blocks (`make_glm53_fixture`: three
    /// KDA blocks and one DSA block, the DSA one seeing every position) against
    /// llama.cpp b13004 on the same file. Loose bounds, like the other cuts.
    /// Measured on 14-dic-2026 (b13004, CPU): first token 6/6, whole answer 5/6; the
    /// one divergence (4th token of the capital-of-France prompt) follows a first
    /// step whose top-1 and top-2 differ by 0.0685 in probability.
    #[test]
    #[ignore = "needs GLM-5.3-Flash-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn glm53_first4_matches_llama_cpp() {
        agree_on(
            "GLM-5.3-Flash-first4.gguf",
            crate::models::GLM53_FLASH_TOKENIZER.name,
            GLM_PROMPTS,
            5,
            2,
            0,
        );
    }

    /// Same cut with `indexer.top_k` lowered to 8 (`-topk8`): over 24-token
    /// prompts the indexer must choose which pools the DSA block attends to.
    /// Measured on 14-dic-2026 (b13004, CPU): first token 6/6, whole answer 4/6.
    #[test]
    #[ignore = "needs GLM-5.3-Flash-first4-topk8.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn glm53_first4_sparse_selection_matches_llama_cpp() {
        agree_on(
            "GLM-5.3-Flash-first4-topk8.gguf",
            crate::models::GLM53_FLASH_TOKENIZER.name,
            GLM53_LONG_PROMPTS,
            5,
            2,
            24,
        );
    }

    /// The symbols of llama.cpp's NextN / extended-batch API (b13004, `llama.h`) that
    /// the parity test needs and the engine does not bind: the production engine must
    /// not depend on them (b12835 lacks some), so they live here and are resolved from
    /// the pinned DLL on their own.
    struct NextnApi {
        set_embeddings_nextn: unsafe extern "C" fn(*mut c_void, bool, bool),
        embeddings_nextn_ith: unsafe extern "C" fn(*mut c_void, i32) -> *mut f32,
        batch_init: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        batch_free: unsafe extern "C" fn(*mut c_void),
        batch_add_token: unsafe extern "C" fn(*mut c_void, i32, i32) -> i32,
        set_embd_state: unsafe extern "C" fn(*mut c_void, i32, LlamaEmbd) -> bool,
        set_output_logits: unsafe extern "C" fn(*mut c_void, i32, bool) -> bool,
        set_pos: unsafe extern "C" fn(*mut c_void, i32, *const i32) -> bool,
        process: unsafe extern "C" fn(*mut c_void, i32, *mut c_void) -> i32,
        logits_ith: unsafe extern "C" fn(*mut c_void, i32) -> *mut f32,
        model_n_embd: unsafe extern "C" fn(*const c_void) -> i32,
        model_vocab: unsafe extern "C" fn(*const c_void) -> *const c_void,
        vocab_n_tokens: unsafe extern "C" fn(*const c_void) -> i32,
        // Last field: the pointers above die with the library.
        _lib: libloading::Library,
    }

    /// `struct llama_embd`: `n_rows` rows of `n_embd` floats at `data`.
    #[repr(C)]
    struct LlamaEmbd {
        data: *const f32,
        n_rows: usize,
        n_embd: usize,
    }

    /// `LLAMA_CONTEXT_TYPE_MTP` and `LLAMA_PROCESS_TYPE_DECODE`.
    const CONTEXT_TYPE_MTP: i32 = 1;
    const PROCESS_TYPE_DECODE: i32 = 1;

    impl NextnApi {
        fn load() -> Result<Self> {
            // The engine's own handle (and the ggml libraries it preloaded) is alive:
            // opening the DLL again only adds a reference.
            symbols()?;
            // SAFETY: the pinned DLL and each symbol, declared as in `llama.h` of b13004,
            // are used only while `_lib` is alive.
            unsafe {
                let lib = open_library(&dll_path())?;
                macro_rules! sym {
                    ($name:literal) => {
                        *lib.get(concat!($name, "\0").as_bytes())
                            .with_context(|| format!("llama.cpp lacks {}", $name))?
                    };
                }
                Ok(Self {
                    set_embeddings_nextn: sym!("llama_set_embeddings_nextn"),
                    embeddings_nextn_ith: sym!("llama_get_embeddings_nextn_ith"),
                    batch_init: sym!("llama_batch_ext_init"),
                    batch_free: sym!("llama_batch_ext_free"),
                    batch_add_token: sym!("llama_batch_ext_add_token"),
                    set_embd_state: sym!("llama_batch_ext_set_embd_state"),
                    set_output_logits: sym!("llama_batch_ext_set_output_logits"),
                    set_pos: sym!("llama_batch_ext_set_pos"),
                    process: sym!("llama_process"),
                    logits_ith: sym!("llama_get_logits_ith"),
                    model_n_embd: sym!("llama_model_n_embd"),
                    model_vocab: sym!("llama_model_get_vocab"),
                    vocab_n_tokens: sym!("llama_vocab_n_tokens"),
                    _lib: lib,
                })
            }
        }
    }

    /// llama.cpp's NextN draft for each `(prompt, next)`: the trunk decodes the prompt
    /// and gives its state (`h_nextn`, after the final norm) for every position; the
    /// MTP context then reads each position's state with the token that follows it
    /// (the prompt's own, and `next` after the last one) and its logits at the last
    /// position say which token comes after `next`. Greedy, on the model's own file.
    fn llama_nextn_drafts(path: &Path, prompts: &[(Vec<u32>, u32)]) -> Result<Vec<u32>> {
        let (lib, api) = (symbols()?, NextnApi::load()?);
        let name = CString::new(path.to_string_lossy().as_bytes())?;
        // SAFETY: the calls follow `llama.h`: every object is freed after what depends
        // on it, and the rows handed to the batch outlive `llama_process`.
        unsafe {
            let mut mparams = (lib.model_default_params)();
            mparams.n_gpu_layers = gpu_layers(std::env::var("IAMULE_GPU_LAYERS").ok().as_deref())?;
            mparams.load_mtp = true;
            let model = (lib.model_load)(name.as_ptr(), mparams);
            ensure!(
                !model.is_null(),
                "llama.cpp could not load {}",
                path.display()
            );
            let n_embd = (api.model_n_embd)(model) as usize;
            let n_vocab = (api.vocab_n_tokens)((api.model_vocab)(model)) as usize;
            let mut drafts = Vec::new();
            for (ids, next) in prompts {
                let context = |mtp: bool, other: *mut c_void| {
                    let mut params = (lib.context_default_params)();
                    params.n_ctx = 256;
                    params.n_batch = 512;
                    params.n_ubatch = 512;
                    params.no_perf = true;
                    if mtp {
                        params.ctx_type = CONTEXT_TYPE_MTP;
                        params.ctx_other = other;
                    }
                    (lib.init)(model, params)
                };
                let trunk = context(false, std::ptr::null_mut());
                ensure!(
                    !trunk.is_null(),
                    "llama.cpp could not create the trunk context"
                );
                (api.set_embeddings_nextn)(trunk, true, false);
                let mut tokens: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
                let status = (lib.decode)(
                    trunk,
                    (lib.batch_one)(tokens.as_mut_ptr(), tokens.len() as i32),
                );
                ensure!(
                    status == 0,
                    "the trunk's llama_decode failed with status {status}"
                );
                let states: Vec<Vec<f32>> = (0..ids.len())
                    .map(|i| {
                        let row = (api.embeddings_nextn_ith)(trunk, i as i32);
                        assert!(!row.is_null(), "no NextN state for position {i}");
                        std::slice::from_raw_parts(row, n_embd).to_vec()
                    })
                    .collect();

                let mtp = context(true, trunk);
                ensure!(!mtp.is_null(), "llama.cpp could not create the MTP context");
                let batch = (api.batch_init)(mtp);
                for (i, state) in states.iter().enumerate() {
                    let token = ids.get(i + 1).copied().unwrap_or(*next);
                    let at = (api.batch_add_token)(batch, 0, token as i32);
                    ensure!(at >= 0, "llama_batch_ext_add_token failed with {at}");
                    let embd = LlamaEmbd {
                        data: state.as_ptr(),
                        n_rows: 1,
                        n_embd,
                    };
                    ensure!(
                        (api.set_embd_state)(batch, at, embd),
                        "the MTP context takes no state"
                    );
                    let position = i as i32;
                    ensure!(
                        (api.set_pos)(batch, at, &position),
                        "llama_batch_ext_set_pos failed"
                    );
                    (api.set_output_logits)(batch, at, i + 1 == states.len());
                }
                let status = (api.process)(mtp, PROCESS_TYPE_DECODE, batch);
                ensure!(
                    status == 0,
                    "the MTP's llama_process failed with status {status}"
                );
                let logits = (api.logits_ith)(mtp, -1);
                ensure!(!logits.is_null(), "the MTP context gave no logits");
                let logits = std::slice::from_raw_parts(logits, n_vocab);
                let best = (0..n_vocab)
                    .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                    .unwrap();
                drafts.push(best as u32);
                (api.batch_free)(batch);
                (lib.free)(mtp);
                (lib.free)(trunk);
            }
            (lib.model_free)(model);
            Ok(drafts)
        }
    }

    /// The NextN block of GLM-5.3-Flash on the cut `make_glm53_nextn_fixture` writes, against
    /// llama.cpp b13004 on the same file: the trunk of four blocks gives its normed state
    /// for every prompt position, the NextN block reads them with the tokens that follow,
    /// and both engines must draft the same token after the prompt and the token the
    /// trunk chose. Run on the CPU. Not measured yet: the shards that hold the NextN
    /// block (5 and 6) were still downloading when it was written.
    #[test]
    #[ignore = "needs GLM-5.3-Flash-first4-nextn.gguf in IAMULE_TEST_MODEL's folder and IAMULE_LLAMA_DLL (b13004)"]
    fn glm53_first4_nextn_drafts_match_llama_cpp() {
        use iamule_model::{HiddenDraft, Mtp, MtpDraft};
        use std::sync::Arc;

        let dir = test_models_dir();
        let path = dir.join("GLM-5.3-Flash-first4-nextn.gguf");
        let tokenizer =
            Tokenizer::from_file(dir.join(crate::models::GLM53_FLASH_TOKENIZER.name)).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        assert_eq!((config.num_layers, config.nextn_layers), (4, 1));
        // candle first, dropped before `llama.dll` loads the same file.
        let stage = Arc::new(
            Stage::load(
                &mut GgufFile::open(&path).unwrap(),
                StageSpec::full(&config),
                &Device::Cpu,
            )
            .unwrap(),
        );
        let mtp = Arc::new(
            Mtp::load_nextn(&mut GgufFile::open(&path).unwrap(), &config, &Device::Cpu).unwrap(),
        );
        let (mut inputs, mut candle) = (Vec::new(), Vec::new());
        for text in GLM_PROMPTS {
            let ids = tokenize(&tokenizer, text).unwrap();
            let wide = stage
                .forward(
                    &stage.embed(&ids).unwrap(),
                    0,
                    &mut stage.new_cache(),
                    &NoExperts,
                )
                .unwrap();
            let next = *stage.predict(&wide).unwrap().last().unwrap();
            let mut draft = MtpDraft::new(mtp.clone(), stage.clone());
            draft.absorb(0, &wide, &ids[1..]).unwrap();
            let drafted = draft.propose(ids.len() - 1, next, 1).unwrap()[0];
            candle.push(drafted);
            inputs.push((ids, next));
        }
        drop((stage, mtp));
        let llama = llama_nextn_drafts(&path, &inputs).unwrap();
        let agree = candle.iter().zip(&llama).filter(|(a, b)| a == b).count();
        println!("candle {candle:?}\nllama  {llama:?}\nagree {agree}/6");
        assert!(agree >= 5, "the NextN drafts agree in {agree} of 6 prompts");
    }

    /// The six prompts Qwen3.5, Qwen3.6 and Qwen3.8 share against llama.cpp:
    /// two chat turns, one bare sentence, one request, one sum and one code
    /// fragment.
    const QWEN35_PROMPTS: [&str; 6] = [
        "<|im_start|>user
Hola<|im_end|>
<|im_start|>assistant
<think>

</think>

",
        "<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
<think>

</think>

",
        "The quick brown fox jumps over the lazy dog and",
        "<|im_start|>user
Write one sentence about the sea.<|im_end|>
<|im_start|>assistant
<think>

</think>

",
        "<|im_start|>user
2+2=<|im_end|>
<|im_start|>assistant
<think>

</think>

",
        "def fib(n):
    if n < 2:
        return n
    return",
    ];

    /// The six Qwen3.5 prompts rendered with Inkling's `chat_template.jinja`.
    /// Chat turns carry the default thinking-effort line (0.9). The bare
    /// sentence and the code fragment stay bare.
    const INKLING_PROMPTS: [&str; 6] = [
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>Hola<|end_message|>",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>What is the capital of France?<|end_message|>",
        "The quick brown fox jumps over the lazy dog and",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>Write one sentence about the sea.<|end_message|>",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>2+2=<|end_message|>",
        "def fib(n):\n    if n < 2:\n        return n\n    return",
    ];

    /// MiniCPM5-15B-A2.5B cut to its first four blocks (`make_minicpm5_fixture`:
    /// one dense and three with gated attention and MoE) against llama.cpp b13004
    /// on the same file. Chat prompts include `<s>` (bos_token) like
    /// `chat_template.jinja` and `client::chat_prompt`. The first greedy token
    /// agrees in four of six prompts; two chat prompts still diverge on step one
    /// while the greedy stream then lines up for several steps. The full
    /// eight-token answer agrees in two prompts (Hola and France); later tokens
    /// diverge elsewhere when the router MoE is near a tie or top-1/top-2
    /// probabilities are close (e.g. def fib gap 0,0338). Measured 5-dic-2026
    /// with b13004 CUDA: prefixes 8, 8, 3, 0, 0 and 5 tokens.
    #[test]
    #[ignore = "needs MiniCPM5-15B-A2.5B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn minicpm5_first4_matches_llama_cpp() {
        agree_with_llama_cpp_bounds(
            "MiniCPM5-15B-A2.5B-first4.gguf",
            ModelId::MiniCpm5_15bA2_5b,
            [
                "<s><|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think>\n",
                "<s><|im_start|>user\nWhat is the capital of France?<|im_end|>\n\
                 <|im_start|>assistant\n<think>\n",
                "The quick brown fox jumps over the lazy dog and",
                "<s><|im_start|>user\nWrite one sentence about the sea.<|im_end|>\n\
                 <|im_start|>assistant\n<think>\n",
                "<s><|im_start|>user\n2+2=<|im_end|>\n<|im_start|>assistant\n<think>\n",
                "def fib(n):\n    if n < 2:\n        return n\n    return",
            ],
            4,
            2,
        );
    }

    /// Inkling-2-Mini cut to blocks 0, 5, 6 and 11 (`make_inkling2_fixture`:
    /// core 2..4, three passes, global attention on 1 and 3) against llama.cpp
    /// b13004 on the same file. A wrong loop schedule, convolution or router
    /// moves every prompt. Measured: first token 6/6, prefixes [5, 6, 5, 8, 5, 1]
    /// of 8 tokens. A four-block cut has a flat distribution (top-1 minus top-2
    /// of 0.15-0.25), so a later token can flip on rounding alone: the bounds
    /// are first token 5/6 and one prompt whole. The whole-model test is the
    /// real check.
    #[test]
    #[ignore = "needs Inkling-2-Mini-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn inkling2_first4_matches_llama_cpp() {
        agree_with_llama_cpp_bounds(
            "Inkling-2-Mini-first4.gguf",
            ModelId::Inkling2Mini,
            INKLING_PROMPTS,
            5,
            1,
        );
    }

    /// Path, tokenizer and config of the cut Inkling-2-Mini the `first4` tests share.
    fn inkling_first4() -> (PathBuf, Tokenizer, ModelConfig) {
        let dir = test_models_dir();
        let path = dir.join("Inkling-2-Mini-first4.gguf");
        let tokenizer =
            Tokenizer::from_file(dir.join(ModelId::Inkling2Mini.tokenizer().name)).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        (path, tokenizer, config)
    }

    /// The error a stage of `spec` gives when loaded from the cut model.
    fn refused(path: &Path, spec: StageSpec) -> String {
        Stage::load(&mut GgufFile::open(path).unwrap(), spec, &Device::Cpu)
            .err()
            .expect("the stage loaded")
            .to_string()
    }

    /// What a node does: the ends in one stage and the indivisible trunk in
    /// another give the tokens of the whole stage.
    #[test]
    #[ignore = "needs Inkling-2-Mini-first4.gguf in IAMULE_TEST_MODEL"]
    fn inkling2_first4_split_ends_and_trunk_match_the_whole_stage() {
        let (path, tokenizer, config) = inkling_first4();
        let (layers, experts) = (config.num_layers, config.expert_count as u32);
        let ids = tokenize(&tokenizer, INKLING_PROMPTS[0]).unwrap();
        let load = |spec: StageSpec| {
            Stage::load(&mut GgufFile::open(&path).unwrap(), spec, &Device::Cpu).unwrap()
        };
        let mut whole = load(StageSpec::full(&config));
        let (want, _) = futures::executor::block_on(generate(&mut whole, &ids, 8, &[])).unwrap();
        drop(whole);

        let ends = load(StageSpec {
            layers: 0..0,
            embed: true,
            head: true,
            experts: 0..0,
        });
        let trunk = load(StageSpec {
            layers: 0..layers,
            embed: false,
            head: false,
            experts: 0..experts,
        });
        let mut cache = trunk.new_cache();
        let (mut got, mut fed, mut offset) = (Vec::new(), ids.clone(), 0);
        for _ in 0..8 {
            let hidden = ends.embed(&fed).unwrap();
            let hidden = trunk
                .forward(&hidden, offset, &mut cache, &NoExperts)
                .unwrap();
            offset += fed.len();
            let next = *ends.predict(&hidden).unwrap().last().unwrap();
            got.push(next);
            fed = vec![next];
        }
        assert_eq!(got, want);
    }

    /// A whole prompt in one call (`tokens > 1`) gives the next token a token-by-token
    /// run gives: the one-download-per-visit and host K/V paths agree with each other.
    #[test]
    #[ignore = "needs Inkling-2-Mini-first4.gguf in IAMULE_TEST_MODEL"]
    fn a_prompt_in_one_call_matches_token_by_token() {
        let (path, tokenizer, config) = inkling_first4();
        let ids = tokenize(&tokenizer, INKLING_PROMPTS[0]).unwrap();
        assert!(ids.len() > 1, "the prompt must have several tokens");
        let stage = Stage::load(
            &mut GgufFile::open(&path).unwrap(),
            StageSpec::full(&config),
            &parity_device(),
        )
        .unwrap();
        let embed = |toks: &[u32]| stage.embed(toks).unwrap();
        let mut whole_cache = stage.new_cache();
        let all = stage
            .forward(&embed(&ids), 0, &mut whole_cache, &NoExperts)
            .unwrap();
        let want = *stage.predict(&all).unwrap().last().unwrap();
        let want_row = all
            .narrow(1, ids.len() - 1, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let mut steps = stage.new_cache();
        let mut last = None;
        for (t, &id) in ids.iter().enumerate() {
            last = Some(
                stage
                    .forward(&embed(&[id]), t, &mut steps, &NoExperts)
                    .unwrap(),
            );
        }
        let last = last.unwrap();
        let got = *stage.predict(&last).unwrap().last().unwrap();
        let got_row = last.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let scale = want_row.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = want_row
            .iter()
            .zip(&got_row)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        // The rows are not bit-identical (the batched visit reduces in another order);
        // what matters is the answer. The gap is printed to follow it, and bounded so
        // a regression does not pass unnoticed.
        println!("last hidden row: max difference {diff} (scale {scale})");
        assert!(diff <= 0.1 * scale, "hidden row gap {diff} (scale {scale})");
        assert_eq!(got, want, "next token");
    }

    /// A prompt longer than the sliding window: the ring of the windowed visits
    /// must give llama.cpp's first token.
    #[test]
    #[ignore = "needs Inkling-2-Mini-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn inkling2_first4_long_prompt_first_token_matches_llama_cpp() {
        let (path, tokenizer, config) = inkling_first4();
        let window = config.sliding_window.expect("Inkling has a sliding window");
        let mut ids = tokenize(&tokenizer, INKLING_PROMPTS[0]).unwrap();
        let filler = tokenize(&tokenizer, "The quick brown fox jumps over the lazy dog. ").unwrap();
        while ids.len() < window + 16 {
            ids.extend_from_slice(&filler);
        }
        println!("window {window}, prompt {} tokens", ids.len());
        let mut ours = Stage::load(
            &mut GgufFile::open(&path).unwrap(),
            StageSpec::full(&config),
            &Device::Cpu,
        )
        .unwrap();
        let (mine, _) = futures::executor::block_on(generate(&mut ours, &ids, 4, &[])).unwrap();
        let mut theirs = LlamaSession::new(&path, context_for(ids.len() + 16, 4, 0)).unwrap();
        let (llama, _) = futures::executor::block_on(generate(&mut theirs, &ids, 4, &[])).unwrap();
        println!("long prompt candle {mine:?} llama {llama:?}");
        assert_eq!(mine[0], llama[0], "first token");
    }

    /// Regenerating or editing a turn: a call that goes back inside the cache
    /// is refused with the error a conversation answers by replaying from
    /// zero, and replaying gives what a fresh stage gives.
    #[test]
    #[ignore = "needs Inkling-2-Mini-first4.gguf in IAMULE_TEST_MODEL"]
    fn inkling2_first4_a_diverging_prompt_replays_like_a_fresh_stage() {
        let (path, tokenizer, config) = inkling_first4();
        let stage = Stage::load(
            &mut GgufFile::open(&path).unwrap(),
            StageSpec::full(&config),
            &Device::Cpu,
        )
        .unwrap();
        let first = tokenize(&tokenizer, INKLING_PROMPTS[0]).unwrap();
        let second = tokenize(&tokenizer, INKLING_PROMPTS[1]).unwrap();
        let next = |cache: &mut iamule_model::KvCache, ids: &[u32], offset: usize| {
            let hidden = stage.embed(ids).unwrap();
            let hidden = stage.forward(&hidden, offset, cache, &NoExperts)?;
            Ok::<_, anyhow::Error>(*stage.predict(&hidden).unwrap().last().unwrap())
        };
        let mut cache = stage.new_cache();
        next(&mut cache, &first, 0).unwrap();
        // The second prompt shares a prefix with the first and goes on from it.
        let shared = iamule_model::BEYOND_LAST_CALL;
        let common = 3.min(first.len() - 1);
        let err = next(&mut cache, &second[common..], common)
            .expect_err("the convolution cannot rewind")
            .to_string();
        assert!(err.contains(shared), "{err}");
        let replayed = next(&mut cache, &second, 0).unwrap();
        let fresh = next(&mut stage.new_cache(), &second, 0).unwrap();
        assert_eq!(replayed, fresh);
    }

    /// An `inkling2_loop` trunk cannot be cut by layers.
    #[test]
    #[ignore = "needs Inkling-2-Mini-first4.gguf in IAMULE_TEST_MODEL"]
    fn inkling2_first4_refuses_half_a_trunk() {
        let (path, _, config) = inkling_first4();
        let err = refused(
            &path,
            StageSpec {
                layers: 0..2,
                embed: false,
                head: false,
                experts: 0..config.expert_count as u32,
            },
        );
        assert!(err.contains("indivisible"), "{err}");
    }

    /// A node asked for half of the experts of the trunk: a clear error too.
    #[test]
    #[ignore = "needs Inkling-2-Mini-first4.gguf in IAMULE_TEST_MODEL"]
    fn inkling2_first4_refuses_half_the_experts() {
        let (path, _, config) = inkling_first4();
        let err = refused(
            &path,
            StageSpec {
                layers: 0..config.num_layers,
                embed: false,
                head: false,
                experts: 0..config.expert_count as u32 / 2,
            },
        );
        assert!(err.contains("indivisible"), "{err}");
    }

    /// The full Inkling-2-Mini GGUF against llama.cpp b13004: trunk on the GPU,
    /// experts in host memory, eight greedy tokens. The first token must match.
    #[test]
    #[ignore = "needs Inkling-2-Mini-UD-Q4_K_M.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL; a CUDA build uses the GPU unless IAMULE_TEST_CPU is set"]
    fn inkling2_full_first_token_matches_llama_cpp() {
        let dir = test_models_dir();
        let path = dir.join(ModelId::Inkling2Mini.file().name);
        let tokenizer =
            Tokenizer::from_file(dir.join(ModelId::Inkling2Mini.tokenizer().name)).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        assert_eq!(config.num_layers, 24);
        assert_eq!(config.loop_core, Some((6..18, 3)));
        let text = INKLING_PROMPTS[0];
        let ids = tokenize(&tokenizer, text).unwrap();
        let device = if std::env::var_os("IAMULE_TEST_CPU").is_some() {
            Device::Cpu
        } else {
            Device::cuda_if_available(0).unwrap()
        };
        let mut ours = Stage::load(
            &mut GgufFile::open(&path).unwrap(),
            StageSpec::full(&config),
            &device,
        )
        .unwrap();
        let (mine, _) = futures::executor::block_on(generate(&mut ours, &ids, 8, &[])).unwrap();
        // The 16 GB of experts do not fit twice in 15 GB of RAM: free ours before
        // llama.cpp maps the file (run with `IAMULE_GPU_LAYERS=0`: all of it does
        // not fit the 8 GB GPU either).
        drop(ours);
        let mut theirs = LlamaSession::new(&path, context_for(64, 8, 0)).unwrap();
        let (llama, _) = futures::executor::block_on(generate(&mut theirs, &ids, 8, &[])).unwrap();
        println!("full model greedy candle {mine:?} llama {llama:?}");
        assert_eq!(mine[0], llama[0], "first token");
    }

    /// Speed of the full Inkling-2-Mini on candle: trunk on the GPU, experts in
    /// host memory, 48 greedy tokens after one warm-up. Prints tok/s. llama.cpp
    /// is measured with `llama-bench` (its experts on the CPU too), because the
    /// 16 GB GGUF cannot sit in memory twice.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs Inkling-2-Mini-UD-Q4_K_M.gguf in IAMULE_TEST_MODEL and a CUDA build"]
    fn inkling2_full_speed_candle_gpu() {
        let dir = test_models_dir();
        let path = dir.join(ModelId::Inkling2Mini.file().name);
        let tokenizer =
            Tokenizer::from_file(dir.join(ModelId::Inkling2Mini.tokenizer().name)).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        let ids = tokenize(&tokenizer, INKLING_PROMPTS[0]).unwrap();
        let device = Device::cuda_if_available(0).unwrap();
        assert!(device.is_cuda(), "computed off the GPU");
        let mut ours = Stage::load(
            &mut GgufFile::open(&path).unwrap(),
            StageSpec::full(&config),
            &device,
        )
        .unwrap();
        // `IAMULE_SPEED_ROUNDS` and `IAMULE_SPEED_TOKENS` shorten the run on a PC that
        // pages the experts in from disk.
        let env = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default)
        };
        let tokens = env("IAMULE_SPEED_TOKENS", 48);
        for round in 0..env("IAMULE_SPEED_ROUNDS", 4) {
            let (_, mine) =
                futures::executor::block_on(generate(&mut ours, &ids, tokens, &[])).unwrap();
            println!(
                "round {round}: candle {:.2} tok/s",
                mine.tokens as f64 / mine.elapsed.as_secs_f64()
            );
        }
    }

    /// The full MiniCPM5 Q4_K_M GGUF against llama.cpp b13004 on the same file:
    /// first greedy token on a canonical chat prompt (with `<s>`). Later tokens
    /// are not bounded here; rounding and MoE routing widen on 28 blocks.
    #[test]
    #[ignore = "needs MiniCPM5-15B-A2.5B-Q4_K_M.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn minicpm5_full_first_token_matches_llama_cpp() {
        let dir = test_models_dir();
        let path = dir.join(ModelId::MiniCpm5_15bA2_5b.file().name);
        let tokenizer =
            Tokenizer::from_file(dir.join(ModelId::MiniCpm5_15bA2_5b.tokenizer().name)).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        assert_eq!(config.num_layers, 28);
        let text = "<s><|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think>\n";
        let ids = tokenize(&tokenizer, text).unwrap();
        let mut ours = Stage::load(
            &mut GgufFile::open(&path).unwrap(),
            StageSpec::full(&config),
            &Device::Cpu,
        )
        .unwrap();
        let mut theirs = LlamaSession::new(&path, context_for(64, 8, 0)).unwrap();
        let (mine, _) = futures::executor::block_on(generate(&mut ours, &ids, 8, &[])).unwrap();
        let (llama, _) = futures::executor::block_on(generate(&mut theirs, &ids, 8, &[])).unwrap();
        println!("full model greedy candle {mine:?} llama {llama:?}");
        let agree = mine.iter().zip(&llama).take_while(|(a, b)| a == b).count();
        println!("prefix {agree}/8");
        assert_eq!(mine[0], llama[0], "first token");
    }

    /// Speed of the full MiniCPM5 model: candle on the GPU (build with the
    /// `cuda` feature) against `llama.dll` b13004, 48 greedy tokens after one
    /// warm-up. Prints tok/s for the ladder decision; asserts nothing.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs MiniCPM5-15B-A2.5B-Q4_K_M.gguf in IAMULE_TEST_MODEL, IAMULE_LLAMA_DLL and a CUDA build"]
    fn minicpm5_full_speed_candle_gpu_vs_llama_cpp() {
        let dir = test_models_dir();
        let path = dir.join(ModelId::MiniCpm5_15bA2_5b.file().name);
        let tokenizer =
            Tokenizer::from_file(dir.join(ModelId::MiniCpm5_15bA2_5b.tokenizer().name)).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        let ids = tokenize(
            &tokenizer,
            "<s><|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think>\n",
        )
        .unwrap();
        let device = Device::cuda_if_available(0).unwrap();
        assert!(device.is_cuda(), "computed off the GPU");
        let mut ours = Stage::load(
            &mut GgufFile::open(&path).unwrap(),
            StageSpec::full(&config),
            &device,
        )
        .unwrap();
        let mut theirs = LlamaSession::new(&path, context_for(64, 48, 0)).unwrap();
        for round in 0..3 {
            let (_, mine) =
                futures::executor::block_on(generate(&mut ours, &ids, 48, &[])).unwrap();
            let (_, llama) =
                futures::executor::block_on(generate(&mut theirs, &ids, 48, &[])).unwrap();
            let rate = |s: &GenStats| s.tokens as f64 / s.elapsed.as_secs_f64();
            println!(
                "round {round}: candle {:.1} tok/s, llama.cpp {:.1} tok/s",
                rate(&mine),
                rate(&llama)
            );
        }
    }

    /// Qwen3.5-35B-A3B cut to its first four blocks (`make_qwen35_fixture`:
    /// three with linear attention, the gated delta net, and one with full
    /// attention and its output gate) against llama.cpp b12835 on the same file,
    /// with the same bounds as GLM-4.5-Air. A misread convolution, delta rule,
    /// head order or gate moves every prompt, not one. Run with
    /// `IAMULE_LLAMA_DLL` pointing at the `llama.dll` of the verified b12835 zip.
    #[test]
    #[ignore = "needs Qwen3.5-35B-A3B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn qwen35_first4_matches_llama_cpp() {
        agree_with_llama_cpp(
            "Qwen3.5-35B-A3B-first4.gguf",
            ModelId::Qwen35_35bA3b,
            QWEN35_PROMPTS,
        );
    }

    /// The 17 blocks `make_sensenova_fixture` keeps of SenseNova-Loop-9B, as numbered in
    /// the cut: the loop's first four blocks (4..8, run twice), the four after the
    /// loop (52..55 become 12..15, where the cut's 16 layers expect them) and the
    /// NextN block (56 becomes 16).
    fn sensenova_cut_block(block: u32) -> Option<u32> {
        match block {
            0..=7 => Some(block),
            52..=55 => Some(block - 40),
            56 => Some(16),
            _ => None,
        }
    }

    /// Writes `SenseNova-Loop-9B-loop4.gguf` in the models directory: SenseNova-Loop-9B
    /// with a loop over blocks 4..8 instead of 4..28 (so the cut is 16 layers: 0..8,
    /// the loop's second visit, and 4 more), tensors copied byte-exact, about 3 GB.
    #[test]
    #[ignore = "writes a 3 GB fixture from SenseNova-Loop-9B-Q4_K_M.gguf in IAMULE_TEST_MODEL"]
    fn make_sensenova_fixture() {
        use candle_core::quantized::gguf_file::{Content, Value, write};
        use std::io::BufReader;
        let dir = test_models_dir();
        let mut reader =
            BufReader::new(std::fs::File::open(dir.join("SenseNova-Loop-9B-Q4_K_M.gguf")).unwrap());
        let content = Content::read(&mut reader).unwrap();
        let mut names: Vec<&String> = content.tensor_infos.keys().collect();
        names.sort();
        let mut tensors = Vec::new();
        for name in names {
            let renamed = match name.strip_prefix("blk.") {
                None => name.clone(),
                Some(rest) => {
                    let (block, tail) = rest.split_once('.').unwrap();
                    match sensenova_cut_block(block.parse().unwrap()) {
                        Some(to) => format!("blk.{to}.{tail}"),
                        None => continue,
                    }
                }
            };
            tensors.push((
                renamed,
                content.tensor(&mut reader, name, &Device::Cpu).unwrap(),
            ));
        }
        let mut metadata = content.metadata.clone();
        let mut put = |key: &str, value: Value| {
            metadata.insert(format!("sensenova_loop.{key}"), value);
        };
        put("block_count", Value::U32(17));
        put("loop.end", Value::U32(8));
        put("hyper_connection.end", Value::U32(8));
        // Layers 0..15 follow `full_attention_interval`; the NextN block is full attention.
        put(
            "attention.recurrent_layers",
            Value::Array(
                (0..17)
                    .map(|i| Value::Bool(i < 16 && (i + 1) % 4 != 0))
                    .collect(),
            ),
        );
        let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let tensors: Vec<(&str, &_)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let mut out = std::fs::File::create(dir.join("SenseNova-Loop-9B-loop4.gguf")).unwrap();
        write(&mut out, &metadata, &tensors).unwrap();
    }

    /// SenseNova-Loop-9B with a loop of four blocks run twice (`make_sensenova_fixture`: 16
    /// layers, mHC of two streams in the loop, the GDN and full-attention blocks of the
    /// real model) against llama.cpp built from PR 32588 (head `0c2287f`) on the same file.
    /// No count bounds, since a loop that runs four of its 24 blocks twice leaves the
    /// activations far from anything the model was trained on and rounding alone parts
    /// the engines after a few tokens (19-dic-2026, CPU: first token 5/6, whole answer
    /// 1/6, the miss on a prompt whose top two tokens were 0.0017 apart). Instead every
    /// divergence must be a near-tie: llama.cpp's token is candle's second and under
    /// half a logit below its favourite. This is a relaxed check (it does not show
    /// token-for-token parity, and its 1/6 whole answers must not be quoted as such):
    /// the exact parity check is the whole model, below.
    #[test]
    #[ignore = "needs SenseNova-Loop-9B-loop4.gguf in IAMULE_TEST_MODEL and the llama.dll of PR 32588 in IAMULE_LLAMA_DLL"]
    fn sensenova_loop4_matches_llama_cpp() {
        agree_on_layers_within(
            "SenseNova-Loop-9B-loop4.gguf",
            ModelId::SenseNovaLoop9b.tokenizer().name,
            QWEN35_PROMPTS,
            [0, 0, 0],
            16,
            Some(0.5),
        );
    }

    /// The whole of SenseNova-Loop-9B over the six prompts, eight tokens each, against
    /// llama.cpp built from PR 32588 (CPU, `IAMULE_GPU_LAYERS=0`): the real model's
    /// activations are not noise, so the bounds are tight.
    #[test]
    #[ignore = "needs SenseNova-Loop-9B-Q4_K_M.gguf in IAMULE_TEST_MODEL, the llama.dll of PR 32588 in IAMULE_LLAMA_DLL and IAMULE_GPU_LAYERS=0"]
    fn sensenova_full_matches_llama_cpp_on_six_prompts() {
        agree_on_layers(
            "SenseNova-Loop-9B-Q4_K_M.gguf",
            ModelId::SenseNovaLoop9b.tokenizer().name,
            QWEN35_PROMPTS,
            [6, 5, 0],
            56,
        );
    }

    /// The whole SenseNova-Loop-9B and the ids of the second Qwen3.5 prompt.
    fn sensenova_prompt() -> (PathBuf, Vec<u32>) {
        let dir = test_models_dir();
        let tokenizer =
            Tokenizer::from_file(dir.join(ModelId::SenseNovaLoop9b.tokenizer().name)).unwrap();
        let ids = tokenize(&tokenizer, QWEN35_PROMPTS[1]).unwrap();
        (dir.join("SenseNova-Loop-9B-Q4_K_M.gguf"), ids)
    }

    /// Speed of the whole SenseNova-Loop-9B: candle on the CPU against llama.dll with the
    /// layers `IAMULE_GPU_LAYERS` sends to the GPU (none on the CPU), 48 greedy tokens
    /// after one warm-up, one engine at a time. Prints tok/s; asserts nothing.
    #[test]
    #[ignore = "needs SenseNova-Loop-9B-Q4_K_M.gguf in IAMULE_TEST_MODEL and the llama.dll of PR 32588 in IAMULE_LLAMA_DLL"]
    fn sensenova_full_speed_candle_cpu_vs_llama_cpp() {
        let (path, ids) = sensenova_prompt();
        let rate = |s: &GenStats| s.tokens as f64 / s.elapsed.as_secs_f64();
        {
            let mut ours = candle_cpu(&path);
            futures::executor::block_on(generate(&mut ours, &ids, 4, &[])).unwrap();
            let (_, stats) =
                futures::executor::block_on(generate(&mut ours, &ids, 48, &[])).unwrap();
            println!("candle {:.2} tok/s", rate(&stats));
        }
        let mut theirs = LlamaSession::new(&path, context_for(ids.len(), 48, 0)).unwrap();
        futures::executor::block_on(generate(&mut theirs, &ids, 4, &[])).unwrap();
        let (_, stats) = futures::executor::block_on(generate(&mut theirs, &ids, 48, &[])).unwrap();
        println!("llama.cpp {:.2} tok/s", rate(&stats));
    }

    /// The whole of SenseNova-Loop-9B (56 layers, 24 of them visited twice): the first
    /// token of eight greedy ones after one prompt, candle (CPU) against llama.cpp
    /// built from PR 32588 on the CPU (`IAMULE_GPU_LAYERS=0`).
    #[test]
    #[ignore = "needs SenseNova-Loop-9B-Q4_K_M.gguf in IAMULE_TEST_MODEL, the llama.dll of PR 32588 in IAMULE_LLAMA_DLL and IAMULE_GPU_LAYERS=0"]
    fn sensenova_full_first_token_matches_llama_cpp() {
        let (path, ids) = sensenova_prompt();
        let mine = {
            let mut ours = candle_cpu(&path);
            assert_eq!(ModelConfig::read(&path).unwrap().num_layers, 56);
            futures::executor::block_on(generate(&mut ours, &ids, 8, &[]))
                .unwrap()
                .0
        };
        let mut theirs = LlamaSession::new(&path, context_for(ids.len(), 8, 0)).unwrap();
        let (llama, _) = futures::executor::block_on(generate(&mut theirs, &ids, 8, &[])).unwrap();
        let agree = mine.iter().zip(&llama).take_while(|(a, b)| a == b).count();
        println!("full model greedy candle {mine:?} llama {llama:?}, prefix {agree}/8");
        assert_eq!(mine[0], llama[0], "first token");
    }

    /// Qwen3.6-35B-A3B cut to its first four blocks (`make_qwen36_fixture`)
    /// against llama.cpp b12835, with the same prompts and bounds as Qwen3.5.
    /// The GGUF is still `qwen35moe`. A first token that differs on every prompt
    /// means the weights were misread; a difference on one prompt is a near-tie.
    /// Measured on 5-dic-2026: first token 6/6, whole answer 2/6 (prefixes of 5,
    /// 4, 5 and 2 tokens on the other four).
    #[test]
    #[ignore = "needs Qwen3.6-35B-A3B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn qwen36_first4_matches_llama_cpp() {
        agree_with_llama_cpp(
            "Qwen3.6-35B-A3B-first4.gguf",
            ModelId::Qwen36_35bA3b,
            QWEN35_PROMPTS,
        );
    }

    /// Qwen3.5-122B-A10B cut to its first four blocks (`make_qwen35_122b_fixture`:
    /// three with linear attention, the gated delta net, and one with full attention
    /// and its sigmoid output gate) against llama.cpp b12835 on the same file,
    /// with the same bounds as Qwen3.5.
    #[test]
    #[ignore = "needs Qwen3.5-122B-A10B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn qwen35_122b_first4_matches_llama_cpp() {
        agree_with_llama_cpp(
            "Qwen3.5-122B-A10B-first4.gguf",
            ModelId::Qwen35_122bA10b,
            QWEN35_PROMPTS,
        );
    }

    /// Qwen3.5-397B-A17B cut to its first four blocks and 128 of its 512 experts
    /// (`make_qwen35_397b_fixture`) against llama.cpp b12835 on the same file, with
    /// the same bounds as the 122B.
    #[test]
    #[ignore = "needs Qwen3.5-397B-A17B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn qwen35_397b_first4_matches_llama_cpp() {
        agree_with_llama_cpp(
            "Qwen3.5-397B-A17B-first4.gguf",
            ModelId::Qwen35_397bA17b,
            QWEN35_PROMPTS,
        );
    }

    /// The six prompts of `QWEN35_PROMPTS` in Qwen4's chat format: the effort
    /// line first and an empty think block to answer straight away
    /// (`client::chat_prompt`).
    const QWEN4_PROMPTS: [&str; 6] = [
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
         <|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
         <|im_start|>user\nWhat is the capital of France?<|im_end|>\n\
         <|im_start|>assistant\n<think></think>",
        "The quick brown fox jumps over the lazy dog and",
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
         <|im_start|>user\nWrite one sentence about the sea.<|im_end|>\n\
         <|im_start|>assistant\n<think></think>",
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
         <|im_start|>user\n2+2=<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "def fib(n):\n    if n < 2:\n        return n\n    return",
    ];

    /// Qwen4-35B-A3B cut to its first four blocks (`make_qwen4_fixture`: three
    /// linear blocks, the PLE in the second, and one with full attention; the
    /// PLE table cut to 16,857 rows) against llama.cpp b13004 on the same file,
    /// with the bounds of Qwen3.5. A misread hyper-connection, PLE row, fused
    /// projection or gate moves every prompt, not one: if the first token
    /// disagrees, compare the activations layer by layer before lowering any
    /// bound.
    #[test]
    #[ignore = "needs Qwen4-35B-A3B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL (b13004 or later)"]
    fn qwen4_first4_matches_llama_cpp() {
        agree_with_llama_cpp(
            "Qwen4-35B-A3B-first4.gguf",
            ModelId::Qwen4_35bA3b,
            QWEN4_PROMPTS,
        );
    }

    /// The whole Qwen4-35B-A3B Q4_K_M against llama.cpp b13004 on the same
    /// files: the client's ends read the real 160M-row PLE table by rows and
    /// the 40 layers are read from disk on every call (`DiskLayers`), so it
    /// fits 15 GB of RAM. The first token and the next four greedy ones of the
    /// first prompt. Run with `IAMULE_GPU_LAYERS=0` (llama.cpp on the CPU) and
    /// about 30 minutes.
    #[test]
    #[ignore = "needs the Qwen4-35B-A3B Q4_K_M files in IAMULE_TEST_MODEL, IAMULE_LLAMA_DLL and IAMULE_GPU_LAYERS=0 (the model does not fit the GPU); about 30 minutes"]
    fn qwen4_full_first_token_matches_llama_cpp() {
        use iamule_model::DiskLayers;

        let dir = test_models_dir();
        let model = ModelId::Qwen4_35bA3b;
        let path = dir.join(model.file().name);
        let tokenizer = Tokenizer::from_file(dir.join(model.tokenizer().name)).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        assert_eq!(config.num_layers, 40);
        let prompt = tokenize(&tokenizer, QWEN4_PROMPTS[0]).unwrap();
        const NEW: usize = 5;

        // Candle: the ends in memory, the layers from the files.
        let ends = Stage::load(
            &mut GgufFile::open(&path).unwrap(),
            StageSpec {
                layers: 0..0,
                embed: true,
                head: true,
                experts: 0..0,
            },
            &Device::Cpu,
        )
        .unwrap();
        let disk = DiskLayers::new(config.clone(), 0..config.num_layers, &Device::Cpu).unwrap();
        let mut source = GgufFile::open(&path).unwrap();
        let mut cache = disk.new_cache();
        let mut tokens = prompt.clone();
        let mut offset = 0;
        let mut mine = Vec::new();
        for _ in 0..NEW {
            let hidden = ends.embed_in(&tokens, offset..tokens.len()).unwrap();
            let hidden = disk
                .forward(
                    &mut source,
                    &hidden,
                    offset,
                    &mut cache,
                    0..config.num_layers,
                )
                .unwrap();
            let next = *ends.predict(&hidden).unwrap().last().unwrap();
            offset = tokens.len();
            tokens.push(next);
            mine.push(next);
        }
        drop(source);
        println!("full model greedy candle {mine:?}");

        let mut theirs = LlamaSession::new(&path, context_for(prompt.len(), NEW, 0)).unwrap();
        let (llama, _) =
            futures::executor::block_on(generate(&mut theirs, &prompt, NEW, &[])).unwrap();
        println!("full model greedy candle {mine:?} llama {llama:?}");
        let agree = mine.iter().zip(&llama).take_while(|(a, b)| a == b).count();
        println!("prefix {agree}/{NEW}");
        assert_eq!(mine[0], llama[0], "first token");
    }

    /// Qwen3.8-27B cut to its first four blocks (`make_qwen38_fixture`: three
    /// with linear attention, the gated delta net, and one with full attention
    /// and its sigmoid output gate — the GGUF declares no gate type and
    /// llama.cpp applies a sigmoid there) against llama.cpp b12835 on the same
    /// file, with the same bounds as Qwen3.5. A misread convolution, delta rule,
    /// head order or gate moves every prompt, not one. Run with
    /// `IAMULE_LLAMA_DLL` pointing at the `llama.dll` of the verified b12835 zip.
    #[test]
    #[ignore = "needs Qwen3.8-27B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn qwen38_first4_matches_llama_cpp() {
        agree_with_llama_cpp(
            "Qwen3.8-27B-first4.gguf",
            ModelId::Qwen38_27b,
            QWEN35_PROMPTS,
        );
    }

    /// Qwen3.5-2B cut to its first four blocks (`make_qwen35_small_fixtures`:
    /// three with linear attention and one with full attention) against
    /// llama.cpp on the same file, with the same bounds as Qwen3.8. Run with
    /// `IAMULE_LLAMA_DLL` pointing at the `llama.dll` of the verified zip.
    #[test]
    #[ignore = "needs Qwen3.5-2B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn qwen35_2b_first4_matches_llama_cpp() {
        agree_with_llama_cpp("Qwen3.5-2B-first4.gguf", ModelId::Qwen35_2b, QWEN35_PROMPTS);
    }

    /// Qwen3.5-9B cut to its first four blocks against llama.cpp, same setup
    /// and bounds as the 2B one.
    #[test]
    #[ignore = "needs Qwen3.5-9B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn qwen35_9b_first4_matches_llama_cpp() {
        agree_with_llama_cpp("Qwen3.5-9B-first4.gguf", ModelId::Qwen35_9b, QWEN35_PROMPTS);
    }

    /// Two chat turns, one bare sentence, one request, one sum and one code fragment,
    /// in Hy3's chat format with the direct-answer header.
    const HY3_PROMPTS: [&str; 6] = [
        "<｜hy_begin_of_sentence:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_User:opensource｜>Hola<｜hy_Assistant:opensource｜><think:opensource></think:opensource>",
        "<｜hy_begin_of_sentence:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_User:opensource｜>What is the capital of France?<｜hy_Assistant:opensource｜><think:opensource></think:opensource>",
        "The quick brown fox jumps over the lazy dog and",
        "<｜hy_begin_of_sentence:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_User:opensource｜>Write one sentence about the sea.<｜hy_Assistant:opensource｜><think:opensource></think:opensource>",
        "2+2=",
        "def fib(n):\n    if n < 2:\n        return n\n    return",
    ];

    /// Hy3 cut to its first four blocks (`make_hy3_fixture`: one dense and three with
    /// the sigmoid router, its bias and the shared expert) against llama.cpp b12835 on
    /// the same file. A misread q/k norm, RoPE, bias name or router scale moves every
    /// prompt, not one. Run with `IAMULE_LLAMA_DLL` pointing at the `llama.dll` of the
    /// verified zip.
    #[test]
    #[ignore = "needs Hy3-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn hy3_first4_matches_llama_cpp() {
        agree_with_llama_cpp("Hy3-first4.gguf", ModelId::Hy3, HY3_PROMPTS);
    }

    /// Two chat turns, one bare sentence, one request, one sum and one code fragment,
    /// in Maxwell's chat format with the direct-answer header.
    const MAXWELL_PROMPTS: [&str; 6] = [
        "<|maxwell_start|>user\nHola<|maxwell_end|>\n<|maxwell_start|>assistant\n<think>\n\n</think>\n\n",
        "<|maxwell_start|>user\nWhat is the capital of France?<|maxwell_end|>\n<|maxwell_start|>assistant\n<think>\n\n</think>\n\n",
        "The quick brown fox jumps over the lazy dog and",
        "<|maxwell_start|>user\nWrite one sentence about the sea.<|maxwell_end|>\n<|maxwell_start|>assistant\n<think>\n\n</think>\n\n",
        "2+2=",
        "def fib(n):\n    if n < 2:\n        return n\n    return",
    ];

    /// Maxwell-V1-Flash cut to its first four blocks (`make_maxwell_fixture`: three
    /// dense and one with the sigmoid router) against llama.cpp on the same file. A
    /// misread mHC mixing, q/k norm or head mixer moves every prompt. Run with
    /// `IAMULE_LLAMA_DLL` pointing at a `llama.dll` that knows `maxwell-moe`.
    #[test]
    #[ignore = "needs Maxwell-V1-Flash-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn maxwell_first4_matches_llama_cpp() {
        agree_with_llama_cpp(
            "Maxwell-V1-Flash-first4.gguf",
            ModelId::MaxwellV1Flash,
            MAXWELL_PROMPTS,
        );
    }

    /// Two chat turns, one bare sentence, one request, one sum and one code fragment,
    /// in Raon's chat format with the direct-answer header.
    const RAON_PROMPTS: [&str; 6] = [
        "<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n",
        "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n",
        "The quick brown fox jumps over the lazy dog and",
        "<|im_start|>user\nWrite one sentence about the sea.<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n",
        "2+2=",
        "def fib(n):\n    if n < 2:\n        return n\n    return",
    ];

    /// Raon-1-mini cut to its first four blocks (`make_raon_fixture`) against llama.cpp on
    /// the same file. A misread RDA write gate, Helmert mixing, NoPE key or SiTU moves every
    /// prompt. The effort steering (blocks 12-20) is not in the cut, so it has no parity test.
    #[test]
    #[ignore = "needs raon-1-mini-first4.gguf in the test models directory and IAMULE_LLAMA_DLL"]
    fn raon1_mini_first4_matches_llama_cpp() {
        agree_with_llama_cpp("raon-1-mini-first4.gguf", ModelId::Raon1Mini, RAON_PROMPTS);
    }

    /// Nanbeige4.3-33B (dense `llama`, grouped-query attention, no QK norm) cut
    /// to its first four blocks (`make_nanbeige_fixture`) against llama.cpp on
    /// the same file, with the same bounds as the other cuts. Run with
    /// `IAMULE_LLAMA_DLL` pointing at the `llama.dll` of the verified zip.
    /// Measured on 11-dic-2026 (b13004 Vulkan): first token 6/6, whole answer
    /// 5/6.
    #[test]
    #[ignore = "needs Nanbeige4.3-33B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn nanbeige_first4_matches_llama_cpp() {
        agree_with_llama_cpp(
            "Nanbeige4.3-33B-first4.gguf",
            ModelId::Nanbeige43_33b,
            QWEN35_PROMPTS,
        );
    }

    /// The six prompts of the house for the `gemma4` models, in the chat format of
    /// the Nemotron Bolt template (`client::chat_prompt`): `<bos>` is written, the
    /// tokenizer adds nothing. Two chat turns, one bare sentence, one request, one
    /// sum and one code fragment.
    const GEMMA_PROMPTS: [&str; 6] = [
        "<bos><|turn>user\nHola<turn|>\n<|turn>model\n",
        "<bos><|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n",
        "<bos>The quick brown fox jumps over the lazy dog and",
        "<bos><|turn>user\nWrite one sentence about the sea.<turn|>\n<|turn>model\n",
        "<bos><|turn>user\n2+2=<turn|>\n<|turn>model\n",
        "<bos>def fib(n):\n    if n < 2:\n        return n\n    return",
    ];

    /// The same for Gemma 4 26B-A4B, whose answers open with an empty thought.
    const GEMMA_26B_PROMPTS: [&str; 6] = [
        "<bos><|turn>user\nHola<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
        "<bos><|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
        "<bos>The quick brown fox jumps over the lazy dog and",
        "<bos><|turn>user\nWrite one sentence about the sea.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
        "<bos><|turn>user\n2+2=<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
        "<bos>def fib(n):\n    if n < 2:\n        return n\n    return",
    ];

    /// Gemma 4 26B-A4B cut to its first six blocks (`make_gemma4_fixture`: five
    /// sliding-window blocks and the first full-attention one, every block with
    /// its experts) against llama.cpp b12835 on the same file. Run with
    /// `IAMULE_LLAMA_DLL` pointing at the `llama.dll` of the verified zip.
    #[test]
    #[ignore = "needs gemma-4-26B-A4B-it-first6.gguf in IAMULE_TEST_MODEL's folder and IAMULE_LLAMA_DLL"]
    fn gemma4_26b_first6_matches_llama_cpp() {
        agree_with_llama_cpp_in_turns(
            "gemma-4-26B-A4B-it-first6.gguf",
            ModelId::Gemma4_26bA4b,
            GEMMA_26B_PROMPTS,
            5,
            2,
        );
    }

    /// The whole Nemotron Bolt E4B (per-layer embeddings, shared keys, IQ4_NL
    /// tensors) against llama.cpp on the same file.
    #[test]
    #[ignore = "needs NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf in IAMULE_TEST_MODEL's folder and IAMULE_LLAMA_DLL"]
    fn nemotron_bolt_e4b_matches_llama_cpp() {
        agree_with_llama_cpp_in_turns(
            "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf",
            ModelId::NemotronBoltE4b,
            GEMMA_PROMPTS,
            5,
            2,
        );
    }

    /// The whole Nemotron Bolt E2B against llama.cpp on the same file.
    #[test]
    #[ignore = "needs Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf in IAMULE_TEST_MODEL's folder and IAMULE_LLAMA_DLL"]
    fn nemotron_bolt_e2b_matches_llama_cpp() {
        agree_with_llama_cpp_in_turns(
            "Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf",
            ModelId::NemotronBoltE2b,
            GEMMA_PROMPTS,
            5,
            2,
        );
    }

    /// The same prompts for Nemotron Lightning, whose answers open with an
    /// empty think block (thinking is off).
    const NEMOTRON_LIGHTNING_PROMPTS: [&str; 6] = [
        "<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "The quick brown fox jumps over the lazy dog and",
        "<|im_start|>user\nWrite one sentence about the sea.<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "<|im_start|>user\n2+2=<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "def fib(n):\n    if n < 2:\n        return n\n    return",
    ];

    /// Nemotron-3.5-Lightning-30B-A3B cut to its first six blocks
    /// (`make_nemotron_lightning_fixture`: Mamba2, MoE, Mamba2, MoE, Mamba2 and
    /// the first full-attention one, every MoE block with its experts) against
    /// llama.cpp b12835 on the same file. Run with `IAMULE_LLAMA_DLL` pointing
    /// at the `llama.dll` of the verified zip.
    #[test]
    #[ignore = "needs NVIDIA-Nemotron-3.5-Lightning-30B-A3B-first6.gguf in IAMULE_TEST_MODEL's folder and IAMULE_LLAMA_DLL"]
    fn nemotron_lightning_first6_matches_llama_cpp() {
        agree_with_llama_cpp_in_turns(
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-first6.gguf",
            ModelId::NemotronLightning30bA3b,
            NEMOTRON_LIGHTNING_PROMPTS,
            5,
            2,
        );
    }

    /// Nemotron-Labs-Cascade-3-30B-A3B cut to its first six blocks
    /// (`make_nemotron_cascade3_fixture`), with Lightning's prompts: the same
    /// ChatML with an empty think block. Against llama.cpp b12835.
    #[test]
    #[ignore = "needs cascade-3-first6.gguf in IAMULE_TEST_MODEL's folder and IAMULE_LLAMA_DLL"]
    fn nemotron_cascade3_first6_matches_llama_cpp() {
        agree_with_llama_cpp_in_turns(
            "cascade-3-first6.gguf",
            ModelId::NemotronCascade3_30bA3b,
            NEMOTRON_LIGHTNING_PROMPTS,
            5,
            2,
        );
    }

    /// The usual six, the chat ones in Muse Glimmer's format.
    const MUSE_GLIMMER_PROMPTS: [&str; 6] = [
        "<|begin_of_text|><|start|>user<|message|>Hola<|eot|><|start|>assistant to=user<|message|>",
        "<|begin_of_text|><|start|>user<|message|>What is the capital of France?<|eot|><|start|>assistant to=user<|message|>",
        "The quick brown fox jumps over the lazy dog and",
        "<|begin_of_text|><|start|>user<|message|>Write one sentence about the sea.<|eot|><|start|>assistant to=user<|message|>",
        "<|begin_of_text|><|start|>user<|message|>2+2=<|eot|><|start|>assistant to=user<|message|>",
        "def fib(n):\n    if n < 2:\n        return n\n    return",
    ];

    /// Muse-Glimmer-1.5-30B cut to its first four blocks (`make_muse_glimmer_fixture`:
    /// three sliding and one full) against llama.cpp b12835 on the same file.
    #[test]
    #[ignore = "needs Muse-Glimmer-1.5-30B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn muse_glimmer_first4_matches_llama_cpp() {
        agree_with_llama_cpp(
            "Muse-Glimmer-1.5-30B-first4.gguf",
            ModelId::MuseGlimmer15_30b,
            MUSE_GLIMMER_PROMPTS,
        );
    }

    /// A prompt longer than the window (2048): the sliding blocks have forgotten
    /// its start on both engines, so the first token must still agree.
    #[test]
    #[ignore = "needs Muse-Glimmer-1.5-30B-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn muse_glimmer_first4_matches_llama_cpp_past_the_window() {
        let dir = test_models_dir();
        let path = dir.join("Muse-Glimmer-1.5-30B-first4.gguf");
        let text = MUSE_GLIMMER_PROMPTS[2].repeat(240);
        let ids = tokenize(&muse_glimmer_tokenizer(&dir), &text).unwrap();
        assert!((2_200..=2_600).contains(&ids.len()), "{} tokens", ids.len());
        let mut ours = candle_cpu(&path);
        let mut theirs = LlamaSession::new(&path, context_for(ids.len(), 8, 0)).unwrap();
        let (mine, _) = futures::executor::block_on(generate(&mut ours, &ids, 8, &[])).unwrap();
        let (llama, _) = futures::executor::block_on(generate(&mut theirs, &ids, 8, &[])).unwrap();
        println!("{} tokens: candle {mine:?} llama {llama:?}", ids.len());
        assert_eq!(mine[0], llama[0], "first token");
    }

    /// The whole model against llama.cpp on the same GGUF: first greedy token of
    /// a chat prompt. One engine at a time, as with gpt-oss.
    #[test]
    #[ignore = "needs Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf in IAMULE_TEST_MODEL, IAMULE_LLAMA_DLL and 24 GB of RAM"]
    fn muse_glimmer_full_first_token_matches_llama_cpp() {
        let dir = test_models_dir();
        let path = dir.join(ModelId::MuseGlimmer15_30b.file().name);
        let ids = tokenize(&muse_glimmer_tokenizer(&dir), MUSE_GLIMMER_PROMPTS[1]).unwrap();
        let mine = {
            let mut ours = candle_cpu(&path);
            assert_eq!(ModelConfig::read(&path).unwrap().num_layers, 52);
            futures::executor::block_on(generate(&mut ours, &ids, 8, &[]))
                .unwrap()
                .0
        };
        let mut theirs = LlamaSession::new(&path, context_for(ids.len(), 8, 0)).unwrap();
        let (llama, _) = futures::executor::block_on(generate(&mut theirs, &ids, 8, &[])).unwrap();
        let agree = mine.iter().zip(&llama).take_while(|(a, b)| a == b).count();
        println!("full model greedy candle {mine:?} llama {llama:?}, prefix {agree}/8");
        assert_eq!(mine[0], llama[0], "first token");
    }

    fn muse_glimmer_tokenizer(dir: &Path) -> Tokenizer {
        Tokenizer::from_file(dir.join(ModelId::MuseGlimmer15_30b.tokenizer().name)).unwrap()
    }

    /// The per-layer table of the real E4B, read row by row from the file, gives
    /// the bits the table loaded in memory gives. Loads the ends twice, one after
    /// the other (never both in memory).
    #[test]
    #[ignore = "needs NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf in IAMULE_TEST_MODEL's folder"]
    fn nemotron_bolt_e4b_per_layer_table_on_disk_matches_in_memory() {
        let path = test_models_dir().join(ModelId::NemotronBoltE4b.file().name);
        let config = ModelConfig::read(&path).unwrap();
        let spec = StageSpec {
            layers: 0..0,
            embed: true,
            head: false,
            experts: 0..0,
        };
        let tokens: Vec<u32> = (0..16).map(|i| i * 997 + 3).collect();
        let embed_with = |place: &str| {
            // SAFETY: tests of this binary that read the variable do not run at the
            // same time (`--test-threads=1` for the models).
            unsafe { std::env::set_var("IAMULE_PLE", place) };
            let ends = Stage::load(
                &mut GgufFile::open(&path).unwrap(),
                spec.clone(),
                &Device::Cpu,
            )
            .unwrap();
            ends.embed(&tokens)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let on_disk = embed_with("disk");
        let in_memory = embed_with("ram");
        unsafe { std::env::remove_var("IAMULE_PLE") };
        assert_eq!(on_disk.len(), tokens.len() * config.stream_width());
        assert_eq!(on_disk, in_memory);
    }

    /// Speed of the whole E4B: candle on the GPU against `llama.dll`. Prints tok/s.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs the E4B in IAMULE_TEST_MODEL's folder, IAMULE_LLAMA_DLL and a CUDA build"]
    fn nemotron_bolt_e4b_speed_candle_gpu_vs_llama_cpp() {
        first4_speed_candle_gpu_vs_llama_cpp(
            "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf",
            ModelId::NemotronBoltE4b,
            GEMMA_PROMPTS[0],
        );
    }

    /// Speed of the whole E2B, same setup as the E4B one.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs the E2B in IAMULE_TEST_MODEL's folder, IAMULE_LLAMA_DLL and a CUDA build"]
    fn nemotron_bolt_e2b_speed_candle_gpu_vs_llama_cpp() {
        first4_speed_candle_gpu_vs_llama_cpp(
            "Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf",
            ModelId::NemotronBoltE2b,
            GEMMA_PROMPTS[0],
        );
    }

    /// The token ids of `logits` from most to least probable, and the
    /// probability gap between the first two.
    fn top_two(logits: &[f32]) -> (Vec<usize>, f32) {
        let top = logits.iter().cloned().fold(f32::MIN, f32::max);
        let sum: f32 = logits.iter().map(|x| (x - top).exp()).sum();
        let mut ranked: Vec<usize> = (0..logits.len()).collect();
        ranked.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let gap = ((logits[ranked[0]] - top).exp() - (logits[ranked[1]] - top).exp()) / sum;
        (ranked, gap)
    }

    #[test]
    fn top_two_orders_ids_by_probability() {
        let (ranked, gap) = top_two(&[1.0, 3.0, 2.0, 0.0, -1.0, 2.5]);
        assert_eq!(ranked, vec![1, 5, 2, 0, 3, 4]);
        // softmax: exp(3) and exp(2.5) over the sum of all six exponentials.
        let sum: f32 = [1.0f32, 3.0, 2.0, 0.0, -1.0, 2.5]
            .iter()
            .map(|x| x.exp())
            .sum();
        let want = (3.0f32.exp() - 2.5f32.exp()) / sum;
        assert!((gap - want).abs() < 1e-6, "{gap} vs {want}");
    }

    /// Like `agree_with_llama_cpp_bounds`, for a model of any depth: candle (CPU)
    /// generates all the answers and is dropped before llama.cpp loads the file,
    /// so the two engines are never in memory together.
    fn agree_with_llama_cpp_in_turns(
        file: &str,
        model: ModelId,
        prompts: [&str; 6],
        min_first: usize,
        min_whole: usize,
    ) {
        let dir = test_models_dir();
        let path = dir.join(file);
        let tokenizer = Tokenizer::from_file(dir.join(model.tokenizer().name)).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        let mut ids = Vec::new();
        let mut candle = Vec::new();
        {
            let mut ours = Stage::load(
                &mut GgufFile::open(&path).unwrap(),
                StageSpec::full(&config),
                &Device::Cpu,
            )
            .unwrap();
            for text in prompts {
                let tokens = tokenize(&tokenizer, text).unwrap();
                // Where candle puts its two most probable tokens at the first step: a
                // small gap means llama.cpp may pick the other one by rounding alone.
                let mut cache = ours.new_cache();
                let hidden = ours
                    .forward(&ours.embed(&tokens).unwrap(), 0, &mut cache, &NoExperts)
                    .unwrap();
                let logits = ours.logits(&hidden).unwrap();
                // Only the last position decides the first token.
                let vocab = logits.dim(D::Minus1).unwrap();
                let logits = logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let logits = &logits[logits.len() - vocab..];
                let (ranked, gap) = top_two(logits);
                let (first, second) = (ranked[0], ranked[1]);
                println!(
                    "{text:?}: candle top-1 {first}, top-2 {second}, probability gap {gap:.4}"
                );
                let best: Vec<_> = ranked[..5].iter().map(|&i| (i, logits[i])).collect();
                println!("    candle top-5 (id, logit): {best:?}");
                let (mine, _) =
                    futures::executor::block_on(generate(&mut ours, &tokens, 8, &[])).unwrap();
                ids.push(tokens);
                candle.push(mine);
            }
        }
        let mut theirs = LlamaSession::new(&path, context_for(64, 8, 0)).unwrap();
        let llama: Vec<_> = ids
            .iter()
            .map(|tokens| {
                futures::executor::block_on(generate(&mut theirs, tokens, 8, &[]))
                    .unwrap()
                    .0
            })
            .collect();
        assert_agreement(&prompts, &candle, &llama, min_first, min_whole);
    }

    const GPT_OSS_PROMPTS: [&str; 6] = [
        "<|start|>user<|message|>Hola<|end|><|start|>assistant<|channel|>final<|message|>",
        "<|start|>user<|message|>What is the capital of France?<|end|><|start|>assistant<|channel|>final<|message|>",
        "The quick brown fox jumps over the lazy dog and",
        "<|start|>user<|message|>Write one sentence about the sea.<|end|><|start|>assistant<|channel|>final<|message|>",
        "<|start|>user<|message|>2+2=<|end|><|start|>assistant<|channel|>final<|message|>",
        "def fib(n):\n    if n < 2:\n        return n\n    return",
    ];

    /// gpt-oss-20b cut to its first four blocks (`make_gpt_oss_fixture`) against
    /// llama.cpp b12835 on the same file: MXFP4 experts, YaRN, sinks, a sliding
    /// and a full block twice over.
    #[test]
    #[ignore = "needs gpt-oss-20b-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn gpt_oss_first4_matches_llama_cpp() {
        agree_with_llama_cpp(
            "gpt-oss-20b-first4.gguf",
            ModelId::GptOss20b,
            GPT_OSS_PROMPTS,
        );
    }

    /// A prompt longer than the window (128): the sliding blocks have forgotten
    /// its start on both engines, so the first token must still agree.
    #[test]
    #[ignore = "needs gpt-oss-20b-first4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn gpt_oss_first4_matches_llama_cpp_past_the_window() {
        let dir = test_models_dir();
        let path = dir.join("gpt-oss-20b-first4.gguf");
        let text = GPT_OSS_PROMPTS[2].repeat(40);
        let ids = tokenize(&gpt_oss_tokenizer(&dir), &text).unwrap();
        assert!((300..=450).contains(&ids.len()), "{} tokens", ids.len());
        let mut ours = candle_cpu(&path);
        let mut theirs = LlamaSession::new(&path, context_for(ids.len(), 8, 0)).unwrap();
        let (mine, _) = futures::executor::block_on(generate(&mut ours, &ids, 8, &[])).unwrap();
        let (llama, _) = futures::executor::block_on(generate(&mut theirs, &ids, 8, &[])).unwrap();
        println!("{} tokens: candle {mine:?} llama {llama:?}", ids.len());
        assert_eq!(mine[0], llama[0], "first token");
    }

    /// The whole gpt-oss-20b against llama.cpp on the same GGUF: first greedy
    /// token of a chat prompt. One engine at a time: the file is 12.1 GB and the
    /// PC has 15 GB, so candle answers and lets go before llama.cpp loads.
    #[test]
    #[ignore = "needs gpt-oss-20b-MXFP4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn gpt_oss_full_first_token_matches_llama_cpp() {
        let (path, ids) = gpt_oss_full();
        let mine = {
            let mut ours = candle_cpu(&path);
            assert_eq!(ModelConfig::read(&path).unwrap().num_layers, 24);
            futures::executor::block_on(generate(&mut ours, &ids, 8, &[]))
                .unwrap()
                .0
        };
        let mut theirs = LlamaSession::new(&path, context_for(ids.len(), 8, 0)).unwrap();
        let (llama, _) = futures::executor::block_on(generate(&mut theirs, &ids, 8, &[])).unwrap();
        let agree = mine.iter().zip(&llama).take_while(|(a, b)| a == b).count();
        println!("full model greedy candle {mine:?} llama {llama:?}, prefix {agree}/8");
        assert_eq!(mine[0], llama[0], "first token");
    }

    /// The whole model in `path` on candle's CPU path.
    fn candle_cpu(path: &Path) -> Stage {
        let config = ModelConfig::read(path).unwrap();
        Stage::load(
            &mut GgufFile::open(path).unwrap(),
            StageSpec::full(&config),
            &Device::Cpu,
        )
        .unwrap()
    }

    /// The path of the whole gpt-oss-20b and a chat prompt for it, tokenized.
    fn gpt_oss_full() -> (std::path::PathBuf, Vec<u32>) {
        let dir = test_models_dir();
        let ids = tokenize(&gpt_oss_tokenizer(&dir), GPT_OSS_PROMPTS[1]).unwrap();
        (dir.join(ModelId::GptOss20b.file().name), ids)
    }

    fn gpt_oss_tokenizer(dir: &Path) -> Tokenizer {
        Tokenizer::from_file(dir.join(ModelId::GptOss20b.tokenizer().name)).unwrap()
    }

    /// Speed of the four-block cut: candle on the GPU (MXFP4 experts in host
    /// memory) against llama.dll. Prints tok/s; asserts nothing.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs gpt-oss-20b-first4.gguf in IAMULE_TEST_MODEL, IAMULE_LLAMA_DLL and a CUDA build"]
    fn gpt_oss_first4_speed_candle_gpu_vs_llama_cpp() {
        first4_speed_candle_gpu_vs_llama_cpp(
            "gpt-oss-20b-first4.gguf",
            ModelId::GptOss20b,
            GPT_OSS_PROMPTS[0],
        );
    }

    /// Speed of the whole model on the CPU: candle against llama.dll with no
    /// layer on the GPU, 48 greedy tokens after one warm-up, one engine at a time.
    #[test]
    #[ignore = "needs gpt-oss-20b-MXFP4.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn gpt_oss_full_speed_candle_cpu_vs_llama_cpp() {
        let (path, ids) = gpt_oss_full();
        let rate = |s: &GenStats| s.tokens as f64 / s.elapsed.as_secs_f64();
        {
            let mut ours = candle_cpu(&path);
            futures::executor::block_on(generate(&mut ours, &ids, 4, &[])).unwrap();
            let (_, stats) =
                futures::executor::block_on(generate(&mut ours, &ids, 48, &[])).unwrap();
            println!("candle {:.2} tok/s", rate(&stats));
        }
        let mut theirs = LlamaSession::new(&path, context_for(ids.len(), 48, 0)).unwrap();
        futures::executor::block_on(generate(&mut theirs, &ids, 4, &[])).unwrap();
        let (_, stats) = futures::executor::block_on(generate(&mut theirs, &ids, 48, &[])).unwrap();
        println!("llama.cpp {:.2} tok/s", rate(&stats));
    }

    /// Runs the four-block cut `file` of `model` on candle (CPU) and on
    /// llama.cpp over six prompts, eight greedy tokens each. Four blocks are
    /// very sensitive to rounding (and to a router near-tie), so the bounds
    /// are loose: the first token agrees in at least five of the six prompts and
    /// two prompts agree on all eight tokens.
    fn agree_with_llama_cpp(file: &str, model: ModelId, prompts: [&str; 6]) {
        agree_with_llama_cpp_bounds(file, model, prompts, 5, 2);
    }

    fn agree_with_llama_cpp_bounds(
        file: &str,
        model: ModelId,
        prompts: [&str; 6],
        min_first: usize,
        min_whole: usize,
    ) {
        agree_on(
            file,
            model.tokenizer().name,
            prompts,
            min_first,
            min_whole,
            0,
        );
    }

    /// The most probable tokens candle gives after some text, with their logits
    /// (highest first), and the gap in probability between the first two.
    struct Leaders {
        top: Vec<(u32, f32)>,
        prob_gap: f32,
    }

    impl Leaders {
        /// How far below candle's favourite `token` sits in logits, with its rank,
        /// or `None` when it is outside the leaders kept.
        fn deficit(&self, token: u32) -> Option<(usize, f32)> {
            let rank = self.top.iter().position(|&(id, _)| id == token)?;
            Some((rank + 1, self.top[0].1 - self.top[rank].1))
        }
    }

    fn leaders(stage: &mut Stage, seen: &[u32]) -> Leaders {
        let mut cache = stage.new_cache();
        let hidden = stage
            .forward(&stage.embed(seen).unwrap(), 0, &mut cache, &NoExperts)
            .unwrap();
        let logits = stage.logits(&hidden).unwrap();
        let logits = logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let best = logits[order[0]];
        let sum: f32 = logits.iter().map(|x| (x - best).exp()).sum();
        Leaders {
            prob_gap: (1.0 - (logits[order[1]] - best).exp()) / sum,
            top: order[..16]
                .iter()
                .map(|&id| (id as u32, logits[id]))
                .collect(),
        }
    }

    /// The CPU, or (in a build with the `cuda` feature, with `IAMULE_TEST_GPU` set) the GPU:
    /// the parity tests then check the GPU kernels, experts included.
    fn parity_device() -> Device {
        #[cfg(feature = "cuda")]
        if std::env::var_os("IAMULE_TEST_GPU").is_some() {
            let device = Device::cuda_if_available(0).unwrap();
            assert!(device.is_cuda(), "computed off the GPU");
            return device;
        }
        Device::Cpu
    }

    /// Same as `agree_with_llama_cpp_bounds` for a model without a `ModelId`
    /// (its tokenizer file is named directly).
    fn agree_on(
        file: &str,
        tokenizer_file: &str,
        prompts: [&str; 6],
        min_first: usize,
        min_whole: usize,
        min_prompt_tokens: usize,
    ) {
        agree_on_layers(
            file,
            tokenizer_file,
            prompts,
            [min_first, min_whole, min_prompt_tokens],
            4,
        );
    }

    /// [`agree_on`] for a cut of `layers` layers; `bounds` are `min_first`,
    /// `min_whole` and `min_prompt_tokens`.
    fn agree_on_layers(
        file: &str,
        tokenizer_file: &str,
        prompts: [&str; 6],
        bounds: [usize; 3],
        layers: usize,
    ) {
        agree_on_layers_within(file, tokenizer_file, prompts, bounds, layers, None);
    }

    /// [`agree_on_layers`] with, when `max_deficit` is set, a margin check on top of the
    /// bounds: wherever the engines part, llama.cpp's token must be one of candle's top
    /// two and under `max_deficit` logits below its favourite (a near-tie that rounding
    /// alone can flip); any other divergence fails.
    fn agree_on_layers_within(
        file: &str,
        tokenizer_file: &str,
        prompts: [&str; 6],
        bounds: [usize; 3],
        layers: usize,
        max_deficit: Option<f32>,
    ) {
        let [min_first, min_whole, min_prompt_tokens] = bounds;
        let dir = test_models_dir();
        let path = dir.join(file);
        let tokenizer = Tokenizer::from_file(dir.join(tokenizer_file)).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        assert_eq!(config.num_layers, layers);
        // candle answers first and is dropped before `llama.dll` loads the same file, so
        // the two copies of a multi-GB cut are never in memory together.
        let mut ours = Stage::load(
            &mut GgufFile::open(&path).unwrap(),
            StageSpec::full(&config),
            &parity_device(),
        )
        .unwrap();
        let mut answers = Vec::new();
        for text in prompts {
            let ids = tokenize(&tokenizer, text).unwrap();
            assert!(
                ids.len() >= min_prompt_tokens,
                "prompt under {min_prompt_tokens} tokens: {text}"
            );
            let (mine, _) = futures::executor::block_on(generate(&mut ours, &ids, 8, &[])).unwrap();
            // Where candle puts its two most probable tokens at every step: when llama.cpp
            // diverges, a small logit gap with its token second means rounding alone.
            let tops: Vec<_> = (0..mine.len())
                .map(|step| {
                    let seen: Vec<u32> = ids.iter().chain(&mine[..step]).copied().collect();
                    leaders(&mut ours, &seen)
                })
                .collect();
            println!(
                "{text:?}: candle first-step top-1 minus top-2 probability {:.4}",
                tops[0].prob_gap
            );
            answers.push((ids, mine, tops));
        }
        drop(ours);
        let mut theirs = LlamaSession::new(&path, context_for(64, 8, 0)).unwrap();
        let (mut candle, mut llama) = (Vec::new(), Vec::new());
        let mut too_far = Vec::new();
        for (text, (ids, mine, tops)) in prompts.iter().zip(answers) {
            let (theirs_ids, _) =
                futures::executor::block_on(generate(&mut theirs, &ids, 8, &[])).unwrap();
            let agree = mine
                .iter()
                .zip(&theirs_ids)
                .take_while(|(a, b)| a == b)
                .count();
            if let (Some(top), Some(&theirs_id)) = (tops.get(agree), theirs_ids.get(agree))
                && mine.get(agree) != Some(&theirs_id)
            {
                // The step where the engines part, in candle's own logits: how far
                // below its favourite llama.cpp's token sits.
                println!(
                    "{text:?}: diverges at step {agree}: candle {}, llama {theirs_id}; llama's token is {} in candle (top-2 probability gap {:.4}, top-1 minus top-2 {:.4} logits)",
                    mine[agree],
                    top.deficit(theirs_id).map_or_else(
                        || "outside candle's top 16".to_string(),
                        |(rank, gap)| format!("#{rank}, {gap:.4} logits below the favourite"),
                    ),
                    top.prob_gap,
                    top.top[0].1 - top.top[1].1
                );
                if let Some(max) = max_deficit
                    && !top
                        .deficit(theirs_id)
                        .is_some_and(|(rank, gap)| rank <= 2 && gap < max)
                {
                    too_far.push(format!("{text:?}: step {agree}"));
                }
            }
            candle.push(mine);
            llama.push(theirs_ids);
        }
        assert!(
            too_far.is_empty(),
            "divergences that are not near-ties (under {max_deficit:?} logits): {too_far:#?}"
        );
        assert_agreement(&prompts, &candle, &llama, min_first, min_whole);
    }

    /// Prints how far each prompt's candle answer agrees with llama.cpp's and
    /// asserts the bounds: the first token agrees in at least `min_first`
    /// prompts and the whole answer in at least `min_whole`.
    fn assert_agreement(
        prompts: &[&str],
        candle: &[Vec<u32>],
        llama: &[Vec<u32>],
        min_first: usize,
        min_whole: usize,
    ) {
        let (mut first_agrees, mut whole_agrees, mut mismatches, mut prefix_lens) =
            (0, 0, Vec::new(), Vec::new());
        for ((text, mine), llama) in prompts.iter().zip(candle).zip(llama) {
            let agree = mine.iter().zip(llama).take_while(|(a, b)| a == b).count();
            println!("{text:?}\n  candle {mine:?}\n  llama  {llama:?}\n  agree {agree}/8");
            if mine[0] == llama[0] {
                first_agrees += 1;
            } else {
                mismatches.push(format!("{text:?}: first token {} vs {}", mine[0], llama[0]));
            }
            whole_agrees += usize::from(agree == mine.len());
            prefix_lens.push(agree);
        }
        println!(
            "first token {first_agrees}/6, whole answer {whole_agrees}/6, prefixes {prefix_lens:?}: {mismatches:#?}"
        );
        assert!(
            first_agrees >= min_first && whole_agrees >= min_whole,
            "need first>={min_first} whole>={min_whole}: {mismatches:#?}"
        );
    }

    /// Speed of the four-block Qwen3.5 cut: candle on the GPU (build with the
    /// `cuda` feature) against `llama.dll` (the device `IAMULE_DEVICE` picks),
    /// 48 greedy tokens each after one warm-up run. Prints tok/s; asserts nothing.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs Qwen3.5-35B-A3B-first4.gguf in IAMULE_TEST_MODEL, IAMULE_LLAMA_DLL and a CUDA build"]
    fn qwen35_first4_speed_candle_gpu_vs_llama_cpp() {
        first4_speed_candle_gpu_vs_llama_cpp(
            "Qwen3.5-35B-A3B-first4.gguf",
            ModelId::Qwen35_35bA3b,
            "<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );
    }

    /// Speed of the Inkling-2-Mini cut (8 visits instead of 48), same setup as
    /// the Qwen3.5 one: the cut fits in RAM, so it measures the compute of the
    /// experts without the paging the whole model needs on a 15 GB PC.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs Inkling-2-Mini-first4.gguf in IAMULE_TEST_MODEL, IAMULE_LLAMA_DLL and a CUDA build"]
    fn inkling2_first4_speed_candle_gpu_vs_llama_cpp() {
        first4_speed_candle_gpu_vs_llama_cpp(
            "Inkling-2-Mini-first4.gguf",
            ModelId::Inkling2Mini,
            INKLING_PROMPTS[0],
        );
    }

    /// Speed of the four-block Qwen3.8 cut, same setup as the Qwen3.5 one.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs Qwen3.8-27B-first4.gguf in IAMULE_TEST_MODEL, IAMULE_LLAMA_DLL and a CUDA build"]
    fn qwen38_first4_speed_candle_gpu_vs_llama_cpp() {
        first4_speed_candle_gpu_vs_llama_cpp(
            "Qwen3.8-27B-first4.gguf",
            ModelId::Qwen38_27b,
            "<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );
    }

    /// Speed of the four-block Qwen3.5-2B cut, same setup as the Qwen3.8 one.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs Qwen3.5-2B-first4.gguf in IAMULE_TEST_MODEL, IAMULE_LLAMA_DLL and a CUDA build"]
    fn qwen35_2b_first4_speed_candle_gpu_vs_llama_cpp() {
        first4_speed_candle_gpu_vs_llama_cpp(
            "Qwen3.5-2B-first4.gguf",
            ModelId::Qwen35_2b,
            "<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );
    }

    /// Speed of the four-block Qwen3.5-9B cut, same setup as the Qwen3.8 one.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs Qwen3.5-9B-first4.gguf in IAMULE_TEST_MODEL, IAMULE_LLAMA_DLL and a CUDA build"]
    fn qwen35_9b_first4_speed_candle_gpu_vs_llama_cpp() {
        first4_speed_candle_gpu_vs_llama_cpp(
            "Qwen3.5-9B-first4.gguf",
            ModelId::Qwen35_9b,
            "<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );
    }

    /// Speed of the four-block Qwen3.5-122B cut, same setup as the Qwen3.5 one.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs Qwen3.5-122B-A10B-first4.gguf in IAMULE_TEST_MODEL, IAMULE_LLAMA_DLL and a CUDA build"]
    fn qwen35_122b_first4_speed_candle_gpu_vs_llama_cpp() {
        first4_speed_candle_gpu_vs_llama_cpp(
            "Qwen3.5-122B-A10B-first4.gguf",
            ModelId::Qwen35_122bA10b,
            "<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );
    }

    /// Speed of the four-block Qwen3.5-397B cut (128 experts), same setup as the Qwen3.5 one.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs Qwen3.5-397B-A17B-first4.gguf in IAMULE_TEST_MODEL, IAMULE_LLAMA_DLL and a CUDA build"]
    fn qwen35_397b_first4_speed_candle_gpu_vs_llama_cpp() {
        first4_speed_candle_gpu_vs_llama_cpp(
            "Qwen3.5-397B-A17B-first4.gguf",
            ModelId::Qwen35_397bA17b,
            "<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );
    }

    /// Speed of the four-block Flint cut, same setup as the Qwen3.5 one.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires Flint-v1.1-cut.gguf in the local models dir (IAMULE_TEST_MODEL), IAMULE_LLAMA_DLL and a CUDA build"]
    fn flint_first4_speed_candle_gpu_vs_llama_cpp() {
        first4_speed_candle_gpu_vs_llama_cpp(
            "Flint-v1.1-cut.gguf",
            ModelId::Flint1_1,
            "<|system|>Be brief.<|user|>Hi<|assistant|>",
        );
    }

    /// Runs the four-block cut `file` of `model` three rounds of 48 greedy
    /// tokens on candle (GPU) and on `llama.dll`, and prints both tok/s.
    #[cfg(feature = "cuda")]
    fn first4_speed_candle_gpu_vs_llama_cpp(file: &str, model: ModelId, prompt: &str) {
        let dir = test_models_dir();
        let path = dir.join(file);
        let tokenizer = Tokenizer::from_file(dir.join(model.tokenizer().name)).unwrap();
        let config = ModelConfig::read(&path).unwrap();
        let ids = tokenize(&tokenizer, prompt).unwrap();
        // `IAMULE_TEST_CPU` runs the candle trunk on the CPU, to compare it with the GPU.
        let device = if std::env::var_os("IAMULE_TEST_CPU").is_some() {
            Device::Cpu
        } else {
            let device = Device::cuda_if_available(0).unwrap();
            assert!(device.is_cuda(), "computed off the GPU");
            device
        };
        let mut ours = Stage::load(
            &mut GgufFile::open(&path).unwrap(),
            StageSpec::full(&config),
            &device,
        )
        .unwrap();
        let mut theirs = LlamaSession::new(&path, context_for(64, 48, 0)).unwrap();
        for round in 0..3 {
            let (_, mine) =
                futures::executor::block_on(generate(&mut ours, &ids, 48, &[])).unwrap();
            let (_, llama) =
                futures::executor::block_on(generate(&mut theirs, &ids, 48, &[])).unwrap();
            let rate = |s: &GenStats| s.tokens as f64 / s.elapsed.as_secs_f64();
            println!(
                "round {round}: candle {:.1} tok/s, llama.cpp {:.1} tok/s",
                rate(&mine),
                rate(&llama)
            );
        }
    }

    #[test]
    fn a_turn_context_grows_in_steps_and_stops_at_the_model_limit() {
        assert_eq!(context_for_turn(54, 0, 40_960), 1024);
        assert_eq!(context_for_turn(1024, 0, 40_960), 1024);
        assert_eq!(context_for_turn(1020, 4, 40_960), 2048);
        assert_eq!(context_for_turn(50_000, 0, 40_960), 40_960);
    }

    #[test]
    fn a_long_call_goes_in_batches() {
        assert_eq!(batches(5, 2048), vec![0..5]);
        assert_eq!(batches(4097, 2048), vec![0..2048, 2048..4096, 4096..4097]);
        assert!(batches(0, 2048).is_empty());
    }

    fn qwen3_4b() -> PathBuf {
        test_models_dir().join("Qwen3-4B-Q4_K_M.gguf")
    }

    /// Greedy next token of `ids` by a session of its own, all decoded in one call.
    fn next_alone(model: &Arc<LlamaModel>, ids: &[u32], n_ctx: u32) -> u32 {
        let mut alone = model.session(n_ctx, BENCH_UBATCH).unwrap();
        *futures::executor::block_on(alone.argmax(ids, 0))
            .unwrap()
            .last()
            .unwrap()
    }

    #[test]
    #[ignore = "needs Qwen3-4B-Q4_K_M.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn a_session_restores_its_prefix_after_growing() {
        let model = LlamaModel::load(&qwen3_4b()).unwrap();
        let mut session = model.session(256, BENCH_UBATCH).unwrap();
        let prompt = [9707u32, 11, 1246, 525, 498, 30];
        let (mut all, _) =
            futures::executor::block_on(generate(&mut session, &prompt, 8, &[])).unwrap();
        let mut ids = prompt.to_vec();
        ids.append(&mut all);
        session.reserve(2048).unwrap();
        assert_eq!(session.n_ctx(), 2048);
        let ours = session.argmax_after(&ids, &[9707], ids.len()).unwrap();
        ids.push(9707);
        assert_eq!(ours.last(), Some(&next_alone(&model, &ids, 2048)));
    }

    #[test]
    #[ignore = "needs Qwen3-4B-Q4_K_M.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn a_session_asked_from_nowhere_decodes_what_it_lacks() {
        let model = LlamaModel::load(&qwen3_4b()).unwrap();
        let prompt = [9707u32, 11, 1246, 525, 498, 30, 9707];
        let n = prompt.len();
        let mut empty = model.session(1024, BENCH_UBATCH).unwrap();
        let theirs = empty
            .argmax_after(&prompt[..n - 1], &prompt[n - 1..], n - 1)
            .unwrap();
        assert_eq!(theirs.last(), Some(&next_alone(&model, &prompt, 1024)));
        // It now holds the whole prompt: asking again from a shorter prefix rolls back.
        let again = empty.argmax_after(&prompt[..2], &prompt[2..], 2).unwrap();
        assert_eq!(again.last(), theirs.last());
    }

    #[test]
    #[ignore = "needs Qwen3-4B-Q4_K_M.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn two_sessions_of_one_model_answer_as_each_alone() {
        let model = LlamaModel::load(&qwen3_4b()).unwrap();
        let (pa, pb) = (vec![9707u32, 11, 1246], vec![785u32, 6722, 315, 9625, 374]);
        let alone = |prompt: &[u32]| {
            let mut s = model.session(1024, BENCH_UBATCH).unwrap();
            futures::executor::block_on(generate(&mut s, prompt, 16, &[]))
                .unwrap()
                .0
        };
        let (want_a, want_b) = (alone(&pa), alone(&pb));
        let (mut a, mut b) = (
            model.session(1024, BENCH_UBATCH).unwrap(),
            model.session(1024, BENCH_UBATCH).unwrap(),
        );
        let (mut ta, mut tb) = (pa.clone(), pb.clone());
        let next = |s: &mut LlamaSession, ids: &mut Vec<u32>| {
            let offset = if s.held.is_empty() { 0 } else { ids.len() - 1 };
            let fed = &ids[offset..];
            let token = *futures::executor::block_on(s.argmax(fed, offset))
                .unwrap()
                .last()
                .unwrap();
            ids.push(token);
        };
        for _ in 0..16 {
            next(&mut a, &mut ta);
            next(&mut b, &mut tb);
        }
        assert_eq!(ta[pa.len()..], want_a[..]);
        assert_eq!(tb[pb.len()..], want_b[..]);
    }

    #[test]
    #[ignore = "needs Qwen3-4B-Q4_K_M.gguf in IAMULE_TEST_MODEL and IAMULE_LLAMA_DLL"]
    fn a_prompt_longer_than_a_batch_decodes() {
        let model = LlamaModel::load(&qwen3_4b()).unwrap();
        let prompt = vec![9707u32; 2500];
        let mut session = model.session(3072, BENCH_UBATCH).unwrap();
        let all = futures::executor::block_on(session.argmax(&prompt, 0)).unwrap();
        assert_eq!(all.len(), 2500);
        let mut by_hand = model.session(3072, BENCH_UBATCH).unwrap();
        futures::executor::block_on(by_hand.argmax(&prompt[..2048], 0)).unwrap();
        let rest = futures::executor::block_on(by_hand.argmax(&prompt[2048..], 2048)).unwrap();
        assert_eq!(all.last(), rest.last());
    }

    #[test]
    fn the_context_limit_is_an_error_not_an_abort() {
        assert!(ensure_fits(256, 0, 256).is_ok());
        assert!(ensure_fits(256, 255, 1).is_ok());
        assert!(ensure_fits(256, 0, 257).is_err());
        assert!(ensure_fits(256, 256, 1).is_err());
        assert!(ensure_fits(54, 0, 54).is_ok());
        assert!(ensure_fits(54, 0, 55).is_err());
    }
}
