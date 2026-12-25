//! Image encoder backed by llama.cpp's `mtmd.dll`, running on the CPU without text weights.
//!
//! Opens a vocab-only copy of the text model's GGUF header (stripped of `split.*` keys)
//! alongside the `mmproj` GGUF, encodes an RGB image into decoder embedding rows and their
//! M-RoPE `(t, x, y)` positions, and frees everything on drop.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::gguf_file::{self, Content, Value};

use crate::backends::{VISION, VISION_UNSUPPORTED};
use crate::cuda_libs::dll_missing;

const MIN_SIDE: u32 = 1;
const MAX_SIDE: u32 = 8192;
const MIN_TOKENS: u32 = 64;
const MAX_TOKENS: u32 = 4096;

/// Packed 8-bit RGB image (`width * height * 3` bytes, row-major).
pub struct RgbImage<'a> {
    pub width: u32,
    pub height: u32,
    pub pixels: &'a [u8],
}

/// Embedding rows produced by encoding one image.
///
/// `positions`: `(t, x, y)` of each row, from 0.
pub struct ImageRows {
    pub rows: Vec<f32>,
    pub width: usize,
    pub n_pos: u32,
    pub positions: Vec<[u32; 3]>,
}

/// Loaded `mtmd` vision encoder for one text model width and token budget.
pub struct Vision {
    inner: ffi::Inner,
}

impl Vision {
    /// Validates the token budget, DLL folder, text header and `mmproj`, then loads the
    /// vision encoder on the CPU.
    pub fn open(libs: &Path, text_gguf: &Path, mmproj: &Path, max_tokens: u32) -> Result<Self> {
        validate_max_tokens(max_tokens)?;
        let Some(archive) = VISION else {
            bail!("{VISION_UNSUPPORTED}");
        };
        for dll in archive.dlls {
            ensure!(
                !dll_missing(libs, dll),
                "vision library {} is missing or has the wrong size in {}",
                dll.name(),
                libs.display()
            );
        }
        let header = read_vocab_header(text_gguf)?;
        check_mmproj(mmproj, header.width)?;
        let vocab = temp_vocab()?;
        header.write(&vocab)?;
        let inner = ffi::Inner::open(libs, &vocab, mmproj, header.width, max_tokens)?;
        Ok(Self { inner })
    }

    /// Encodes `image` into embedding rows and M-RoPE positions.
    pub fn encode(&self, image: &RgbImage) -> Result<ImageRows> {
        validate_image(image)?;
        self.inner.encode(image)
    }
}

fn validate_max_tokens(max_tokens: u32) -> Result<()> {
    ensure!(
        (MIN_TOKENS..=MAX_TOKENS).contains(&max_tokens),
        "max_tokens must be in {MIN_TOKENS}..={MAX_TOKENS}, got {max_tokens}"
    );
    Ok(())
}

fn validate_image(image: &RgbImage) -> Result<()> {
    ensure!(
        (MIN_SIDE..=MAX_SIDE).contains(&image.width)
            && (MIN_SIDE..=MAX_SIDE).contains(&image.height),
        "image dimensions must be in {MIN_SIDE}..={MAX_SIDE}, got {}x{}",
        image.width,
        image.height
    );
    let expected = image.width as usize * image.height as usize * 3;
    ensure!(
        image.pixels.len() == expected,
        "expected {expected} RGB bytes for {}x{}, got {}",
        image.width,
        image.height,
        image.pixels.len()
    );
    Ok(())
}

/// A text GGUF's metadata, and the width of its embeddings (`<arch>.embedding_length`).
struct VocabHeader {
    content: Content,
    width: usize,
}

fn read_vocab_header(text_gguf: &Path) -> Result<VocabHeader> {
    let content = read_gguf(text_gguf)
        .with_context(|| format!("reading text GGUF {}", text_gguf.display()))?;
    let arch = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .context("text GGUF lacks general.architecture")?;
    let key = format!("{arch}.embedding_length");
    let width_u64 = content
        .metadata
        .get(&key)
        .with_context(|| format!("text GGUF lacks {key}"))?
        .to_u64()
        .with_context(|| format!("{key} is not an integer"))?;
    let width = usize::try_from(width_u64).context("embedding_length does not fit in usize")?;
    ensure!(width > 0, "{key} must be greater than 0");
    Ok(VocabHeader { content, width })
}

impl VocabHeader {
    /// Writes the metadata without tensors and without `split.*` keys to `out`.
    fn write(&self, out: &Path) -> Result<()> {
        let mut metadata: Vec<(&str, &Value)> = self
            .content
            .metadata
            .iter()
            .filter(|(k, _)| !k.starts_with("split."))
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        metadata.sort_by_key(|(k, _)| *k);

        let file = File::create(out).with_context(|| format!("creating {}", out.display()))?;
        let mut writer = BufWriter::new(file);
        gguf_file::write(&mut writer, &metadata, &[])
            .with_context(|| format!("writing vocab GGUF {}", out.display()))
    }
}

/// Validates that `mmproj` is a readable GGUF whose vision projection matches `width` and
/// that does not use deepstack layers.
fn check_mmproj(mmproj: &Path, width: usize) -> Result<()> {
    let content =
        read_gguf(mmproj).with_context(|| format!("reading mmproj GGUF {}", mmproj.display()))?;
    let proj_dim = content
        .metadata
        .get("clip.vision.projection_dim")
        .context("mmproj lacks clip.vision.projection_dim")?
        .to_u64()
        .context("clip.vision.projection_dim is not an integer")?;
    ensure!(
        proj_dim == width as u64,
        "mmproj projection_dim ({proj_dim}) does not match text embedding_length ({width})"
    );
    if let Some(deepstack) = content.metadata.get("clip.vision.is_deepstack_layers") {
        let flags = deepstack
            .to_vec()
            .context("clip.vision.is_deepstack_layers is not an array")?;
        for (i, flag) in flags.iter().enumerate() {
            ensure!(
                !flag.to_bool().with_context(|| format!(
                    "clip.vision.is_deepstack_layers[{i}] is not a bool"
                ))?,
                "mmproj uses deepstack layers (layer {i}), which are not supported"
            );
        }
    }
    Ok(())
}

fn read_gguf(path: &Path) -> Result<Content> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    Ok(Content::read(&mut reader)?)
}

/// A unique temporary GGUF, removed on drop.
fn temp_vocab() -> Result<tempfile::TempPath> {
    Ok(tempfile::Builder::new()
        .prefix("iamule-vocab-")
        .suffix(".gguf")
        .tempfile()
        .context("creating a temporary vocab GGUF")?
        .into_temp_path())
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod ffi {
    use std::ffi::{c_char, c_int, c_void};
    use std::path::Path;
    use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

    use anyhow::{Context, Result, bail, ensure};
    use iamule_model::ggml::{Kind, backend_libs, open_library, preload};

    use super::{ImageRows, RgbImage};
    use crate::llama::{LlamaModelParams, c_path, sym};

    const MTMD_INPUT_CHUNK_TYPE_IMAGE: c_int = 1;
    const MEDIA_MARKER: &[u8] = b"<__media__>\0";

    #[repr(C)]
    struct MtmdContextParams {
        use_gpu: bool,
        device: *mut c_void,
        print_timings: bool,
        n_threads: i32,
        image_marker: *const c_char,
        media_marker: *const c_char,
        flash_attn_type: i32,
        warmup: bool,
        image_min_tokens: i32,
        image_max_tokens: i32,
        cb_eval: *const c_void,
        cb_eval_user_data: *mut c_void,
        batch_max_tokens: i32,
        progress_callback: *const c_void,
        progress_callback_user_data: *mut c_void,
    }

    #[repr(C)]
    struct MtmdInputText {
        text: *const c_char,
        text_len: usize,
        add_special: bool,
        parse_special: bool,
    }

    #[repr(C)]
    struct MtmdDecoderPos {
        t: u32,
        x: u32,
        y: u32,
        _z: u32,
    }

    struct Symbols {
        dev_by_type: unsafe extern "C" fn(c_int) -> *mut c_void,
        backend_load: unsafe extern "C" fn(*const c_char) -> bool,
        backend_init: unsafe extern "C" fn(),
        model_default_params: unsafe extern "C" fn() -> LlamaModelParams,
        model_load: unsafe extern "C" fn(*const c_char, LlamaModelParams) -> *mut c_void,
        model_free: unsafe extern "C" fn(*mut c_void),
        context_params_default: unsafe extern "C" fn() -> MtmdContextParams,
        init_from_file:
            unsafe extern "C" fn(*const c_char, *const c_void, MtmdContextParams) -> *mut c_void,
        mtmd_free: unsafe extern "C" fn(*mut c_void),
        decode_use_mrope: unsafe extern "C" fn(*const c_void) -> bool,
        support_vision: unsafe extern "C" fn(*const c_void) -> bool,
        bitmap_init: unsafe extern "C" fn(u32, u32, *const u8) -> *mut c_void,
        bitmap_free: unsafe extern "C" fn(*mut c_void),
        chunks_init: unsafe extern "C" fn() -> *mut c_void,
        chunks_size: unsafe extern "C" fn(*const c_void) -> usize,
        chunks_get: unsafe extern "C" fn(*const c_void, usize) -> *const c_void,
        chunks_free: unsafe extern "C" fn(*mut c_void),
        chunk_get_type: unsafe extern "C" fn(*const c_void) -> c_int,
        chunk_get_tokens_image: unsafe extern "C" fn(*const c_void) -> *const c_void,
        chunk_get_n_tokens: unsafe extern "C" fn(*const c_void) -> usize,
        chunk_get_n_pos: unsafe extern "C" fn(*const c_void) -> i32,
        image_tokens_get_decoder_pos:
            unsafe extern "C" fn(*const c_void, i32, usize) -> MtmdDecoderPos,
        tokenize: unsafe extern "C" fn(
            *const c_void,
            *mut c_void,
            *const MtmdInputText,
            *const *const c_void,
            usize,
        ) -> i32,
        encode_chunk: unsafe extern "C" fn(*mut c_void, *const c_void) -> i32,
        get_output_embd: unsafe extern "C" fn(*mut c_void) -> *const f32,
        // Last field: the function pointers above die with the loaded libraries.
        _libs: Vec<libloading::Library>,
    }

    unsafe impl Send for Symbols {}
    unsafe impl Sync for Symbols {}

    impl Symbols {
        fn load(dir: &Path) -> Result<Self> {
            // SAFETY: libraries are kept alive in `_libs` inside the process-wide `OnceLock`.
            unsafe {
                let mut libs = preload(dir, Kind::in_dir(dir))?;
                let llama_path = dir.join("llama.dll");
                let llama = open_library(&llama_path)
                    .with_context(|| format!("loading {}", llama_path.display()))?;
                let mtmd_path = dir.join("mtmd.dll");
                let mtmd = open_library(&mtmd_path)
                    .with_context(|| format!("loading {}", mtmd_path.display()))?;
                let ggml = &libs[libs.len() - 1];

                let syms = Self {
                    dev_by_type: sym(ggml, b"ggml_backend_dev_by_type\0")?,
                    backend_load: sym(ggml, b"ggml_backend_load\0")?,
                    backend_init: sym(&llama, b"llama_backend_init\0")?,
                    model_default_params: sym(&llama, b"llama_model_default_params\0")?,
                    model_load: sym(&llama, b"llama_model_load_from_file\0")?,
                    model_free: sym(&llama, b"llama_model_free\0")?,
                    context_params_default: sym(&mtmd, b"mtmd_context_params_default\0")?,
                    init_from_file: sym(&mtmd, b"mtmd_init_from_file\0")?,
                    mtmd_free: sym(&mtmd, b"mtmd_free\0")?,
                    decode_use_mrope: sym(&mtmd, b"mtmd_decode_use_mrope\0")?,
                    support_vision: sym(&mtmd, b"mtmd_support_vision\0")?,
                    bitmap_init: sym(&mtmd, b"mtmd_bitmap_init\0")?,
                    bitmap_free: sym(&mtmd, b"mtmd_bitmap_free\0")?,
                    chunks_init: sym(&mtmd, b"mtmd_input_chunks_init\0")?,
                    chunks_size: sym(&mtmd, b"mtmd_input_chunks_size\0")?,
                    chunks_get: sym(&mtmd, b"mtmd_input_chunks_get\0")?,
                    chunks_free: sym(&mtmd, b"mtmd_input_chunks_free\0")?,
                    chunk_get_type: sym(&mtmd, b"mtmd_input_chunk_get_type\0")?,
                    chunk_get_tokens_image: sym(&mtmd, b"mtmd_input_chunk_get_tokens_image\0")?,
                    chunk_get_n_tokens: sym(&mtmd, b"mtmd_input_chunk_get_n_tokens\0")?,
                    chunk_get_n_pos: sym(&mtmd, b"mtmd_input_chunk_get_n_pos\0")?,
                    image_tokens_get_decoder_pos: sym(
                        &mtmd,
                        b"mtmd_image_tokens_get_decoder_pos\0",
                    )?,
                    tokenize: sym(&mtmd, b"mtmd_tokenize\0")?,
                    encode_chunk: sym(&mtmd, b"mtmd_encode_chunk\0")?,
                    get_output_embd: sym(&mtmd, b"mtmd_get_output_embd\0")?,
                    _libs: {
                        libs.push(llama);
                        libs.push(mtmd);
                        libs
                    },
                };
                Ok(syms)
            }
        }
    }

    static SYMBOLS: OnceLock<Symbols> = OnceLock::new();
    /// Serializes backend registration, model/context creation, encoding and freeing.
    static ENGINE: Mutex<()> = Mutex::new(());

    fn lock() -> MutexGuard<'static, ()> {
        ENGINE.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The libraries of the first `dir` asked for, loaded once. Call with `ENGINE` held.
    fn symbols(dir: &Path) -> Result<&'static Symbols> {
        if let Some(lib) = SYMBOLS.get() {
            return Ok(lib);
        }
        let lib = Symbols::load(dir)?;
        // SAFETY: `lib` keeps the libraries alive and every path is a valid C string.
        unsafe {
            if (lib.dev_by_type)(0).is_null() {
                // Only the CPU variants: the first of the list is the graphics backend.
                for name in backend_libs(Kind::in_dir(dir)).into_iter().skip(1) {
                    let path = c_path(&dir.join(name))?;
                    let _ = (lib.backend_load)(path.as_ptr());
                }
            }
            ensure!(
                !(lib.dev_by_type)(0).is_null(),
                "ggml could not register a CPU backend from {}",
                dir.display()
            );
            (lib.backend_init)();
        }
        Ok(SYMBOLS.get_or_init(|| lib))
    }

    /// An `mtmd` object, freed on drop.
    struct Owned {
        ptr: *mut c_void,
        free: unsafe extern "C" fn(*mut c_void),
    }

    impl Drop for Owned {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: allocated by the matching `init` function and freed once.
                unsafe { (self.free)(self.ptr) };
            }
        }
    }

    pub(super) struct Inner {
        lib: &'static Symbols,
        model: *mut c_void,
        ctx: *mut c_void,
        width: usize,
    }

    // SAFETY: every FFI call on `model` and `ctx` holds the global `ENGINE` mutex.
    unsafe impl Send for Inner {}
    unsafe impl Sync for Inner {}

    impl Inner {
        pub(super) fn open(
            libs: &Path,
            vocab_gguf: &Path,
            mmproj: &Path,
            width: usize,
            max_tokens: u32,
        ) -> Result<Self> {
            let vocab_c = c_path(vocab_gguf)?;
            let mmproj_c = c_path(mmproj)?;
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8)) as i32;

            let _guard = lock();
            let lib = symbols(libs)?;
            // SAFETY: `lib` is loaded and both paths are valid C strings.
            let model = unsafe {
                let mut mparams = (lib.model_default_params)();
                mparams.vocab_only = true;
                mparams.n_gpu_layers = 0;
                (lib.model_load)(vocab_c.as_ptr(), mparams)
            };
            ensure!(
                !model.is_null(),
                "llama.cpp could not load vocab header {}",
                vocab_gguf.display()
            );

            // SAFETY: `model` is valid and `mmproj_c` is a valid C string.
            let ctx = unsafe {
                let mut cparams = (lib.context_params_default)();
                cparams.use_gpu = false;
                cparams.warmup = false;
                cparams.n_threads = threads;
                cparams.image_max_tokens = max_tokens as i32;
                (lib.init_from_file)(mmproj_c.as_ptr(), model, cparams)
            };
            // SAFETY: `ctx` is only queried when it is not null.
            let failure = unsafe {
                if ctx.is_null() {
                    Some(format!("mtmd could not load {}", mmproj.display()))
                } else if !(lib.support_vision)(ctx) {
                    Some(format!(
                        "mmproj {} does not support vision",
                        mmproj.display()
                    ))
                } else if !(lib.decode_use_mrope)(ctx) {
                    Some("vision encoder requires an M-RoPE model".to_owned())
                } else {
                    None
                }
            };
            if let Some(failure) = failure {
                // Freed by hand: dropping a `Self` here would lock `ENGINE` again.
                // SAFETY: both were created above and are freed once, context first.
                unsafe {
                    if !ctx.is_null() {
                        (lib.mtmd_free)(ctx);
                    }
                    (lib.model_free)(model);
                }
                bail!("{failure}");
            }
            Ok(Self {
                lib,
                model,
                ctx,
                width,
            })
        }

        pub(super) fn encode(&self, image: &RgbImage) -> Result<ImageRows> {
            let _guard = lock();
            // SAFETY: `image.pixels` has been validated to have `width * height * 3` bytes.
            let bitmap = Owned {
                free: self.lib.bitmap_free,
                ptr: unsafe {
                    (self.lib.bitmap_init)(image.width, image.height, image.pixels.as_ptr())
                },
            };
            ensure!(
                !bitmap.ptr.is_null(),
                "mtmd could not allocate image bitmap"
            );

            let chunks = Owned {
                free: self.lib.chunks_free,
                ptr: unsafe { (self.lib.chunks_init)() },
            };
            ensure!(
                !chunks.ptr.is_null(),
                "mtmd could not allocate input chunks"
            );

            let text = MtmdInputText {
                text: MEDIA_MARKER.as_ptr().cast(),
                text_len: MEDIA_MARKER.len() - 1,
                add_special: false,
                parse_special: true,
            };
            let bitmaps = [bitmap.ptr as *const c_void];

            // SAFETY: `self.ctx`, `chunks.ptr`, `text` and `bitmaps` are valid for the call.
            let rc =
                unsafe { (self.lib.tokenize)(self.ctx, chunks.ptr, &text, bitmaps.as_ptr(), 1) };
            ensure!(rc == 0, "mtmd_tokenize failed with code {rc}");
            let n_chunks = unsafe { (self.lib.chunks_size)(chunks.ptr) };
            let mut image_chunk = None;
            for i in 0..n_chunks {
                let candidate = unsafe { (self.lib.chunks_get)(chunks.ptr, i) };
                ensure!(!candidate.is_null(), "mtmd returned a null chunk");
                let kind = unsafe { (self.lib.chunk_get_type)(candidate) };
                if kind == MTMD_INPUT_CHUNK_TYPE_IMAGE {
                    ensure!(
                        image_chunk.is_none(),
                        "expected exactly one image chunk, got more than one"
                    );
                    image_chunk = Some(candidate);
                } else {
                    ensure!(kind == 0, "unexpected media chunk type {kind}");
                }
            }
            let chunk =
                image_chunk.context("expected exactly one image chunk (type 1), got none")?;

            let img_tokens = unsafe { (self.lib.chunk_get_tokens_image)(chunk) };
            ensure!(!img_tokens.is_null(), "image chunk lacks image tokens");
            let n_tokens = unsafe { (self.lib.chunk_get_n_tokens)(chunk) };
            ensure!(n_tokens > 0, "image chunk has no tokens");
            let n_pos = unsafe { (self.lib.chunk_get_n_pos)(chunk) };
            ensure!(n_pos > 0, "image chunk has invalid n_pos ({n_pos})");

            let rc = unsafe { (self.lib.encode_chunk)(self.ctx, chunk) };
            ensure!(rc == 0, "mtmd_encode_chunk failed with code {rc}");

            let out = unsafe { (self.lib.get_output_embd)(self.ctx) };
            ensure!(!out.is_null(), "mtmd_get_output_embd returned null");
            let len = n_tokens
                .checked_mul(self.width)
                .context("image embedding size overflows")?;
            // Copy before releasing `ENGINE` so no concurrent encode can overwrite the buffer.
            let rows = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
            ensure!(
                rows.iter().all(|v| v.is_finite()),
                "vision encoder produced a non-finite embedding"
            );

            let mut positions = Vec::with_capacity(n_tokens);
            for i in 0..n_tokens {
                let p = unsafe { (self.lib.image_tokens_get_decoder_pos)(img_tokens, 0, i) };
                positions.push([p.t, p.x, p.y]);
            }

            Ok(ImageRows {
                rows,
                width: self.width,
                n_pos: n_pos as u32,
                positions,
            })
        }
    }

    impl Drop for Inner {
        fn drop(&mut self) {
            let _guard = lock();
            // SAFETY: free the context before the model it references.
            unsafe {
                (self.lib.mtmd_free)(self.ctx);
                (self.lib.model_free)(self.model);
            }
        }
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
mod ffi {
    use std::path::Path;

    use anyhow::{Result, bail};

    use super::{ImageRows, RgbImage};
    use crate::backends::VISION_UNSUPPORTED;

    pub(super) struct Inner;

    impl Inner {
        pub(super) fn open(_: &Path, _: &Path, _: &Path, _: usize, _: u32) -> Result<Self> {
            bail!("{VISION_UNSUPPORTED}");
        }

        pub(super) fn encode(&self, _: &RgbImage) -> Result<ImageRows> {
            bail!("{VISION_UNSUPPORTED}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    use candle_core::quantized::QTensor;
    use candle_core::{Device, Tensor};

    fn write_synthetic_gguf(path: &Path, metadata: &[(&str, &Value)], with_tensor: bool) {
        let mut w = BufWriter::new(File::create(path).unwrap());
        if with_tensor {
            let t = QTensor::quantize(
                &Tensor::zeros((2, 2), candle_core::DType::F32, &Device::Cpu).unwrap(),
                candle_core::quantized::GgmlDType::F32,
            )
            .unwrap();
            gguf_file::write(&mut w, metadata, &[("blk.0.weight", &t)]).unwrap();
        } else {
            gguf_file::write(&mut w, metadata, &[]).unwrap();
        }
    }

    fn fake_libs_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        if let Some(archive) = VISION {
            for dll in archive.dlls {
                let f = File::create(dir.path().join(dll.name())).unwrap();
                f.set_len(dll.size).unwrap();
            }
        }
        dir
    }

    #[test]
    fn validates_image_dimensions_byte_len_and_token_budget() {
        assert!(validate_max_tokens(64).is_ok());
        assert!(validate_max_tokens(4096).is_ok());
        assert!(validate_max_tokens(63).is_err());
        assert!(validate_max_tokens(4097).is_err());

        let px = vec![0u8; 4 * 2 * 3];
        assert!(
            validate_image(&RgbImage {
                width: 4,
                height: 2,
                pixels: &px
            })
            .is_ok()
        );
        assert!(
            validate_image(&RgbImage {
                width: 0,
                height: 2,
                pixels: &[]
            })
            .is_err()
        );
        assert!(
            validate_image(&RgbImage {
                width: 8193,
                height: 1,
                pixels: &[]
            })
            .is_err()
        );
        assert!(
            validate_image(&RgbImage {
                width: 4,
                height: 2,
                pixels: &px[..px.len() - 1]
            })
            .is_err()
        );
    }

    #[test]
    fn writes_vocab_gguf_without_tensors_or_split_keys() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("model.gguf");
        let dst = dir.path().join("vocab.gguf");
        let arch = Value::String("qwen35".into());
        let width = Value::U32(64);
        let split_count = Value::U16(2);
        let split_no = Value::U16(0);
        write_synthetic_gguf(
            &src,
            &[
                ("general.architecture", &arch),
                ("qwen35.embedding_length", &width),
                ("split.count", &split_count),
                ("split.no", &split_no),
            ],
            true,
        );
        let header = read_vocab_header(&src).unwrap();
        assert_eq!(header.width, 64);
        header.write(&dst).unwrap();

        let content = read_gguf(&dst).unwrap();
        assert!(content.tensor_infos.is_empty());
        assert!(!content.metadata.keys().any(|k| k.starts_with("split.")));
        assert_eq!(
            content.metadata["general.architecture"]
                .to_string()
                .unwrap(),
            "qwen35"
        );
        assert_eq!(
            content.metadata["qwen35.embedding_length"]
                .to_u64()
                .unwrap(),
            64
        );
    }

    #[test]
    fn rejects_missing_garbage_mismatched_or_deepstack_mmproj() {
        let dir = tempfile::tempdir().unwrap();
        let text = dir.path().join("text.gguf");
        let arch = Value::String("qwen35".into());
        let width = Value::U32(128);
        write_synthetic_gguf(
            &text,
            &[
                ("general.architecture", &arch),
                ("qwen35.embedding_length", &width),
            ],
            false,
        );
        let libs = fake_libs_dir();

        // Missing mmproj
        let missing = dir.path().join("missing.gguf");
        assert!(Vision::open(libs.path(), &text, &missing, 256).is_err());

        // Garbage mmproj
        let garbage = dir.path().join("garbage.gguf");
        fs::write(&garbage, b"not a gguf").unwrap();
        assert!(Vision::open(libs.path(), &text, &garbage, 256).is_err());

        // Wrong projection_dim
        let wrong_dim = dir.path().join("wrong.gguf");
        let dim = Value::U32(256);
        write_synthetic_gguf(&wrong_dim, &[("clip.vision.projection_dim", &dim)], false);
        assert!(check_mmproj(&wrong_dim, 128).is_err());

        // Deepstack layer enabled
        let deep = dir.path().join("deep.gguf");
        let dim = Value::U32(128);
        let flags = Value::Array(vec![Value::Bool(false), Value::Bool(true)]);
        write_synthetic_gguf(
            &deep,
            &[
                ("clip.vision.projection_dim", &dim),
                ("clip.vision.is_deepstack_layers", &flags),
            ],
            false,
        );
        assert!(check_mmproj(&deep, 128).is_err());

        // Valid mmproj header
        let ok = dir.path().join("ok.gguf");
        let flags_ok = Value::Array(vec![Value::Bool(false), Value::Bool(false)]);
        write_synthetic_gguf(
            &ok,
            &[
                ("clip.vision.projection_dim", &dim),
                ("clip.vision.is_deepstack_layers", &flags_ok),
            ],
            false,
        );
        assert!(check_mmproj(&ok, 128).is_ok());

        // Missing DLLs directory
        let empty = tempfile::tempdir().unwrap();
        assert!(Vision::open(empty.path(), &text, &ok, 256).is_err());
    }

    #[test]
    #[ignore]
    fn encodes_a_real_image() {
        let libs = PathBuf::from(std::env::var("IAMULE_GGML_DIR").expect("IAMULE_GGML_DIR"));
        let text_gguf =
            PathBuf::from(std::env::var("IAMULE_TEST_MODEL").expect("IAMULE_TEST_MODEL"));
        let mmproj =
            PathBuf::from(std::env::var("IAMULE_TEST_MMPROJ").expect("IAMULE_TEST_MMPROJ"));
        crate::backends::fetch_vision(&libs).unwrap();

        let (w, h) = (640u32, 448u32);
        let gradient: Vec<u8> = (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| [(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
            })
            .collect();
        let solid = vec![128u8; (w * h * 3) as usize];
        let img_a = RgbImage {
            width: w,
            height: h,
            pixels: &gradient,
        };
        let img_b = RgbImage {
            width: w,
            height: h,
            pixels: &solid,
        };

        let vision = Vision::open(&libs, &text_gguf, &mmproj, 1024).unwrap();
        let started = std::time::Instant::now();
        let a = vision.encode(&img_a).unwrap();
        let elapsed_a = started.elapsed();
        assert_eq!(a.width, 1024);
        assert_eq!(a.positions.len(), 280);
        assert_eq!(a.rows.len(), 280 * 1024);
        assert_eq!(a.n_pos, 20);
        assert_eq!(a.positions[0], [0, 0, 0]);
        assert_eq!(a.positions[279], [0, 19, 13]);
        eprintln!(
            "max_tokens=1024: {}x{} n_pos={} first={:?} last={:?} ({:.2}s)",
            a.positions.len(),
            a.width,
            a.n_pos,
            a.positions[0],
            a.positions[279],
            elapsed_a.as_secs_f32()
        );
        let b = vision.encode(&img_b).unwrap();
        assert_eq!(b.rows.len(), a.rows.len());
        assert_ne!(a.rows, b.rows);
        drop(vision);

        let small = Vision::open(&libs, &text_gguf, &mmproj, 64).unwrap();
        let started = std::time::Instant::now();
        let s = small.encode(&img_a).unwrap();
        let elapsed_s = started.elapsed();
        assert_eq!(s.width, 1024);
        assert_eq!(s.positions.len(), 54);
        assert_eq!(s.rows.len(), 54 * 1024);
        eprintln!(
            "max_tokens=64: {}x{} n_pos={} first={:?} last={:?} ({:.2}s)",
            s.positions.len(),
            s.width,
            s.n_pos,
            s.positions[0],
            s.positions[s.positions.len() - 1],
            elapsed_s.as_secs_f32()
        );
    }
}
