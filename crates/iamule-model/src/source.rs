//! Where a stage reads its tensors from: a whole GGUF file on disk, or (in the
//! `iamule` crate) a store of verified pieces.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use anyhow::{Context, Result, ensure};
use candle_core::quantized::{GgmlDType, QTensor, ggml_file::qtensor_from_ggml, gguf_file};
use candle_core::{DType, Device, Tensor};

use crate::cuda::{self, Gpu};
use crate::ple::{FileRows, RowReader};

/// Starts the error of a tensor a source does not hold; optional tensors are
/// told apart by it.
pub const NO_TENSOR: &str = "no tensor";

/// Tensors by GGUF name. Sources hand out CPU tensors.
pub trait TensorSource {
    /// A whole tensor. `*_exps` tensors are read per expert, with `expert`: a store of
    /// pieces holds each expert in a piece of its own and cannot return them whole.
    fn tensor(&mut self, name: &str) -> Result<QTensor>;
    /// Expert `expert` of an `*_exps` tensor: the tensor without its outer dimension.
    fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor>;
    fn metadata(&self) -> &HashMap<String, gguf_file::Value>;
    /// Whether the source holds a tensor called `name` (outside or inside the
    /// expert pieces): told apart from one it holds but fails to read. A source
    /// that cannot tell says yes, so a failed read is never taken for an absence.
    fn has(&self, _name: &str) -> bool {
        true
    }
    /// A reader of `name`'s rows that leaves the tensor where it is, if this
    /// source can give one; `None` means "load it whole".
    fn row_reader(&mut self, _name: &str) -> Result<Option<Box<dyn RowReader>>> {
        Ok(None)
    }
    /// `name` as a table read row by row; sources that cannot do it say so.
    fn row_table(&mut self, name: &str) -> Result<Arc<dyn RowTable>> {
        anyhow::bail!("this source cannot read {name} row by row")
    }
}

/// A table too big for memory, read from disk a few rows at a time.
pub trait RowTable: Send + Sync {
    /// The stored (quantized) bytes of `rows`, one row after another.
    fn read(&self, rows: &[u32]) -> Result<Vec<u8>>;
    fn dtype(&self) -> GgmlDType;
    /// (rows, width)
    fn shape(&self) -> (usize, usize);
}

/// Bytes of one row of `width` elements of `dtype`, which must be a whole
/// number of blocks to be read on its own.
pub fn row_bytes(dtype: GgmlDType, width: usize) -> Result<usize> {
    ensure!(
        width.is_multiple_of(dtype.block_size()),
        "a row of {width} {dtype:?} values is not a whole number of blocks"
    );
    Ok(width / dtype.block_size() * dtype.type_size())
}

/// A table of a GGUF file, read with positioned reads on a handle of its own.
struct GgufRows {
    file: File,
    /// Where the first row is in the file.
    start: u64,
    rows: usize,
    width: usize,
    row_bytes: usize,
    dtype: GgmlDType,
}

impl RowTable for GgufRows {
    fn read(&self, rows: &[u32]) -> Result<Vec<u8>> {
        let mut out = vec![0u8; rows.len() * self.row_bytes];
        for (&row, into) in rows.iter().zip(out.chunks_exact_mut(self.row_bytes)) {
            ensure!(
                (row as usize) < self.rows,
                "row {row} is past the table's {} rows",
                self.rows
            );
            read_exact_at(
                &self.file,
                into,
                self.start + row as u64 * self.row_bytes as u64,
            )
            .with_context(|| format!("reading row {row} of the table"))?;
        }
        Ok(out)
    }

    fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    fn shape(&self) -> (usize, usize) {
        (self.rows, self.width)
    }
}

/// Fills `buf` from `file` at `offset`, without moving any cursor.
pub fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, buf, offset)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

static GPU: Mutex<()> = Mutex::new(());

thread_local! {
    /// The GPU's turn, while this thread holds it (`computing_on`).
    static TURN: RefCell<Option<MutexGuard<'static, ()>>> = const { RefCell::new(None) };
}

/// Runs `f`, which computes on `device`, alone on the GPU if `device` is one. Two
/// threads computing on the same CUDA device at once give wrong numbers (two
/// conversations at once on two threads answer other tokens than each alone): a
/// node's layers and its coordinator's ends and draft, or a client's conversations,
/// take turns there. What runs on the CPU does not wait. `off_gpu` gives the turn
/// up for a while. Not reentrant: `f` must not call it again.
pub fn computing_on<T>(device: &Device, f: impl FnOnce() -> T) -> T {
    if device.is_cpu() {
        return f();
    }
    in_turn(f)
}

/// Fails with "cancelled" if `cancel` is set: the check a long job makes between
/// its steps so a stopped load does not keep computing.
pub fn ensure_not_cancelled(cancel: Option<&AtomicBool>) -> Result<()> {
    ensure!(
        cancel.is_none_or(|c| !c.load(Ordering::Relaxed)),
        "cancelled"
    );
    Ok(())
}

/// Runs `f` holding the GPU's turn; gives it back when `f` ends, even by a panic.
fn in_turn<T>(f: impl FnOnce() -> T) -> T {
    struct Release;
    impl Drop for Release {
        fn drop(&mut self) {
            TURN.with_borrow_mut(Option::take);
        }
    }
    let turn = GPU.lock().unwrap_or_else(PoisonError::into_inner);
    TURN.with_borrow_mut(|held| *held = Some(turn));
    let _release = Release;
    f()
}

/// Runs `f`, which does not compute on the GPU, without the GPU's turn: if this
/// thread holds it (`computing_on`), others may take it meanwhile, and it is taken
/// again when `f` ends (even by a panic). What `f` needs from the GPU must be
/// copied off it first: a copy to the CPU waits for what was queued there.
pub fn off_gpu<T>(f: impl FnOnce() -> T) -> T {
    let held = TURN.with_borrow_mut(Option::take);
    if held.is_none() {
        return f();
    }
    drop(held);
    struct TakeBack;
    impl Drop for TakeBack {
        fn drop(&mut self) {
            let turn = GPU.lock().unwrap_or_else(PoisonError::into_inner);
            TURN.with_borrow_mut(|held| *held = Some(turn));
        }
    }
    let _take_back = TakeBack;
    f()
}

/// The device of `stage_device`, once made.
static DEVICE: OnceLock<Device> = OnceLock::new();

/// Makes the context of the process's GPU (`stage_device`, if it is one) current on
/// this thread. Before dropping what may hold memory of the GPU on a thread that never
/// computed there: cudarc frees it in whatever context is current, and with none the
/// memory stays taken and the error comes back from the next call on the GPU.
pub fn bind_gpu() {
    #[cfg(feature = "cuda")]
    if let Some(Device::Cuda(gpu)) = DEVICE.get() {
        let _ = gpu.cuda_stream().context().bind_to_thread();
    }
}

/// The candle device this process computes on: the first NVIDIA GPU when the executable was
/// built with the `cuda` feature and one is ready (`cuda::detect`), else the CPU.
/// `IAMULE_DEVICE` set to `cpu`, `cuda` or `vulkan` decides instead (`cuda` fails without a
/// ready GPU; `vulkan` keeps the ends in candle's CPU and runs the trunk in ggml).
///
/// It is one device for the whole process, made once: tensors made on two handles of
/// the same GPU do not mix.
pub fn stage_device() -> Result<Device> {
    if let Some(device) = DEVICE.get() {
        return Ok(device.clone());
    }
    let device = match std::env::var("IAMULE_DEVICE").as_deref() {
        Ok("cpu") => Device::Cpu,
        // The engine choice lives inside `Stage`; candle has no Vulkan device.
        Ok(d) if d.eq_ignore_ascii_case("vulkan") => Device::Cpu,
        Ok("cuda") => match cuda::detect() {
            Gpu::Ready(_) => computing_gpu().context("IAMULE_DEVICE is cuda")?,
            Gpu::Missing { libs, .. } => {
                anyhow::bail!("IAMULE_DEVICE is cuda, but the CUDA libraries {libs:?} are missing")
            }
            Gpu::Old { gpu, capability } => {
                anyhow::bail!(
                    "IAMULE_DEVICE is cuda, but {}",
                    cuda::too_old(&gpu, capability)
                )
            }
            Gpu::None => anyhow::bail!("IAMULE_DEVICE is cuda, but there is no usable NVIDIA GPU"),
        },
        Err(_) if matches!(cuda::detect(), Gpu::Ready(_)) => computing_gpu().unwrap_or(Device::Cpu),
        Err(_) => Device::Cpu,
        Ok(other) => anyhow::bail!("IAMULE_DEVICE is {other:?}: expected cpu, cuda or vulkan"),
    };
    Ok(DEVICE.get_or_init(|| device).clone())
}

/// The device this process already settled on (`stage_device`), if any. Never creates it.
pub fn active_device() -> Option<&'static Device> {
    DEVICE.get()
}

/// The first GPU, once a kernel has run on it. The driver compiles candle's kernels
/// (PTX in the executable) on first use, and refuses when it is older than the CUDA
/// they were built with or the GPU older than the architecture they target.
fn computing_gpu() -> Result<Device> {
    let device = Device::new_cuda(0)?;
    Tensor::ones(2, DType::F32, &device)?
        .affine(2.0, 1.0)?
        .to_vec1::<f32>()?;
    Ok(device)
}

/// Where one part of a benchmark runs: the CPU when the environment variable `var`
/// is `cpu`, the process's device (`stage_device`) when it is unset or `cuda`.
pub fn device_from(var: &str) -> Result<Device> {
    match std::env::var(var).as_deref() {
        Ok("cpu") => Ok(Device::Cpu),
        Ok(d) if d.eq_ignore_ascii_case("vulkan") => Ok(Device::Cpu),
        Ok("cuda") => {
            let device = stage_device()?;
            ensure!(
                device.is_cuda(),
                "{var} is cuda, but this process runs on the CPU"
            );
            Ok(device)
        }
        Err(_) => stage_device(),
        Ok(other) => anyhow::bail!("{var} is {other:?}: expected cpu, cuda or vulkan"),
    }
}

/// Free and total memory of the GPU `device` is, in bytes; `None` for the CPU.
pub fn gpu_memory(device: &Device) -> Result<Option<(u64, u64)>> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(cuda) = device {
        let (free, total) = cuda
            .cuda_stream()
            .context()
            .mem_get_info()
            .map_err(|e| anyhow::anyhow!("reading the GPU's memory: {e}"))?;
        return Ok(Some((free as u64, total as u64)));
    }
    let _ = device;
    Ok(None)
}

/// The tensors of another source, moved to a device as they are handed out
/// (sources read into main memory).
pub(crate) struct OnDevice<'a> {
    pub inner: &'a mut dyn TensorSource,
    pub device: &'a Device,
}

impl OnDevice<'_> {
    fn moved(&self, name: &str, tensor: QTensor) -> Result<QTensor> {
        // Already there (a source wrapped twice, as a stage's experts are): nothing to move.
        // The per-layer table stays in main memory: only the rows asked for go to the device.
        // MXFP4 weights have no GPU kernel and stay in main memory too.
        if self.device.is_cpu()
            || tensor.device().same_device(self.device)
            || name == crate::ple::TABLE
            || tensor.dtype() == GgmlDType::Mxfp4
        {
            return Ok(tensor);
        }
        let dims = tensor.shape().dims().to_vec();
        Ok(qtensor_from_ggml(
            tensor.dtype(),
            &tensor.data()?,
            dims,
            self.device,
        )?)
    }
}

impl TensorSource for OnDevice<'_> {
    fn tensor(&mut self, name: &str) -> Result<QTensor> {
        let tensor = self.inner.tensor(name)?;
        self.moved(name, tensor)
    }

    fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
        let tensor = self.inner.expert(name, expert)?;
        self.moved(name, tensor)
    }

    fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
        self.inner.metadata()
    }

    fn row_table(&mut self, name: &str) -> Result<Arc<dyn RowTable>> {
        self.inner.row_table(name)
    }

    fn has(&self, name: &str) -> bool {
        self.inner.has(name)
    }

    fn row_reader(&mut self, name: &str) -> Result<Option<Box<dyn RowReader>>> {
        self.inner.row_reader(name)
    }
}

/// One file of a GGUF model, with the tensors it holds.
struct GgufPart {
    path: PathBuf,
    reader: BufReader<File>,
    content: gguf_file::Content,
}

/// A GGUF model on disk: one file, or every file of a split model (as GLM-4.5-Air's
/// two GGUFs). Opening any one of them opens its siblings, so callers that know
/// only the first file can still load tensors held by the others.
pub struct GgufFile {
    parts: Vec<GgufPart>,
}

/// The path of part `no + 1` of a split model, from the name of another part.
/// GGUF names them `...-00001-of-00002.gguf`, `...-00002-of-00002.gguf`.
fn split_path(path: &Path, no: u64, count: u64) -> Result<PathBuf> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .with_context(|| format!("{} has no UTF-8 name", path.display()))?;
    let at = name
        .rfind("-of-")
        .with_context(|| format!("{} is not named like a split GGUF", path.display()))?;
    let (left, right) = (&name[..at], &name[at + 4..]);
    let no_digits = left.bytes().rev().take_while(u8::is_ascii_digit).count();
    let count_digits = right.bytes().take_while(u8::is_ascii_digit).count();
    ensure!(
        no_digits > 0 && count_digits > 0,
        "{} has no part numbers",
        path.display()
    );
    let stem = format!(
        "{}{:0no_digits$}-of-{:0count_digits$}{}",
        &left[..left.len() - no_digits],
        no + 1,
        count,
        &right[count_digits..],
    );
    Ok(path.with_file_name(stem))
}

/// The `split.no` a part declares, if any.
fn split_no(part: &GgufPart) -> Result<Option<u64>> {
    Ok(part
        .content
        .metadata
        .get("split.no")
        .map(gguf_file::Value::to_u64)
        .transpose()?)
}

impl GgufFile {
    /// Reads the headers of the model; tensors are read when asked for. The
    /// siblings of a split GGUF must be beside it, named as llama.cpp names them.
    pub fn open(path: &Path) -> Result<Self> {
        let part = Self::open_part(path)?;
        let count = match part.content.metadata.get("split.count") {
            Some(value) => value.to_u64()?,
            None => 1,
        };
        ensure!(
            count > 0 && count <= u16::MAX as u64,
            "{path:?} says it has {count} parts"
        );
        let first_no = split_no(&part)?.unwrap_or(0);
        ensure!(first_no < count, "{path:?} is part {first_no} of {count}");
        let mut given = Some(part);
        let mut parts = Vec::with_capacity(count as usize);
        for no in 0..count {
            if no == first_no {
                parts.push(given.take().expect("each part is used once"));
                continue;
            }
            let sibling = split_path(path, no, count)?;
            let part = Self::open_part(&sibling)?;
            let actual =
                split_no(&part)?.with_context(|| format!("{sibling:?} has no split.no"))?;
            ensure!(actual == no, "{sibling:?} is part {actual}, expected {no}");
            parts.push(part);
        }
        Ok(Self { parts })
    }

    fn open_part(path: &Path) -> Result<GgufPart> {
        let mut reader = BufReader::new(
            File::open(path).with_context(|| format!("opening {}", path.display()))?,
        );
        let content = gguf_file::Content::read(&mut reader)
            .with_context(|| format!("reading the GGUF header of {}", path.display()))?;
        Ok(GgufPart {
            path: path.to_path_buf(),
            reader,
            content,
        })
    }

    fn part(&mut self, name: &str) -> Result<&mut GgufPart> {
        self.parts
            .iter_mut()
            .find(|p| p.content.tensor_infos.contains_key(name))
            .with_context(|| format!("{NO_TENSOR} {name} in any GGUF of the model"))
    }
}

impl TensorSource for GgufFile {
    fn tensor(&mut self, name: &str) -> Result<QTensor> {
        let part = self.part(name)?;
        Ok(part.content.tensor(&mut part.reader, name, &Device::Cpu)?)
    }

    fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
        let part = self.part(name)?;
        let info = part
            .content
            .tensor_infos
            .get(name)
            .with_context(|| format!("{NO_TENSOR} {name}"))?;
        let dims = info.shape.dims().to_vec();
        ensure!(dims.len() >= 2, "{name} is not an expert tensor: {dims:?}");
        let n = dims[0];
        ensure!(
            (expert as usize) < n,
            "{name} has {n} experts, there is no expert {expert}"
        );
        let dtype = info.ggml_dtype;
        let slice_elems = info.shape.elem_count() / n;
        ensure!(
            slice_elems.is_multiple_of(dtype.block_size()),
            "{name}: an expert slice is not a whole number of blocks"
        );
        let slice_bytes = slice_elems / dtype.block_size() * dtype.type_size();
        let start =
            part.content.tensor_data_offset + info.offset + expert as u64 * slice_bytes as u64;
        let mut raw = vec![0u8; slice_bytes];
        part.reader.seek(SeekFrom::Start(start))?;
        part.reader
            .read_exact(&mut raw)
            .with_context(|| format!("reading expert {expert} of {name}"))?;
        Ok(qtensor_from_ggml(
            dtype,
            &raw,
            dims[1..].to_vec(),
            &Device::Cpu,
        )?)
    }

    fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
        &self.parts[0].content.metadata
    }

    fn row_table(&mut self, name: &str) -> Result<Arc<dyn RowTable>> {
        let part = self.part(name)?;
        let info = &part.content.tensor_infos[name];
        let [rows, width] = info.shape.dims() else {
            anyhow::bail!("{name} is not a table: {:?}", info.shape.dims())
        };
        let dtype = info.ggml_dtype;
        Ok(Arc::new(GgufRows {
            file: File::open(&part.path)
                .with_context(|| format!("opening {}", part.path.display()))?,
            start: part.content.tensor_data_offset + info.offset,
            rows: *rows,
            width: *width,
            row_bytes: row_bytes(dtype, *width)?,
            dtype,
        }))
    }

    fn has(&self, name: &str) -> bool {
        self.parts
            .iter()
            .any(|p| p.content.tensor_infos.contains_key(name))
    }

    /// Rows read from the file itself, through a handle of their own.
    fn row_reader(&mut self, name: &str) -> Result<Option<Box<dyn RowReader>>> {
        let part = self.part(name)?;
        let info = &part.content.tensor_infos[name];
        Ok(Some(Box::new(FileRows::new(
            File::open(&part.path).with_context(|| format!("opening {}", part.path.display()))?,
            part.content.tensor_data_offset + info.offset,
            name,
            info.shape.dims(),
            info.ggml_dtype,
        )?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::IndexOp;
    use candle_core::quantized::GgmlDType;
    use std::panic::catch_unwind;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    /// The turn is one process-wide mutex: these tests take it one at a time.
    static TEST: Mutex<()> = Mutex::new(());

    /// A GGUF with one plain tensor and one of 3 experts, in a file of its own.
    struct TempGguf(std::path::PathBuf);

    impl TempGguf {
        fn new() -> Self {
            let t = |shape: &[usize], seed: usize| {
                let n: usize = shape.iter().product();
                let data: Vec<f32> = (0..n)
                    .map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) / 7.0)
                    .collect();
                let t = Tensor::from_vec(data, shape.to_vec(), &Device::Cpu).unwrap();
                QTensor::quantize(&t, GgmlDType::Q8_0).unwrap()
            };
            let plain = t(&[8, 64], 1);
            let exps = t(&[3, 8, 64], 2);
            let path = std::env::temp_dir().join(format!(
                "iamule-source-test-{}-{:?}.gguf",
                std::process::id(),
                std::thread::current().id()
            ));
            let mut file = File::create(&path).unwrap();
            gguf_file::write(
                &mut file,
                &[(
                    "general.architecture",
                    &gguf_file::Value::String("qwen3".into()),
                )],
                &[
                    ("plain.weight", &plain),
                    ("blk.0.ffn_up_exps.weight", &exps),
                ],
            )
            .unwrap();
            Self(path)
        }
    }

    impl Drop for TempGguf {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn a_gguf_file_reads_rows_of_a_table_in_any_order() {
        let tmp = TempGguf::new();
        let mut file = GgufFile::open(&tmp.0).unwrap();
        let table = file.row_table("plain.weight").unwrap();
        assert_eq!((table.shape(), table.dtype()), ((8, 64), GgmlDType::Q8_0));
        let rows = [7u32, 0, 7, 3];
        let raw = table.read(&rows).unwrap();
        let got = qtensor_from_ggml(GgmlDType::Q8_0, &raw, vec![rows.len(), 64], &Device::Cpu)
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap();
        let whole = file
            .tensor("plain.weight")
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap();
        let want = whole
            .index_select(&Tensor::new(&rows[..], &Device::Cpu).unwrap(), 0)
            .unwrap();
        assert_eq!(
            got.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            want.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }

    #[test]
    fn a_row_past_the_table_is_an_error() {
        let tmp = TempGguf::new();
        let table = GgufFile::open(&tmp.0)
            .unwrap()
            .row_table("plain.weight")
            .unwrap();
        let err = table.read(&[8]).unwrap_err().to_string();
        assert!(err.contains("row 8") && err.contains("8 rows"), "{err}");
    }

    #[test]
    fn a_source_that_cannot_read_rows_says_so() {
        struct Nothing(HashMap<String, gguf_file::Value>);
        impl TensorSource for Nothing {
            fn tensor(&mut self, name: &str) -> Result<QTensor> {
                anyhow::bail!("no {name}")
            }
            fn expert(&mut self, name: &str, _: u32) -> Result<QTensor> {
                anyhow::bail!("no {name}")
            }
            fn metadata(&self) -> &HashMap<String, gguf_file::Value> {
                &self.0
            }
        }
        let err = Nothing(HashMap::new())
            .row_table("t")
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("row by row"), "{err}");
    }

    #[test]
    fn an_expert_is_a_slice_of_its_tensor() {
        let tmp = TempGguf::new();
        let mut file = GgufFile::open(&tmp.0).unwrap();
        assert_eq!(
            file.metadata()["general.architecture"].to_string().unwrap(),
            "qwen3"
        );
        assert_eq!(file.tensor("plain.weight").unwrap().shape().dims(), [8, 64]);

        let name = "blk.0.ffn_up_exps.weight";
        let whole = file.tensor(name).unwrap().dequantize(&Device::Cpu).unwrap();
        for e in 0..3 {
            let one = file.expert(name, e).unwrap();
            assert_eq!(one.shape().dims(), [8, 64]);
            let one = one.dequantize(&Device::Cpu).unwrap();
            let want = whole.i(e as usize).unwrap();
            assert_eq!(
                one.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                want.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
        }
        assert!(file.expert(name, 3).is_err());
        assert!(file.tensor("missing").is_err());
    }

    /// Opening one part of a split GGUF must expose the tensors of the others.
    #[test]
    fn a_split_gguf_finds_tensors_in_its_siblings() {
        let tensor = |seed: usize| {
            let data: Vec<f32> = (0..64).map(|i| (i + seed) as f32 / 64.0).collect();
            QTensor::quantize(
                &Tensor::from_vec(data, (2, 32), &Device::Cpu).unwrap(),
                GgmlDType::Q8_0,
            )
            .unwrap()
        };
        let (first, second) = (tensor(1), tensor(2));
        let prefix = format!("iamule-split-source-{}", std::process::id());
        let paths: Vec<_> = (1..=2)
            .map(|no| std::env::temp_dir().join(format!("{prefix}-{no:05}-of-00002.gguf")))
            .collect();
        let arch = gguf_file::Value::String("glm4moe".into());
        let count = gguf_file::Value::U16(2);
        for (no, name) in [(0u16, "first.weight"), (1, "second.weight")] {
            let number = gguf_file::Value::U16(no);
            let metadata: Vec<(&str, &gguf_file::Value)> = vec![
                ("general.architecture", &arch),
                ("split.no", &number),
                ("split.count", &count),
            ];
            let mut file = File::create(&paths[no as usize]).unwrap();
            gguf_file::write(
                &mut file,
                &metadata,
                &[(name, if no == 0 { &first } else { &second })],
            )
            .unwrap();
        }
        let values = |t: &QTensor| {
            t.dequantize(&Device::Cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        for path in &paths {
            let mut file = GgufFile::open(path).unwrap();
            assert_eq!(file.parts.len(), 2);
            assert_eq!(file.metadata()["split.count"].to_u64().unwrap(), 2);
            assert_eq!(
                values(&file.tensor("first.weight").unwrap()),
                values(&first)
            );
            assert_eq!(
                values(&file.tensor("second.weight").unwrap()),
                values(&second)
            );
            assert!(file.tensor("missing.weight").is_err());
        }
        std::fs::remove_file(&paths[1]).unwrap();
        assert!(GgufFile::open(&paths[0]).is_err());
        std::fs::remove_file(&paths[0]).unwrap();
    }

    /// A sibling that declares another part number, or none, is refused.
    #[test]
    fn a_split_gguf_refuses_a_sibling_with_the_wrong_part_number() {
        let tensor = QTensor::quantize(
            &Tensor::zeros((2, 32), DType::F32, &Device::Cpu).unwrap(),
            GgmlDType::Q8_0,
        )
        .unwrap();
        let prefix = format!("iamule-split-wrong-{}", std::process::id());
        let paths: Vec<_> = (1..=2)
            .map(|no| std::env::temp_dir().join(format!("{prefix}-{no:05}-of-00002.gguf")))
            .collect();
        let count = gguf_file::Value::U16(2);
        let write = |path: &Path, no: Option<u16>| {
            let number = gguf_file::Value::U16(no.unwrap_or(0));
            let mut metadata: Vec<(&str, &gguf_file::Value)> = vec![("split.count", &count)];
            if no.is_some() {
                metadata.push(("split.no", &number));
            }
            let mut file = File::create(path).unwrap();
            gguf_file::write(&mut file, &metadata, &[("w.weight", &tensor)]).unwrap();
        };
        write(&paths[0], Some(0));
        write(&paths[1], Some(0));
        let wrong = GgufFile::open(&paths[0]).err().unwrap().to_string();
        assert!(wrong.contains("is part 0, expected 1"), "{wrong}");
        write(&paths[1], None);
        let missing = GgufFile::open(&paths[0]).err().unwrap().to_string();
        assert!(missing.contains("has no split.no"), "{missing}");
        write(&paths[1], Some(1));
        assert_eq!(GgufFile::open(&paths[0]).unwrap().parts.len(), 2);
        for path in &paths {
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn another_thread_waits_for_the_gpu_turn() {
        let _serial = TEST.lock().unwrap_or_else(PoisonError::into_inner);
        let (trying_tx, trying_rx) = mpsc::channel();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let other = thread::spawn(move || {
            trying_tx.send(()).unwrap();
            in_turn(|| entered_tx.send(()).unwrap());
            done_tx.send(()).unwrap();
        });
        in_turn(|| {
            trying_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(
                entered_rx.recv_timeout(Duration::from_millis(100)).is_err(),
                "another thread computed while this one held the turn"
            );
        });
        done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        other.join().unwrap();
    }

    #[test]
    fn off_gpu_lets_another_thread_take_the_turn() {
        let _serial = TEST.lock().unwrap_or_else(PoisonError::into_inner);
        let (start_tx, start_rx) = mpsc::channel();
        let (entered_tx, entered_rx) = mpsc::channel();
        let other = thread::spawn(move || {
            start_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            in_turn(|| entered_tx.send(()).unwrap());
        });
        let (c_trying_tx, c_trying_rx) = mpsc::channel();
        let (c_entered_tx, c_entered_rx) = mpsc::channel();
        let mut third = None;
        in_turn(|| {
            off_gpu(|| {
                start_tx.send(()).unwrap();
                entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            });
            // The turn was taken back: a third thread cannot have it now.
            third = Some(thread::spawn(move || {
                c_trying_tx.send(()).unwrap();
                in_turn(|| c_entered_tx.send(()).unwrap());
            }));
            c_trying_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(
                c_entered_rx
                    .recv_timeout(Duration::from_millis(100))
                    .is_err(),
                "the turn was not taken back after off_gpu"
            );
        });
        c_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        third.unwrap().join().unwrap();
        other.join().unwrap();
    }

    #[test]
    fn off_gpu_without_the_turn_just_runs() {
        let _serial = TEST.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(off_gpu(|| 7), 7);
        in_turn(|| {});
        let (entered_tx, entered_rx) = mpsc::channel();
        let other = thread::spawn(move || in_turn(|| entered_tx.send(()).unwrap()));
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        other.join().unwrap();
    }

    #[test]
    fn a_panic_in_off_gpu_leaves_the_turn_as_it_was() {
        let _serial = TEST.lock().unwrap_or_else(PoisonError::into_inner);
        let (entered_tx, entered_rx) = mpsc::channel();
        let mut blocked = None;
        in_turn(|| {
            assert!(catch_unwind(|| off_gpu(|| -> () { panic!("boom") })).is_err());
            blocked = Some(thread::spawn(move || {
                in_turn(|| entered_tx.send(()).unwrap())
            }));
            assert!(
                entered_rx.recv_timeout(Duration::from_millis(100)).is_err(),
                "a panic in off_gpu lost the turn"
            );
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        blocked.unwrap().join().unwrap();
    }
}
