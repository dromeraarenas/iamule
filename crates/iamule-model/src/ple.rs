//! Per-layer embeddings (PLE), as `gemma4` models use them (Gemma E2B/E4B and
//! Nemotron Bolt): every token also has a small vector for each layer, made
//! from a huge table indexed by token (1.5 to 2.5 GB, more than the layers
//! of the model it serves) and from a projection of the token's embedding.
//!
//! Between stages the activations are one wide tensor `(1, n, hidden + ple_dim
//! · layers)`: the hidden states first, then the input of layer 0, of layer 1,
//! and so on. That way `Stage::embed`, `forward` and the network keep passing
//! a single tensor.
//!
//! The table can stay where it is stored (the GGUF file, or the piece of a
//! store) and be read one row per token: only a few KB per token come in.

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::QTensor;
use candle_core::{DType, Device, Tensor};

use crate::source::TensorSource;
use crate::stage::{Linear, ModelConfig, dequantized};

/// The tensor with a vector per layer for each token.
pub(crate) const TABLE: &str = "per_layer_token_embd.weight";

/// Reads rows of a 2-D tensor straight from where it is stored, without
/// loading the tensor: one row per token.
pub trait RowReader: Send + Sync {
    /// Row `row`, dequantized, on the CPU.
    fn row(&self, row: u32) -> Result<Vec<f32>>;
    fn rows(&self) -> u32;
    /// Values in each row.
    fn width(&self) -> usize;
}

/// Where the table is read from.
enum Table {
    Memory(QTensor),
    Disk(Box<dyn RowReader>),
}

impl Table {
    /// `(rows, values per row)`.
    fn dims(&self) -> Result<(usize, usize)> {
        Ok(match self {
            Self::Memory(table) => table.shape().dims2()?,
            Self::Disk(reader) => (reader.rows() as usize, reader.width()),
        })
    }

    /// The rows of `tokens`, one after another, as f32.
    fn gather(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let (rows, width) = self.dims()?;
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= rows) {
            bail!("token {t} is outside the per-layer table of {rows} rows");
        }
        match self {
            Self::Memory(table) => {
                let ids = Tensor::new(tokens, &Device::Cpu)?.unsqueeze(0)?;
                Ok(table.embedding(&ids)?.flatten_all()?.to_vec1()?)
            }
            Self::Disk(reader) => {
                let mut out = Vec::with_capacity(tokens.len() * width);
                for &t in tokens {
                    out.extend(reader.row(t)?);
                }
                Ok(out)
            }
        }
    }
}

/// Where `IAMULE_PLE` says the table lives.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Where {
    Disk,
    Ram,
}

impl Where {
    /// `disk` (the default) or `ram`.
    pub(crate) fn from_env() -> Result<Self> {
        match std::env::var("IAMULE_PLE").as_deref() {
            Err(_) | Ok("disk") => Ok(Self::Disk),
            Ok("ram") => Ok(Self::Ram),
            Ok(_) => bail!("IAMULE_PLE must be disk or ram"),
        }
    }
}

pub struct PerLayerEmbeddings {
    table: Table,
    /// `per_layer_model_proj`: hidden → `layers · ple_dim`.
    proj: Linear,
    /// `per_layer_proj_norm` (`ple_dim` weights), already divided by √2.
    proj_norm: Tensor,
    /// Weights of one for the norm that has none of its own.
    ones: Tensor,
    /// `rms_eps · hidden`: the norm runs on a projection scaled by 1/√hidden, which this folds in.
    proj_eps: f32,
    ple_dim: usize,
    layers: usize,
    device: Device,
}

impl PerLayerEmbeddings {
    /// `None` when the model has none (`ple_dim == 0`). The table stays on
    /// disk when the source offers a reader, unless `where_` asks for RAM.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        device: &Device,
        where_: Where,
    ) -> Result<Option<Self>> {
        let Some(gemma) = cfg.gemma.as_ref().filter(|g| g.ple_dim > 0) else {
            return Ok(None);
        };
        let ple_dim = gemma.ple_dim;
        let reader = match where_ {
            Where::Disk => source.row_reader(TABLE)?,
            Where::Ram => None,
        };
        let table = match reader {
            Some(reader) => Table::Disk(reader),
            None => Table::Memory(source.tensor(TABLE)?),
        };
        let hidden = cfg.hidden_size;
        let width = cfg.num_layers * ple_dim;
        let (rows, cols) = table.dims()?;
        ensure!(
            cols == width && rows > 0,
            "{TABLE} is {rows} x {cols}, expected a row of {width} values per token"
        );
        let proj = Linear::load(source, "per_layer_model_proj.weight")?;
        let norm = dequantized(source, "per_layer_proj_norm.weight")?;
        ensure!(
            norm.dims() == [ple_dim],
            "per_layer_proj_norm.weight is {:?}, expected [{ple_dim}]",
            norm.dims()
        );
        let inv_sqrt2 = 1.0 / 2f32.sqrt();
        let projection_scale = 1.0 / (hidden as f32).sqrt();
        Ok(Some(Self {
            table,
            proj,
            proj_norm: (norm.to_dtype(DType::F32)? * f64::from(inv_sqrt2))?,
            ones: Tensor::ones(ple_dim, DType::F32, device)?,
            proj_eps: cfg.rms_norm_eps() / (projection_scale * projection_scale),
            ple_dim,
            layers: cfg.num_layers,
            device: device.clone(),
        }))
    }

    /// Whether the table is read from where it is stored.
    #[cfg(test)]
    fn on_disk(&self) -> bool {
        matches!(self.table, Table::Disk(_))
    }

    /// Scaled token embeddings `(1, n, hidden)` of `tokens` → the wide stream
    /// `(1, n, hidden + ple_dim · layers)`: the hidden states first, then the
    /// input of each layer.
    pub(crate) fn widen(&self, tokens: &[u32], hidden: &Tensor) -> Result<Tensor> {
        let n = tokens.len();
        let width = self.layers * self.ple_dim;
        // The table's rows, scaled by √ple_dim (and 1/√2, which the projection's share also gets).
        let rows = Tensor::from_vec(self.table.gather(tokens)?, (n, width), &self.device)?;
        let scale = (self.ple_dim as f32).sqrt() / 2f32.sqrt();
        let from_table = (rows * f64::from(scale))?;
        // The projection of the embedding: normed per layer, then scaled by √(1/2).
        let projected = self
            .proj
            .forward(hidden)?
            .reshape((n * self.layers, self.ple_dim))?;
        let normed = candle_nn::ops::rms_norm(&projected.contiguous()?, &self.ones, self.proj_eps)?
            .broadcast_mul(&self.proj_norm)?
            .reshape((n, width))?;
        let inputs = (normed + from_table)?.unsqueeze(0)?;
        Ok(Tensor::cat(&[hidden, &inputs], 2)?)
    }
}

/// The hidden states of a wide stream.
pub(crate) fn hidden_of(stream: &Tensor, hidden: usize) -> Result<Tensor> {
    Ok(stream.narrow(2, 0, hidden)?.contiguous()?)
}

/// Layer `layer`'s per-layer input `(1, n, ple_dim)` of a wide stream.
pub(crate) fn input_of(
    stream: &Tensor,
    hidden: usize,
    ple_dim: usize,
    layer: usize,
) -> Result<Tensor> {
    Ok(stream
        .narrow(2, hidden + layer * ple_dim, ple_dim)?
        .contiguous()?)
}

/// `stream` with its hidden part replaced.
pub(crate) fn with_hidden(stream: &Tensor, new: &Tensor) -> Result<Tensor> {
    let hidden = new.dim(2)?;
    let rest = stream.dim(2)? - hidden;
    Ok(Tensor::cat(&[new, &stream.narrow(2, hidden, rest)?], 2)?)
}

/// Rows read from a file with positioned reads, so `row` needs no `&mut`.
pub struct FileRows {
    pub file: std::fs::File,
    /// Offset in the file of row 0.
    pub start: u64,
    pub rows: u32,
    pub width: usize,
    pub dtype: candle_core::quantized::GgmlDType,
}

impl FileRows {
    /// Rows of the 2-D tensor `name` of shape `dims` whose row 0 is at `start` in `file`.
    pub fn new(
        file: std::fs::File,
        start: u64,
        name: &str,
        dims: &[usize],
        dtype: candle_core::quantized::GgmlDType,
    ) -> Result<Self> {
        let [rows, width] = *dims else {
            bail!("{name} is not a 2-D tensor: {dims:?}");
        };
        ensure!(
            width.is_multiple_of(dtype.block_size()),
            "{name}: a row is not a whole number of blocks"
        );
        Ok(Self {
            file,
            start,
            rows: u32::try_from(rows)?,
            width,
            dtype,
        })
    }

    fn row_bytes(&self) -> usize {
        self.width / self.dtype.block_size() * self.dtype.type_size()
    }
}

impl RowReader for FileRows {
    fn row(&self, row: u32) -> Result<Vec<f32>> {
        ensure!(
            row < self.rows,
            "row {row} is outside the table of {} rows",
            self.rows
        );
        let mut raw = vec![0u8; self.row_bytes()];
        let at = self.start + u64::from(row) * raw.len() as u64;
        read_exact_at(&self.file, &mut raw, at)
            .with_context(|| format!("reading row {row} of the per-layer table"))?;
        let row = candle_core::quantized::ggml_file::qtensor_from_ggml(
            self.dtype,
            &raw,
            vec![1, self.width],
            &Device::Cpu,
        )?;
        Ok(row.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1()?)
    }

    fn rows(&self) -> u32 {
        self.rows
    }

    fn width(&self) -> usize {
        self.width
    }
}

#[cfg(windows)]
fn read_exact_at(file: &std::fs::File, mut buf: &mut [u8], mut at: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, at)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                buf = &mut buf[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(file: &std::fs::File, buf: &mut [u8], at: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::GgufFile;
    use crate::testing::{TempFile, bits, tiny_gemma4_dense_gguf, tiny_gemma4_moe_gguf};

    fn config_of(gguf: &[u8]) -> ModelConfig {
        let content =
            candle_core::quantized::gguf_file::Content::read(&mut std::io::Cursor::new(gguf))
                .unwrap();
        ModelConfig::from_metadata(&content.metadata).unwrap()
    }

    fn load_with(where_: Where, gguf: &[u8], tag: &str) -> (PerLayerEmbeddings, TempFile) {
        let file = TempFile::new(tag, gguf);
        let mut source = GgufFile::open(&file.0).unwrap();
        let ple = PerLayerEmbeddings::load(&mut source, &config_of(gguf), &Device::Cpu, where_)
            .unwrap()
            .unwrap();
        (ple, file)
    }

    /// The scaled embeddings of `tokens`, as `Stage::embed` makes them.
    fn hidden_for(gguf: &[u8], tokens: &[u32]) -> Tensor {
        // Tests run in parallel: each file needs a name of its own.
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let file = TempFile::new(&format!("ple-hidden-{n}"), gguf);
        let table = GgufFile::open(&file.0)
            .unwrap()
            .tensor("token_embd.weight")
            .unwrap();
        let ids = Tensor::new(tokens, &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        (table.embedding(&ids).unwrap() * 4.0).unwrap() // √16
    }

    #[test]
    fn rows_from_disk_equal_rows_in_memory() {
        let gguf = tiny_gemma4_dense_gguf();
        let (disk, _a) = load_with(Where::Disk, &gguf, "ple-disk");
        let (ram, _b) = load_with(Where::Ram, &gguf, "ple-ram");
        assert!(disk.on_disk() && !ram.on_disk());
        let h0 = hidden_for(&gguf, &[3, 7, 31]);
        assert_eq!(
            bits(&disk.widen(&[3, 7, 31], &h0).unwrap()),
            bits(&ram.widen(&[3, 7, 31], &h0).unwrap())
        );
    }

    #[test]
    fn the_wide_stream_is_hidden_then_one_input_per_layer() {
        let gguf = tiny_gemma4_dense_gguf();
        let (ple, _f) = load_with(Where::Ram, &gguf, "ple-wide");
        let h0 = hidden_for(&gguf, &[5, 9]);
        let stream = ple.widen(&[5, 9], &h0).unwrap();
        assert_eq!(stream.dims(), &[1, 2, 16 + 4 * 6]);
        assert_eq!(bits(&hidden_of(&stream, 16).unwrap()), bits(&h0));
        assert_eq!(input_of(&stream, 16, 4, 5).unwrap().dims(), &[1, 2, 4]);
        let back = with_hidden(&stream, &(&h0 * 2.0).unwrap()).unwrap();
        assert_eq!(back.dims(), stream.dims());
        assert_eq!(
            bits(&input_of(&back, 16, 4, 3).unwrap()),
            bits(&input_of(&stream, 16, 4, 3).unwrap())
        );
    }

    #[test]
    fn a_per_layer_input_follows_the_reference_formula() {
        let gguf = tiny_gemma4_dense_gguf();
        let (ple, file) = load_with(Where::Ram, &gguf, "ple-formula");
        let h0 = hidden_for(&gguf, &[9]);
        let got = input_of(&ple.widen(&[9], &h0).unwrap(), 16, 4, 2)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mut source = GgufFile::open(&file.0).unwrap();
        let dense = |source: &mut GgufFile, name: &str| dequantized(source, name).unwrap();
        let proj = dense(&mut source, "per_layer_model_proj.weight"); // (24, 16)
        let weight = dense(&mut source, "per_layer_proj_norm.weight")
            .to_vec1::<f32>()
            .unwrap();
        let table = dense(&mut source, TABLE); // (32, 24)
        let x = h0.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let p = proj.to_vec2::<f32>().unwrap();
        let row = table.to_vec2::<f32>().unwrap()[9].clone();
        // Layer 2's chunk of the projection, the norm with eps · hidden, both 1/√2.
        let chunk: Vec<f64> = (8..12)
            .map(|i| p[i].iter().zip(&x).map(|(a, b)| f64::from(a * b)).sum())
            .collect();
        let mean = chunk.iter().map(|v| v * v).sum::<f64>() / 4.0;
        let inv = 1.0 / (mean + 1e-6 * 16.0).sqrt();
        for j in 0..4 {
            let want = chunk[j] * inv * f64::from(weight[j]) / 2f64.sqrt()
                + f64::from(row[8 + j]) * 2.0 / 2f64.sqrt();
            assert!(
                (want - f64::from(got[j])).abs() < 1e-4,
                "{j}: {want} vs {}",
                got[j]
            );
        }
    }

    #[test]
    fn a_token_alone_gives_the_same_bits_as_in_a_batch() {
        let gguf = tiny_gemma4_dense_gguf();
        let (ple, _f) = load_with(Where::Ram, &gguf, "ple-alone");
        let both = ple.widen(&[5, 9], &hidden_for(&gguf, &[5, 9])).unwrap();
        let alone = ple.widen(&[9], &hidden_for(&gguf, &[9])).unwrap();
        assert_eq!(bits(&both.narrow(1, 1, 1).unwrap()), bits(&alone));
    }

    #[test]
    fn a_token_outside_the_table_is_an_error() {
        let gguf = tiny_gemma4_dense_gguf();
        for (where_, tag) in [(Where::Disk, "ple-out-disk"), (Where::Ram, "ple-out-ram")] {
            let (ple, _f) = load_with(where_, &gguf, tag);
            let h0 = hidden_for(&gguf, &[0]);
            let err = ple.widen(&[32], &h0).unwrap_err().to_string();
            assert!(err.contains("token 32"), "{err}");
        }
    }

    #[test]
    fn a_model_without_per_layer_embeddings_loads_none() {
        let gguf = tiny_gemma4_moe_gguf();
        let file = TempFile::new("ple-none", &gguf);
        let mut source = GgufFile::open(&file.0).unwrap();
        let ple =
            PerLayerEmbeddings::load(&mut source, &config_of(&gguf), &Device::Cpu, Where::Disk)
                .unwrap();
        assert!(ple.is_none());
    }
}
