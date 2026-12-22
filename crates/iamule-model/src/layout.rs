//! Describes a GGUF model as "pieces" (ends, trunk of each layer, each expert of each
//! layer) with the exact byte range of every tensor slice, so a node can download and
//! load only the pieces it holds.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Result, bail};
use candle_core::quantized::GgmlDType;
use candle_core::quantized::gguf_file;

use crate::source::row_bytes;
use crate::stage::{ModelConfig, SENSENOVA_LOOP, Visits};

/// A unit of the model that can be held, downloaded and verified on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PieceId {
    /// Everything outside the transformer blocks (embeddings, final norm, output head).
    Ends,
    /// All the non-expert tensors of one layer.
    Trunk(u32),
    /// One expert of one layer (its gate, up and down slices).
    Expert { layer: u32, expert: u32 },
    /// The model's next-token-prediction layer, kept in a safetensors file of the
    /// manifest (not in the GGUF, so never part of a `Layout`). Only a client loads it.
    Mtp,
    /// A run of rows of the per-layer token table (`per_layer_token_embd.weight`).
    /// Only whoever embeds tokens keeps them, on disk. Last, so that adding it
    /// moves no existing piece in the order of a manifest.
    Ple(u32),
}

/// The per-layer token table of `qwen4exp`: too big for memory, so it is cut
/// into pieces of [`PLE_CHUNK_ROWS`] rows instead of staying in the ends.
pub const PLE_TABLE: &str = "per_layer_token_embd.weight";
/// Rows of one `Ple` piece (the last holds what is left).
pub const PLE_CHUNK_ROWS: usize = 1 << 20;

impl PieceId {
    /// Stable textual key: `ends`, `t12`, `x12.37`, `mtp`, `p3`.
    pub fn key(&self) -> String {
        match self {
            PieceId::Ends => "ends".to_string(),
            PieceId::Trunk(l) => format!("t{l}"),
            PieceId::Expert { layer, expert } => format!("x{layer}.{expert}"),
            PieceId::Mtp => "mtp".to_string(),
            PieceId::Ple(n) => format!("p{n}"),
        }
    }

    pub fn parse(key: &str) -> Option<Self> {
        match key {
            "ends" => return Some(PieceId::Ends),
            "mtp" => return Some(PieceId::Mtp),
            _ => {}
        }
        if let Some(rest) = key.strip_prefix('t') {
            return parse_u32(rest).map(PieceId::Trunk);
        }
        if let Some(rest) = key.strip_prefix('p') {
            return parse_u32(rest).map(PieceId::Ple);
        }
        if let Some(rest) = key.strip_prefix('x') {
            let (l, e) = rest.split_once('.')?;
            return Some(PieceId::Expert {
                layer: parse_u32(l)?,
                expert: parse_u32(e)?,
            });
        }
        None
    }
}

/// Strict decimal: digits only (no sign, no empty string).
fn parse_u32(s: &str) -> Option<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteRange {
    pub file: u16,
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug, Clone)]
pub struct TensorSlice {
    pub name: String,
    pub dtype: GgmlDType,
    pub dims: Vec<usize>,
    pub range: ByteRange,
}

#[derive(Debug, Clone)]
pub struct Layout {
    /// Header size of each file (bytes before the tensor data).
    pub files: Vec<u64>,
    pub layers: u32,
    /// 0 in a dense model.
    pub experts: u32,
    /// Expert slices have the dims of the full tensor without its outer dimension.
    pub pieces: BTreeMap<PieceId, Vec<TensorSlice>>,
    /// GGUF metadata of the first file (architecture, sizes, tokenizer).
    pub metadata: HashMap<String, gguf_file::Value>,
}

/// Bytes before the tensor data of a GGUF file.
pub fn header_len(content: &gguf_file::Content) -> u64 {
    content.tensor_data_offset
}

/// `blk.{L}.<rest>` -> (L, rest)
fn split_block_name(name: &str) -> Option<(u32, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (l, rest) = rest.split_once('.')?;
    Some((parse_u32(l)?, rest))
}

fn is_expert_tensor(rest: &str) -> bool {
    matches!(
        rest,
        "ffn_gate_exps.weight"
            | "ffn_up_exps.weight"
            | "ffn_gate_up_exps.weight"
            | "ffn_down_exps.weight"
            | "ffn_gate_exps.bias"
            | "ffn_up_exps.bias"
            | "ffn_down_exps.bias"
    )
}

impl Layout {
    /// Whether the trunk is a recurrent loop (`inkling2_loop`, `sensenova_loop`):
    /// its layers are revisited with residuals between blocks, so one node runs all of it.
    pub fn is_loop(&self) -> bool {
        self.metadata
            .get("general.architecture")
            .and_then(|arch| arch.to_string().ok())
            .is_some_and(|arch| arch == "inkling2_loop" || arch == SENSENOVA_LOOP)
    }

    /// One `Content` per file of a (possibly split) model; `file` is the slice position.
    pub fn from_headers(headers: &[gguf_file::Content]) -> Result<Self> {
        Self::from_headers_chunked(headers, PLE_CHUNK_ROWS)
    }

    /// The PLE pieces, in order (none in a model without the table).
    pub fn ple_pieces(&self) -> impl Iterator<Item = PieceId> + '_ {
        self.pieces
            .keys()
            .copied()
            .filter(|id| matches!(id, PieceId::Ple(_)))
    }

    /// `from_headers` with the PLE table cut into pieces of `ple_rows` rows.
    fn from_headers_chunked(headers: &[gguf_file::Content], ple_rows: usize) -> Result<Self> {
        if headers.len() > u16::MAX as usize {
            bail!("too many files: {}", headers.len());
        }
        let mut files = Vec::with_capacity(headers.len());
        let mut pieces: BTreeMap<PieceId, Vec<TensorSlice>> = BTreeMap::new();
        let mut layers = 0u32;
        let mut experts = 0u32;

        // `gemma4` keeps its table whole, in the ends piece, and reads rows of it in
        // place; `qwen4exp` cuts its (much bigger) table into pieces of rows. Only the
        // first file of a split model carries the architecture.
        // A `sensenova_loop` revisits blocks: its trunk pieces are the blocks that
        // hold weights, numbered in order, and the NextN block stays in the ends.
        let first = headers.first();
        let arch = first
            .and_then(|c| c.metadata.get("general.architecture"))
            .and_then(|v| v.to_string().ok())
            .map(String::as_str);
        let visits: Option<Visits> = match first {
            Some(first) if arch == Some(SENSENOVA_LOOP) => {
                ModelConfig::from_metadata(&first.metadata)?.visits
            }
            _ => None,
        };
        let cut_table = arch != Some("gemma4");

        for (k, content) in headers.iter().enumerate() {
            let file = k as u16;
            files.push(header_len(content));
            // Sorted by name so the layout is deterministic.
            let mut names: Vec<&String> = content.tensor_infos.keys().collect();
            names.sort();
            for name in names {
                let info = &content.tensor_infos[name];
                let dims = info.shape.dims().to_vec();
                let block = info.ggml_dtype.block_size() as u64;
                let type_size = info.ggml_dtype.type_size() as u64;
                let elems = info.shape.elem_count() as u64;
                if !elems.is_multiple_of(block) {
                    bail!(
                        "tensor {name}: {elems} elements is not a multiple of block size {block}"
                    );
                }
                let total = elems / block * type_size;
                let base = content.tensor_data_offset + info.offset;

                let block_name = split_block_name(name);
                if let (Some((l, _)), None) = (block_name, &visits) {
                    layers = layers.max(l + 1);
                }
                if cut_table && block_name.is_none() && name.as_str() == PLE_TABLE {
                    let [rows, width] = dims[..] else {
                        bail!("{PLE_TABLE} must have 2 dims, has {dims:?}");
                    };
                    let row_bytes = row_bytes(info.ggml_dtype, width)? as u64;
                    for (n, start) in (0..rows).step_by(ple_rows).enumerate() {
                        let count = ple_rows.min(rows - start);
                        pieces
                            .entry(PieceId::Ple(n as u32))
                            .or_default()
                            .push(TensorSlice {
                                name: name.clone(),
                                dtype: info.ggml_dtype,
                                dims: vec![count, width],
                                range: ByteRange {
                                    file,
                                    offset: base + start as u64 * row_bytes,
                                    len: count as u64 * row_bytes,
                                },
                            });
                    }
                    continue;
                }
                match block_name {
                    Some((layer, rest)) if is_expert_tensor(rest) => {
                        if dims.len() < 2 {
                            bail!("expert tensor {name} must have at least 2 dims, has {dims:?}");
                        }
                        let n = dims[0];
                        if n == 0 {
                            bail!("expert tensor {name} has no experts");
                        }
                        if experts != 0 && experts as usize != n {
                            bail!("expert tensor {name} has {n} experts, expected {experts}");
                        }
                        experts = n as u32;
                        let slice_elems = elems / n as u64;
                        if !slice_elems.is_multiple_of(block) {
                            bail!(
                                "tensor {name}: expert slice of {slice_elems} elements is not a multiple of block size {block}"
                            );
                        }
                        let slice_bytes = slice_elems / block * type_size;
                        debug_assert_eq!(slice_bytes * n as u64, total);
                        for e in 0..n as u32 {
                            pieces
                                .entry(PieceId::Expert { layer, expert: e })
                                .or_default()
                                .push(TensorSlice {
                                    name: name.clone(),
                                    dtype: info.ggml_dtype,
                                    dims: dims[1..].to_vec(),
                                    range: ByteRange {
                                        file,
                                        offset: base + e as u64 * slice_bytes,
                                        len: slice_bytes,
                                    },
                                });
                        }
                    }
                    other => {
                        let id = match (other, &visits) {
                            (Some((layer, _)), Some(visits)) => visits
                                .piece_of_block(layer as usize)
                                .map_or(PieceId::Ends, |piece| PieceId::Trunk(piece as u32)),
                            (Some((layer, _)), None) => PieceId::Trunk(layer),
                            (None, _) => PieceId::Ends,
                        };
                        pieces.entry(id).or_default().push(TensorSlice {
                            name: name.clone(),
                            dtype: info.ggml_dtype,
                            dims,
                            range: ByteRange {
                                file,
                                offset: base,
                                len: total,
                            },
                        });
                    }
                }
            }
        }
        if let Some(visits) = &visits {
            layers = visits.trunk_len() as u32;
        }
        Ok(Self {
            files,
            layers,
            experts,
            pieces,
            metadata: headers
                .first()
                .map(|c| c.metadata.clone())
                .unwrap_or_default(),
        })
    }

    /// Sum of the bytes of every tensor slice of the piece (0 if unknown).
    pub fn piece_bytes(&self, id: &PieceId) -> u64 {
        self.pieces
            .get(id)
            .map_or(0, |v| v.iter().map(|s| s.range.len).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::{QTensor, ggml_file::qtensor_from_ggml};
    use candle_core::{Device, Tensor};
    use std::io::Cursor;

    const COLS: usize = 64;
    const ROWS: usize = 8;
    const N_EXP: usize = 4;

    fn q8(shape: &[usize], seed: usize) -> QTensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) / 7.0)
            .collect();
        let t = Tensor::from_vec(data, shape.to_vec(), &Device::Cpu).unwrap();
        QTensor::quantize(&t, GgmlDType::Q8_0).unwrap()
    }

    fn f32t(shape: &[usize]) -> QTensor {
        let n: usize = shape.iter().product();
        let t = Tensor::from_vec(vec![0.5f32; n], shape.to_vec(), &Device::Cpu).unwrap();
        QTensor::quantize(&t, GgmlDType::F32).unwrap()
    }

    /// (name, tensor) for the MoE test model; `layers` selects which blocks go in.
    fn moe_tensors(layers: &[usize], with_ends: bool) -> Vec<(String, QTensor)> {
        let mut v = Vec::new();
        if with_ends {
            v.push(("token_embd.weight".to_string(), q8(&[16, COLS], 1)));
            v.push(("output_norm.weight".to_string(), f32t(&[COLS])));
        }
        for &l in layers {
            v.push((format!("blk.{l}.attn_q.weight"), q8(&[ROWS, COLS], 10 + l)));
            for (i, n) in ["gate", "up", "down"].iter().enumerate() {
                v.push((
                    format!("blk.{l}.ffn_{n}_exps.weight"),
                    q8(&[N_EXP, ROWS, COLS], 100 + l * 3 + i),
                ));
            }
        }
        v
    }

    fn write_gguf(tensors: &[(String, QTensor)]) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        let refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        gguf_file::write(&mut buf, &[], &refs).unwrap();
        buf.into_inner()
    }

    fn read_header(bytes: &[u8]) -> gguf_file::Content {
        gguf_file::Content::read(&mut Cursor::new(bytes)).unwrap()
    }

    /// A GGUF whose PLE table has 5 rows of 64 (Q8_0), with ends and one block.
    fn ple_gguf() -> (Vec<(String, QTensor)>, Vec<u8>) {
        let mut tensors = moe_tensors(&[0], true);
        tensors.push((PLE_TABLE.to_string(), q8(&[5, COLS], 7)));
        let bytes = write_gguf(&tensors);
        (tensors, bytes)
    }

    #[test]
    fn the_ple_table_is_cut_into_row_pieces_and_leaves_the_ends() {
        let (tensors, bytes) = ple_gguf();
        let header = read_header(&bytes);
        let layout = Layout::from_headers_chunked(&[header], 2).unwrap();
        assert_eq!(
            layout.ple_pieces().collect::<Vec<_>>(),
            [PieceId::Ple(0), PieceId::Ple(1), PieceId::Ple(2)]
        );
        assert_eq!(layout.pieces[&PieceId::Ple(0)][0].dims, vec![2, COLS]);
        assert_eq!(layout.pieces[&PieceId::Ple(2)][0].dims, vec![1, COLS]);
        assert!(
            layout.pieces[&PieceId::Ends]
                .iter()
                .all(|s| s.name != PLE_TABLE)
        );
        // The three ranges are contiguous and add up to the tensor.
        let ranges: Vec<ByteRange> = layout
            .ple_pieces()
            .map(|id| layout.pieces[&id][0].range)
            .collect();
        assert_eq!(ranges[0].offset + ranges[0].len, ranges[1].offset);
        assert_eq!(ranges[1].offset + ranges[1].len, ranges[2].offset);
        let whole = tensors.last().unwrap().1.storage_size_in_bytes() as u64;
        assert_eq!(ranges.iter().map(|r| r.len).sum::<u64>(), whole);
    }

    #[test]
    fn a_split_gemma4_keeps_a_table_of_a_later_file_in_the_ends() {
        // Only the first file carries `general.architecture`.
        let mut first = Cursor::new(Vec::new());
        let ends = moe_tensors(&[0], true);
        let refs: Vec<(&str, &QTensor)> = ends.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let arch = gguf_file::Value::String("gemma4".to_string());
        gguf_file::write(&mut first, &[("general.architecture", &arch)], &refs).unwrap();
        let table = [(PLE_TABLE.to_string(), q8(&[5, COLS], 7))];
        let second = write_gguf(&table);
        let layout =
            Layout::from_headers_chunked(&[read_header(first.get_ref()), read_header(&second)], 2)
                .unwrap();
        assert_eq!(layout.ple_pieces().count(), 0);
        assert!(
            layout.pieces[&PieceId::Ends]
                .iter()
                .any(|s| s.name == PLE_TABLE)
        );
    }

    #[test]
    fn a_ple_table_that_fits_one_piece_is_a_single_piece() {
        let (_, bytes) = ple_gguf();
        let layout = Layout::from_headers(&[read_header(&bytes)]).unwrap();
        assert_eq!(layout.ple_pieces().collect::<Vec<_>>(), [PieceId::Ple(0)]);
        let plain = write_gguf(&moe_tensors(&[0], true));
        let layout = Layout::from_headers(&[read_header(&plain)]).unwrap();
        assert_eq!(layout.ple_pieces().count(), 0);
    }

    #[test]
    fn piece_keys_round_trip_with_ple() {
        assert_eq!(PieceId::Ple(152).key(), "p152");
        assert_eq!(PieceId::parse("p152"), Some(PieceId::Ple(152)));
        assert_eq!(PieceId::parse("p"), None);
        assert_eq!(PieceId::parse("p-1"), None);
        // `Ple` sorts after every other piece, so manifests keep their order.
        assert!(PieceId::Mtp < PieceId::Ple(0));
    }

    #[test]
    fn classifies_by_tensor_name() {
        let bytes = write_gguf(&moe_tensors(&[0, 1], true));
        let layout = Layout::from_headers(&[read_header(&bytes)]).unwrap();
        assert_eq!(layout.layers, 2);
        assert_eq!(layout.experts, 4);
        assert_eq!(layout.pieces.len(), 1 + 2 + 8);
        let trunk1: Vec<&str> = layout.pieces[&PieceId::Trunk(1)]
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(trunk1, vec!["blk.1.attn_q.weight"]);
        assert_eq!(layout.pieces[&PieceId::Ends].len(), 2);
        let x = &layout.pieces[&PieceId::Expert {
            layer: 1,
            expert: 3,
        }];
        assert_eq!(x.len(), 3);
        assert_eq!(x[0].dims, vec![ROWS, COLS]);
    }

    /// A dense model: the ends and a piece per block, its four norms in it.
    #[test]
    fn muse_glimmer_layout_has_the_ends_and_a_piece_per_block() {
        let bytes = crate::testing::tiny_muse_glimmer_gguf();
        let layout = Layout::from_headers(&[read_header(&bytes)]).unwrap();
        assert_eq!((layout.layers, layout.experts), (4, 0));
        assert_eq!(layout.pieces.len(), 1 + 4);
        assert!(layout.pieces.contains_key(&PieceId::Ends));
        for block in 0..4 {
            let names: Vec<&str> = layout.pieces[&PieceId::Trunk(block)]
                .iter()
                .map(|s| s.name.as_str())
                .collect();
            for norm in [
                "attn_norm",
                "post_attention_norm",
                "ffn_norm",
                "post_ffw_norm",
            ] {
                let name = format!("blk.{block}.{norm}.weight");
                assert!(names.contains(&name.as_str()), "{name} in {names:?}");
            }
        }
    }

    #[test]
    fn an_expert_slice_holds_exactly_its_bytes() {
        let tensors = moe_tensors(&[0, 1], true);
        let bytes = write_gguf(&tensors);
        let layout = Layout::from_headers(&[read_header(&bytes)]).unwrap();
        let id = PieceId::Expert {
            layer: 1,
            expert: 2,
        };
        let slices = &layout.pieces[&id];
        assert_eq!(slices.len(), 3);
        assert_eq!(
            layout.piece_bytes(&id),
            slices.iter().map(|s| s.range.len).sum::<u64>()
        );
        for s in slices {
            let r = s.range;
            // A copy of its own, aligned for the block type.
            let raw = bytes[r.offset as usize..(r.offset + r.len) as usize].to_vec();
            let got = qtensor_from_ggml(s.dtype, &raw, s.dims.clone(), &Device::Cpu)
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap();
            let full = &tensors.iter().find(|(n, _)| *n == s.name).unwrap().1;
            let want = full
                .dequantize(&Device::Cpu)
                .unwrap()
                .narrow(0, 2, 1)
                .unwrap()
                .squeeze(0)
                .unwrap();
            assert_eq!(got.dims(), want.dims());
            assert_eq!(
                got.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                want.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
        }
    }

    #[test]
    fn a_dense_model_has_no_expert_pieces() {
        let tensors: Vec<(String, QTensor)> = vec![
            ("token_embd.weight".into(), q8(&[16, COLS], 1)),
            ("blk.0.attn_q.weight".into(), q8(&[ROWS, COLS], 2)),
            ("blk.0.ffn_gate.weight".into(), q8(&[ROWS, COLS], 3)),
            ("blk.0.ffn_up.weight".into(), q8(&[ROWS, COLS], 4)),
            ("blk.0.ffn_down.weight".into(), q8(&[ROWS, COLS], 5)),
        ];
        let bytes = write_gguf(&tensors);
        let layout = Layout::from_headers(&[read_header(&bytes)]).unwrap();
        assert_eq!(layout.experts, 0);
        assert_eq!(layout.layers, 1);
        assert_eq!(layout.pieces.len(), 2);
        assert!(
            layout.pieces[&PieceId::Trunk(0)]
                .iter()
                .any(|s| s.name == "blk.0.ffn_gate.weight")
        );
    }

    #[test]
    fn split_files_keep_their_file_index() {
        let whole = write_gguf(&moe_tensors(&[0, 1], true));
        let part0 = write_gguf(&moe_tensors(&[0], true));
        // Second file: layer 1 only (no ends).
        let part1 = write_gguf(&moe_tensors(&[1], false));
        let one = Layout::from_headers(&[read_header(&whole)]).unwrap();
        let two = Layout::from_headers(&[read_header(&part0), read_header(&part1)]).unwrap();
        assert_eq!(two.files.len(), 2);
        assert_eq!(two.layers, one.layers);
        assert_eq!(two.experts, one.experts);
        assert_eq!(
            one.pieces.keys().collect::<Vec<_>>(),
            two.pieces.keys().collect::<Vec<_>>()
        );
        for (id, slices) in &two.pieces {
            let want_file = match id {
                PieceId::Ends | PieceId::Trunk(0) => 0,
                PieceId::Expert { layer: 0, .. } => 0,
                _ => 1,
            };
            for s in slices {
                assert_eq!(s.range.file, want_file, "{id:?} {}", s.name);
            }
            assert_eq!(two.piece_bytes(id), one.piece_bytes(id));
        }
        // Offsets resolve inside the right file.
        let id = PieceId::Expert {
            layer: 1,
            expert: 1,
        };
        for s in &two.pieces[&id] {
            assert!(s.range.offset >= two.files[1]);
            assert!(s.range.offset + s.range.len <= part1.len() as u64);
        }
    }

    #[test]
    fn piece_keys_round_trip() {
        for id in [
            PieceId::Ends,
            PieceId::Trunk(12),
            PieceId::Expert {
                layer: 12,
                expert: 37,
            },
            PieceId::Mtp,
        ] {
            assert_eq!(PieceId::parse(&id.key()), Some(id));
        }
        assert_eq!(
            PieceId::Expert {
                layer: 12,
                expert: 37
            }
            .key(),
            "x12.37"
        );
        assert_eq!(PieceId::Mtp.key(), "mtp");
        for bad in [
            "", "t", "x1", "x1.", "x.2", "t-1", "xa.b", "tx1", "ends2", "x1.2.3", "mtp2", "Mtp",
        ] {
            assert_eq!(PieceId::parse(bad), None, "{bad}");
        }
    }

    #[test]
    #[ignore = "needs the 30B model"]
    fn the_moe_model_has_48_layers_of_128_experts() {
        let path = std::env::var("IAMULE_TEST_MOE_FULL").unwrap_or_else(|_| {
            format!(
                "{}/../../models/Qwen3-30B-A3B-Q4_K_M.gguf",
                env!("CARGO_MANIFEST_DIR")
            )
        });
        let mut f = std::fs::File::open(&path).unwrap();
        let content = gguf_file::Content::read(&mut f).unwrap();
        let layout = Layout::from_headers(&[content]).unwrap();
        assert_eq!(layout.layers, 48);
        assert_eq!(layout.experts, 128);
        for (l, e) in [(0u32, 0u32), (47, 127), (10, 64)] {
            let b = layout.piece_bytes(&PieceId::Expert {
                layer: l,
                expert: e,
            });
            assert!((2_000_000..=4_000_000).contains(&b), "expert {l}.{e}: {b}");
        }
        let total: u64 = layout
            .pieces
            .keys()
            .map(|id| layout.piece_bytes(id))
            .sum::<u64>()
            + layout.files[0];
        assert_eq!(total, 18_556_685_824);
    }
    /// The header of the GGUF file at `url`, read by ranges: 16 MB more at a time until
    /// it parses.
    fn remote_header(url: &str) -> gguf_file::Content {
        use std::io::Read;
        const STEP: u64 = 16 << 20;
        let agent = crate::testing::http_agent();
        let mut bytes: Vec<u8> = Vec::new();
        loop {
            let from = bytes.len() as u64;
            let range = format!("bytes={from}-{}", from + STEP - 1);
            let mut response = agent.get(url).header("Range", range).call().unwrap();
            assert_eq!(response.status().as_u16(), 206, "{url}: no partial content");
            response
                .body_mut()
                .with_config()
                .limit(2 * STEP)
                .reader()
                .read_to_end(&mut bytes)
                .unwrap();
            match gguf_file::Content::read(&mut std::io::Cursor::new(&bytes)) {
                Ok(content) if content.tensor_data_offset <= bytes.len() as u64 => return content,
                // Cut short: the header goes on.
                Ok(_) => {}
                Err(e) => assert!(
                    bytes.len() < 512 << 20,
                    "{url}: no header in the first 512 MB ({e})"
                ),
            }
        }
    }

    /// The machinery built for Qwen3-MoE describes GLM-5.3 as well: only the headers of
    /// its 17 files are read (a few MB each), nothing of its 746 GB of weights.
    #[test]
    #[ignore = "network: reads the headers of GLM-5.3 from Hugging Face"]
    fn glm_5_3_headers_describe_as_pieces() {
        const FILES: u32 = 17;
        let headers: Vec<gguf_file::Content> = (1..=FILES)
            .map(|k| {
                remote_header(&format!(
                    "https://huggingface.co/unsloth/GLM-5.3-GGUF/resolve/main/Q8_0/GLM-5.3-Q8_0-{k:05}-of-{FILES:05}.gguf"
                ))
            })
            .collect();
        let layout = Layout::from_headers(&headers).unwrap();

        // 78 layers and, as block 78, the layer that predicts one token further
        // ahead (MTP, `nextn.*`), which the GGUF carries and plain decoding skips.
        assert_eq!(layout.layers, 79);
        assert_eq!(layout.experts, 256);
        let names = |id: PieceId| -> Vec<&str> {
            layout.pieces[&id].iter().map(|s| s.name.as_str()).collect()
        };
        let has = |id: PieceId, rest: &str| {
            let PieceId::Trunk(l) = id else {
                unreachable!()
            };
            names(id).contains(&format!("blk.{l}.{rest}").as_str())
        };
        assert!(has(PieceId::Trunk(78), "nextn.eh_proj.weight"));
        for layer in 0..layout.layers {
            let trunk = PieceId::Trunk(layer);
            let experts = (0..layout.experts)
                .filter(|&expert| {
                    layout
                        .pieces
                        .contains_key(&PieceId::Expert { layer, expert })
                })
                .count();
            if layer < 3 {
                // The first three layers are dense: a trunk with a fixed FFN, no experts.
                assert_eq!(experts, 0, "layer {layer}");
                assert!(has(trunk, "ffn_gate.weight"), "layer {layer}");
            } else {
                assert_eq!(experts, 256, "layer {layer}");
                // The router, its bias and the shared expert stay with the trunk.
                for rest in [
                    "ffn_gate_inp.weight",
                    "exp_probs_b.bias",
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    assert!(has(trunk, rest), "layer {layer}: {rest}");
                }
                let expert = PieceId::Expert { layer, expert: 255 };
                assert_eq!(layout.pieces[&expert].len(), 3, "layer {layer}");
            }
        }
        assert_eq!(layout.pieces.len(), 1 + 79 + 76 * 256);

        // Every tensor of every file is in some piece.
        let mut placed: Vec<&str> = layout
            .pieces
            .values()
            .flatten()
            .map(|s| s.name.as_str())
            .collect();
        placed.sort();
        placed.dedup();
        let mut all: Vec<&str> = headers
            .iter()
            .flat_map(|h| h.tensor_infos.keys().map(String::as_str))
            .collect();
        all.sort();
        assert_eq!(all.len(), 1809);
        assert_eq!(placed, all);

        // Within a file no two ranges overlap, and all of them lie after the header.
        for file in 0..FILES as u16 {
            let mut ranges: Vec<(u64, u64)> = layout
                .pieces
                .values()
                .flatten()
                .filter(|s| s.range.file == file)
                .map(|s| (s.range.offset, s.range.len))
                .collect();
            ranges.sort();
            assert!(ranges[0].0 >= layout.files[file as usize], "file {file}");
            for pair in ranges.windows(2) {
                assert!(pair[0].0 + pair[0].1 <= pair[1].0, "file {file}: {pair:?}");
            }
        }
    }

    /// The six shards of GLM-5.3-Flash describe as pieces: 46 blocks (45 and the NextN
    /// one), 288 experts in each block after the three dense ones, the indexer and the
    /// hyper-connections with the trunk, and a first shard that holds no tensor at all.
    /// Only the headers are read, so shards that are still downloading serve.
    #[test]
    #[ignore = "reads the headers of the six GLM-5.3-Flash shards in IAMULE_GLM53_DIR"]
    fn glm53_flash_headers_describe_as_pieces() {
        let dir = std::path::PathBuf::from(std::env::var("IAMULE_GLM53_DIR").unwrap());
        let headers: Vec<gguf_file::Content> = (1..=6)
            .map(|k| {
                let name = format!("GLM-5.3-Flash-UD-Q4_K_XL-{k:05}-of-00006.gguf");
                let mut file = std::fs::File::open(dir.join(name)).unwrap();
                gguf_file::Content::read(&mut file).unwrap()
            })
            .collect();
        assert!(headers[0].tensor_infos.is_empty(), "shard 1 holds tensors");
        let layout = Layout::from_headers(&headers).unwrap();

        assert_eq!(layout.layers, 46);
        assert_eq!(layout.experts, 288);
        let has = |layer: u32, rest: &str| {
            layout.pieces[&PieceId::Trunk(layer)]
                .iter()
                .any(|s| s.name == format!("blk.{layer}.{rest}"))
        };
        for rest in [
            "indexer.proj.weight",
            "indexer_compressor_ape.weight",
            "hc_attn_fn.weight",
            "hc_ffn_fn.weight",
            "ffn_gate_inp.weight",
            "exp_probs_b.bias",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ] {
            assert!(has(3, rest), "blk.3.{rest}");
        }
        assert!(has(0, "ffn_gate.weight"));
        assert!(has(0, "ssm_conv1d_q.weight"));
        for layer in 0..layout.layers {
            let experts = (0..layout.experts)
                .filter(|&expert| {
                    layout
                        .pieces
                        .contains_key(&PieceId::Expert { layer, expert })
                })
                .count();
            assert_eq!(experts, if layer < 3 { 0 } else { 288 }, "layer {layer}");
        }
        let last = PieceId::Expert {
            layer: 3,
            expert: 287,
        };
        assert_eq!(layout.pieces[&last].len(), 3);

        // Every tensor of every shard is in some piece, exactly once.
        let mut placed: Vec<&str> = layout
            .pieces
            .values()
            .flatten()
            .map(|s| s.name.as_str())
            .collect();
        placed.sort();
        placed.dedup();
        let mut all: Vec<&str> = headers
            .iter()
            .flat_map(|h| h.tensor_infos.keys().map(String::as_str))
            .collect();
        all.sort();
        assert_eq!(placed, all);
        eprintln!(
            "GLM-5.3-Flash: {} tensors in {} pieces",
            all.len(),
            layout.pieces.len()
        );
    }

    #[test]
    fn a_fused_gate_up_tensor_is_split_per_expert() {
        let bytes = crate::testing::tiny_gemma4_moe_gguf();
        let content = gguf_file::Content::read(&mut Cursor::new(bytes)).unwrap();
        let layout = Layout::from_headers(&[content]).unwrap();
        let experts = layout
            .pieces
            .keys()
            .filter(|p| matches!(p, PieceId::Expert { .. }))
            .count();
        assert_eq!((layout.layers, layout.experts, experts), (6, 4, 6 * 4));
        // The per-expert scales and the router's are the trunk's, not an expert's.
        let trunk: Vec<&str> = layout.pieces[&PieceId::Trunk(0)]
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        for name in ["blk.0.ffn_down_exps.scale", "blk.0.ffn_gate_inp.scale"] {
            assert!(trunk.contains(&name), "{name} is not in {trunk:?}");
        }
        let expert: Vec<&str> = layout.pieces[&PieceId::Expert {
            layer: 0,
            expert: 1,
        }]
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(
            expert,
            [
                "blk.0.ffn_down_exps.weight",
                "blk.0.ffn_gate_up_exps.weight"
            ]
        );
    }

    /// A `sensenova_loop` revisits blocks: its trunk pieces are the blocks that hold
    /// weights in order (the loop's, then the ones after it), and the NextN block
    /// is in the ends.
    #[test]
    fn sensenova_blocks_are_trunk_pieces_and_a_nextn() {
        let bytes = crate::testing::tiny_sensenova_gguf();
        let layout = Layout::from_headers(&[read_header(&bytes)]).unwrap();
        assert!(layout.is_loop());
        // Blocks 0, 1, 2 and 5 are the pieces 0..4; block 6 is the NextN.
        assert_eq!(layout.layers, 4);
        let trunk: Vec<PieceId> = layout
            .pieces
            .keys()
            .copied()
            .filter(|id| matches!(id, PieceId::Trunk(_)))
            .collect();
        assert_eq!(trunk, (0..4).map(PieceId::Trunk).collect::<Vec<_>>());
        let names = |id: PieceId| -> Vec<&str> {
            layout.pieces[&id].iter().map(|s| s.name.as_str()).collect()
        };
        assert!(
            names(PieceId::Trunk(3))
                .iter()
                .all(|n| n.starts_with("blk.5."))
        );
        assert!(
            names(PieceId::Ends)
                .iter()
                .any(|n| n.starts_with("blk.6.nextn."))
        );
        assert!(
            !layout
                .pieces
                .keys()
                .any(|id| matches!(id, PieceId::Expert { .. } | PieceId::Trunk(4..)))
        );
    }
}
