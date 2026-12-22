//! Pins every piece of a model by SHA-256, so a node can fetch single pieces and
//! never use bytes that were not checked. The manifests of the known models are
//! compiled into the binary; `iamule manifest` generates them.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use candle_core::quantized::gguf_file;
use clap::Args;
use iamule_model::{ByteRange, Layout, PieceId, SafeTensorInfo, SafetensorsHeader, header_len};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::models::{ModelId, hex_of, sha256_hex};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub model: String,
    pub files: Vec<SourceFile>,
    pub pieces: Vec<PieceEntry>,
    #[serde(skip)]
    index: OnceLock<HashMap<PieceId, usize>>,
}

/// How the header of a source file is laid out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SourceFormat {
    /// The model's GGUF files: they give the layout of every piece but the MTP.
    #[default]
    Gguf,
    /// A file of the original model, kept only for the MTP piece. Listed after the GGUFs.
    Safetensors,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceFile {
    pub url: String,
    /// Absent in the manifests of GGUF-only models.
    #[serde(default, skip_serializing_if = "is_gguf")]
    pub format: SourceFormat,
    /// Name of the file in the flat models folder. Empty: the tail of `url`.
    /// Needed when two repos ship the same name (`model.safetensors-00037-of-…`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    pub size: u64,
    pub sha256: String,
    /// Bytes before the tensor data.
    pub header_len: u64,
    /// SHA-256 of those bytes.
    pub header_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PieceEntry {
    /// Always the canonical `PieceId::key()`.
    pub key: String,
    /// SHA-256 of the concatenation of `ranges`, in order.
    pub sha256: String,
    pub ranges: Vec<RangeEntry>,
}

impl PieceEntry {
    /// The size of the piece: the bytes of its ranges together.
    pub fn bytes(&self) -> u64 {
        self.ranges.iter().map(|r| r.len).sum()
    }
}

/// Serializable twin of `iamule_model::ByteRange`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeEntry {
    pub file: u16,
    pub offset: u64,
    pub len: u64,
}

impl From<ByteRange> for RangeEntry {
    fn from(r: ByteRange) -> Self {
        Self {
            file: r.file,
            offset: r.offset,
            len: r.len,
        }
    }
}

impl From<RangeEntry> for ByteRange {
    fn from(r: RangeEntry) -> Self {
        Self {
            file: r.file,
            offset: r.offset,
            len: r.len,
        }
    }
}

fn is_gguf(format: &SourceFormat) -> bool {
    *format == SourceFormat::Gguf
}

pub(crate) fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl Manifest {
    /// Parse and validate a manifest.
    pub fn from_json(json: &str) -> Result<Self> {
        let m: Manifest = serde_json::from_str(json).context("manifest is not valid JSON")?;
        m.validate()?;
        Ok(m)
    }

    /// The manifest compiled into the binary for `model`; parsed once.
    pub fn builtin(model: ModelId) -> &'static Manifest {
        static CELLS: [OnceLock<Manifest>; 33] = [const { OnceLock::new() }; 33];
        let json = match model {
            ModelId::Qwen3_30bA3b => include_str!("../manifests/qwen3-30b-a3b-q4_k_m.json"),
            ModelId::Qwen3_4b => include_str!("../manifests/qwen3-4b-q4_k_m.json"),
            ModelId::Qwen3_14b => include_str!("../manifests/qwen3-14b-q4_k_m.json"),
            ModelId::Qwen3_30bA3b2507 => {
                include_str!("../manifests/qwen3-30b-a3b-2507-q4_k_m.json")
            }
            ModelId::Qwen3_4b2507 => include_str!("../manifests/qwen3-4b-2507-q4_k_m.json"),
            ModelId::Glm47Flash => include_str!("../manifests/glm-4.7-flash-q4_k_m.json"),
            ModelId::Glm45Air => include_str!("../manifests/glm-4.5-air-q4_k_m.json"),
            ModelId::Qwen35_35bA3b => include_str!("../manifests/qwen3.5-35b-a3b-q4_k_m.json"),
            ModelId::Qwen36_35bA3b => {
                include_str!("../manifests/qwen3.6-35b-a3b-ud-q4_k_m.json")
            }
            ModelId::Qwen35_0_8b => include_str!("../manifests/qwen3.5-0.8b-q4_k_m.json"),
            ModelId::Qwen35_2b => include_str!("../manifests/qwen3.5-2b-q4_k_m.json"),
            ModelId::Qwen35_4b => include_str!("../manifests/qwen3.5-4b-q4_k_m.json"),
            ModelId::Qwen35_9b => include_str!("../manifests/qwen3.5-9b-q4_k_m.json"),
            ModelId::Qwen38_27b => include_str!("../manifests/qwen3.8-27b-q4_k_m.json"),
            ModelId::MiniCpm5_15bA2_5b => {
                include_str!("../manifests/minicpm5-15b-a2.5b-q4_k_m.json")
            }
            ModelId::Qwen35_122bA10b => {
                include_str!("../manifests/qwen3.5-122b-a10b-q4_k_m.json")
            }
            ModelId::Qwen35_397bA17b => {
                include_str!("../manifests/qwen3.5-397b-a17b-q4_k_m.json")
            }
            ModelId::Flint1_1 => include_str!("../manifests/flint-v1.1-q4_k_m.json"),
            ModelId::Inkling2Mini => include_str!("../manifests/inkling-2-mini-ud-q4_k_m.json"),
            ModelId::Nanbeige43_33b => {
                include_str!("../manifests/nanbeige4.3-33b-q4_k_m.json")
            }
            ModelId::Qwen4_35bA3b => include_str!("../manifests/qwen4-35b-a3b-q4_k_m.json"),
            ModelId::Gemma4_26bA4b => {
                include_str!("../manifests/gemma-4-26b-a4b-ud-q4_k_m.json")
            }
            ModelId::NemotronBoltE4b => {
                include_str!("../manifests/nemotron-bolt-e4b-ud-q4_k_xl.json")
            }
            ModelId::NemotronBoltE2b => {
                include_str!("../manifests/nemotron-bolt-e2b-q4_k_m.json")
            }
            ModelId::GptOss20b => include_str!("../manifests/gpt-oss-20b-mxfp4.json"),
            ModelId::Hy3 => include_str!("../manifests/hy3-q4_k_m.json"),
            ModelId::NemotronLightning30bA3b => {
                include_str!("../manifests/nemotron-3.5-lightning-30b-a3b-q4_0.json")
            }
            ModelId::MaxwellV1Flash => include_str!("../manifests/maxwell-v1-flash-q8_0.json"),
            ModelId::Raon1Mini => include_str!("../manifests/raon-1-mini-q4_k_m.json"),
            ModelId::Glm53Flash => {
                include_str!("../manifests/glm-5.3-flash-ud-q4_k_xl.json")
            }
            ModelId::SenseNovaLoop9b => {
                include_str!("../manifests/sensenova-loop-9b-q4_k_m.json")
            }
            ModelId::NemotronCascade3_30bA3b => {
                include_str!("../manifests/nemotron-cascade-3-30b-a3b-q4_0.json")
            }
            ModelId::MuseGlimmer15_30b => {
                include_str!("../manifests/muse-glimmer-1.5-30b-int4-q4_k.json")
            }
        };
        let cell = &CELLS[model as usize];
        cell.get_or_init(|| Manifest::from_json(json).expect("built-in manifest is valid"))
    }

    /// Canonical keys, no duplicates, well-formed hashes, and ranges that lie after
    /// the header, inside their file and never overlap.
    pub fn validate(&self) -> Result<()> {
        for f in &self.files {
            ensure!(is_sha256_hex(&f.sha256), "bad file sha256 {}", f.sha256);
            ensure!(
                is_sha256_hex(&f.header_sha256),
                "bad header sha256 {}",
                f.header_sha256
            );
            ensure!(f.header_len <= f.size, "header longer than its file");
        }
        let gguf = self.gguf_files().count();
        ensure!(
            self.files[gguf..]
                .iter()
                .all(|f| f.format == SourceFormat::Safetensors),
            "safetensors files must come after the GGUF files"
        );
        let mut seen = HashMap::new();
        let mut per_file: Vec<Vec<(u64, u64)>> = vec![Vec::new(); self.files.len()];
        for p in &self.pieces {
            let id = PieceId::parse(&p.key)
                .with_context(|| format!("piece key {:?} does not parse", p.key))?;
            ensure!(id.key() == p.key, "piece key {:?} is not canonical", p.key);
            ensure!(seen.insert(id, ()).is_none(), "duplicate piece {}", p.key);
            ensure!(
                is_sha256_hex(&p.sha256),
                "piece {}: bad sha256 {}",
                p.key,
                p.sha256
            );
            ensure!(!p.ranges.is_empty(), "piece {} has no ranges", p.key);
            for r in &p.ranges {
                let file = self
                    .files
                    .get(r.file as usize)
                    .with_context(|| format!("piece {}: no file {}", p.key, r.file))?;
                let end = r
                    .offset
                    .checked_add(r.len)
                    .with_context(|| format!("piece {}: range overflows", p.key))?;
                ensure!(
                    r.offset >= file.header_len && end <= file.size,
                    "piece {}: range {}..{} is outside the data of file {}",
                    p.key,
                    r.offset,
                    end,
                    r.file
                );
                ensure!(
                    (file.format == SourceFormat::Safetensors) == (id == PieceId::Mtp),
                    "piece {}: lies in a {:?} file",
                    p.key,
                    file.format
                );
                per_file[r.file as usize].push((r.offset, end));
            }
        }
        for (k, ranges) in per_file.iter_mut().enumerate() {
            ranges.sort_unstable();
            for w in ranges.windows(2) {
                ensure!(
                    w[0].1 <= w[1].0,
                    "ranges {}..{} and {}..{} of file {k} overlap",
                    w[0].0,
                    w[0].1,
                    w[1].0,
                    w[1].1
                );
            }
        }
        Ok(())
    }

    /// The GGUF files, which come first: the ones a node holds pieces of.
    pub fn gguf_files(&self) -> impl Iterator<Item = &SourceFile> {
        self.files
            .iter()
            .take_while(|f| f.format == SourceFormat::Gguf)
    }

    /// The pieces a node may serve: all but the ends, the MTP and the per-layer
    /// token table, which only clients load.
    pub fn node_pieces(&self) -> impl Iterator<Item = (PieceId, &PieceEntry)> {
        (self.pieces.iter())
            .filter_map(|p| Some((PieceId::parse(&p.key)?, p)))
            .filter(|(id, _)| !matches!(id, PieceId::Ends | PieceId::Mtp | PieceId::Ple(_)))
    }

    /// The pieces of the per-layer token table (none in a model without it).
    pub fn ple_pieces(&self) -> impl Iterator<Item = PieceId> + '_ {
        (self.pieces.iter())
            .filter_map(|p| PieceId::parse(&p.key))
            .filter(|id| matches!(id, PieceId::Ple(_)))
    }

    pub fn piece(&self, id: &PieceId) -> Option<&PieceEntry> {
        let index = self.index.get_or_init(|| {
            self.pieces
                .iter()
                .enumerate()
                .filter_map(|(i, p)| PieceId::parse(&p.key).map(|id| (id, i)))
                .collect()
        });
        index.get(id).map(|&i| &self.pieces[i])
    }

    /// `bytes` is the concatenation of the piece's ranges; it must hash to the pinned value.
    pub fn verify(&self, id: &PieceId, bytes: &[u8]) -> Result<()> {
        let entry = self
            .piece(id)
            .with_context(|| format!("piece {} is not in the manifest", id.key()))?;
        let want = entry.bytes();
        ensure!(
            bytes.len() as u64 == want,
            "piece {}: {} bytes, expected {want}",
            entry.key,
            bytes.len()
        );
        let mut h = Sha256::new();
        h.update(bytes);
        let got = hex_of(h);
        ensure!(
            got == entry.sha256,
            "piece {}: checksum mismatch (expected {}, got {got})",
            entry.key,
            entry.sha256
        );
        Ok(())
    }

    /// Rebuild the layout from the header bytes of each GGUF file (the first `header_len`
    /// bytes). The headers are checked against `header_sha256`, and the resulting layout
    /// must agree with the manifest piece by piece. The MTP piece is not in a GGUF: it
    /// is not part of the layout.
    pub fn layout(&self, headers: &[Vec<u8>]) -> Result<Layout> {
        let gguf = self.gguf_files().count();
        ensure!(
            headers.len() == gguf,
            "{} headers given, the manifest has {gguf} GGUF files",
            headers.len()
        );
        let mut contents = Vec::with_capacity(headers.len());
        for (k, (bytes, file)) in headers.iter().zip(self.gguf_files()).enumerate() {
            file.check_header(k, bytes)?;
            let content = gguf_file::Content::read(&mut Cursor::new(bytes))
                .with_context(|| format!("header {k} is not a GGUF header"))?;
            ensure!(
                header_len(&content) == file.header_len,
                "header {k}: tensor data does not start where the manifest says"
            );
            contents.push(content);
        }
        let layout = Layout::from_headers(&contents)?;
        let mtp = usize::from(self.piece(&PieceId::Mtp).is_some());
        ensure!(
            layout.pieces.len() + mtp == self.pieces.len(),
            "layout has {} pieces, the manifest {}",
            layout.pieces.len() + mtp,
            self.pieces.len()
        );
        for (id, slices) in &layout.pieces {
            let entry = self
                .piece(id)
                .with_context(|| format!("layout piece {} is not in the manifest", id.key()))?;
            let theirs: Vec<ByteRange> = entry.ranges.iter().map(|r| (*r).into()).collect();
            let ours: Vec<ByteRange> = slices.iter().map(|s| s.range).collect();
            ensure!(
                theirs == ours,
                "piece {}: ranges differ from the header layout",
                entry.key
            );
        }
        Ok(layout)
    }

    /// The index of the file with the MTP piece, if the model has one. The MTP
    /// may span several safetensors shards (Qwen3.5/3.6 split it across two):
    /// `mtp_files` lists them all; `mtp_file` keeps the first for the single-file
    /// case (GLM).
    pub fn mtp_files(&self) -> Vec<usize> {
        let Some(entry) = self.piece(&PieceId::Mtp) else {
            return Vec::new();
        };
        let mut files: Vec<usize> = entry.ranges.iter().map(|r| r.file as usize).collect();
        files.sort_unstable();
        files.dedup();
        files
    }

    /// The first safetensors file with the MTP piece, as `headers` gives the others.
    #[cfg(test)]
    pub fn mtp_file(&self) -> Option<usize> {
        self.mtp_files().first().copied()
    }

    /// The tensors of the MTP piece, in the order of the piece's bytes.
    /// `headers` is the header of each safetensors file in `mtp_files` order;
    /// a piece whose MTP spans several shards (Qwen3.5/3.6) takes its tensors
    /// from the matching shard's header, by `(file, offset, len)`.
    pub fn mtp_tensors(&self, headers: &[Vec<u8>]) -> Result<Vec<SafeTensorInfo>> {
        let entry = self
            .piece(&PieceId::Mtp)
            .context("the model has no MTP piece")?;
        let files = self.mtp_files();
        ensure!(
            headers.len() == files.len(),
            "{} headers given, the manifest has {} safetensors files",
            headers.len(),
            files.len()
        );
        let parsed: Vec<SafetensorsHeader> = headers
            .iter()
            .enumerate()
            .map(|(i, bytes)| {
                self.files[files[i]].check_header(files[i], bytes)?;
                Ok::<_, anyhow::Error>(SafetensorsHeader::parse(bytes)?.0)
            })
            .collect::<Result<_>>()?;
        entry
            .ranges
            .iter()
            .map(|r| {
                let pos = files
                    .iter()
                    .position(|f| *f == r.file as usize)
                    .with_context(|| format!("piece range in unknown file {}", r.file))?;
                parsed[pos]
                    .tensors
                    .iter()
                    .find(|t| t.offset == r.offset && t.len == r.len)
                    .cloned()
                    .with_context(|| {
                        format!(
                            "no tensor at file {} {}..{}",
                            r.file,
                            r.offset,
                            r.offset + r.len
                        )
                    })
            })
            .collect()
    }
}

impl SourceFile {
    /// The name of the file in the local models folder.
    pub fn local_name(&self) -> &str {
        if !self.name.is_empty() {
            return &self.name;
        }
        let tail = self.url.rsplit('/').next().unwrap_or("");
        tail.split('?').next().unwrap_or("")
    }

    /// `bytes` must be the header of file number `k`: its length and SHA-256.
    pub fn check_header(&self, k: usize, bytes: &[u8]) -> Result<()> {
        ensure!(
            bytes.len() as u64 == self.header_len,
            "header {k}: {} bytes, expected {}",
            bytes.len(),
            self.header_len
        );
        let mut h = Sha256::new();
        h.update(bytes);
        ensure!(
            hex_of(h) == self.header_sha256,
            "header {k}: checksum mismatch"
        );
        Ok(())
    }
}

/// A file to pin: where it is, where it comes from, and the SHA-256 it must have.
pub struct SourceSpec<'a> {
    pub path: &'a Path,
    pub format: SourceFormat,
    pub url: String,
    /// Local name; empty to keep the tail of `url`.
    pub name: String,
    pub sha256: String,
}

/// Hash `len` bytes at `offset`, streaming.
fn hash_range(file: &mut File, offset: u64, len: u64, hasher: &mut Sha256) -> Result<()> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; 1 << 20];
    let mut left = len;
    while left > 0 {
        let n = buf.len().min(left as usize);
        file.read_exact(&mut buf[..n])
            .with_context(|| format!("reading {n} bytes at {offset}"))?;
        hasher.update(&buf[..n]);
        left -= n as u64;
    }
    Ok(())
}

/// The first `len` bytes of `f`.
fn read_head(f: &mut impl Read, len: u64) -> Result<Vec<u8>> {
    let mut head = vec![0u8; len as usize];
    f.read_exact(&mut head)?;
    Ok(head)
}

/// Read the files completely and pin every piece. Memory stays at a few MiB. The GGUF
/// files come first. A safetensors file gives the MTP piece: its tensors of the layer
/// after the last block of the GGUF, by name.
pub fn generate(model: &str, specs: &[SourceSpec]) -> Result<Manifest> {
    let mut files = Vec::new();
    let mut contents = Vec::new();
    let mut mtp_sources: Vec<(u16, Vec<SafeTensorInfo>)> = Vec::new();
    for (k, spec) in specs.iter().enumerate() {
        let actual = sha256_hex(spec.path)?;
        ensure!(
            actual.eq_ignore_ascii_case(&spec.sha256),
            "{}: checksum mismatch (expected {}, got {actual})",
            spec.path.display(),
            spec.sha256
        );
        let size = std::fs::metadata(spec.path)?.len();
        let mut f = BufReader::new(File::open(spec.path)?);
        let (hl, head) = match spec.format {
            SourceFormat::Gguf => {
                ensure!(
                    mtp_sources.is_empty(),
                    "the GGUF files come before the safetensors ones"
                );
                let content = gguf_file::Content::read(&mut f)
                    .with_context(|| format!("{} is not a GGUF file", spec.path.display()))?;
                let hl = header_len(&content);
                f.seek(SeekFrom::Start(0))?;
                contents.push(content);
                (hl, read_head(&mut f, hl)?)
            }
            SourceFormat::Safetensors => {
                let mut prefix = [0u8; 8];
                f.read_exact(&mut prefix)?;
                let hl = 8 + iamule_model::safetensors::json_len(prefix);
                ensure!(
                    hl <= size,
                    "{}: header longer than its file",
                    spec.path.display()
                );
                f.seek(SeekFrom::Start(0))?;
                let head = read_head(&mut f, hl)?;
                let (header, _) = SafetensorsHeader::parse(&head).with_context(|| {
                    format!("{} is not a safetensors file", spec.path.display())
                })?;
                mtp_sources.push((k as u16, header.tensors));
                (hl, head)
            }
        };
        let mut h = Sha256::new();
        h.update(&head);
        files.push(SourceFile {
            url: spec.url.clone(),
            format: spec.format,
            name: spec.name.clone(),
            size,
            sha256: actual,
            header_len: hl,
            header_sha256: hex_of(h),
        });
    }
    let layout = Layout::from_headers(&contents)?;
    let mut handles = specs
        .iter()
        .map(|s| File::open(s.path))
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut to_pin: BTreeMap<PieceId, Vec<ByteRange>> = layout
        .pieces
        .iter()
        .map(|(id, slices)| (*id, slices.iter().map(|s| s.range).collect()))
        .collect();
    if !mtp_sources.is_empty() {
        // The safetensors prefix of the MTP block: `model.layers.{n}.` for GLM
        // (its `block_count` already names the layer after the trunk), or `mtp.`
        // for `qwen35moe`, whose original safetensors name the MTP block and its
        // own tensors under `mtp.layers.0.*` and `mtp.*` (no `model.layers.{n}.`).
        let arch = contents[0]
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok());
        let prefix = if arch.map(|s| s.as_str()) == Some("qwen35moe") {
            "mtp.".to_string()
        } else {
            // A GGUF whose `block_count` includes its MTP layer names the block
            // after the trunk: GLM-4.5-Air's last block is 46, but its MTP
            // tensors in the original safetensors are `model.layers.46.*`, not 47.
            let nextn = contents[0]
                .metadata
                .iter()
                .find(|(key, _)| key.ends_with(".nextn_predict_layers"))
                .map(|(_, value)| value.to_u32())
                .transpose()?
                .unwrap_or(0);
            ensure!(nextn <= layout.layers, "more MTP layers than blocks");
            format!("model.layers.{}.", layout.layers - nextn)
        };
        let mut ranges: Vec<ByteRange> = Vec::new();
        for (file, tensors) in &mtp_sources {
            ranges.extend(
                tensors
                    .iter()
                    .filter(|t| t.name.starts_with(&prefix))
                    .map(|t| ByteRange {
                        file: *file,
                        offset: t.offset,
                        len: t.len,
                    }),
            );
        }
        ensure!(
            !ranges.is_empty(),
            "the safetensors files have no {prefix}* tensors"
        );
        to_pin.insert(PieceId::Mtp, ranges);
    }
    let mut by_id: BTreeMap<PieceId, PieceEntry> = BTreeMap::new();
    for (id, ranges) in to_pin {
        let mut hasher = Sha256::new();
        for r in &ranges {
            hash_range(&mut handles[r.file as usize], r.offset, r.len, &mut hasher)?;
        }
        by_id.insert(
            id,
            PieceEntry {
                key: id.key(),
                sha256: hex_of(hasher),
                ranges: ranges.into_iter().map(RangeEntry::from).collect(),
            },
        );
    }
    let manifest = Manifest {
        model: model.to_string(),
        files,
        pieces: by_id.into_values().collect(),
        index: OnceLock::new(),
    };
    manifest.validate()?;
    Ok(manifest)
}

#[derive(Args)]
pub struct ManifestArgs {
    /// Expected SHA-256 of the file [default: the one pinned in the registry].
    #[arg(long)]
    sha256: Option<String>,

    /// A safetensors file with the MTP layer (repeatable, one per shard, in the
    /// order the manifest lists them). Their URL, size and SHA-256 are those
    /// pinned in the registry.
    #[arg(long, value_name = "FILE")]
    mtp_from: Vec<PathBuf>,

    /// Every GGUF of the model, in order (one for most models, two for GLM-4.5-Air).
    #[arg(required = true)]
    files: Vec<PathBuf>,
}

/// The files `iamule manifest` pins: the model's GGUFs in order, then its MTP
/// safetensors shards when `--mtp-from` gives them. The override of `--sha256`
/// is for the first GGUF, the one `--model-id` names.
fn sources(args: &ManifestArgs, model: ModelId) -> Result<(String, Vec<SourceSpec<'_>>)> {
    let known = model.files();
    ensure!(
        args.files.len() == known.len(),
        "{} has {} GGUFs, {} given",
        model,
        known.len(),
        args.files.len()
    );
    let mut specs: Vec<SourceSpec> = args
        .files
        .iter()
        .zip(known)
        .enumerate()
        .map(|(k, (path, file))| SourceSpec {
            path,
            format: SourceFormat::Gguf,
            url: file.url.to_string(),
            name: file.name.to_string(),
            sha256: if k == 0 {
                args.sha256
                    .clone()
                    .unwrap_or_else(|| file.sha256.to_string())
            } else {
                file.sha256.to_string()
            },
        })
        .collect();
    let mtp = model.mtp_files();
    ensure!(
        args.mtp_from.len() <= mtp.len(),
        "{} has {} MTP shard(s), {} given with --mtp-from",
        model,
        mtp.len(),
        args.mtp_from.len()
    );
    for (path, file) in args.mtp_from.iter().zip(mtp) {
        ensure!(
            std::fs::metadata(path)?.len() == file.size,
            "{} is not {} bytes",
            path.display(),
            file.size
        );
        specs.push(SourceSpec {
            path,
            format: SourceFormat::Safetensors,
            url: file.url.to_string(),
            name: file.name.to_string(),
            sha256: file.sha256.to_string(),
        });
    }
    Ok((model.file().name.to_string(), specs))
}

/// `iamule manifest`: write the manifest of the given files to stdout.
/// The files are those of `model` (the global `--model-id`).
pub fn run(args: ManifestArgs, model: ModelId) -> Result<()> {
    let (name, specs) = sources(&args, model)?;
    let manifest = generate(&name, &specs)?;
    for (file, known) in manifest.gguf_files().zip(model.files()) {
        ensure!(
            file.size == known.size,
            "{} is {} bytes, the registry says {}",
            known.name,
            file.size,
            known.size
        );
    }
    println!("{}", serde_json::to_string(&manifest)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testserver::synthetic_gguf;
    use std::path::Path;

    fn sha_of(bytes: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(bytes);
        crate::models::hex_of(h)
    }

    fn generated(bytes: &[u8], dir: &Path) -> Manifest {
        let path = dir.join("m.gguf");
        std::fs::write(&path, bytes).unwrap();
        generate(
            "synthetic",
            &[SourceSpec {
                path: &path,
                format: SourceFormat::Gguf,
                url: "https://example.invalid/m.gguf".into(),
                name: String::new(),
                sha256: sha_of(bytes),
            }],
        )
        .unwrap()
    }

    fn piece_bytes(m: &Manifest, id: &PieceId, file: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for r in &m.piece(id).unwrap().ranges {
            out.extend_from_slice(&file[r.offset as usize..(r.offset + r.len) as usize]);
        }
        out
    }

    #[test]
    fn verify_accepts_the_right_bytes_and_rejects_one_flipped_bit() {
        let dir = tempfile::tempdir().unwrap();
        let file = synthetic_gguf();
        let m = generated(&file, dir.path());
        m.validate().unwrap();
        assert_eq!(m.pieces.len(), 1 + 2 + 8);
        assert_eq!(m.files[0].size, file.len() as u64);
        for p in &m.pieces {
            let id = PieceId::parse(&p.key).unwrap();
            let mut bytes = piece_bytes(&m, &id, &file);
            m.verify(&id, &bytes).unwrap();
            let last = bytes.len() - 1;
            bytes[last] ^= 1;
            assert!(m.verify(&id, &bytes).is_err(), "{}", p.key);
            bytes[last] ^= 1;
            bytes.pop();
            assert!(m.verify(&id, &bytes).is_err(), "short {}", p.key);
        }
        let unknown = PieceId::Trunk(99);
        assert!(m.verify(&unknown, &[]).is_err());
    }

    #[test]
    fn generation_refuses_a_file_with_the_wrong_checksum() {
        let dir = tempfile::tempdir().unwrap();
        let file = synthetic_gguf();
        let path = dir.path().join("m.gguf");
        std::fs::write(&path, &file).unwrap();
        let err = generate(
            "synthetic",
            &[SourceSpec {
                path: &path,
                format: SourceFormat::Gguf,
                url: String::new(),
                name: String::new(),
                sha256: "00".repeat(32),
            }],
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("checksum"), "{err:#}");
    }

    #[test]
    fn lookup_goes_through_the_piece_id_not_the_raw_string() {
        let dir = tempfile::tempdir().unwrap();
        let m = generated(&synthetic_gguf(), dir.path());
        // `t001` parses to Trunk(1) but is not canonical: it must not be a key.
        let id = PieceId::parse("t001").unwrap();
        assert_eq!(id, PieceId::Trunk(1));
        assert_eq!(m.piece(&id).unwrap().key, "t1");
    }

    #[test]
    fn layout_is_rebuilt_from_verified_headers() {
        let dir = tempfile::tempdir().unwrap();
        let file = synthetic_gguf();
        let m = generated(&file, dir.path());
        let hl = m.files[0].header_len as usize;
        let layout = m.layout(&[file[..hl].to_vec()]).unwrap();
        assert_eq!(layout.layers, 2);
        assert_eq!(layout.experts, 4);
        assert_eq!(layout.pieces.len(), m.pieces.len());
        let mut tampered = file[..hl].to_vec();
        tampered[hl - 1] ^= 1;
        assert!(m.layout(&[tampered]).is_err());
        assert!(m.layout(&[]).is_err());
    }

    #[test]
    fn json_round_trips_and_validation_catches_bad_manifests() {
        let dir = tempfile::tempdir().unwrap();
        let m = generated(&synthetic_gguf(), dir.path());
        let json = serde_json::to_string(&m).unwrap();
        let back = Manifest::from_json(&json).unwrap();
        assert_eq!(back.pieces.len(), m.pieces.len());

        let parse = |f: &dyn Fn(&mut Manifest)| {
            let mut bad: Manifest = serde_json::from_str(&json).unwrap();
            f(&mut bad);
            bad.validate()
        };
        assert!(
            parse(&|m| m.pieces[0].key = "t007".into()).is_err(),
            "non-canonical key"
        );
        assert!(
            parse(&|m| m.pieces[1].key = m.pieces[0].key.clone()).is_err(),
            "duplicate key"
        );
        assert!(
            parse(&|m| {
                let r = m.pieces[0].ranges[0];
                m.pieces[1].ranges.push(r);
            })
            .is_err(),
            "overlap"
        );
        assert!(
            parse(&|m| m.pieces[0].ranges[0].len = m.files[0].size).is_err(),
            "outside the file"
        );
    }

    /// A piece whose hash is a placeholder would be refused by every node.
    #[test]
    fn builtin_manifests_have_real_piece_hashes() {
        use clap::ValueEnum;
        let zero = "0".repeat(64);
        for id in ModelId::value_variants() {
            let m = Manifest::builtin(*id);
            assert!(
                m.pieces.iter().all(|piece| piece.sha256 != zero),
                "{id}: a piece hash is all zeros"
            );
        }
    }

    #[test]
    fn local_name_falls_back_to_the_url_tail() {
        let mut f = SourceFile {
            url: "https://h/x/resolve/main/a.gguf?download=true".into(),
            format: SourceFormat::Gguf,
            name: String::new(),
            size: 0,
            sha256: String::new(),
            header_len: 0,
            header_sha256: String::new(),
        };
        assert_eq!(f.local_name(), "a.gguf");
        f.name = "mine.gguf".into();
        assert_eq!(f.local_name(), "mine.gguf");
    }

    #[test]
    fn safetensors_with_the_same_remote_name_get_distinct_local_names() {
        let mut seen = std::collections::HashSet::new();
        for &id in <ModelId as clap::ValueEnum>::value_variants() {
            for f in &Manifest::builtin(id).files {
                let name = f.local_name();
                assert!(seen.insert(name.to_string()), "{id}: duplicate {name}");
                if f.format == SourceFormat::Safetensors {
                    let tail = f.url.rsplit('/').next().unwrap();
                    assert!(
                        !f.name.is_empty() && f.name != tail,
                        "{id}: {tail} needs its own local name"
                    );
                }
            }
        }
    }

    #[test]
    fn qwen35_397b_manifest_points_at_its_own_repo() {
        let m = Manifest::builtin(ModelId::Qwen35_397bA17b);
        assert_eq!(m.model, "Qwen3.5-397B-A17B-Q4_K_M-00001-of-00006.gguf");
        assert!(m.files.iter().all(|f| !f.url.contains("122B")));
        assert_eq!(m.gguf_files().count(), 6);
        assert_eq!(m.mtp_files().len(), 4);
    }

    #[test]
    fn builtin_manifests_parse_and_cover_every_piece() {
        // Layers, experts and leading dense layers (which have no expert pieces).
        for (id, layers, experts, dense) in [
            (ModelId::Qwen3_30bA3b, 48u32, 128u32, 0u32),
            (ModelId::Qwen3_4b, 36, 0, 0),
            (ModelId::Qwen3_14b, 40, 0, 0),
            (ModelId::Qwen3_30bA3b2507, 48, 128, 0),
            (ModelId::Qwen3_4b2507, 36, 0, 0),
            (ModelId::Glm47Flash, 47, 64, 1),
            (ModelId::Glm45Air, 47, 128, 1),
            (ModelId::Qwen35_35bA3b, 40, 256, 0),
            (ModelId::Qwen36_35bA3b, 40, 256, 0),
            // The small Qwen3.5 GGUFs hold no MTP block: their layouts are
            // exactly the 24 or 32 trunk layers.
            (ModelId::Qwen35_0_8b, 24, 0, 0),
            (ModelId::Qwen35_2b, 24, 0, 0),
            (ModelId::Qwen35_4b, 32, 0, 0),
            (ModelId::Qwen35_9b, 32, 0, 0),
            // SenseNova-Loop-9B: 32 trunk pieces (blocks 0..27 and 52..55); its NextN block
            // 56 goes to the ends piece, so the layout counts the trunk only.
            (ModelId::SenseNovaLoop9b, 32, 0, 0),
            // The Qwen3.8 GGUF holds its MTP layer as block 64, so its file
            // layout has 65 blocks: 64 trunk layers plus the MTP one.
            (ModelId::Qwen38_27b, 65, 0, 0),
            (ModelId::MiniCpm5_15bA2_5b, 28, 160, 1),
            (ModelId::Qwen35_122bA10b, 48, 256, 0),
            (ModelId::Qwen35_397bA17b, 60, 512, 0),
            (ModelId::Flint1_1, 49, 256, 2),
            (ModelId::Inkling2Mini, 24, 128, 0),
            (ModelId::Nanbeige43_33b, 52, 0, 0),
            (ModelId::Qwen4_35bA3b, 40, 256, 0),
            (ModelId::Gemma4_26bA4b, 30, 128, 0),
            (ModelId::NemotronBoltE4b, 42, 0, 0),
            (ModelId::NemotronBoltE2b, 35, 0, 0),
            (ModelId::GptOss20b, 24, 32, 0),
            // The Hy3 GGUF holds its MTP block as block 80: 80 trunk layers plus that one.
            (ModelId::Hy3, 81, 192, 1),
            // 29 blocks without experts (23 Mamba2 and 6 attention ones), not a
            // prefix of the model: the `moe_layer` closure below names the MoE ones.
            (ModelId::NemotronLightning30bA3b, 52, 128, 29),
            // Cascade 3 has Lightning's layout.
            (ModelId::NemotronCascade3_30bA3b, 52, 128, 29),
            (ModelId::MuseGlimmer15_30b, 52, 0, 0),
            // Three dense blocks, then 42 with 256 experts.
            (ModelId::MaxwellV1Flash, 45, 256, 3),
            // One dense block, then 24 with 128 experts.
            (ModelId::Raon1Mini, 25, 128, 1),
        ] {
            let m = Manifest::builtin(id);
            m.validate().unwrap();
            let mtp = id.mtp_files().len();
            let gguf = id.files().len();
            assert_eq!(m.files.len(), gguf + mtp);
            assert_eq!(m.gguf_files().count(), gguf);
            assert_eq!(m.piece(&PieceId::Mtp).is_some(), mtp >= 1);
            for (file, known) in m.gguf_files().zip(id.files()) {
                assert_eq!(file.size, known.size);
                assert_eq!(file.sha256, known.sha256);
                assert_eq!(file.url, known.url);
                // A single GGUF is opened by the path the caller names, so only the
                // parts of a split model need their registry name here.
                if gguf > 1 {
                    assert_eq!(file.local_name(), known.name);
                }
            }
            for (&k, known) in m.mtp_files().iter().zip(id.mtp_files()) {
                assert_eq!(m.files[k].local_name(), known.name);
                assert_eq!(m.files[k].url, known.url);
            }
            // The PLE table, if the model has one, adds its own pieces.
            let ple = m.ple_pieces().count() as u32;
            assert_eq!(
                m.pieces.len() as u32,
                1 + layers + (layers - dense) * experts + (mtp >= 1) as u32 + ple
            );
            assert!(m.piece(&PieceId::Ends).is_some());
            // Nemotron Lightning's MoE blocks are interleaved with the Mamba2 and
            // attention ones, so `l >= dense` does not name them there.
            const NEMOTRON_LIGHTNING_MOE_BLOCKS: [u32; 23] = [
                1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49,
                51,
            ];
            let moe_layer = |l: u32| {
                if matches!(
                    id,
                    ModelId::NemotronLightning30bA3b | ModelId::NemotronCascade3_30bA3b
                ) {
                    NEMOTRON_LIGHTNING_MOE_BLOCKS.contains(&l)
                } else {
                    l >= dense
                }
            };
            for l in 0..layers {
                assert!(m.piece(&PieceId::Trunk(l)).is_some());
                for e in 0..experts {
                    assert_eq!(
                        m.piece(&PieceId::Expert {
                            layer: l,
                            expert: e
                        })
                        .is_some(),
                        moe_layer(l)
                    );
                }
            }
            // The headers plus every piece tile the whole of each GGUF, except the
            // zero padding that aligns each tensor to 32 bytes (a 4-byte tensor such
            // as gemma4's `layer_output_scale` leaves 28 bytes before the next one).
            for k in 0..gguf {
                let mut ranges: Vec<_> = m
                    .pieces
                    .iter()
                    .flat_map(|p| &p.ranges)
                    .filter(|r| r.file as usize == k)
                    .collect();
                ranges.sort_by_key(|r| r.offset);
                let mut end = m.files[k].header_len;
                for r in ranges {
                    assert!(
                        r.offset == end || r.offset == end.next_multiple_of(32),
                        "file {k}: gap or overlap at {end}..{}",
                        r.offset
                    );
                    end = r.offset + r.len;
                }
                assert!(
                    m.files[k].size == end || m.files[k].size == end.next_multiple_of(32),
                    "file {k}: pieces end at {end} of {}",
                    m.files[k].size
                );
            }
        }
    }

    /// Blocks 0..4 and embeddings of Qwen3.5-122B live in parts 1 and 2: their pieces do not
    /// reference the third part (file index 2).
    #[test]
    fn qwen35_122b_first_blocks_need_no_third_part() {
        let m = Manifest::builtin(ModelId::Qwen35_122bA10b);
        for p in &m.pieces {
            let id = PieceId::parse(&p.key).expect("valid piece key");
            let relevant = match id {
                PieceId::Ends => true,
                PieceId::Trunk(l) if l < 4 => true,
                PieceId::Expert { layer, .. } if layer < 4 => true,
                _ => false,
            };
            if relevant {
                assert!(
                    p.ranges.iter().all(|r| r.file != 2),
                    "piece {} references third part",
                    p.key
                );
            }
        }
    }

    /// The synthetic model's MTP layer would be `model.layers.2`; `other` is not part of it.
    fn synthetic_safetensors() -> Vec<u8> {
        let json = concat!(
            r#"{"model.layers.2.b":{"dtype":"BF16","shape":[3],"data_offsets":[8,14]},"#,
            r#""model.layers.2.a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"#,
            r#""other":{"dtype":"BF16","shape":[2],"data_offsets":[14,18]}}"#
        );
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(json.as_bytes());
        file.extend((1..=18u8).collect::<Vec<_>>());
        file
    }

    fn with_mtp(dir: &Path) -> (Manifest, Vec<u8>, Vec<u8>) {
        let (gguf, st) = (synthetic_gguf(), synthetic_safetensors());
        let (p1, p2) = (dir.join("m.gguf"), dir.join("m.safetensors"));
        std::fs::write(&p1, &gguf).unwrap();
        std::fs::write(&p2, &st).unwrap();
        let spec = |path, format, bytes: &[u8]| SourceSpec {
            path,
            format,
            url: String::new(),
            name: String::new(),
            sha256: sha_of(bytes),
        };
        let m = generate(
            "synthetic",
            &[
                spec(&p1, SourceFormat::Gguf, &gguf),
                spec(&p2, SourceFormat::Safetensors, &st),
            ],
        )
        .unwrap();
        (m, gguf, st)
    }

    #[test]
    fn a_manifest_with_a_safetensors_file_validates() {
        let dir = tempfile::tempdir().unwrap();
        let (m, gguf, st) = with_mtp(dir.path());
        m.validate().unwrap();
        assert_eq!(m.pieces.len(), 1 + 2 + 8 + 1);
        assert_eq!(m.files[1].format, SourceFormat::Safetensors);
        assert_eq!(m.gguf_files().count(), 1);
        // Both tensors of layer 2, by name, after the header; `other` is left out.
        let hl = m.files[1].header_len;
        let mtp = m.piece(&PieceId::Mtp).unwrap();
        assert_eq!(
            mtp.ranges,
            [
                RangeEntry {
                    file: 1,
                    offset: hl,
                    len: 8
                },
                RangeEntry {
                    file: 1,
                    offset: hl + 8,
                    len: 6
                }
            ]
        );
        let bytes = st[hl as usize..hl as usize + 14].to_vec();
        m.verify(&PieceId::Mtp, &bytes).unwrap();
        // The GGUF pieces are those of the GGUF alone.
        let alone = generated(&gguf, dir.path());
        for p in &alone.pieces {
            assert_eq!(
                m.piece(&PieceId::parse(&p.key).unwrap()).unwrap().sha256,
                p.sha256
            );
        }
        // The layout is rebuilt from the GGUF header only; the MTP tensors from the other.
        let layout = m
            .layout(&[gguf[..m.files[0].header_len as usize].to_vec()])
            .unwrap();
        assert_eq!(layout.pieces.len(), 11);
        let head = st[..hl as usize].to_vec();
        let names: Vec<_> = m
            .mtp_tensors(std::slice::from_ref(&head))
            .unwrap()
            .into_iter()
            .map(|t| t.name)
            .collect();
        assert_eq!(names, ["model.layers.2.a", "model.layers.2.b"]);
        assert_eq!(m.mtp_file(), Some(1));
        let mut bad = head.clone();
        bad[10] ^= 1;
        assert!(m.mtp_tensors(std::slice::from_ref(&bad)).is_err());
        // It survives JSON, and validation catches pieces in the wrong kind of file.
        let json = serde_json::to_string(&m).unwrap();
        assert!(json.contains(r#""format":"safetensors""#));
        Manifest::from_json(&json).unwrap();
        let broken = |f: &dyn Fn(&mut Manifest)| {
            let mut bad: Manifest = serde_json::from_str(&json).unwrap();
            f(&mut bad);
            bad.validate()
        };
        assert!(broken(&|m| m.files.swap(0, 1)).is_err(), "order");
        assert!(
            broken(&|m| m.files[1].format = SourceFormat::Gguf).is_err(),
            "mtp in a GGUF"
        );
        assert!(
            broken(&|m| {
                let i = m.pieces.iter().position(|p| p.key == "ends").unwrap();
                m.pieces[i].ranges[0].file = 1;
            })
            .is_err(),
            "a GGUF piece in a safetensors file"
        );
        // A range cannot reach into the header of the safetensors file.
        assert!(broken(&|m| m.pieces.last_mut().unwrap().ranges[0].offset = 0).is_err());
    }

    #[test]
    fn the_cli_pins_every_gguf_of_a_split_model_in_order() {
        let args = ManifestArgs {
            sha256: None,
            mtp_from: Vec::new(),
            files: vec![PathBuf::from("one.gguf"), PathBuf::from("two.gguf")],
        };
        let (name, specs) = sources(&args, ModelId::Glm45Air).unwrap();
        assert_eq!(name, ModelId::Glm45Air.file().name);
        assert_eq!(specs.len(), 2);
        for (spec, known) in specs.iter().zip(ModelId::Glm45Air.files()) {
            assert_eq!(
                spec.path.as_os_str(),
                if known.name.contains("00001") {
                    "one.gguf"
                } else {
                    "two.gguf"
                }
            );
            assert_eq!(spec.url, known.url);
            assert_eq!(spec.sha256, known.sha256);
            assert_eq!(spec.format, SourceFormat::Gguf);
        }
        let mut short = ManifestArgs {
            files: vec![PathBuf::from("one.gguf")],
            ..args
        };
        assert!(sources(&short, ModelId::Glm45Air).is_err());
        short.files.push(PathBuf::from("two.gguf"));
        short.sha256 = Some("ab".repeat(32));
        let (_, specs) = sources(&short, ModelId::Glm45Air).unwrap();
        assert_eq!(specs[0].sha256, "ab".repeat(32));
        assert_eq!(specs[1].sha256, ModelId::Glm45Air.files()[1].sha256);
    }

    #[test]
    fn old_manifests_read_as_gguf() {
        let dir = tempfile::tempdir().unwrap();
        let m = generated(&synthetic_gguf(), dir.path());
        let json = serde_json::to_string(&m).unwrap();
        // GGUF-only manifests are written as they always were.
        assert!(!json.contains("format"));
        let back = Manifest::from_json(&json).unwrap();
        assert_eq!(back.files[0].format, SourceFormat::Gguf);
        for id in [ModelId::Qwen3_4b, ModelId::Qwen3_30bA3b] {
            let m = Manifest::builtin(id);
            assert!(m.files.iter().all(|f| f.format == SourceFormat::Gguf));
            assert!(m.piece(&PieceId::Mtp).is_none());
        }
    }

    #[test]
    fn a_store_imports_every_piece_but_the_mtp_and_reads_no_safetensors_header() {
        let dir = tempfile::tempdir().unwrap();
        let (m, gguf, _) = with_mtp(dir.path());
        let m: &'static Manifest = Box::leak(Box::new(m));
        let store = crate::store::PieceStore::open(dir.path().join("pieces"), m).unwrap();
        let path = dir.path().join("m.gguf");
        assert_eq!(store.import_file(&path).unwrap(), 11);
        assert!(!store.has(&PieceId::Mtp));
        assert_eq!(
            store.headers().unwrap(),
            [gguf[..m.files[0].header_len as usize].to_vec()]
        );
    }

    fn model_path(name: &str) -> std::path::PathBuf {
        crate::models::test_models_dir().join(name)
    }

    /// Checks the built-in manifest of `id` against the headers of its real GGUF files.
    fn assert_manifest_matches_real_headers(id: ModelId) {
        use std::io::Read;
        let m = Manifest::builtin(id);
        let heads: Vec<Vec<u8>> = m
            .gguf_files()
            .zip(id.files())
            .map(|(file, known)| {
                let mut head = vec![0u8; file.header_len as usize];
                std::fs::File::open(model_path(known.name))
                    .unwrap()
                    .read_exact(&mut head)
                    .unwrap();
                head
            })
            .collect();
        // `layout` checks every header's SHA-256 and that the ranges of
        // every piece equal the manifest's, in every GGUF of the model.
        let layout = m.layout(&heads).unwrap();
        assert_eq!(
            layout.pieces.len() + usize::from(m.piece(&PieceId::Mtp).is_some()),
            m.pieces.len()
        );
    }

    #[test]
    #[ignore = "needs the model files"]
    fn builtin_manifests_match_the_layout_of_the_real_headers() {
        for id in [
            ModelId::Qwen3_4b,
            ModelId::Qwen3_14b,
            ModelId::Qwen3_30bA3b,
            ModelId::Qwen3_4b2507,
            ModelId::Qwen3_30bA3b2507,
            ModelId::Glm47Flash,
            ModelId::Glm45Air,
            ModelId::Qwen35_35bA3b,
            ModelId::Qwen36_35bA3b,
            ModelId::Qwen35_0_8b,
            ModelId::Qwen35_2b,
            ModelId::Qwen35_4b,
            ModelId::Qwen35_9b,
            ModelId::Qwen38_27b,
            ModelId::MiniCpm5_15bA2_5b,
            ModelId::Qwen35_122bA10b,
            ModelId::Qwen4_35bA3b,
            ModelId::Gemma4_26bA4b,
            ModelId::NemotronBoltE4b,
            ModelId::NemotronBoltE2b,
            ModelId::Hy3,
            ModelId::NemotronLightning30bA3b,
            ModelId::NemotronCascade3_30bA3b,
            ModelId::MuseGlimmer15_30b,
            ModelId::Raon1Mini,
            ModelId::Inkling2Mini,
            ModelId::SenseNovaLoop9b,
        ] {
            assert_manifest_matches_real_headers(id);
        }
    }

    #[test]
    #[ignore = "needs the six 397B GGUF parts"]
    fn qwen35_397b_manifest_matches_the_layout_of_the_real_headers() {
        assert_manifest_matches_real_headers(ModelId::Qwen35_397bA17b);
    }

    #[test]
    #[ignore = "needs the model files"]
    fn raon1_mini_manifest_matches_the_layout_of_the_real_header() {
        assert_manifest_matches_real_headers(ModelId::Raon1Mini);
    }

    /// Qwen4's per-layer token table is 153 pieces of its own, served by
    /// no node, and leaves the ends small enough to keep on a client.
    #[test]
    fn qwen4_manifest_keeps_the_ple_table_out_of_the_ends() {
        let m = Manifest::builtin(ModelId::Qwen4_35bA3b);
        let ple: Vec<_> = (0..)
            .map(PieceId::Ple)
            .map_while(|id| m.piece(&id))
            .collect();
        assert_eq!(ple.len(), 153);
        assert_eq!(ple.iter().map(|p| p.bytes()).sum::<u64>(), 11_520_258_048);
        assert!(m.piece(&PieceId::Ends).unwrap().bytes() < 1_200_000_000);
        assert_eq!(m.node_pieces().count(), 40 + 40 * 256);
    }

    #[test]
    fn model_ids_have_cli_names() {
        use clap::ValueEnum;
        assert_eq!(
            ModelId::from_str("qwen3-30b-a3b", false).unwrap(),
            ModelId::Qwen3_30bA3b
        );
        assert_eq!(
            ModelId::from_str("qwen3-4b", false).unwrap(),
            ModelId::Qwen3_4b
        );
        assert_eq!(
            ModelId::from_str("qwen3-14b", false).unwrap(),
            ModelId::Qwen3_14b
        );
        assert_eq!(
            ModelId::from_str("qwen3-4b-2507", false).unwrap(),
            ModelId::Qwen3_4b2507
        );
        assert_eq!(
            ModelId::from_str("qwen3-30b-a3b-2507", false).unwrap(),
            ModelId::Qwen3_30bA3b2507
        );
        assert_eq!(
            ModelId::from_str("glm-4.7-flash", false).unwrap(),
            ModelId::Glm47Flash
        );
        assert_eq!(ModelId::default(), ModelId::Glm47Flash);
        assert_eq!(ModelId::Qwen3_4b.file().name, crate::models::TARGET.name);
        // The Instruct 2507 models answer without a think block; the others with one.
        assert!(ModelId::Qwen3_4b.thinks() && ModelId::Qwen3_30bA3b.thinks());
        assert!(!ModelId::Qwen3_4b2507.thinks() && !ModelId::Qwen3_30bA3b2507.thinks());
        assert!(ModelId::Qwen3_30bA3b2507.is_moe() && !ModelId::Qwen3_4b2507.is_moe());
        // The 14B is dense, thinks, and shares Qwen's tokenizer and draft.
        assert!(ModelId::Qwen3_14b.thinks() && !ModelId::Qwen3_14b.is_moe());
        assert_eq!(
            ModelId::Qwen3_14b.file().name,
            crate::models::QWEN3_14B.name
        );
        assert_eq!(
            ModelId::Qwen3_14b.tokenizer().name,
            crate::models::TOKENIZER.name
        );
        assert_eq!(
            ModelId::Qwen3_14b.draft().map(|d| d.name),
            Some(crate::models::DRAFT.name)
        );
        assert!(ModelId::Glm47Flash.is_moe() && ModelId::Glm47Flash.thinks());
        // GLM's tokenizer does not overwrite Qwen's on disk.
        assert_ne!(
            ModelId::Glm47Flash.tokenizer().name,
            ModelId::Qwen3_4b.tokenizer().name
        );
        assert_eq!(
            ModelId::from_str("qwen3.8-27b", false).unwrap(),
            ModelId::Qwen38_27b
        );
        assert_eq!(
            ModelId::from_str("qwen3.5-0.8b", false).unwrap(),
            ModelId::Qwen35_0_8b
        );
        assert_eq!(
            ModelId::from_str("qwen3.5-2b", false).unwrap(),
            ModelId::Qwen35_2b
        );
        assert_eq!(
            ModelId::from_str("qwen3.5-4b", false).unwrap(),
            ModelId::Qwen35_4b
        );
        assert_eq!(
            ModelId::from_str("qwen3.5-9b", false).unwrap(),
            ModelId::Qwen35_9b
        );
        for (name, id) in [
            ("gemma-4-26b-a4b", ModelId::Gemma4_26bA4b),
            ("nemotron-bolt-e4b", ModelId::NemotronBoltE4b),
            ("nemotron-bolt-e2b", ModelId::NemotronBoltE2b),
        ] {
            assert_eq!(ModelId::from_str(name, false).unwrap(), id);
        }
        assert_eq!(ModelId::from_str("hy3", false).unwrap(), ModelId::Hy3);
        assert_eq!(
            ModelId::from_str("nemotron-cascade-3-30b-a3b", false).unwrap(),
            ModelId::NemotronCascade3_30bA3b
        );
        assert_eq!(
            ModelId::from_str("muse-glimmer-1.5-30b", false).unwrap(),
            ModelId::MuseGlimmer15_30b
        );
    }

    /// The four-block cut and the ends of Hy3 come from the first part alone.
    #[test]
    fn hy3_first_blocks_live_in_the_first_part() {
        let m = Manifest::builtin(ModelId::Hy3);
        assert_eq!(m.pieces.len(), 15_442);
        for p in &m.pieces {
            let first = match PieceId::parse(&p.key).expect("valid piece key") {
                PieceId::Ends => true,
                PieceId::Trunk(l) => l < 4,
                PieceId::Expert { layer, .. } => layer < 4,
                PieceId::Mtp | PieceId::Ple(_) => false,
            };
            if first {
                assert!(p.ranges.iter().all(|r| r.file == 0), "piece {}", p.key);
            }
        }
    }

    /// Pins GLM-5.3-Flash's six shards (verifying each one's size and SHA-256)
    /// and writes its manifest. Run once, after the 200 GB download.
    #[test]
    #[ignore = "reads the six GLM-5.3-Flash shards from IAMULE_GLM53_DIR (~200 GB)"]
    fn make_glm53_manifest() {
        let dir = std::path::PathBuf::from(std::env::var("IAMULE_GLM53_DIR").unwrap());
        let files = [
            crate::models::GLM53_FLASH_1,
            crate::models::GLM53_FLASH_2,
            crate::models::GLM53_FLASH_3,
            crate::models::GLM53_FLASH_4,
            crate::models::GLM53_FLASH_5,
            crate::models::GLM53_FLASH_6,
        ];
        let paths: Vec<_> = files.iter().map(|f| dir.join(f.name)).collect();
        let specs: Vec<_> = files
            .iter()
            .zip(&paths)
            .map(|(f, path)| SourceSpec {
                path,
                format: SourceFormat::Gguf,
                url: f.url.to_string(),
                name: f.name.to_string(),
                sha256: f.sha256.to_string(),
            })
            .collect();
        let manifest = generate(files[0].name, &specs).unwrap();
        for (file, known) in manifest.gguf_files().zip(&files) {
            assert_eq!(file.size, known.size);
        }
        let out =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("manifests/glm-5.3-flash-ud-q4_k_xl.json");
        std::fs::write(out, serde_json::to_string(&manifest).unwrap()).unwrap();
    }

    #[test]
    fn node_pieces_leave_out_the_ple_table() {
        let dir = tempfile::tempdir().unwrap();
        let m = generated(&iamule_model::testing::tiny_qwen4exp_ple_gguf(), dir.path());
        assert!(m.piece(&PieceId::Ple(0)).is_some(), "the table is a piece");
        assert!(
            m.node_pieces()
                .all(|(id, _)| !matches!(id, PieceId::Ple(_)))
        );
        assert!(
            m.node_pieces()
                .any(|(id, _)| matches!(id, PieceId::Trunk(_)))
        );
    }

    #[test]
    fn glm53_flash_parses_from_its_cli_name() {
        use clap::ValueEnum;
        assert_eq!(
            ModelId::from_str("glm-5.3-flash", true),
            Ok(ModelId::Glm53Flash)
        );
    }

    #[test]
    fn glm53_flash_builtin_manifest_pins_the_six_shards() {
        let m = Manifest::builtin(ModelId::Glm53Flash);
        let files: Vec<_> = m.gguf_files().collect();
        assert_eq!(files.len(), 6);
        for (file, known) in files.iter().zip(ModelId::Glm53Flash.files()) {
            assert_eq!(
                (file.size, file.sha256.as_str()),
                (known.size, known.sha256)
            );
        }
    }
}
