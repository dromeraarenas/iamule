//! Layers run by reading them from disk on every call, for a network that
//! cannot hold the whole model in memory.
//!
//! A disk layer is never loaded whole: each call reads the layer's trunk (its
//! attention, norms, router and shared expert), runs the block, and reads
//! only the experts the router picks, one at a time, each dropped before the
//! next is read. The block is the one a stage runs (`Layer::forward`, mixing
//! the experts in `MoeFfn::forward`), so a layer gives the same bits from
//! disk as from memory.

use std::ops::Range;
use std::sync::{Mutex, OnceLock};

use anyhow::{Result, anyhow, bail, ensure};
use candle_core::{Device, Tensor};

use crate::gemma::LayerInputs;
use crate::kv::KvCache;
use crate::moe::{Expert, ExpertBank, ExpertCompute};
use crate::source::TensorSource;
use crate::stage::{Layer, ModelConfig, Ropes};

/// A run of whole layers of a model, read from a `TensorSource` on each call.
/// It holds no weights, only what it needs to build the blocks.
pub struct DiskLayers {
    config: ModelConfig,
    device: Device,
    /// Made on the first call: a `gemma4` model reads its RoPE factors from the source.
    ropes: OnceLock<Ropes>,
    layers: Range<usize>,
}

impl DiskLayers {
    /// Layers `layers` of the model `config` describes, on `device` (the CPU only).
    pub fn new(config: ModelConfig, layers: Range<usize>, device: &Device) -> Result<Self> {
        // Sources hand out CPU tensors, and these are read on every call.
        ensure!(device.is_cpu(), "disk layers run on the CPU only");
        ensure!(
            layers.start <= layers.end && layers.end <= config.num_layers,
            "layers {layers:?} out of range: the model has {}",
            config.num_layers
        );
        // The per-layer embeddings and the keys other layers read are carried by
        // the activations and the cache of a whole stage: not by a layer read alone.
        if let Some(g) = &config.gemma
            && (g.ple_dim > 0 || g.shared_kv_layers > 0)
        {
            bail!("disk mode does not run gemma4 layers with shared keys or per-layer embeddings");
        }
        Ok(Self {
            config,
            device: device.clone(),
            ropes: OnceLock::new(),
            layers,
        })
    }

    pub fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    /// An empty cache for a new conversation through these layers.
    pub fn new_cache(&self) -> KvCache {
        KvCache::new(self.layers.len())
    }

    /// Bytes of cache one position takes in `layers`: only the blocks with
    /// full attention grow with the conversation.
    pub fn cache_bytes_per_position(&self, layers: Range<usize>) -> u64 {
        layers.map(|l| self.config.layer_cache_bytes(l)).sum()
    }

    /// Bytes of cache `positions` take in `layers`: a sliding-window block keeps a
    /// ring of `window + MAX_MARKS` positions allocated up front; a full-attention
    /// block grows with the conversation; a linear block keeps no KV. SWA-aware,
    /// unlike `cache_bytes_per_position`, which counts every cached block per
    /// position and overstates SWA past its window.
    pub fn cache_bytes(&self, layers: Range<usize>, positions: usize) -> u64 {
        self.config.cache_bytes(layers, positions)
    }

    /// Runs `layers` (within `self.layers()`) reading each from `source`: its trunk
    /// piece, then only the experts the router picks, one at a time, each dropped
    /// before the next is read. `cache` is this tramo's cache of the conversation.
    pub fn forward(
        &self,
        source: &mut (dyn TensorSource + Send),
        hidden: &Tensor,
        offset: usize,
        cache: &mut KvCache,
        layers: Range<usize>,
    ) -> Result<Tensor> {
        let held = &self.layers;
        ensure!(
            cache.layers.len() == held.len(),
            "a cache for {} layers cannot serve disk layers {held:?}",
            cache.layers.len()
        );
        ensure!(
            held.start <= layers.start && layers.start <= layers.end && layers.end <= held.end,
            "layers {layers:?} are not among the disk layers {held:?}"
        );
        let ropes = match self.ropes.get() {
            Some(ropes) => ropes,
            None => {
                let made = Ropes::load(source, &self.config, &self.device)?;
                self.ropes.get_or_init(|| made)
            }
        };
        let none_here = ExpertBank::default();
        let mut h = hidden.clone();
        for layer in layers {
            // The trunk only: `MoeFfn::forward` asks `routed` for the experts.
            let block = Layer::load(source, &self.config, ropes, layer)?;
            let routed = RoutedFromSource(Mutex::new(&mut *source));
            let kv = &mut cache.layers[layer - held.start];
            h = block.forward(&h, offset, kv, LayerInputs::default(), &none_here, &routed)?;
        }
        Ok(h)
    }
}

/// Computes the routed experts of a disk layer, each read from the source
/// just before it runs and dropped right after.
struct RoutedFromSource<'a>(Mutex<&'a mut (dyn TensorSource + Send)>);

impl ExpertCompute for RoutedFromSource<'_> {
    fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
        let mut source = self
            .0
            .lock()
            .map_err(|_| anyhow!("reading an expert of layer {layer} panicked"))?;
        work.iter()
            .map(|(expert, rows)| {
                ReadExpert::read(&mut **source, layer, *expert)?
                    .0
                    .forward(rows)
            })
            .collect()
    }
}

/// One routed expert read for one call. Tests count the ones alive.
struct ReadExpert(Expert);

impl ReadExpert {
    fn read(source: &mut dyn TensorSource, layer: u32, expert: u32) -> Result<Self> {
        let (expert, _) = Expert::load(source, layer, expert)?;
        #[cfg(test)]
        tests::expert_alive(true);
        Ok(Self(expert))
    }
}

#[cfg(test)]
impl Drop for ReadExpert {
    fn drop(&mut self) {
        tests::expert_alive(false);
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;

    use candle_core::quantized::{QTensor, gguf_file};

    use super::*;
    use crate::moe::NoExperts;
    use crate::source::GgufFile;
    use crate::stage::{ROWWISE_MAX, Stage, StageSpec};
    use crate::testing::{
        TINY_EXPERTS, TINY_LAYERS, TINY_USED, TempFile, bits, tiny_mla_gguf, tiny_moe_gguf,
    };

    thread_local! {
        /// Routed experts read and not yet dropped on this thread, and the most at once.
        static ALIVE: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    }

    /// Counts a routed expert read (`up`) or dropped.
    pub(super) fn expert_alive(up: bool) {
        ALIVE.with(|alive| {
            let (now, peak) = alive.get();
            let now = if up { now + 1 } else { now - 1 };
            alive.set((now, peak.max(now)));
        });
    }

    /// The most routed experts alive at once since the last call.
    fn take_peak() -> usize {
        ALIVE.with(|alive| {
            let (now, peak) = alive.get();
            alive.set((now, now));
            peak
        })
    }

    /// The two tiny models: Qwen3-MoE (grouped-query attention, experts in
    /// every layer) and GLM (latent attention, layer 0 dense, layer 1 with
    /// experts and a shared one).
    fn models(tag: &str) -> [TempFile; 2] {
        [
            TempFile::new(&format!("disk-{tag}-qwen"), &tiny_moe_gguf()),
            TempFile::new(&format!("disk-{tag}-glm"), &tiny_mla_gguf()),
        ]
    }

    fn load(path: &Path, spec: StageSpec) -> Stage {
        Stage::load(&mut GgufFile::open(path).unwrap(), spec, &Device::Cpu).unwrap()
    }

    /// Blocks `layers` in memory, with the experts `experts` of each.
    fn in_memory(path: &Path, layers: Range<usize>, experts: Range<u32>) -> Stage {
        let spec = StageSpec {
            layers,
            embed: false,
            head: false,
            experts,
        };
        load(path, spec)
    }

    fn on_disk(path: &Path, layers: Range<usize>) -> DiskLayers {
        DiskLayers::new(ModelConfig::read(path).unwrap(), layers, &Device::Cpu).unwrap()
    }

    /// The embedding of `n` varied tokens: (1, n, hidden).
    fn hidden(path: &Path, n: usize) -> Tensor {
        let spec = StageSpec {
            layers: 0..0,
            embed: true,
            head: false,
            experts: 0..0,
        };
        let tokens: Vec<u32> = (0..n as u32).map(|i| (i * 7 + 3) % 32).collect();
        load(path, spec).embed(&tokens).unwrap()
    }

    /// Calls of `chunks` positions, one after the other, through layers `run`
    /// of a stage in memory and of disk layers both holding `held`: every
    /// call gives the same bits.
    fn same_bits(path: &Path, held: Range<usize>, run: Range<usize>, chunks: &[usize]) {
        let hidden = hidden(path, chunks.iter().sum());
        let stage = in_memory(path, held.clone(), 0..TINY_EXPERTS);
        let disk = on_disk(path, held.clone());
        assert_eq!(disk.layers(), held);
        let mut source = GgufFile::open(path).unwrap();
        let (mut memory_cache, mut disk_cache) = (stage.new_cache(), disk.new_cache());
        let mut at = 0;
        for &len in chunks {
            let h = hidden.narrow(1, at, len).unwrap();
            let want = stage
                .forward_layers(&h, at, &mut memory_cache, &NoExperts, run.clone())
                .unwrap();
            let got = disk
                .forward(&mut source, &h, at, &mut disk_cache, run.clone())
                .unwrap();
            assert!(
                bits(&got) == bits(&want),
                "{}, layers {run:?} of {held:?}: {len} rows at {at} differ",
                path.display()
            );
            at += len;
        }
        assert_eq!(disk_cache.len(), at);
    }

    /// A prompt of 5, then one row at a time, then batches of 1 to
    /// `ROWWISE_MAX` rows, each call going on from the last.
    #[test]
    fn a_disk_layer_gives_the_bits_of_the_layer_in_memory() {
        let mut chunks = vec![5, 1, 1, 1];
        chunks.extend(1..=ROWWISE_MAX);
        for file in models("bits") {
            let all = 0..TINY_LAYERS as usize;
            same_bits(&file.0, all.clone(), all.clone(), &chunks);
            same_bits(&file.0, 1..all.end, 1..all.end, &chunks);
            // Some of the layers held only.
            same_bits(&file.0, all.clone(), 1..all.end, &chunks);
            same_bits(&file.0, all, 0..1, &chunks);
        }
    }

    #[test]
    fn a_long_prompt_through_disk_layers_matches_memory() {
        for file in models("long") {
            let all = 0..TINY_LAYERS as usize;
            same_bits(&file.0, all.clone(), all, &[40, 1, 1, 3]);
        }
    }

    #[test]
    fn disk_layers_refuse_what_they_do_not_hold() {
        let file = TempFile::new("disk-refuse", &tiny_moe_gguf());
        let config = ModelConfig::read(&file.0).unwrap();
        let past = 0..TINY_LAYERS as usize + 1;
        assert!(DiskLayers::new(config.clone(), past, &Device::Cpu).is_err());

        let disk = on_disk(&file.0, 1..2);
        assert_eq!(
            disk.cache_bytes_per_position(1..2),
            config.layer_cache_bytes_per_position()
        );
        // SWA-aware: one position gives the same bytes as the per-position count.
        assert_eq!(
            disk.cache_bytes(1..2, 1),
            config.layer_cache_bytes_per_position()
        );
        let mut source = GgufFile::open(&file.0).unwrap();
        let h = hidden(&file.0, 3);
        let err = disk
            .forward(&mut source, &h, 0, &mut disk.new_cache(), 0..2)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not among"), "{err}");
        let err = disk
            .forward(&mut source, &h, 0, &mut KvCache::new(2), 1..2)
            .unwrap_err()
            .to_string();
        assert!(err.contains("cache"), "{err}");
    }

    /// Hands every read on to a GGUF file, and records it: the tensor's name
    /// and, for one expert of it, which.
    struct Counting {
        inner: GgufFile,
        reads: Vec<(String, Option<u32>)>,
    }

    impl Counting {
        fn open(path: &Path) -> Self {
            Self {
                inner: GgufFile::open(path).unwrap(),
                reads: Vec::new(),
            }
        }
    }

    impl TensorSource for Counting {
        fn tensor(&mut self, name: &str) -> Result<QTensor> {
            self.reads.push((name.to_string(), None));
            self.inner.tensor(name)
        }

        fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor> {
            self.reads.push((name.to_string(), Some(expert)));
            self.inner.expert(name, expert)
        }

        fn metadata(&self) -> &std::collections::HashMap<String, gguf_file::Value> {
            self.inner.metadata()
        }
    }

    /// Computes the experts a stage asks for from a bank, and records which,
    /// by layer.
    struct Asked<'a> {
        bank: &'a ExpertBank,
        asked: Mutex<BTreeMap<u32, Vec<u32>>>,
    }

    impl ExpertCompute for Asked<'_> {
        fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
            let experts = work.iter().map(|(e, _)| *e);
            self.asked
                .lock()
                .unwrap()
                .entry(layer)
                .or_default()
                .extend(experts);
            self.bank.compute(layer, work)
        }
    }

    /// The layer of a tensor `blk.{layer}.*`.
    fn layer_of(name: &str) -> usize {
        name.split('.').nth(1).unwrap().parse().unwrap()
    }

    /// One row after a prompt: each MoE layer reads, after its trunk, exactly
    /// the experts its router picks (those a stage in memory without experts
    /// asks for), each of their tensors once; no expert tensor is read whole.
    #[test]
    fn only_the_routed_experts_are_read() {
        for file in models("routed") {
            let path = &file.0;
            let config = ModelConfig::read(path).unwrap();
            let all = 0..config.num_layers;
            let hidden = hidden(path, 6);
            let (prompt, step) = (
                hidden.narrow(1, 0, 5).unwrap(),
                hidden.narrow(1, 5, 1).unwrap(),
            );

            let pieces = config.expert_pieces(all.clone(), 0..TINY_EXPERTS);
            let bank =
                ExpertBank::load(&mut GgufFile::open(path).unwrap(), pieces, &Device::Cpu).unwrap();
            let asked = Asked {
                bank: &bank,
                asked: Mutex::new(BTreeMap::new()),
            };
            let stage = in_memory(path, all.clone(), 0..0);
            let mut memory_cache = stage.new_cache();
            stage
                .forward(&prompt, 0, &mut memory_cache, &asked)
                .unwrap();
            asked.asked.lock().unwrap().clear();
            stage.forward(&step, 5, &mut memory_cache, &asked).unwrap();
            let routed = asked.asked.into_inner().unwrap();

            let disk = on_disk(path, all.clone());
            let mut source = Counting::open(path);
            let mut disk_cache = disk.new_cache();
            disk.forward(&mut source, &prompt, 0, &mut disk_cache, all.clone())
                .unwrap();
            source.reads.clear();
            disk.forward(&mut source, &step, 5, &mut disk_cache, all.clone())
                .unwrap();
            let reads = source.reads;

            // Layer by layer, each one's trunk before its experts.
            let layers: Vec<usize> = reads.iter().map(|(n, _)| layer_of(n)).collect();
            assert!(layers.windows(2).all(|w| w[0] <= w[1]), "{reads:?}");
            for l in all {
                let of_layer: Vec<&(String, Option<u32>)> =
                    reads.iter().filter(|(n, _)| layer_of(n) == l).collect();
                let first_expert = of_layer.iter().position(|(_, e)| e.is_some());
                let trunk = first_expert.unwrap_or(of_layer.len());
                assert!(trunk > 0, "layer {l} read no trunk: {reads:?}");
                assert!(
                    of_layer[trunk..].iter().all(|(_, e)| e.is_some()),
                    "layer {l}: trunk after experts: {reads:?}"
                );
                assert!(
                    of_layer[..trunk].iter().all(|(n, _)| !n.contains("_exps")),
                    "layer {l}: an expert tensor read whole: {reads:?}"
                );

                let mut parts: BTreeMap<u32, Vec<&str>> = BTreeMap::new();
                for (name, expert) in &of_layer[trunk..] {
                    parts.entry(expert.unwrap()).or_default().push(name);
                }
                let read: Vec<u32> = parts.keys().copied().collect();
                let want = routed.get(&(l as u32)).cloned().unwrap_or_default();
                assert_eq!(read, want, "layer {l}");
                if config.is_moe_layer(l) {
                    assert_eq!(read.len(), TINY_USED as usize, "layer {l}");
                }
                for (expert, names) in parts {
                    let distinct: BTreeSet<&&str> = names.iter().collect();
                    assert_eq!(
                        (names.len(), distinct.len()),
                        (3, 3),
                        "layer {l}, expert {expert}: {names:?}"
                    );
                }
            }
        }
    }

    /// A prompt that routes to most experts of each MoE layer reads them one
    /// at a time: never two read and not yet dropped.
    #[test]
    fn experts_are_read_one_at_a_time() {
        for file in models("one-at-a-time") {
            let path = &file.0;
            let all = 0..TINY_LAYERS as usize;
            let disk = on_disk(path, all.clone());
            let mut source = Counting::open(path);
            take_peak();
            disk.forward(
                &mut source,
                &hidden(path, 12),
                0,
                &mut disk.new_cache(),
                all,
            )
            .unwrap();
            let experts: BTreeSet<(String, u32)> = source
                .reads
                .iter()
                .filter_map(|(n, e)| e.map(|e| (n[..n.find(".ffn").unwrap()].to_string(), e)))
                .collect();
            assert!(experts.len() > TINY_USED as usize, "{experts:?}");
            assert_eq!(take_peak(), 1, "experts alive at once");
        }
    }

    #[test]
    fn disk_layers_refuse_gemma4_with_shared_keys() {
        let file = TempFile::new("disk-gemma4", &crate::testing::tiny_gemma4_dense_gguf());
        let config = ModelConfig::read(&file.0).unwrap();
        let err = DiskLayers::new(config, 0..6, &Device::Cpu)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("shared keys or per-layer embeddings"), "{err}");
        // The MoE model has neither: it runs from disk.
        let file = TempFile::new("disk-gemma4-moe", &crate::testing::tiny_gemma4_moe_gguf());
        let config = ModelConfig::read(&file.0).unwrap();
        assert!(DiskLayers::new(config, 0..6, &Device::Cpu).is_ok());
    }
}
