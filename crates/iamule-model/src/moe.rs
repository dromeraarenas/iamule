//! Mixture-of-experts blocks: the router, experts loaded one by one, who
//! computes the experts a block routes to, and a combination of their outputs
//! that gives the same bits wherever each expert ran.
//!
//! A MoE feed-forward (`MoeFfn::forward`) works in four steps:
//! 1. the router picks the experts of each position and their weights
//!    (`Router`, kept apart from everything else so other routing schemes can
//!    sit beside it);
//! 2. the positions are grouped by expert, in their order;
//! 3. the experts the stage holds are computed here, and the others are asked
//!    for in a single `ExpertCompute::compute` call per block, off the GPU's turn
//!    (`off_gpu`) with their rows copied to the CPU first;
//! 4. each position's output is the weighted sum of its experts' outputs,
//!    added in increasing order of expert id.
//!
//! An expert computes a row to the same bits whether the row comes alone or
//! in a batch (`Expert::forward`), and step 4 does not depend on where an
//! expert ran, so a stage gives the same result with its experts all local,
//! all remote or anything in between.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::QTensor;
use candle_core::{Device, Tensor};

use crate::source::{OnDevice, TensorSource, computing_on, ensure_not_cancelled, off_gpu};
use crate::stage::{
    Linear, Mlp, ModelConfig, NEMOTRON_H_MOE, ROWWISE_MAX, Routing, Situ, clamp_of, dequantized,
    has_expert_bias, situ, situ_of, swiglu, swiglu_oai,
};

/// Computes experts on behalf of a stage, wherever they are held.
pub trait ExpertCompute: Sync {
    /// For layer `layer`, the SwiGLU output of each requested expert on its rows, in the same order.
    fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>>;
}

/// For stages without experts (dense models): asking it for one is an error.
pub struct NoExperts;

impl ExpertCompute for NoExperts {
    fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
        let asked: Vec<u32> = work.iter().map(|(e, _)| *e).collect();
        bail!("no experts available: layer {layer} asked for experts {asked:?}")
    }
}

/// One expert of one layer: a gated feed-forward of its own (SwiGLU, or GELU
/// in `gemma4`), or a relu² one without a gate (`nemotron_h_moe`). A clone
/// shares the weights (and candle's repacked copy of them) with the original.
#[derive(Clone)]
pub struct Expert {
    gate_up: GateUp,
    down: Linear,
    /// The limit of its SwiGLU (`swiglu_clamp_exp` of its layer), if the model sets one.
    clamp: Option<f32>,
    /// SiTU in place of SwiGLU (`raon1`).
    situ: Option<Situ>,
    /// What the gate goes through: `gemma4` uses GELU, every other model SiLU.
    gelu: bool,
    /// gpt-oss: a bias after each of gate, up and down, and OpenAI's SwiGLU
    /// instead of the usual one. Experts without them are plain.
    bias: Option<[Tensor; 3]>,
    /// Where the weights are: MXFP4 stays in main memory even in a GPU build, so
    /// rows are brought here.
    device: Device,
}

/// The gate and up projections of an expert: two tensors, (`gemma4`) one with
/// the gate's rows first and the up's after them, or (`nemotron_h_moe`, whose
/// experts are relu²) the up projection alone.
#[derive(Clone)]
enum GateUp {
    Split { gate: Linear, up: Linear },
    Fused(Linear),
    UpOnly(Linear),
}

impl Expert {
    /// Expert `expert` of block `layer`, with its size in bytes.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        layer: u32,
        expert: u32,
    ) -> Result<(Self, u64)> {
        let mut bytes = 0;
        let arch = source
            .metadata()
            .get("general.architecture")
            .and_then(|a| a.to_string().ok());
        // A `nemotron_h_moe` expert has no gate: its MLP is relu(up(x))² → down.
        let (gelu, relu2) = match arch.map(String::as_str) {
            Some("gemma4") => (true, false),
            Some(NEMOTRON_H_MOE) => (false, true),
            _ => (false, false),
        };
        let has_fused = gelu && source.has(&format!("blk.{layer}.ffn_gate_up_exps.weight"));
        let with_bias = has_expert_bias(source.metadata());
        let mut read = |part: &str, kind: &str| -> Result<QTensor> {
            let name = format!("blk.{layer}.ffn_{part}_exps.{kind}");
            let t = source
                .expert(&name, expert)
                .with_context(|| format!("loading expert {expert} of layer {layer}"))?;
            bytes += t.storage_size_in_bytes() as u64;
            Ok(t)
        };
        // A `gemma4` file may fuse the gate and the up of its experts in one
        // tensor, or not; ask for the fused one first and fall back to the pair.
        // (The error of a file with neither names the pair.) No other
        // architecture fuses them. A fused tensor that fails to read is an error,
        // not a reason to look for the pair.
        let fused = if has_fused {
            Some(read("gate_up", "weight")?)
        } else {
            None
        };
        let (gate_up, device) = if relu2 {
            let up = read("up", "weight")?;
            let device = up.device();
            (GateUp::UpOnly(Linear::new(up)?), device)
        } else {
            match fused {
                Some(fused) => {
                    let device = fused.device();
                    (GateUp::Fused(Linear::new(fused)?), device)
                }
                None => {
                    let gate = read("gate", "weight")?;
                    let device = gate.device();
                    let up = read("up", "weight")?;
                    (
                        GateUp::Split {
                            gate: Linear::new(gate)?,
                            up: Linear::new(up)?,
                        },
                        device,
                    )
                }
            }
        };
        let down = Linear::new(read("down", "weight")?)?;
        // gpt-oss experts carry three biases in their piece, read like the weights.
        ensure!(
            !(relu2 && with_bias),
            "relu² experts of layer {layer} carry biases, which the engine does not apply"
        );
        let bias = if with_bias {
            let mut read_bias = |part: &str| -> Result<Tensor> {
                Ok(read(part, "bias")?.dequantize(&device)?.flatten_all()?)
            };
            Some([read_bias("gate")?, read_bias("up")?, read_bias("down")?])
        } else {
            None
        };
        let clamp = clamp_of(source.metadata(), "swiglu_clamp_exp", layer as usize)?;
        let expert = Self {
            gate_up,
            down,
            gelu,
            bias,
            device,
            clamp,
            situ: situ_of(source.metadata())?,
        };
        Ok((expert, bytes))
    }

    /// Rows (n, hidden) → outputs (n, hidden).
    ///
    /// A row gets the same bits alone or in a batch. The experts of
    /// Qwen3-30B-A3B Q4_K_M are Q4_K (gate, up) and Q6_K or Q4_K (down: Q6_K
    /// in 24 of the 48 layers, all four of the 4-layer cut the tests use).
    /// On x86-64 the guarantee holds up to `ROWWISE_MAX` (16) rows: Q6_K uses
    /// compact weights and one routine up to 16 rows, and Q4_K one routine for
    /// any number of rows (except on Linux machines with AMX, where calls of
    /// 32 rows or more take AMX tiles). Tests cover batches of 1 to 16 rows
    /// (AVX2, no AMX); more rows reach one expert only in a long prefill,
    /// which every way of generating shares.
    pub fn forward(&self, rows: &Tensor) -> Result<Tensor> {
        let x = rows.to_device(&self.device)?.unsqueeze(0)?;
        let out = match (&self.gate_up, &self.bias, self.gelu) {
            (GateUp::Split { gate, up }, Some([gate_b, up_b, down_b]), _) => {
                let g = gate.forward(&x)?.broadcast_add(gate_b)?;
                let u = up.forward(&x)?.broadcast_add(up_b)?;
                self.down
                    .forward(&swiglu_oai(&g, &u)?)?
                    .broadcast_add(down_b)?
            }
            (GateUp::Split { gate, up }, None, false) => match self.situ {
                Some(s) => self
                    .down
                    .forward(&situ(&gate.forward(&x)?, &up.forward(&x)?, s)?)?,
                None => swiglu(gate, up, &self.down, &x, self.clamp)?,
            },
            (GateUp::UpOnly(up), _, _) => {
                let u = up.forward(&x)?;
                self.down.forward(&u.relu()?.sqr()?)?
            }
            (gate_up, _, gelu) => {
                let (gate, up) = match gate_up {
                    GateUp::Split { gate, up } => (gate.forward(&x)?, up.forward(&x)?),
                    GateUp::Fused(both) => {
                        let both = both.forward(&x)?;
                        let ff = both.dim(2)? / 2;
                        (both.narrow(2, 0, ff)?, both.narrow(2, ff, ff)?)
                    }
                    GateUp::UpOnly(_) => unreachable!("handled above"),
                };
                // GELU (tanh approximation) in `gemma4`, SiLU elsewhere.
                let gate = if gelu {
                    gate.gelu()?
                } else {
                    candle_nn::ops::silu(&gate)?
                };
                self.down.forward(&(gate * up)?)?
            }
        };
        Ok(out.squeeze(0)?)
    }
}

/// Experts held by this process, by (layer, expert). A clone shares the
/// weights with the original.
#[derive(Default, Clone)]
pub struct ExpertBank {
    /// Each expert with the bytes of its quantized weights.
    experts: BTreeMap<(u32, u32), (Expert, u64)>,
    bytes: u64,
}

impl ExpertBank {
    /// Loads each (layer, expert) of `pieces` onto `device`, all three tensors of one
    /// before the next, so a source that reads whole pieces reads each once.
    pub fn load(
        source: &mut dyn TensorSource,
        pieces: impl IntoIterator<Item = (u32, u32)>,
        device: &Device,
    ) -> Result<Self> {
        Self::load_reusing(source, pieces, device, &[])
    }

    /// Like `load`, but an expert one of `reuse` holds is shared from it
    /// (same weights, nothing read or copied) instead of read from `source`.
    /// Every bank of `reuse` must hold its experts on `device`.
    pub fn load_reusing(
        source: &mut dyn TensorSource,
        pieces: impl IntoIterator<Item = (u32, u32)>,
        device: &Device,
        reuse: &[&ExpertBank],
    ) -> Result<Self> {
        // Sources hand out tensors in main memory; they go to `device` as they are read.
        let source = &mut OnDevice {
            inner: source,
            device,
        };
        let mut bank = Self::default();
        for (layer, expert) in pieces {
            if bank.has(layer, expert) {
                continue;
            }
            let shared = reuse
                .iter()
                .find_map(|other| other.experts.get(&(layer, expert)).cloned());
            let (e, bytes) = match shared {
                Some(held) => held,
                None => Expert::load(source, layer, expert)?,
            };
            bank.experts.insert((layer, expert), (e, bytes));
            bank.bytes += bytes;
        }
        Ok(bank)
    }

    pub fn has(&self, layer: u32, expert: u32) -> bool {
        self.experts.contains_key(&(layer, expert))
    }

    /// For layer `layer`, each expert's output on its rows (n, hidden), in
    /// the order asked. Every expert must be held here.
    pub fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
        work.iter()
            .map(|(expert, rows)| {
                let (e, _) = self.experts.get(&(layer, *expert)).with_context(|| {
                    format!("expert {expert} of layer {layer} is not held here")
                })?;
                e.forward(rows)
            })
            .collect()
    }

    /// Runs every expert held once on one row of zeros on `device`, where they are
    /// (alone there if it is a GPU: `computing_on`), so none pays its first-use cost
    /// (paging in, repacking) on someone's request. Returns how many experts it ran.
    /// `cancel` is checked between experts, so a stopped load does not warm up a
    /// whole bank after being told to let go.
    pub fn warm_up(
        &self,
        hidden_size: usize,
        device: &Device,
        cancel: Option<&AtomicBool>,
    ) -> Result<usize> {
        self.warm_up_each(hidden_size, device, cancel, || {})
    }

    /// `warm_up`, calling `after_expert` once each expert has run.
    fn warm_up_each(
        &self,
        hidden_size: usize,
        device: &Device,
        cancel: Option<&AtomicBool>,
        mut after_expert: impl FnMut(),
    ) -> Result<usize> {
        computing_on(device, || {
            let row = Tensor::zeros((1, hidden_size), candle_core::DType::F32, device)?;
            for (expert, _) in self.experts.values() {
                ensure_not_cancelled(cancel)?;
                expert.forward(&row)?;
                after_expert();
            }
            Ok(self.experts.len())
        })
    }

    /// Bytes of the quantized weights held, as loaded. Not the RAM they take
    /// once used: on its first matmul candle repacks a weight for its CPU
    /// kernels and keeps that copy beside the original (`PackedCache`), so a
    /// used expert can take about 2.3 times this.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl ExpertCompute for ExpertBank {
    fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
        ExpertBank::compute(self, layer, work)
    }
}

/// MoE routing: a linear layer gives one logit per expert, and each position
/// goes to the `top_k` experts that `routing` picks, weighted as it says.
#[derive(Clone)]
struct Router {
    /// `ffn_gate_inp`, dequantized and transposed: (hidden, experts), f32, on the stage's device.
    weights_t: Tensor,
    top_k: usize,
    routing: Routing,
    /// `exp_probs_b.bias`, one per expert: only with `Routing::SigmoidBias`.
    bias: Option<Vec<f32>>,
    /// `ffn_down_exps.scale` (`gemma4`): each expert's output is scaled by its
    /// own factor, which weighs the expert after the weights are normalized.
    expert_scale: Option<Vec<f32>>,
    /// `ffn_gate_inp.bias`, added to the logits (gpt-oss): it moves both who is
    /// picked and how much each weighs.
    logit_bias: Option<Vec<f32>>,
}

impl Router {
    /// Router logits of rows (n, hidden), one `Vec` per row.
    ///
    /// Up to `ROWWISE_MAX` rows, one row at a time, as in the attention: an
    /// f32 matmul sums in an order that depends on the shape of the batch, so
    /// a position could get different logits alone and among others, and a
    /// near tie between two experts could then go either way depending on
    /// how the tokens were split into calls. A longer call is a prefill,
    /// which every way of generating shares.
    fn logits(&self, x: &Tensor) -> Result<Vec<Vec<f32>>> {
        let n = x.dim(0)?;
        let mut logits = if n <= ROWWISE_MAX {
            (0..n)
                .map(|r| {
                    let row = x.narrow(0, r, 1)?.matmul(&self.weights_t)?;
                    Ok(row.squeeze(0)?.to_vec1()?)
                })
                .collect::<Result<Vec<Vec<f32>>>>()?
        } else {
            x.matmul(&self.weights_t)?.to_vec2()?
        };
        if let Some(bias) = &self.logit_bias {
            for row in &mut logits {
                row.iter_mut().zip(bias).for_each(|(l, b)| *l += b);
            }
        }
        Ok(logits)
    }

    /// The experts of each row of (n, hidden), with their weights.
    fn route(&self, x: &Tensor) -> Result<Vec<Vec<(u32, f32)>>> {
        let mut routes = self.pick(x)?;
        if let Some(scale) = &self.expert_scale {
            for (expert, weight) in routes.iter_mut().flatten() {
                *weight *= scale[*expert as usize];
            }
        }
        Ok(routes)
    }

    fn pick(&self, x: &Tensor) -> Result<Vec<Vec<(u32, f32)>>> {
        let logits = self.logits(x)?;
        Ok(match (self.routing, &self.bias) {
            (Routing::Softmax { normalize }, _) => logits
                .iter()
                .map(|l| softmax_top_k(l, self.top_k, normalize))
                .collect(),
            (Routing::Sigmoid { scale, normalize }, _) => logits
                .iter()
                .map(|l| sigmoid_top_k(l, None, self.top_k, normalize, scale))
                .collect(),
            (Routing::SigmoidBias { scale, normalize }, Some(bias)) => logits
                .iter()
                .map(|l| sigmoid_top_k(l, Some(bias), self.top_k, normalize, scale))
                .collect(),
            (Routing::SigmoidBias { .. }, None) => bail!("sigmoid routing without a bias"),
        })
    }
}

/// The `k` experts with the highest `sigmoid(logit)`, optionally nudged by a
/// bias, highest first (ties to the lower id). The bias only decides who is
/// picked: each weight is the plain sigmoid, divided by the sum over the chosen
/// experts when `normalize`, then multiplied by `scale`.
pub(crate) fn sigmoid_top_k(
    logits: &[f32],
    bias: Option<&[f32]>,
    k: usize,
    normalize: bool,
    scale: f32,
) -> Vec<(u32, f32)> {
    let scores: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
    let picked = |e: usize| scores[e] + bias.map_or(0.0, |b| b[e]);
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| picked(b).total_cmp(&picked(a)).then(a.cmp(&b)));
    let mut chosen: Vec<(u32, f32)> = order
        .into_iter()
        .take(k)
        .map(|e| (e as u32, scores[e]))
        .collect();
    if normalize {
        let total: f32 = chosen.iter().map(|c| c.1).sum();
        for c in &mut chosen {
            c.1 /= total;
        }
    }
    for c in &mut chosen {
        c.1 *= scale;
    }
    chosen
}

/// The `k` experts with the highest softmax of `logits`, highest first (ties
/// to the lower id), each with its probability, renormalized to sum to one
/// over the chosen experts when `normalize`.
fn softmax_top_k(logits: &[f32], k: usize, normalize: bool) -> Vec<(u32, f32)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| exps[b].total_cmp(&exps[a]).then(a.cmp(&b)));
    let mut chosen: Vec<(u32, f32)> = order
        .into_iter()
        .take(k)
        .map(|e| (e as u32, exps[e] / sum))
        .collect();
    if normalize {
        // As llama.cpp: no division by less than the smallest f16 normal.
        let total: f32 = chosen.iter().map(|c| c.1).sum::<f32>().max(6.103_515_6e-5);
        for c in &mut chosen {
            c.1 /= total;
        }
    }
    chosen
}

/// The mixture-of-experts feed-forward of one block. The experts are not
/// here: the stage passes those it holds, and someone else computes the rest.
#[derive(Clone)]
pub(crate) struct MoeFfn {
    layer: u32,
    router: Router,
    /// The expert every position goes through, added after the routed ones.
    shared: Option<Mlp>,
    /// Qwen3.5 scales the shared expert's output by `sigmoid(gate . x)`.
    shared_gate: Option<Tensor>,
}

impl MoeFfn {
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        layer: u32,
    ) -> Result<Self> {
        let name = format!("blk.{layer}.ffn_gate_inp.weight");
        // On the device its tensor is on: the rows it routes are there too.
        let weights = dequantized(source, &name)?;
        ensure!(
            weights.dims() == [cfg.expert_count, cfg.hidden_size],
            "{name} is {:?}, expected [{}, {}]",
            weights.dims(),
            cfg.expert_count,
            cfg.hidden_size
        );
        ensure!(
            (1..=cfg.expert_count).contains(&cfg.expert_used_count),
            "{} experts used out of {}",
            cfg.expert_used_count,
            cfg.expert_count
        );
        let bias = match cfg.routing {
            Routing::Softmax { .. } | Routing::Sigmoid { .. } => None,
            Routing::SigmoidBias { .. } => {
                let suffix = if cfg.bare_router_bias { "" } else { ".bias" };
                let name = format!("blk.{layer}.exp_probs_b{suffix}");
                let bias: Vec<f32> = source
                    .tensor(&name)?
                    .dequantize(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1()?;
                ensure!(
                    bias.len() == cfg.expert_count,
                    "{name} has {} values, expected {}",
                    bias.len(),
                    cfg.expert_count
                );
                Some(bias)
            }
        };
        let logit_bias = if cfg.expert_bias {
            let name = format!("blk.{layer}.ffn_gate_inp.bias");
            let bias: Vec<f32> = source
                .tensor(&name)?
                .dequantize(&Device::Cpu)?
                .flatten_all()?
                .to_vec1()?;
            ensure!(
                bias.len() == cfg.expert_count,
                "{name} has {} values, expected {}",
                bias.len(),
                cfg.expert_count
            );
            Some(bias)
        } else {
            None
        };
        let shared = if cfg.shared_experts > 0 {
            let prefix = format!("blk.{layer}");
            Some(
                Mlp::load(source, &prefix, "_shexp", cfg.relu2)?
                    .with_clamp(cfg.clamp_shexp(layer as usize))
                    .with_situ(cfg.situ),
            )
        } else {
            None
        };
        let shared_gate = match (&shared, cfg.shared_gate || cfg.output_gate.is_some()) {
            (Some(_), true) => {
                let name = format!("blk.{layer}.ffn_gate_inp_shexp.weight");
                // The GGUF holds a vector; the safetensors of an MTP layer a
                // row of one (`[1, hidden]`).
                let gate = dequantized(source, &name)?.flatten_all()?;
                ensure!(
                    gate.dims() == [cfg.hidden_size],
                    "{name} is {:?}, expected [{}]",
                    gate.dims(),
                    cfg.hidden_size
                );
                // As a column, to multiply the rows by it.
                Some(gate.unsqueeze(1)?)
            }
            _ => None,
        };
        let scale_name = format!("blk.{layer}.ffn_down_exps.scale");
        // Only `gemma4` has them (a read of a name no other model has would cost a store a lookup).
        let expert_scale = if cfg.gemma.is_some() {
            // Every `gemma4` MoE layer has it: a failed read is an error, not "no scale".
            let scale: Vec<f32> = dequantized(source, &scale_name)?.flatten_all()?.to_vec1()?;
            ensure!(
                scale.len() == cfg.expert_count,
                "{scale_name} has {} values, expected {}",
                scale.len(),
                cfg.expert_count
            );
            Some(scale)
        } else {
            None
        };
        Ok(Self {
            layer,
            router: Router {
                weights_t: weights.t()?.contiguous()?,
                top_k: cfg.expert_used_count,
                routing: cfg.routing,
                bias,
                expert_scale,
                logit_bias,
            },
            shared,
            shared_gate,
        })
    }

    /// Hidden states (b, l, hidden) after the norm → the block's feed-forward
    /// output, same shape. Experts in `local` are computed here, the others
    /// by `remote`, which is called at most once.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        local: &ExpertBank,
        remote: &dyn ExpertCompute,
    ) -> Result<Tensor> {
        self.forward_routed(x, x, local, remote)
    }

    /// Like `forward`, with the router reading `router_in` and the experts
    /// `expert_in` (same shape): `gemma4` routes on one normalization of the
    /// residual and computes on another.
    pub(crate) fn forward_routed(
        &self,
        router_in: &Tensor,
        expert_in: &Tensor,
        local: &ExpertBank,
        remote: &dyn ExpertCompute,
    ) -> Result<Tensor> {
        let (b, l, hidden) = expert_in.dims3()?;
        let n = b * l;
        let x = expert_in.reshape((n, hidden))?;
        let routes = self.router.route(&router_in.reshape((n, hidden))?)?;

        // The rows of each expert, in order, and for each row its experts:
        // (expert, weight, index of the row among the expert's rows).
        let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut slots: Vec<Vec<(u32, f32, usize)>> = Vec::with_capacity(n);
        for (r, row_routes) in routes.iter().enumerate() {
            let mut row = Vec::with_capacity(row_routes.len());
            for &(expert, weight) in row_routes {
                let rows = groups.entry(expert).or_default();
                row.push((expert, weight, rows.len()));
                rows.push(r as u32);
            }
            // Summed in increasing order of expert id (see the end).
            row.sort_by_key(|s| s.0);
            slots.push(row);
        }

        let (mut here, mut there) = (Vec::new(), Vec::new());
        for (&expert, rows) in &groups {
            let ids = Tensor::new(rows.as_slice(), x.device())?;
            let input = x.index_select(&ids, 0)?;
            if local.has(self.layer, expert) {
                here.push((expert, input));
            } else {
                // Copy before giving up the turn: a copy to the CPU waits for
                // what the GPU queued for those rows.
                there.push((expert, input.to_device(&Device::Cpu)?));
            }
        }
        let mut outputs: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        let compute = |work, by: &dyn ExpertCompute, off| {
            if off {
                off_gpu(|| by.compute(self.layer, work))
            } else {
                by.compute(self.layer, work)
            }
        };
        for (work, by, off) in [
            (here, local as &dyn ExpertCompute, false),
            (there, remote, true),
        ] {
            if work.is_empty() {
                continue;
            }
            let asked: Vec<u32> = work.iter().map(|w| w.0).collect();
            let out = compute(work, by, off)?;
            ensure!(
                out.len() == asked.len(),
                "layer {}: asked for {} experts, got {} outputs",
                self.layer,
                asked.len(),
                out.len()
            );
            for (expert, t) in asked.into_iter().zip(out) {
                let want = [groups[&expert].len(), hidden];
                ensure!(
                    t.dims() == want,
                    "layer {}, expert {expert}: output {:?}, expected {want:?}",
                    self.layer,
                    t.dims()
                );
                outputs.insert(expert, t.flatten_all()?.to_vec1()?);
            }
        }

        // y = Σ weight · output, in increasing order of expert id. Plain f32
        // products and sums in a fixed order: the result depends on the
        // experts' outputs only, not on where they were computed.
        let mut y = vec![0f32; n * hidden];
        for (dst, row) in y.chunks_exact_mut(hidden).zip(&slots) {
            for (i, &(expert, weight, at)) in row.iter().enumerate() {
                let out = &outputs[&expert][at * hidden..(at + 1) * hidden];
                if i == 0 {
                    for (d, o) in dst.iter_mut().zip(out) {
                        *d = weight * o;
                    }
                } else {
                    for (d, o) in dst.iter_mut().zip(out) {
                        *d += weight * o;
                    }
                }
            }
        }
        let routed = Tensor::from_vec(y, (b, l, hidden), x.device())?;
        let Some(shared) = &self.shared else {
            return Ok(routed);
        };
        let x = x.reshape((b, l, hidden))?;
        let extra = shared.forward(&x)?;
        let extra = match &self.shared_gate {
            Some(gate) => {
                extra.broadcast_mul(&candle_nn::ops::sigmoid(&x.broadcast_matmul(gate)?)?)?
            }
            None => extra,
        };
        Ok((routed + extra)?)
    }
}

#[cfg(test)]
mod tests {
    //! The ones that load the real model are ignored by default; they read
    //! IAMULE_TEST_MOE (default: the 4-layer cut of Qwen3-30B-A3B):
    //! `cargo test --release -p iamule-model moe -- --ignored --test-threads=1`

    use std::ops::Range;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    use candle_core::quantized::ggml_file::qtensor_from_ggml;
    use candle_core::quantized::{GgmlDType, QMatMul};
    use candle_core::{Device, Module, Tensor};

    use super::*;
    use crate::generate::GreedyLm;
    use crate::source::GgufFile;
    use crate::stage::{Mlp, ModelConfig, Routing, Stage, StageSpec};
    use crate::testing::{TINY_EXPERTS, TINY_HIDDEN, TINY_LAYERS, bits, rows, tiny_moe_gguf};

    /// The tiny model in a file of its own, deleted on drop.
    struct TinyFile(PathBuf);

    impl TinyFile {
        fn new(tag: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("iamule-moe-{tag}-{}.gguf", std::process::id()));
            std::fs::write(&path, tiny_moe_gguf()).unwrap();
            Self(path)
        }
    }

    impl Drop for TinyFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn load(path: &Path, spec: StageSpec) -> Stage {
        Stage::load(&mut GgufFile::open(path).unwrap(), spec, &Device::Cpu).unwrap()
    }

    /// The blocks `layers` with the experts `experts` of each.
    fn blocks(path: &Path, layers: Range<usize>, experts: Range<u32>) -> Stage {
        let spec = StageSpec {
            layers,
            embed: false,
            head: false,
            experts,
        };
        load(path, spec)
    }

    /// Hidden states of `tokens`, from a stage holding only the embedding.
    fn embed(path: &Path, tokens: &[u32]) -> Tensor {
        let spec = StageSpec {
            layers: 0..0,
            embed: true,
            head: false,
            experts: 0..0,
        };
        load(path, spec).embed(tokens).unwrap()
    }

    fn bank(path: &Path, layers: Range<u32>, experts: Range<u32>) -> ExpertBank {
        let pieces: Vec<(u32, u32)> = layers
            .flat_map(|l| experts.clone().map(move |e| (l, e)))
            .collect();
        ExpertBank::load(&mut GgufFile::open(path).unwrap(), pieces, &Device::Cpu).unwrap()
    }

    /// Hands the work on and records, per call, the layer and the experts asked for.
    struct Recording<'a> {
        inner: &'a dyn ExpertCompute,
        calls: Mutex<Vec<(u32, Vec<u32>)>>,
    }

    impl<'a> Recording<'a> {
        fn new(inner: &'a dyn ExpertCompute) -> Self {
            Self {
                inner,
                calls: Mutex::new(Vec::new()),
            }
        }

        fn take(&self) -> Vec<(u32, Vec<u32>)> {
            std::mem::take(&mut *self.calls.lock().unwrap())
        }
    }

    impl ExpertCompute for Recording<'_> {
        fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
            let asked = work.iter().map(|(e, _)| *e).collect();
            self.calls.lock().unwrap().push((layer, asked));
            self.inner.compute(layer, work)
        }
    }

    /// Calls of 12, 1, 3 and 20 positions (both ways of computing attention
    /// and the router); the bits of each output. `after_each` runs after
    /// every call.
    fn run_calls(
        stage: &Stage,
        hidden: &Tensor,
        remote: &dyn ExpertCompute,
        after_each: &mut dyn FnMut(),
    ) -> Vec<Vec<u32>> {
        let mut cache = stage.new_cache();
        let mut out = Vec::new();
        let mut at = 0;
        for len in [12, 1, 3, 20] {
            let h = hidden.narrow(1, at, len).unwrap();
            out.push(bits(&stage.forward(&h, at, &mut cache, remote).unwrap()));
            after_each();
            at += len;
        }
        out
    }

    /// The remote calls of one `forward`: at most one per layer, each asking
    /// for distinct experts in increasing order, all within `allowed`.
    fn check_calls(calls: &[(u32, Vec<u32>)], allowed: &Range<u32>) {
        let mut layers: Vec<u32> = calls.iter().map(|c| c.0).collect();
        layers.dedup();
        assert_eq!(layers.len(), calls.len(), "one call per layer: {calls:?}");
        for (_, experts) in calls {
            assert!(!experts.is_empty(), "{calls:?}");
            assert!(experts.windows(2).all(|w| w[0] < w[1]), "{calls:?}");
            assert!(experts.iter().all(|e| allowed.contains(e)), "{calls:?}");
        }
    }

    #[test]
    fn routing_takes_the_top_k_of_a_softmax_and_renormalizes() {
        let logits = [0.0f32, 2.0, 1.0, 3.0, -1.0];
        let routes = softmax_top_k(&logits, 2, true);
        let ids: Vec<u32> = routes.iter().map(|r| r.0).collect();
        assert_eq!(ids, [3, 1]);
        let (e3, e2) = (3f32.exp(), 2f32.exp());
        assert!((routes[0].1 - e3 / (e3 + e2)).abs() < 1e-6, "{routes:?}");
        assert!((routes[1].1 - e2 / (e3 + e2)).abs() < 1e-6, "{routes:?}");

        // Without renormalizing, the weights are the softmax over every expert.
        let all: f32 = logits.iter().map(|x| x.exp()).sum();
        let raw = softmax_top_k(&logits, 2, false);
        assert!((raw[0].1 - e3 / all).abs() < 1e-6, "{raw:?}");

        // Ties go to the lower id, so the choice depends on nothing else.
        let tied = softmax_top_k(&[1.0, 1.0, 1.0, 1.0], 2, true);
        assert_eq!(tied.iter().map(|r| r.0).collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn sigmoid_routing_selects_with_the_bias_and_weighs_without_it() {
        let r = sigmoid_top_k(
            &[0.0, 2.0, -1.0, 1.0],
            Some(&[0.0, -3.0, 0.0, 0.5]),
            2,
            true,
            1.8,
        );
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![3, 0]);
        assert!((r[0].1 - 1.068914).abs() < 1e-5 && (r[1].1 - 0.731086).abs() < 1e-5);
    }

    #[test]
    fn sigmoid_routing_without_bias_picks_the_top_k_scores() {
        let r = sigmoid_top_k(&[0.0, 2.0, -1.0, 1.0], None, 2, true, 1.0);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3]);
        assert!((r[0].1 - 0.5464491).abs() < 1e-5 && (r[1].1 - 0.4535509).abs() < 1e-5);
    }

    /// An expert of block 3 of the tiny `glm5-next` model, with its source's clamp.
    fn glm5_expert() -> (Expert, Tensor) {
        let file =
            crate::testing::TempFile::new("moe-glm5-next", &crate::testing::tiny_glm5_next_gguf());
        let mut source = GgufFile::open(&file.0).unwrap();
        let (expert, _) = Expert::load(&mut source, 3, 0).unwrap();
        // Rows large enough for the gate and up projections to pass the limit of 10.
        let rows = (rows(4, crate::testing::TINY_GLM5_HIDDEN, 3) * 100.0).unwrap();
        (expert, rows)
    }

    #[test]
    fn a_raon1_expert_uses_situ() {
        let (_file, mut source, cfg) = crate::testing::open_tiny_raon1("moe-raon1");
        let (expert, _) = Expert::load(&mut source, 1, 0).unwrap();
        assert_eq!(expert.situ, cfg.situ);
        assert!(expert.situ.is_some());
        let rows = rows(3, crate::testing::TINY_RAON_HIDDEN, 5);
        let GateUp::Split { gate, up } = &expert.gate_up else {
            panic!("a raon1 expert has separate gate and up")
        };
        let x = rows.unsqueeze(0).unwrap();
        let by_hand = expert
            .down
            .forward(
                &situ(
                    &gate.forward(&x).unwrap(),
                    &up.forward(&x).unwrap(),
                    cfg.situ.unwrap(),
                )
                .unwrap(),
            )
            .unwrap()
            .squeeze(0)
            .unwrap();
        assert_eq!(bits(&expert.forward(&rows).unwrap()), bits(&by_hand));
        let swish = Expert {
            situ: None,
            ..expert.clone()
        };
        assert_ne!(bits(&swish.forward(&rows).unwrap()), bits(&by_hand));
    }

    #[test]
    fn an_expert_carries_the_clamp_of_its_layer() {
        let (expert, rows) = glm5_expert();
        assert_eq!(expert.clamp, Some(10.0));
        let clamped = expert.forward(&rows).unwrap();
        let plain = Expert {
            clamp: None,
            ..expert.clone()
        }
        .forward(&rows)
        .unwrap();
        // Its output is that of the clamped SwiGLU, and not the plain one.
        let GateUp::Split { gate, up } = &expert.gate_up else {
            panic!("a glm5-next expert has separate gate and up")
        };
        let by_hand = swiglu(
            gate,
            up,
            &expert.down,
            &rows.unsqueeze(0).unwrap(),
            Some(10.0),
        )
        .unwrap()
        .squeeze(0)
        .unwrap();
        assert_eq!(bits(&clamped), bits(&by_hand));
        assert_ne!(bits(&clamped), bits(&plain));
        let largest = |t: &Tensor| {
            t.abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        assert!(
            largest(&clamped) < largest(&plain),
            "{} against {}",
            largest(&clamped),
            largest(&plain)
        );
    }

    #[test]
    fn an_expert_of_a_model_without_clamps_has_none() {
        let file =
            crate::testing::TempFile::new("moe-no-clamp", &crate::testing::tiny_glm4moe_gguf());
        let mut source = GgufFile::open(&file.0).unwrap();
        let (expert, _) = Expert::load(&mut source, 1, 0).unwrap();
        assert_eq!(expert.clamp, None);
    }

    /// The block of the tiny GLM model that has experts, its router and its
    /// shared expert, computed by hand: Σ weight · expert(x) + shared(x).
    #[test]
    fn a_glm_moe_block_adds_the_shared_expert() {
        let path = std::env::temp_dir().join(format!("iamule-moe-glm-{}.gguf", std::process::id()));
        std::fs::write(&path, crate::testing::tiny_mla_gguf()).unwrap();
        let cfg = ModelConfig::read(&path).unwrap();
        let mut source = GgufFile::open(&path).unwrap();
        let moe = MoeFfn::load(&mut source, &cfg, 1).unwrap();
        let shared = Mlp::load(&mut source, "blk.1", "_shexp", false).unwrap();
        let bank = bank(&path, 1..2, 0..cfg.expert_count as u32);
        let gate = source
            .tensor("blk.1.ffn_gate_inp.weight")
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap();
        let bias: Vec<f32> = source
            .tensor("blk.1.exp_probs_b.bias")
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap()
            .to_vec1()
            .unwrap();
        let Routing::SigmoidBias { scale, normalize } = cfg.routing else {
            panic!("{:?}", cfg.routing);
        };
        drop(source);
        let _ = std::fs::remove_file(&path);

        let x = rows(3, TINY_HIDDEN, 5);
        let got = moe
            .forward(&x.unsqueeze(0).unwrap(), &bank, &NoExperts)
            .unwrap()
            .squeeze(0)
            .unwrap();
        for r in 0..3 {
            let row = x.narrow(0, r, 1).unwrap();
            let logits: Vec<f32> = gate
                .matmul(&row.t().unwrap())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let mut want = vec![0f32; TINY_HIDDEN];
            for (e, w) in sigmoid_top_k(
                &logits,
                Some(&bias),
                cfg.expert_used_count,
                normalize,
                scale,
            ) {
                let out = bank.compute(1, vec![(e, row.clone())]).unwrap().remove(0);
                let out: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
                for (d, o) in want.iter_mut().zip(out) {
                    *d += w * o;
                }
            }
            let extra: Vec<f32> = shared
                .forward(&row.unsqueeze(0).unwrap())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            assert!(extra.iter().any(|v| v.abs() > 1e-3), "a zero shared expert");
            let have: Vec<f32> = got
                .narrow(0, r, 1)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            for ((h, w), s) in have.iter().zip(&want).zip(&extra) {
                assert!((h - (w + s)).abs() < 1e-5, "row {r}: {h} vs {}", w + s);
            }
        }
    }

    /// Hy3 names the router bias `exp_probs_b`, with no `.bias`: it loads from
    /// that name, and a file that has the old name is refused naming the tensor.
    #[test]
    fn hy_v3_router_bias_has_no_suffix() {
        use crate::testing::{TempFile, tiny_hy3_gguf, tiny_minicpm5_gguf};
        let hy3 = TempFile::new("moe-hy3", &tiny_hy3_gguf());
        let cfg = ModelConfig::read(&hy3.0).unwrap();
        assert!(cfg.bare_router_bias);
        let mut source = GgufFile::open(&hy3.0).unwrap();
        let loaded = MoeFfn::load(&mut source, &cfg, 1).unwrap();
        assert!(loaded.router.bias.is_some());

        let old = TempFile::new("moe-hy3-old", &tiny_minicpm5_gguf());
        let mut cfg = ModelConfig::read(&old.0).unwrap();
        cfg.bare_router_bias = true;
        let mut source = GgufFile::open(&old.0).unwrap();
        let err = MoeFfn::load(&mut source, &cfg, 1).err().unwrap();
        assert!(format!("{err:#}").contains("blk.1.exp_probs_b"), "{err:#}");
    }

    /// Qwen3.5 scales the shared expert of each position by a sigmoid of its
    /// own gate: the block's output minus the routed experts' is that.
    #[test]
    fn a_qwen35_block_gates_the_shared_expert() {
        let path =
            std::env::temp_dir().join(format!("iamule-moe-qwen35-{}.gguf", std::process::id()));
        std::fs::write(&path, crate::testing::tiny_qwen35_gguf()).unwrap();
        let cfg = ModelConfig::read(&path).unwrap();
        let mut source = GgufFile::open(&path).unwrap();
        let moe = MoeFfn::load(&mut source, &cfg, 0).unwrap();
        let shared = Mlp::load(&mut source, "blk.0", "_shexp", false).unwrap();
        let gate: Vec<f32> = source
            .tensor("blk.0.ffn_gate_inp_shexp.weight")
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap()
            .to_vec1()
            .unwrap();
        let bank = bank(&path, 0..1, 0..cfg.expert_count as u32);
        drop(source);
        let _ = std::fs::remove_file(&path);
        assert!(moe.shared_gate.is_some());

        let ungated = MoeFfn {
            shared_gate: None,
            shared: None,
            ..moe.clone()
        };
        let x = rows(3, TINY_HIDDEN, 5).unsqueeze(0).unwrap();
        let both = moe.forward(&x, &bank, &NoExperts).unwrap();
        let routed = ungated.forward(&x, &bank, &NoExperts).unwrap();
        let extra = shared.forward(&x).unwrap();
        let rows_of = |t: &Tensor| -> Vec<Vec<f32>> { t.squeeze(0).unwrap().to_vec2().unwrap() };
        let (both, routed, extra, x) = (
            rows_of(&both),
            rows_of(&routed),
            rows_of(&extra),
            rows_of(&x),
        );
        for r in 0..3 {
            let logit: f32 = gate.iter().zip(&x[r]).map(|(g, x)| g * x).sum();
            let scale = 1.0 / (1.0 + (-logit).exp());
            assert!(scale > 0.01 && scale < 0.99, "a saturated gate: {scale}");
            for c in 0..TINY_HIDDEN {
                let want = routed[r][c] + scale * extra[r][c];
                assert!(
                    (both[r][c] - want).abs() < 1e-4,
                    "row {r}, column {c}: {} vs {want}",
                    both[r][c]
                );
            }
        }
    }

    #[test]
    fn a_qwen_router_is_unchanged() {
        let weights_t = rows(TINY_HIDDEN, TINY_EXPERTS as usize, 3);
        let router = Router {
            weights_t,
            top_k: 4,
            routing: Routing::Softmax { normalize: true },
            bias: None,
            expert_scale: None,
            logit_bias: None,
        };
        let x = rows(5, TINY_HIDDEN, 9);
        let logits = router.logits(&x).unwrap();
        let routes = router.route(&x).unwrap();
        assert_eq!(routes.len(), 5);
        for (l, got) in logits.iter().zip(&routes) {
            assert_eq!(got, &softmax_top_k(l, 4, true));
        }
    }

    #[test]
    fn a_tiny_expert_gives_a_row_the_same_bits_alone_or_in_a_batch() {
        let file = TinyFile::new("rows");
        let bank = bank(&file.0, 0..TINY_LAYERS, 0..TINY_EXPERTS);
        assert!(bank.has(1, TINY_EXPERTS - 1) && !bank.has(TINY_LAYERS, 0));
        assert!(bank.bytes() > 0);
        let batch = rows(8, TINY_HIDDEN, 7);
        for (layer, expert) in [(0, 0), (1, TINY_EXPERTS - 1)] {
            let all = bank.compute(layer, vec![(expert, batch.clone())]).unwrap();
            assert_eq!(all[0].dims(), batch.dims());
            for r in [1, 3, 7] {
                let one = batch.narrow(0, r, 1).unwrap();
                let alone = bank.compute(layer, vec![(expert, one)]).unwrap();
                assert_eq!(
                    bits(&alone[0]),
                    bits(&all[0].narrow(0, r, 1).unwrap()),
                    "layer {layer}, expert {expert}, row {r}"
                );
            }
        }
        let err = bank
            .compute(TINY_LAYERS, vec![(0, batch)])
            .unwrap_err()
            .to_string();
        assert!(err.contains("not held"), "{err}");
    }

    /// The same blocks compute the same bits whether their experts are all
    /// local, half elsewhere or all elsewhere, and ask for the ones they lack
    /// in at most one call per layer.
    #[test]
    fn tiny_experts_split_between_local_and_remote_give_the_same_bits() {
        let file = TinyFile::new("split");
        let tokens: Vec<u32> = (0..36).map(|i| (i * 7 + 3) % 32).collect();
        let hidden = embed(&file.0, &tokens);
        let layers = 0..TINY_LAYERS as usize;
        let half = TINY_EXPERTS / 2;

        let all_local = blocks(&file.0, layers.clone(), 0..TINY_EXPERTS);
        let want = run_calls(&all_local, &hidden, &NoExperts, &mut || {});

        let other_half = bank(&file.0, 0..TINY_LAYERS, half..TINY_EXPERTS);
        let remote = Recording::new(&other_half);
        let half_local = blocks(&file.0, layers.clone(), 0..half);
        let mut asked_any = false;
        let got = run_calls(&half_local, &hidden, &remote, &mut || {
            let calls = remote.take();
            check_calls(&calls, &(half..TINY_EXPERTS));
            asked_any |= !calls.is_empty();
        });
        assert!(asked_any, "the remote half was never used");
        assert!(got == want, "half local differs from all local");

        let everything = bank(&file.0, 0..TINY_LAYERS, 0..TINY_EXPERTS);
        let remote = Recording::new(&everything);
        let none_local = blocks(&file.0, layers, 0..0);
        let got = run_calls(&none_local, &hidden, &remote, &mut || {
            let calls = remote.take();
            check_calls(&calls, &(0..TINY_EXPERTS));
            let layers: Vec<u32> = calls.iter().map(|c| c.0).collect();
            assert_eq!(layers, (0..TINY_LAYERS).collect::<Vec<_>>());
        });
        assert!(got == want, "all remote differs from all local");

        // With no one to compute the missing experts, the call fails.
        let mut cache = half_local.new_cache();
        let err = half_local
            .forward(&hidden, 0, &mut cache, &NoExperts)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no experts available"), "{err}");
    }

    /// Local experts in the middle of the id range, the others remote: a
    /// position's outputs are still added in increasing expert id, not local
    /// ones first (which the splits above, local experts being a prefix,
    /// cannot tell apart).
    #[test]
    fn tiny_local_experts_in_the_middle_give_the_same_bits() {
        let file = TinyFile::new("middle");
        let tokens: Vec<u32> = (0..36).map(|i| (i * 5 + 1) % 32).collect();
        let hidden = embed(&file.0, &tokens);
        let layers = 0..TINY_LAYERS as usize;
        let want = run_calls(
            &blocks(&file.0, layers.clone(), 0..TINY_EXPERTS),
            &hidden,
            &NoExperts,
            &mut || {},
        );

        let middle = 2..6;
        let everything = bank(&file.0, 0..TINY_LAYERS, 0..TINY_EXPERTS);
        let remote = Recording::new(&everything);
        let stage = blocks(&file.0, layers, middle.clone());
        let mut asked_any = false;
        let got = run_calls(&stage, &hidden, &remote, &mut || {
            let calls = remote.take();
            for (_, experts) in &calls {
                assert!(experts.iter().all(|e| !middle.contains(e)), "{calls:?}");
            }
            asked_any |= !calls.is_empty();
        });
        assert!(asked_any, "no expert was asked for");
        assert!(got == want, "middle experts local differs from all local");
    }

    /// An `ExpertCompute` that fails unless every row it is asked for is on
    /// the CPU, and records that it was asked at all.
    struct OnCpuRows<'a> {
        inner: &'a dyn ExpertCompute,
        used: Mutex<bool>,
    }

    impl<'a> OnCpuRows<'a> {
        fn new(inner: &'a dyn ExpertCompute) -> Self {
            Self {
                inner,
                used: Mutex::new(false),
            }
        }

        fn used(&self) -> bool {
            *self.used.lock().unwrap()
        }
    }

    impl ExpertCompute for OnCpuRows<'_> {
        fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
            assert!(
                work.iter().all(|(_, rows)| rows.device().is_cpu()),
                "experts were asked for rows off the CPU"
            );
            *self.used.lock().unwrap() = true;
            self.inner.compute(layer, work)
        }
    }

    #[test]
    fn the_experts_asked_for_come_on_the_cpu() {
        let file = TinyFile::new("cpu-rows");
        let tokens: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % 32).collect();
        let hidden = embed(&file.0, &tokens);
        let half = TINY_EXPERTS / 2;
        let other = bank(&file.0, 0..TINY_LAYERS, half..TINY_EXPERTS);
        let remote = OnCpuRows::new(&other);
        let stage = blocks(&file.0, 0..TINY_LAYERS as usize, 0..half);
        let mut cache = stage.new_cache();
        stage.forward(&hidden, 0, &mut cache, &remote).unwrap();
        assert!(remote.used(), "no expert was asked for");
    }

    /// A position gets the same bits however the tokens are split into calls:
    /// speculative decoding verifies in one call what plain decoding feeds a
    /// token at a time.
    #[test]
    fn tiny_moe_position_is_computed_the_same_however_tokens_are_batched() {
        let file = TinyFile::new("batched");
        let tokens: Vec<u32> = (0..12).map(|i| (i * 11 + 2) % 32).collect();
        let stage = blocks(&file.0, 0..TINY_LAYERS as usize, 0..TINY_EXPERTS);
        same_bits_however_batched(&stage, &embed(&file.0, &tokens));
    }

    /// 12 positions in one call, in 12 calls of one and in calls of 3 and 9:
    /// every position's output has the same bits.
    fn same_bits_however_batched(stage: &Stage, hidden: &Tensor) {
        let run = |chunks: &[usize]| -> Vec<Vec<u32>> {
            let mut cache = stage.new_cache();
            let mut at = 0;
            let mut rows = Vec::new();
            for &len in chunks {
                let h = hidden.narrow(1, at, len).unwrap();
                let out = stage.forward(&h, at, &mut cache, &NoExperts).unwrap();
                for r in 0..len {
                    rows.push(bits(&out.narrow(1, r, 1).unwrap()));
                }
                at += len;
            }
            rows
        };
        let one_call = run(&[12]);
        assert!(
            run(&[1; 12]) == one_call,
            "12 calls of 1 differ from one call"
        );
        assert!(run(&[3, 9]) == one_call, "3 + 9 differs from one call");
    }

    /// The same on the real model, whose router (2048 × 128 in f32) is where
    /// the batch shape changes a matmul's rounding.
    #[test]
    #[ignore = "needs IAMULE_TEST_MOE (a Qwen3-MoE GGUF)"]
    fn moe_position_is_computed_the_same_however_tokens_are_batched() {
        let path = moe_path();
        let cfg = ModelConfig::read(&path).unwrap();
        let stage = blocks(&path, 0..cfg.num_layers, 0..cfg.expert_count as u32);
        same_bits_however_batched(&stage, &embed(&path, PROMPTS[3]));
    }

    #[test]
    fn a_stage_holds_only_experts_the_model_has() {
        let file = TinyFile::new("spec");
        let cfg = ModelConfig::read(&file.0).unwrap();
        assert_eq!(StageSpec::full(&cfg).experts, 0..TINY_EXPERTS);
        let spec = StageSpec {
            experts: 0..TINY_EXPERTS + 1,
            ..StageSpec::full(&cfg)
        };
        let mut source = GgufFile::open(&file.0).unwrap();
        assert!(Stage::load(&mut source, spec, &Device::Cpu).is_err());

        // A whole stage needs no one else's experts to warm up or predict; a
        // partial one still warms up.
        let mut whole = load(&file.0, StageSpec::full(&cfg));
        whole.warm_up(None).unwrap();
        blocks(&file.0, 0..TINY_LAYERS as usize, 0..1)
            .warm_up(None)
            .unwrap();
        // A cancelled bank stops before the first expert runs.
        let cancel = AtomicBool::new(true);
        let held = bank(&file.0, 0..TINY_LAYERS, 0..TINY_EXPERTS);
        assert_eq!(
            held.warm_up(TINY_HIDDEN, &Device::Cpu, Some(&cancel))
                .unwrap_err()
                .to_string(),
            "cancelled"
        );
        // Cancelled after the first expert: the rest do not run.
        let cancel = AtomicBool::new(false);
        let mut ran = 0;
        let err = held
            .warm_up_each(TINY_HIDDEN, &Device::Cpu, Some(&cancel), || {
                ran += 1;
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            })
            .unwrap_err();
        assert_eq!(err.to_string(), "cancelled");
        assert_eq!(ran, 1);
        let next = block_on(whole.argmax(&[1, 2, 3], 0)).unwrap();
        assert_eq!(next.len(), 3);
    }

    fn block_on<F: Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(f)
    }

    // ---- The real model (by default, a 4-layer cut of Qwen3-30B-A3B) ----

    fn moe_path() -> PathBuf {
        std::env::var_os("IAMULE_TEST_MOE").map_or_else(
            || {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../models/Qwen3-30B-A3B-first4.gguf")
            },
            PathBuf::from,
        )
    }

    /// Token ids of four prompts; the last one is longer than `ROWWISE_MAX`.
    const PROMPTS: [&[u32]; 4] = [
        &[785, 6722, 315, 9625, 374],
        &[9707, 11, 847, 829, 374, 1207, 16948, 13, 358],
        &[
            785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856, 374,
        ],
        &[
            641, 279, 7167, 11, 4228, 3465, 279, 22541, 323, 279, 9393, 13, 4695, 279, 9393, 572,
            2041, 1352, 323, 4287,
        ],
    ];

    #[test]
    #[ignore = "needs IAMULE_TEST_MOE (a Qwen3-MoE GGUF)"]
    fn an_expert_gives_a_row_the_same_bits_alone_or_in_a_batch() {
        let path = moe_path();
        let cfg = ModelConfig::read(&path).unwrap();
        let last_layer = cfg.num_layers as u32 - 1;
        let last_expert = cfg.expert_count as u32 - 1;
        let pieces = [(0, 0), (1, 64), (last_layer, last_expert)];
        let mut source = GgufFile::open(&path).unwrap();
        let bank = ExpertBank::load(&mut source, pieces, &Device::Cpu).unwrap();
        for (layer, expert) in pieces {
            let batch = rows(8, cfg.hidden_size, u64::from(layer * 1000 + expert));
            let all = bank.compute(layer, vec![(expert, batch.clone())]).unwrap();
            let row = |t: &Tensor, r: usize| -> Vec<f32> {
                t.narrow(0, r, 1)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1()
                    .unwrap()
            };
            for r in [1, 3, 7] {
                let one = batch.narrow(0, r, 1).unwrap();
                let alone = bank.compute(layer, vec![(expert, one)]).unwrap();
                assert_eq!(
                    row(&alone[0], 0),
                    row(&all[0], r),
                    "layer {layer}, expert {expert}, row {r}"
                );
            }
            // Other batch sizes up to 16 rows (see `Expert::forward`).
            let more = Tensor::cat(&[batch.clone(), rows(8, cfg.hidden_size, 9)], 0).unwrap();
            for n in [2, 16] {
                let out = bank
                    .compute(layer, vec![(expert, more.narrow(0, 0, n).unwrap())])
                    .unwrap();
                assert_eq!(row(&out[0], 1), row(&all[0], 1), "batch of {n}");
            }
        }
    }

    #[test]
    #[ignore = "needs IAMULE_TEST_MOE (a Qwen3-MoE GGUF)"]
    fn experts_split_between_local_and_remote_give_the_same_bits() {
        let path = moe_path();
        let cfg = ModelConfig::read(&path).unwrap();
        let n = cfg.expert_count as u32;
        let tokens: Vec<u32> = PROMPTS.concat().into_iter().take(36).collect();
        let hidden = embed(&path, &tokens);
        // One stage at a time: memory is short.
        let want = {
            let all = blocks(&path, 0..cfg.num_layers, 0..n);
            run_calls(&all, &hidden, &NoExperts, &mut || {})
        };
        let half = blocks(&path, 0..cfg.num_layers, 0..n / 2);
        let other = bank(&path, 0..cfg.num_layers as u32, n / 2..n);
        let remote = Recording::new(&other);
        let mut asked_any = false;
        let got = run_calls(&half, &hidden, &remote, &mut || {
            let calls = remote.take();
            check_calls(&calls, &(n / 2..n));
            asked_any |= !calls.is_empty();
        });
        assert!(asked_any, "the remote half was never used");
        assert!(got == want, "the split stage differs from the whole one");
    }

    /// Our whole stage (all experts local) against an independent forward
    /// pass made of candle's own parts (see `crate::candle_reference`), on the logits after
    /// the last position of four prompts.
    #[test]
    #[ignore = "needs IAMULE_TEST_MOE (a Qwen3-MoE GGUF)"]
    fn moe_stage_matches_candle_reference() {
        let path = moe_path();
        let cfg = ModelConfig::read(&path).unwrap();
        // One model at a time: memory is short.
        let ours: Vec<Vec<f32>> = {
            let stage = load(&path, StageSpec::full(&cfg));
            PROMPTS
                .iter()
                .map(|p| {
                    let mut cache = stage.new_cache();
                    let h = stage.embed(p).unwrap();
                    let h = stage.forward(&h, 0, &mut cache, &NoExperts).unwrap();
                    let logits = stage.logits(&h).unwrap();
                    let last = logits.dim(1).unwrap() - 1;
                    logits
                        .narrow(1, last, 1)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1()
                        .unwrap()
                })
                .collect()
        };
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        for (experts, tolerance) in [
            (
                crate::candle_reference::Experts::Quantized,
                TOLERANCE_QUANTIZED,
            ),
            (crate::candle_reference::Experts::F32, TOLERANCE_F32),
        ] {
            let theirs = crate::candle_reference::last_logits(&path, &PROMPTS, experts);
            let mut worst = 0f32;
            for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
                let diff = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                let scale = b.iter().map(|x| x.abs()).fold(0f32, f32::max);
                let mut sorted = b.clone();
                sorted.sort_by(|x, y| y.total_cmp(x));
                println!(
                    "{experts:?} experts, prompt {i} ({} tokens): argmax ours {} reference {}, \
                     max |diff| {diff:.5}, max |logit| {scale:.3}, reference top-2 margin {:.4}",
                    PROMPTS[i].len(),
                    argmax(a),
                    argmax(b),
                    sorted[0] - sorted[1]
                );
                assert_eq!(argmax(a), argmax(b), "{experts:?} experts, prompt {i}");
                worst = worst.max(diff);
            }
            assert!(
                worst < tolerance,
                "{experts:?} experts: max |diff| {worst} >= {tolerance}"
            );
        }
    }

    /// Largest differences accepted between our logits and the reference's.
    ///
    /// The two passes differ by rounding noise only (the attention sums in
    /// another order; f32 experts skip the Q8_K quantization of activations).
    /// That noise is not uniform: when an activation sits on a Q8_K rounding
    /// boundary, 1e-7 of noise moves it a whole quantization step, and the
    /// residual stream (|x| up to ~900 by layer 3 of Qwen3-30B-A3B) carries
    /// the jump on. Observed on the 4-layer cut (logits up to ~21): at most
    /// 0.36 with quantized experts (1e-5 on the prompts with no such jump;
    /// every routing decision equal but one near tie, gap 7.6e-7, that cannot
    /// reach the last position) and 0.57 with f32 experts. Dropping the
    /// renormalization of the routing weights gives 6.0 and a wrong argmax.
    const TOLERANCE_QUANTIZED: f32 = 1.0;
    const TOLERANCE_F32: f32 = 1.5;

    // ---- Reusing what a stage already holds ----

    /// A source that refuses every tensor `allowed` rejects, and records the
    /// names (and experts) it hands out.
    struct Guarded<'a> {
        inner: GgufFile,
        allowed: &'a dyn Fn(&str, Option<u32>) -> bool,
        read: Vec<(String, Option<u32>)>,
    }

    impl TensorSource for Guarded<'_> {
        fn tensor(&mut self, name: &str) -> Result<candle_core::quantized::QTensor> {
            ensure!((self.allowed)(name, None), "{name} should not be read");
            self.read.push((name.to_string(), None));
            self.inner.tensor(name)
        }

        fn expert(&mut self, name: &str, expert: u32) -> Result<candle_core::quantized::QTensor> {
            ensure!(
                (self.allowed)(name, Some(expert)),
                "expert {expert} of {name} should not be read"
            );
            self.read.push((name.to_string(), Some(expert)));
            self.inner.expert(name, expert)
        }

        fn metadata(
            &self,
        ) -> &std::collections::HashMap<String, candle_core::quantized::gguf_file::Value> {
            self.inner.metadata()
        }
    }

    fn reuse(
        path: &Path,
        spec: StageSpec,
        from: &Stage,
        allowed: &dyn Fn(&str, Option<u32>) -> bool,
    ) -> (Stage, Vec<(String, Option<u32>)>) {
        let mut source = Guarded {
            inner: GgufFile::open(path).unwrap(),
            allowed,
            read: Vec::new(),
        };
        let stage = Stage::load_reusing(&mut source, spec, &Device::Cpu, Some(from)).unwrap();
        (stage, source.read)
    }

    /// A smaller stage made from a bigger one reads nothing, and a bigger one
    /// made from a smaller one reads only what the smaller one lacks; both
    /// compute the bits of a stage loaded afresh.
    #[test]
    fn a_stage_reuses_the_weights_it_already_holds() {
        let file = TinyFile::new("reuse");
        let path = &file.0;
        let hidden = embed(
            path,
            &[
                3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3, 8, 3,
                2, 7, 9, 5, 0, 2, 8, 8,
            ],
        );
        let everything = bank(path, 0..TINY_LAYERS, 0..TINY_EXPERTS);
        let spec = |layers: Range<usize>, experts: Range<u32>| StageSpec {
            layers,
            embed: false,
            head: false,
            experts,
        };

        let whole = blocks(path, 0..TINY_LAYERS as usize, 0..TINY_EXPERTS);
        let nothing = |_: &str, _: Option<u32>| false;
        let (small, read) = reuse(path, spec(1..2, 2..6), &whole, &nothing);
        assert!(read.is_empty(), "{read:?}");
        assert_eq!(small.spec(), &spec(1..2, 2..6));
        assert!(
            small.experts().has(1, 2) && !small.experts().has(1, 6) && !small.experts().has(0, 2)
        );
        let fresh = blocks(path, 1..2, 2..6);
        assert_eq!(small.experts().bytes(), fresh.experts().bytes());
        let h1 = layer_0(path, &hidden);
        assert!(
            run_calls(&small, &h1, &everything, &mut || ())
                == run_calls(&fresh, &h1, &everything, &mut || ()),
            "the reused stage differs from a fresh one"
        );

        // Growing back: layer 0's trunk and every expert but 2..6 of layer 1
        // are new; nothing else is read again.
        let only_new = |name: &str, expert: Option<u32>| match expert {
            Some(e) => name.starts_with("blk.0.") || !(2..6).contains(&e),
            None => name.starts_with("blk.0."),
        };
        let (grown, read) = reuse(path, spec(0..2, 0..TINY_EXPERTS), &small, &only_new);
        assert!(!read.is_empty());
        assert!(
            read.iter()
                .any(|(n, e)| n.starts_with("blk.1.") && *e == Some(7)),
            "{read:?}"
        );
        assert_eq!(grown.experts().bytes(), whole.experts().bytes());
        assert!(
            run_calls(&grown, &hidden, &NoExperts, &mut || ())
                == run_calls(&whole, &hidden, &NoExperts, &mut || ()),
            "the grown stage differs from a fresh one"
        );
    }

    /// Layer 0 of the tiny model on `hidden`: the input of layer 1.
    fn layer_0(path: &Path, hidden: &Tensor) -> Tensor {
        let first = blocks(path, 0..1, 0..TINY_EXPERTS);
        first
            .forward(hidden, 0, &mut first.new_cache(), &NoExperts)
            .unwrap()
    }

    #[test]
    fn a_bank_reuses_the_experts_other_banks_hold() {
        let file = TinyFile::new("bank-reuse");
        let path = &file.0;
        let a = bank(path, 0..1, 0..4);
        let b = bank(path, 1..2, 4..8);
        let mut source = Guarded {
            inner: GgufFile::open(path).unwrap(),
            allowed: &|name, expert| name.starts_with("blk.1.") && expert == Some(0),
            read: Vec::new(),
        };
        let pieces = [(0, 1), (0, 3), (1, 5), (1, 0)];
        let got = ExpertBank::load_reusing(&mut source, pieces, &Device::Cpu, &[&a, &b]).unwrap();
        assert_eq!(
            source.read.len(),
            3,
            "only expert 0 of layer 1: {:?}",
            source.read
        );
        for (l, e) in pieces {
            assert!(got.has(l, e));
        }
        assert!(!got.has(0, 0) && !got.has(1, 4));
        let want = {
            let mut s = GgufFile::open(path).unwrap();
            ExpertBank::load(&mut s, pieces, &Device::Cpu).unwrap()
        };
        assert_eq!(got.bytes(), want.bytes());
        let x = rows(3, TINY_HIDDEN, 11);
        for (l, e) in pieces {
            let one = got.compute(l, vec![(e, x.clone())]).unwrap();
            let two = want.compute(l, vec![(e, x.clone())]).unwrap();
            assert_eq!(bits(&one[0]), bits(&two[0]));
        }
    }

    /// Every expert of the tiny model, loaded onto the GPU straight from the file (the
    /// bank moves them there), computes what it does on the CPU within the tolerance,
    /// on the GPU, and warms up there.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_tiny_expert_bank_on_the_gpu_computes_as_on_the_cpu() {
        use crate::testing::{GPU_PART_TOLERANCE, relative_gap};
        let gpu = crate::testing::gpu();
        let file = TinyFile::new("gpu-bank");
        let pieces: Vec<(u32, u32)> = (0..TINY_LAYERS)
            .flat_map(|l| (0..TINY_EXPERTS).map(move |e| (l, e)))
            .collect();
        let on_gpu = ExpertBank::load(&mut GgufFile::open(&file.0).unwrap(), pieces, &gpu).unwrap();
        let on_cpu = bank(&file.0, 0..TINY_LAYERS, 0..TINY_EXPERTS);
        assert_eq!(
            on_gpu.warm_up(TINY_HIDDEN, &gpu, None).unwrap(),
            (TINY_LAYERS * TINY_EXPERTS) as usize
        );
        let x = rows(8, TINY_HIDDEN, 7);
        for (layer, expert) in [(0, 0), (1, TINY_EXPERTS - 1)] {
            let want = on_cpu
                .compute(layer, vec![(expert, x.clone())])
                .unwrap()
                .remove(0);
            let got = on_gpu
                .compute(layer, vec![(expert, x.to_device(&gpu).unwrap())])
                .unwrap()
                .remove(0);
            assert!(got.device().is_cuda(), "computed off the GPU");
            let gap = relative_gap(&want, &got);
            println!("layer {layer}, expert {expert}: relative gap {gap}");
            assert!(
                gap < GPU_PART_TOLERANCE,
                "layer {layer}, expert {expert}: {gap}"
            );
        }
    }

    /// The MoE block of the tiny GLM model (router with a bias, shared expert) on the
    /// GPU routes every row to the experts it goes to on the CPU, weighed alike, and
    /// gives its output within the tolerance.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_tiny_glm_moe_block_on_the_gpu_routes_and_computes_as_on_the_cpu() {
        use crate::source::OnDevice;
        use crate::testing::{GPU_PART_TOLERANCE, TempFile, relative_gap, tiny_mla_gguf};
        let gpu = crate::testing::gpu();
        let file = TempFile::new("moe-glm-gpu", &tiny_mla_gguf());
        let cfg = ModelConfig::read(&file.0).unwrap();
        let on = |device: &Device| {
            let mut gguf = GgufFile::open(&file.0).unwrap();
            let mut source = OnDevice {
                inner: &mut gguf,
                device,
            };
            let moe = MoeFfn::load(&mut source, &cfg, 1).unwrap();
            let pieces = (0..cfg.expert_count as u32).map(|e| (1, e));
            let bank = ExpertBank::load(&mut source, pieces, device).unwrap();
            (moe, bank)
        };
        let ((cpu_moe, cpu_bank), (gpu_moe, gpu_bank)) = (on(&Device::Cpu), on(&gpu));
        let x = rows(3, TINY_HIDDEN, 5);
        let x_gpu = x.to_device(&gpu).unwrap();
        let ids = |r: &[(u32, f32)]| r.iter().map(|e| e.0).collect::<Vec<_>>();
        let (want, got) = (
            cpu_moe.router.route(&x).unwrap(),
            gpu_moe.router.route(&x_gpu).unwrap(),
        );
        for (w, g) in want.iter().zip(&got) {
            assert_eq!(ids(w), ids(g), "other experts on the GPU");
            for (a, b) in w.iter().zip(g) {
                assert!((a.1 - b.1).abs() < 1e-4, "{w:?} against {g:?}");
            }
        }
        let want = cpu_moe
            .forward(&x.unsqueeze(0).unwrap(), &cpu_bank, &NoExperts)
            .unwrap();
        let got = gpu_moe
            .forward(&x_gpu.unsqueeze(0).unwrap(), &gpu_bank, &NoExperts)
            .unwrap();
        assert!(got.device().is_cuda(), "computed off the GPU");
        let gap = relative_gap(&want, &got);
        println!("relative gap {gap}");
        assert!(gap < GPU_PART_TOLERANCE, "{gap}");
    }

    /// An expert helper that, on being asked, gives another thread the GPU's
    /// turn for a small calculation and waits for it. It only gets the turn if
    /// the stage let go of it while asking.
    #[cfg(feature = "cuda")]
    struct GpuTurnProbe<'a> {
        gpu: Device,
        inner: &'a dyn ExpertCompute,
    }

    #[cfg(feature = "cuda")]
    impl ExpertCompute for GpuTurnProbe<'_> {
        fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>> {
            use std::sync::mpsc;
            use std::time::Duration;

            use crate::source::computing_on;

            assert!(
                work.iter().all(|(_, rows)| rows.device().is_cpu()),
                "experts were asked for rows off the CPU"
            );
            let (done_tx, done_rx) = mpsc::channel();
            let gpu = self.gpu.clone();
            std::thread::spawn(move || {
                let result = computing_on(&gpu, || -> Result<Vec<f32>> {
                    let t =
                        Tensor::ones((2, 2), candle_core::DType::F32, &gpu)?.affine(2.0, 1.0)?;
                    let values: Vec<f32> = t.flatten_all()?.to_vec1()?;
                    Ok(values)
                });
                done_tx.send(result).unwrap();
            });
            let values = done_rx
                .recv_timeout(Duration::from_secs(10))
                .map_err(|e| anyhow::anyhow!("the GPU turn was not free: {e}"))??;
            assert_eq!(values, vec![3.0; 4], "the other thread did not compute");
            self.inner.compute(layer, work)
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_tiny_moe_stage_on_the_gpu_asks_off_the_gpu_turn() {
        use crate::source::computing_on;
        use crate::testing::{GPU_PART_TOLERANCE, relative_gap};

        let gpu = crate::testing::gpu();
        let file = TinyFile::new("gpu-off-turn");
        let half = TINY_EXPERTS / 2;
        let spec = StageSpec {
            layers: 0..TINY_LAYERS as usize,
            embed: false,
            head: false,
            experts: 0..half,
        };
        let stage = Stage::load(&mut GgufFile::open(&file.0).unwrap(), spec, &gpu).unwrap();
        let other = bank(&file.0, 0..TINY_LAYERS, half..TINY_EXPERTS);
        let probe = GpuTurnProbe {
            gpu: gpu.clone(),
            inner: &other,
        };
        let tokens: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % 32).collect();
        let hidden = embed(&file.0, &tokens);
        let want = {
            let cpu = blocks(&file.0, 0..TINY_LAYERS as usize, 0..half);
            let mut cache = cpu.new_cache();
            cpu.forward(&hidden, 0, &mut cache, &other).unwrap()
        };
        let got = computing_on(&gpu, || {
            let mut cache = stage.new_cache();
            stage
                .forward(&hidden.to_device(&gpu).unwrap(), 0, &mut cache, &probe)
                .unwrap()
        });
        assert!(got.device().is_cuda(), "computed off the GPU");
        let gap = relative_gap(&want, &got);
        println!("relative gap {gap}");
        assert!(gap < GPU_PART_TOLERANCE, "{gap}");
    }

    /// The tiny `gemma4` MoE model in a file of its own.
    fn gemma_file(tag: &str) -> crate::testing::TempFile {
        crate::testing::TempFile::new(tag, &crate::testing::tiny_gemma4_moe_gguf())
    }

    #[test]
    fn a_fused_expert_equals_its_gate_and_up_halves() {
        let file = gemma_file("moe-fused");
        let mut source = GgufFile::open(&file.0).unwrap();
        let (expert, _) = Expert::load(&mut source, 0, 1).unwrap();
        let x = rows(3, 16, 4);
        let got = expert.forward(&x).unwrap();
        // By hand: rows [..32] of the fused tensor are the gate, [32..] the up.
        let mut dense = |name: &str| {
            source
                .expert(name, 1)
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap()
        };
        let both = dense("blk.0.ffn_gate_up_exps.weight"); // (64, 16)
        let (gate, up) = (
            both.narrow(0, 0, 32).unwrap(),
            both.narrow(0, 32, 32).unwrap(),
        );
        let down = dense("blk.0.ffn_down_exps.weight"); // (16, 32), Q5_1
        let act = x.matmul(&gate.t().unwrap()).unwrap().gelu().unwrap();
        let want = (act * x.matmul(&up.t().unwrap()).unwrap())
            .unwrap()
            .matmul(&down.t().unwrap())
            .unwrap();
        // The quantized product also rounds the activations to 8 bits.
        assert!(crate::testing::relative_gap(&want, &got) < 3e-2);
    }

    /// A `nemotron_h_moe` expert has no gate: its output is down(relu(up(x))²).
    #[test]
    fn a_relu2_expert_has_no_gate_and_squares_the_relu() {
        let file =
            crate::testing::TempFile::new("moe-relu2", &crate::testing::tiny_nemotron_h_gguf());
        let mut source = GgufFile::open(&file.0).unwrap();
        // Layer 1 of the tiny model is a MoE one.
        let (expert, _) = Expert::load(&mut source, 1, 0).unwrap();
        let GateUp::UpOnly(up) = &expert.gate_up else {
            panic!("a nemotron_h_moe expert has no gate");
        };
        let x = rows(3, TINY_HIDDEN, 4);
        let got = expert.forward(&x).unwrap();
        let u = up.forward(&x.unsqueeze(0).unwrap()).unwrap();
        let want = expert
            .down
            .forward(&u.relu().unwrap().sqr().unwrap())
            .unwrap()
            .squeeze(0)
            .unwrap();
        assert_eq!(bits(&want), bits(&got));
    }

    #[test]
    fn an_expert_served_alone_matches_the_one_inside_the_stage() {
        let file = gemma_file("moe-remote");
        let cfg = ModelConfig::read(&file.0).unwrap();
        let whole = load(&file.0, StageSpec::full(&cfg));
        let part = load(
            &file.0,
            StageSpec {
                layers: 0..6,
                embed: true,
                head: true,
                experts: 0..2,
            },
        );
        let rest = bank(&file.0, 0..6, 2..4);
        let tokens = [3u32, 1, 4, 1, 5];
        let run = |stage: &Stage, remote: &dyn ExpertCompute| {
            let h = stage.embed(&tokens).unwrap();
            bits(
                &stage
                    .forward(&h, 0, &mut stage.new_cache(), remote)
                    .unwrap(),
            )
        };
        assert_eq!(run(&whole, &NoExperts), run(&part, &rest));
    }

    fn router(scale: Option<Vec<f32>>) -> Router {
        Router {
            weights_t: rows(16, 4, 6),
            top_k: 2,
            routing: Routing::Softmax { normalize: true },
            bias: None,
            expert_scale: scale,
            logit_bias: None,
        }
    }

    #[test]
    fn the_per_expert_scale_weighs_each_expert_output() {
        let x = rows(3, 16, 8);
        let plain = router(None).route(&x).unwrap();
        let scaled = router(Some(vec![2.0, 3.0, 5.0, 7.0])).route(&x).unwrap();
        for (a, b) in plain.iter().flatten().zip(scaled.iter().flatten()) {
            assert_eq!(a.0, b.0);
            let factor = [2.0, 3.0, 5.0, 7.0][a.0 as usize];
            assert_eq!(b.1, a.1 * factor);
        }
    }

    #[test]
    fn gemma4_routes_with_a_softmax_over_every_expert_then_renormalizes_the_top() {
        let x = rows(2, 16, 10);
        let r = router(None);
        for (logits, got) in r.logits(&x).unwrap().iter().zip(r.route(&x).unwrap()) {
            let max = logits.iter().copied().fold(f32::MIN, f32::max);
            let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
            let mut order: Vec<usize> = (0..4).collect();
            order.sort_by(|&a, &b| exps[b].total_cmp(&exps[a]));
            let top = [order[0], order[1]];
            let sum = exps[top[0]] + exps[top[1]];
            for (i, &e) in top.iter().enumerate() {
                assert_eq!(got[i].0 as usize, e);
                assert!((got[i].1 - exps[e] / sum).abs() < 1e-6);
            }
        }
    }

    // ---- MXFP4 weights (candle-core vendored type 39) ----

    fn dequantized_values(t: &QTensor) -> Vec<f32> {
        let t = t.dequantize(&Device::Cpu).unwrap();
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    /// One block by hand: exponent byte 129 is a half-scale of 2 (2^(129-128)),
    /// nibble 1 is +1, nibble 7 is +12, nibble 9 is -1. Low nibbles fill the
    /// first half of the block and high nibbles the second.
    #[test]
    fn an_mxfp4_block_decodes_like_ggml() {
        let mut raw = vec![0u8; 17];
        raw[0] = 129;
        raw[1] = 0x71; // low nibble 1 -> value 0, high nibble 7 -> value 16
        raw[2] = 0x09; // low nibble 9 -> value 1
        let t = qtensor_from_ggml(GgmlDType::Mxfp4, &raw, vec![1, 32], &Device::Cpu).unwrap();
        let ys = dequantized_values(&t);
        assert_eq!(ys[0], 2.0);
        assert_eq!(ys[16], 24.0);
        assert_eq!(ys[1], -2.0);
        assert!(ys[2..16].iter().chain(&ys[17..]).all(|v| *v == 0.0));
    }

    /// Exponent bytes 0 and 1 are the two denormal half-scales, 2^-128 and 2^-127.
    #[test]
    fn the_smallest_mxfp4_exponents_are_denormal() {
        for (e, want) in [(0u8, 0x0020_0000u32), (1, 0x0040_0000)] {
            let mut raw = vec![0u8; 17];
            raw[0] = e;
            raw[1] = 0x01; // nibble 1 is +1
            let t = qtensor_from_ggml(GgmlDType::Mxfp4, &raw, vec![1, 32], &Device::Cpu).unwrap();
            assert_eq!(dequantized_values(&t)[0].to_bits(), want, "exponent {e}");
        }
    }

    #[test]
    fn mxfp4_round_trips_what_it_can_represent() {
        const E2M1: [f32; 16] = [
            0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
        ];
        for n in -3i32..=3 {
            let half_scale = 0.5 * 2f32.powi(n);
            let xs: Vec<f32> = (0..32).map(|i| E2M1[i % 16] * half_scale).collect();
            let t = Tensor::from_vec(xs.clone(), (1, 32), &Device::Cpu).unwrap();
            let q = QTensor::quantize(&t, GgmlDType::Mxfp4).unwrap();
            assert_eq!(dequantized_values(&q), xs, "scale 2^{n}");
        }
    }

    /// The OCP microscaling spec, not ggml's tables: element = E2M1 * 2^(e - 127),
    /// E2M1 = sign, two exponent bits, one mantissa bit; low nibbles are elements
    /// 0..16 of a block and high nibbles 16..32.
    fn spec_decode(block: &[u8]) -> [f32; 32] {
        let scale = 2f64.powi(block[0] as i32 - 127);
        let e2m1 = |nibble: u8| -> f64 {
            let (exp, man) = ((nibble >> 1) & 3, nibble & 1);
            let magnitude = if exp == 0 {
                man as f64 * 0.5
            } else {
                (1.0 + man as f64 * 0.5) * 2f64.powi(exp as i32 - 1)
            };
            if nibble & 8 == 0 {
                magnitude
            } else {
                -magnitude
            }
        };
        let mut out = [0f32; 32];
        for j in 0..16 {
            out[j] = (e2m1(block[1 + j] & 0x0F) * scale) as f32;
            out[j + 16] = (e2m1(block[1 + j] >> 4) * scale) as f32;
        }
        out
    }

    /// The first and last 4096 blocks of every expert tensor of a real gpt-oss
    /// GGUF decode like the spec says (bit for bit, but for the sign of zero).
    #[test]
    #[ignore = "needs IAMULE_TEST_GPT_OSS (a gpt-oss GGUF)"]
    fn mxfp4_matches_an_independent_decoder_on_real_weights() {
        use candle_core::quantized::gguf_file::Content;
        use std::io::{Read, Seek, SeekFrom};
        let path = std::env::var_os("IAMULE_TEST_GPT_OSS").map_or_else(
            || {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../models/gpt-oss-20b-first4.gguf")
            },
            PathBuf::from,
        );
        let mut file = std::fs::File::open(&path).unwrap();
        let content = Content::read(&mut file).unwrap();
        let (mut checked, mut blocks_checked) = (0, 0);
        for (name, info) in &content.tensor_infos {
            if info.ggml_dtype != GgmlDType::Mxfp4 {
                continue;
            }
            let total = info.shape.elem_count() / 32;
            let take = total.min(4096);
            for start in [0, total - take] {
                let mut raw = vec![0u8; take * 17];
                let at = content.tensor_data_offset + info.offset + (start * 17) as u64;
                file.seek(SeekFrom::Start(at)).unwrap();
                file.read_exact(&mut raw).unwrap();
                let t = qtensor_from_ggml(GgmlDType::Mxfp4, &raw, vec![1, take * 32], &Device::Cpu)
                    .unwrap();
                let ours = dequantized_values(&t);
                let spec: Vec<f32> = raw.chunks(17).flat_map(spec_decode).collect();
                assert_eq!(ours.len(), spec.len(), "{name}");
                for (i, (a, b)) in ours.iter().zip(&spec).enumerate() {
                    // Nibble 8 is -0 in the spec and +0 in ggml's table: equal as numbers.
                    assert!(a == b, "{name} value {i}: {a} vs {b}");
                }
                blocks_checked += take;
            }
            checked += 1;
        }
        println!("{checked} MXFP4 tensors, {blocks_checked} blocks: equal values");
        assert!(checked > 0, "no MXFP4 tensor in {}", path.display());
    }

    fn mxfp4_weights() -> QTensor {
        let w = crate::testing::values(&[64, 96], 3, 1.0);
        QTensor::quantize(&w, GgmlDType::Mxfp4).unwrap()
    }

    /// A row gets the same bits alone or among fifteen others.
    #[test]
    fn an_mxfp4_matmul_gives_a_row_the_same_bits_alone_or_in_a_batch() {
        let mm = QMatMul::from_qtensor(mxfp4_weights()).unwrap();
        let batch = rows(16, 96, 7);
        let together = mm.forward(&batch).unwrap();
        for r in 0..16 {
            let alone = mm.forward(&batch.narrow(0, r, 1).unwrap()).unwrap();
            assert_eq!(
                bits(&alone),
                bits(&together.narrow(0, r, 1).unwrap()),
                "row {r}"
            );
        }
    }

    #[test]
    fn an_mxfp4_matmul_is_close_to_the_dequantized_one() {
        let q = mxfp4_weights();
        let w = q.dequantize(&Device::Cpu).unwrap();
        let x = rows(5, 96, 11);
        let want = x.matmul(&w.t().unwrap()).unwrap();
        let got = QMatMul::from_qtensor(q).unwrap().forward(&x).unwrap();
        let gap = crate::testing::relative_gap(&want, &got);
        assert!(gap < 0.01, "{gap}");
    }

    #[test]
    fn an_unknown_ggml_type_is_refused() {
        let err = GgmlDType::from_u32(41).unwrap_err().to_string();
        assert!(err.contains("unknown dtype for tensor 41"), "{err}");
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// The AVX2 routine adds the same integers as the scalar one; only the final
    /// float sums are ordered differently.
    #[test]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn the_mxfp4_simd_dot_matches_the_scalar_one() {
        use candle_core::quantized::GgmlType;
        use candle_core::quantized::k_quants::BlockQ8_0;
        use candle_core::quantized::mxfp4::{BlockMxfp4, vec_dot_avx2};
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let xs: Vec<BlockMxfp4> = (0..90)
            .map(|_| {
                let mut qs = [0u8; 16];
                qs.iter_mut()
                    .for_each(|b| *b = (xorshift(&mut s) >> 32) as u8);
                BlockMxfp4 {
                    e: 110 + (xorshift(&mut s) % 21) as u8,
                    qs,
                }
            })
            .collect();
        let floats: Vec<f32> = (0..90 * 32)
            .map(|_| ((xorshift(&mut s) >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 3.0)
            .collect();
        let mut ys = vec![BlockQ8_0::zeros(); 90];
        BlockQ8_0::from_float(&floats, &mut ys);
        let scalar = BlockMxfp4::vec_dot_unopt(90 * 32, &xs, &ys);
        let simd = unsafe { vec_dot_avx2(90 * 32, &xs, &ys) };
        assert!(
            (simd - scalar).abs() <= 1e-4 * scalar.abs(),
            "{simd} vs {scalar}"
        );
    }

    // ---- gpt-oss ----

    fn gpt_oss_file(tag: &str) -> crate::testing::TempFile {
        crate::testing::TempFile::new(
            &format!("gptoss-{tag}"),
            &crate::testing::tiny_gpt_oss_gguf(),
        )
    }

    /// Rows 3 and -9 through the gate, 2 and 20 through the up path:
    /// min(g, 7) * sigmoid(1.702 * min(g, 7)) * (clamp(u, -7, 7) + 1).
    #[test]
    fn the_openai_swiglu_clamps_gate_and_up() {
        let out = crate::stage::swiglu_oai_values(&[3.0, -9.0, 9.0], &[2.0, 20.0, -20.0]);
        let glu = |g: f32| g / (1.0 + (-1.702 * g).exp());
        assert!((out[0] - glu(3.0) * 3.0).abs() < 1e-6);
        assert!((out[1] - glu(-9.0) * 8.0).abs() < 1e-6);
        assert!((out[2] - glu(7.0) * -6.0).abs() < 1e-6);
    }

    /// The router bias moves both who is picked and how much each weighs.
    #[test]
    fn the_gpt_oss_router_adds_its_bias_to_the_logits() {
        let file = gpt_oss_file("router");
        let cfg = ModelConfig::read(&file.0).unwrap();
        let mut source = GgufFile::open(&file.0).unwrap();
        let moe = MoeFfn::load(&mut source, &cfg, 0).unwrap();
        let bias = moe.router.logit_bias.clone().unwrap();
        let mut plain = moe.clone();
        plain.router.logit_bias = None;
        let x = rows(5, TINY_HIDDEN, 9);
        let with = moe.router.logits(&x).unwrap();
        let without = plain.router.logits(&x).unwrap();
        for (w, wo) in with.iter().zip(&without) {
            for ((a, b), bias) in w.iter().zip(wo).zip(&bias) {
                assert_eq!(*a, b + bias);
            }
        }
        let routed = moe.router.route(&x).unwrap();
        for (row, logits) in routed.iter().zip(&with) {
            assert_eq!(row, &softmax_top_k(logits, 2, true));
        }
    }

    /// Softmax over all the logits, renormalized over the picked ones, is
    /// llama.cpp's softmax over the picked logits.
    #[test]
    fn softmax_top_k_is_the_softmax_of_the_picked_logits() {
        let logits: Vec<f32> = (0..32)
            .map(|i| ((i * 7919 % 31) as f32 - 15.0) / 4.0)
            .collect();
        let routes = softmax_top_k(&logits, 4, true);
        let picked: f32 = routes.iter().map(|(e, _)| logits[*e as usize].exp()).sum();
        for (e, w) in routes {
            assert!((w - logits[e as usize].exp() / picked).abs() < 1e-6);
        }
    }

    fn gpt_oss_bank(path: &Path, layers: Range<usize>) -> ExpertBank {
        let cfg = ModelConfig::read(path).unwrap();
        let mut source = GgufFile::open(path).unwrap();
        ExpertBank::load(
            &mut source,
            cfg.expert_pieces(layers, 0..cfg.expert_count as u32),
            &Device::Cpu,
        )
        .unwrap()
    }

    /// Zeroing the expert biases changes the output: they are applied.
    #[test]
    fn a_gpt_oss_expert_applies_its_biases() {
        let file = gpt_oss_file("bias");
        let mut source = GgufFile::open(&file.0).unwrap();
        let (expert, _) = Expert::load(&mut source, 1, 2).unwrap();
        assert!(expert.bias.is_some());
        let x = rows(3, TINY_HIDDEN, 4);
        let with = expert.forward(&x).unwrap();
        let mut plain = expert.clone();
        plain.bias = None;
        assert_ne!(bits(&with), bits(&plain.forward(&x).unwrap()));
    }

    /// An expert computed from its own piece gives what the whole file gives:
    /// its three biases are in the piece.
    #[test]
    fn expert_biases_travel_with_the_expert_piece() {
        use crate::layout::{Layout, PieceId};
        let file = gpt_oss_file("piece");
        let content = candle_core::quantized::gguf_file::Content::read(
            &mut std::fs::File::open(&file.0).unwrap(),
        )
        .unwrap();
        let layout = Layout::from_headers(&[content]).unwrap();
        let piece = &layout.pieces[&PieceId::Expert {
            layer: 1,
            expert: 2,
        }];
        let mut names: Vec<&str> = piece.iter().map(|s| s.name.as_str()).collect();
        names.sort_unstable();
        let want: Vec<String> = ["gate", "up", "down"]
            .iter()
            .flat_map(|p| ["bias", "weight"].map(|k| format!("blk.1.ffn_{p}_exps.{k}")))
            .collect();
        let mut want: Vec<&str> = want.iter().map(String::as_str).collect();
        want.sort_unstable();
        assert_eq!(names, want);
        assert!(
            layout.pieces[&PieceId::Trunk(1)]
                .iter()
                .all(|s| !s.name.contains("_exps"))
        );

        // A source that only lets that piece through loads the same expert.
        let allowed = |name: &str, expert: Option<u32>| expert == Some(2) && want.contains(&name);
        let mut source = Guarded {
            inner: GgufFile::open(&file.0).unwrap(),
            allowed: &allowed,
            read: Vec::new(),
        };
        let from_piece = ExpertBank::load(&mut source, [(1, 2)], &Device::Cpu).unwrap();
        assert_eq!(source.read.len(), 6, "{:?}", source.read);
        let whole = gpt_oss_bank(&file.0, 1..2);
        let x = rows(3, TINY_HIDDEN, 6);
        assert_eq!(
            bits(&from_piece.compute(1, vec![(2, x.clone())]).unwrap()[0]),
            bits(&whole.compute(1, vec![(2, x)]).unwrap()[0])
        );
    }

    /// On a GPU build the MXFP4 experts stay in host memory and still take rows from the GPU.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn mxfp4_experts_stay_in_host_memory() {
        let gpu = crate::testing::gpu();
        let file = gpt_oss_file("gpu");
        let cfg = ModelConfig::read(&file.0).unwrap();
        let pieces: Vec<(u32, u32)> = cfg
            .expert_pieces(0..2, 0..cfg.expert_count as u32)
            .collect();
        let on_gpu = ExpertBank::load(&mut GgufFile::open(&file.0).unwrap(), pieces, &gpu).unwrap();
        let on_cpu = gpt_oss_bank(&file.0, 0..2);
        let x = rows(4, TINY_HIDDEN, 3);
        let want = on_cpu.compute(1, vec![(1, x.clone())]).unwrap().remove(0);
        let got = on_gpu
            .compute(1, vec![(1, x.to_device(&gpu).unwrap())])
            .unwrap()
            .remove(0);
        assert!(got.device().is_cpu(), "MXFP4 computed off the host");
        assert_eq!(bits(&want), bits(&got));
    }

    /// A stage of the tiny model runs past its window and gives a position the
    /// same result fed token by token or in one call.
    #[test]
    fn gpt_oss_stage_is_the_same_token_by_token_or_in_one_call() {
        let file = gpt_oss_file("stage");
        let cfg = ModelConfig::read(&file.0).unwrap();
        let spec = StageSpec {
            layers: 0..cfg.num_layers,
            embed: true,
            head: true,
            experts: 0..cfg.expert_count as u32,
        };
        let stage = load(&file.0, spec);
        let bank = gpt_oss_bank(&file.0, 0..cfg.num_layers);
        let tokens: Vec<u32> = (0..8).map(|i| (i * 5 + 1) % 32).collect();
        let hidden = stage.embed(&tokens).unwrap();
        let mut cache = stage.new_cache();
        let whole = stage.forward(&hidden, 0, &mut cache, &bank).unwrap();
        let mut cache = stage.new_cache();
        let mut last = None;
        for i in 0..tokens.len() {
            let one = hidden.narrow(1, i, 1).unwrap();
            last = Some(stage.forward(&one, i, &mut cache, &bank).unwrap());
        }
        let gap = crate::testing::relative_gap(&whole.narrow(1, 7, 1).unwrap(), &last.unwrap());
        // Within a window, the call keeps the keys of its own tokens in f32 and
        // token by token reads them back from the f16 cache: a gap of a few
        // percent after four blocks. A wrong ring or window gives a gap of
        // the order of the hidden state itself.
        assert!(gap < 0.06, "{gap}");
    }
}
