//! An independent Qwen3-MoE forward pass made of candle's own parts:
//! `quantized_qwen3::Gguf` reads the tensors (whole, never per expert),
//! `quantized_qwen3_moe::QuantizedAttention` attends (one masked matmul,
//! its own cache), and the MoE block follows candle's
//! `FusedMoeGGUF::forward`, whose routing code is copied as is (softmax
//! over all experts, `arg_sort` top-k, renormalized: `norm_topk_prob` is
//! true for Qwen3-MoE, which has no shared expert). candle runs that block
//! only on CUDA (`moe_gemm_gguf` bails on the CPU, so `GGUFQWenMoE` cannot
//! run here), so the experts are computed here in one of two ways (see
//! `Experts`), both by another route than ours, hence a tolerance instead
//! of equal bits.
//!
//! Used by the tests of `moe` only. The routing code is adapted from
//! candle-transformers' `fused_moe::FusedMoeGGUF::forward` (MIT OR Apache-2.0).

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use candle_core::quantized::{QMatMul, ggml_file::qtensor_from_ggml, gguf_file};
use candle_core::{D, DType, Device, IndexOp, Module, Tensor};
use candle_nn::{Embedding, Linear};
use candle_transformers::models::quantized_qwen3::{Gguf, RotaryEmbedding};
use candle_transformers::models::quantized_qwen3_moe::QuantizedAttention;
use candle_transformers::utils::build_additive_causal_mask;

type Reader = BufReader<File>;
/// Per prompt, per position, per routed expert.
type Routed = Vec<Vec<Vec<Tensor>>>;
/// Per prompt: the experts of each position, and their weights.
type Routes = (Vec<Vec<u32>>, Vec<Vec<f32>>);
/// An input row times the weights of an expert.
type Times = Box<dyn Fn(&Tensor, u32) -> Tensor>;

fn open(path: &Path) -> Gguf<Reader> {
    let mut reader = BufReader::new(File::open(path).unwrap());
    let content = gguf_file::Content::read(&mut reader).unwrap();
    Gguf::new(content, reader, Device::Cpu)
}

/// How the reference computes an expert.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Experts {
    /// With f32 weights, dequantized from the whole expert tensor.
    F32,
    /// With candle's quantized matmul, on the expert's blocks cut out
    /// of the whole tensor (activations quantized to Q8_K, as ours).
    Quantized,
}

/// The logits after the last position of each prompt, each prompt
/// run from scratch in a single call.
pub(crate) fn last_logits(path: &Path, prompts: &[&[u32]], experts: Experts) -> Vec<Vec<f32>> {
    let dev = Device::Cpu;
    let mut gg = open(path);
    let int = |gg: &Gguf<Reader>, key: &str| -> usize {
        gg.metadata()[&format!("qwen3moe.{key}")].to_u32().unwrap() as usize
    };
    let float = |gg: &Gguf<Reader>, key: &str| -> f64 {
        f64::from(gg.metadata()[&format!("qwen3moe.{key}")].to_f32().unwrap())
    };
    let layers = int(&gg, "block_count");
    let heads = int(&gg, "attention.head_count");
    let kv_heads = int(&gg, "attention.head_count_kv");
    let head_dim = int(&gg, "attention.key_length");
    let hidden = int(&gg, "embedding_length");
    let top_k = int(&gg, "expert_used_count");
    let eps = float(&gg, "attention.layer_norm_rms_epsilon");
    let theta = float(&gg, "rope.freq_base");
    let rotary = Arc::new(RotaryEmbedding::new(DType::F32, head_dim, 4096, theta, &dev).unwrap());

    let table = gg.tensor("token_embd.weight").unwrap();
    let embed = Embedding::new(table.dequantize(&dev).unwrap(), hidden);
    // Every prompt advances one layer at a time, so that each expert
    // tensor is dequantized once per layer.
    let mut xs: Vec<Tensor> = prompts
        .iter()
        .map(|p| {
            let ids = Tensor::new(*p, &dev).unwrap().unsqueeze(0).unwrap();
            embed.forward(&ids).unwrap()
        })
        .collect();
    drop(embed);
    for l in 0..layers {
        let p = format!("blk.{l}");
        let attn_norm = gg.rms_norm(&format!("{p}.attn_norm.weight"), eps).unwrap();
        let ffn_norm = gg.rms_norm(&format!("{p}.ffn_norm.weight"), eps).unwrap();
        // After the attention: the residual, and the normed input of the MoE block.
        let mut mids = Vec::new();
        for x in &xs {
            let mut attn = QuantizedAttention::new(
                &mut gg,
                &p,
                DType::F32,
                heads,
                kv_heads,
                head_dim,
                eps,
                &dev,
                rotary.clone(),
            )
            .unwrap();
            let len = x.dim(1).unwrap();
            let mask = (len > 1)
                .then(|| build_additive_causal_mask(len, 0, None, &dev, DType::F32).unwrap());
            let h = attn_norm.forward(x).unwrap();
            let h = attn.forward(&h, mask.as_ref(), 0).unwrap();
            let x = (h + x).unwrap();
            let normed = ffn_norm.forward(&x).unwrap().reshape(((), hidden)).unwrap();
            mids.push((x, normed));
        }

        let gate_inp = gg.tensor(&format!("{p}.ffn_gate_inp.weight")).unwrap();
        let router = Linear::new(gate_inp.dequantize(&dev).unwrap(), None);
        // FusedMoeGGUF::forward's routing, per prompt.
        let routes: Vec<Routes> = mids
            .iter()
            .map(|(_, xs)| {
                let router_logits = router.forward(xs).unwrap();
                let routing_weights = candle_nn::ops::softmax_last_dim(&router_logits).unwrap();
                let topk_ids = routing_weights
                    .arg_sort_last_dim(false)
                    .unwrap()
                    .narrow(D::Minus1, 0, top_k)
                    .unwrap()
                    .contiguous()
                    .unwrap();
                let mut topk_weights = routing_weights.gather(&topk_ids, D::Minus1).unwrap();
                let sum = topk_weights.sum_keepdim(D::Minus1).unwrap();
                topk_weights = topk_weights.broadcast_div(&sum).unwrap();
                (topk_ids.to_vec2().unwrap(), topk_weights.to_vec2().unwrap())
            })
            .collect();

        // x · W_e^T for every routed (position, expert), one whole
        // expert tensor at a time.
        let apply = |name: &str, inputs: &Routed| -> Routed {
            let whole = open(path).tensor(&format!("{p}.{name}.weight")).unwrap();
            let times: Times = match experts {
                Experts::F32 => {
                    let w = whole.dequantize(&dev).unwrap();
                    Box::new(move |x, e| {
                        let we = w.i(e as usize).unwrap();
                        x.matmul(&we.t().unwrap()).unwrap()
                    })
                }
                Experts::Quantized => {
                    let data = whole.data().unwrap().into_owned();
                    let dims = whole.shape().dims().to_vec();
                    let per = data.len() / dims[0];
                    let dtype = whole.dtype();
                    Box::new(move |x, e| {
                        let raw = data[e as usize * per..][..per].to_vec();
                        let q = qtensor_from_ggml(dtype, &raw, dims[1..].to_vec(), &Device::Cpu)
                            .unwrap();
                        QMatMul::from_qtensor(q).unwrap().forward(x).unwrap()
                    })
                }
            };
            inputs
                .iter()
                .zip(&routes)
                .map(|(prompt, (ids, _))| {
                    prompt
                        .iter()
                        .zip(ids)
                        .map(|(xs, ids)| xs.iter().zip(ids).map(|(x, &e)| times(x, e)).collect())
                        .collect()
                })
                .collect()
        };
        // Each position's normed input, once per routed expert.
        let inputs: Routed = mids
            .iter()
            .map(|(_, xs)| {
                (0..xs.dim(0).unwrap())
                    .map(|t| vec![xs.narrow(0, t, 1).unwrap(); top_k])
                    .collect()
            })
            .collect();
        let gate = apply("ffn_gate_exps", &inputs);
        let up = apply("ffn_up_exps", &inputs);
        let acts: Routed = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| {
                g.iter()
                    .zip(u)
                    .map(|(g, u)| {
                        g.iter()
                            .zip(u)
                            .map(|(g, u)| (candle_nn::ops::silu(g).unwrap() * u).unwrap())
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let down = apply("ffn_down_exps", &acts);

        xs = mids
            .iter()
            .zip(&down)
            .zip(&routes)
            .map(|(((x, _), down), (_, weights))| {
                let ys: Vec<Tensor> = down
                    .iter()
                    .zip(weights)
                    .map(|(outs, ws)| {
                        let mut y = Tensor::zeros((1, hidden), DType::F32, &dev).unwrap();
                        for (o, &w) in outs.iter().zip(ws) {
                            y = (y + (o * f64::from(w)).unwrap()).unwrap();
                        }
                        y
                    })
                    .collect();
                let y = Tensor::cat(&ys, 0).unwrap().unsqueeze(0).unwrap();
                (y + x).unwrap()
            })
            .collect();
    }

    let norm = gg.rms_norm("output_norm.weight", eps).unwrap();
    let output = gg.qmatmul("output.weight").unwrap();
    xs.iter()
        .map(|x| {
            let last = x.dim(1).unwrap() - 1;
            let x = norm.forward(&x.narrow(1, last, 1).unwrap()).unwrap();
            let logits = output.forward(&x).unwrap();
            logits.flatten_all().unwrap().to_vec1().unwrap()
        })
        .collect()
}
