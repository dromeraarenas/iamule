//! Test helpers shared with the other crates (feature `testing`): a tiny
//! Qwen3-MoE model that loads like a real one, in a few hundred kilobytes.

use std::io::Cursor;

use candle_core::quantized::{GgmlDType, QTensor, gguf_file};
use candle_core::{DType, Device, Tensor};

use crate::generate::HiddenDraft;

/// Layers of the tiny model.
pub const TINY_LAYERS: u32 = 2;
/// Experts per layer of the tiny model; each position is routed to `TINY_USED`.
pub const TINY_EXPERTS: u32 = 8;
/// More than two, so that the order in which a position's expert outputs are
/// added changes the bits (a sum of two f32 terms does not depend on it).
pub const TINY_USED: u32 = 4;
/// Hidden size: one K-quant block, so the experts use the Q4_K and Q6_K
/// kernels of the real model.
pub const TINY_HIDDEN: usize = 256;
pub const TINY_VOCAB: usize = 32;

/// A deterministic pseudo-random tensor with values in `[-scale, scale]`.
pub(crate) fn values(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let data: Vec<f32> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect();
    Tensor::from_vec(data, shape.to_vec(), &Device::Cpu).unwrap()
}

fn quantized(shape: &[usize], seed: u64, scale: f32, dtype: GgmlDType) -> QTensor {
    QTensor::quantize(&values(shape, seed, scale), dtype).unwrap()
}

/// Norm weights: close to one.
fn norm(len: usize, seed: u64) -> QTensor {
    let t = (values(&[len], seed, 0.1) + 1.0).unwrap();
    QTensor::quantize(&t, GgmlDType::F32).unwrap()
}

/// The bytes of a GGUF file holding a `qwen3moe` model: 2 layers, hidden size
/// 256, 4 query heads of 64 (2 key/value heads), 8 experts of 256 with 4 used
/// per position, a vocabulary of 32. Gate and up projections are Q4_K, the
/// down projections, the value projection and the head Q6_K, as in the real
/// 30B; the router is F32.
pub fn tiny_moe_gguf() -> Vec<u8> {
    tiny_moe_gguf_of(TINY_LAYERS)
}

/// [`tiny_moe_gguf`] with `layers` layers instead of `TINY_LAYERS`.
pub fn tiny_moe_gguf_of(layers: u32) -> Vec<u8> {
    tiny_qwen3_gguf(layers, "qwen3moe")
}

/// The bytes of a GGUF file holding a dense `qwen3` model of `layers` layers: the
/// model of [`tiny_moe_gguf`] with a feed-forward of 256 in place of its experts (gate
/// and up Q4_K, down Q6_K), as the layers of a dense Qwen3.
pub fn tiny_dense_gguf_of(layers: u32) -> Vec<u8> {
    tiny_qwen3_gguf(layers, "qwen3")
}

/// [`tiny_dense_gguf_of`] as a dense `llama` model: no QK norm tensors.
pub fn tiny_llama_gguf_of(layers: u32) -> Vec<u8> {
    tiny_qwen3_gguf(layers, "llama")
}

fn tiny_qwen3_gguf(layers: u32, arch: &str) -> Vec<u8> {
    use GgmlDType::{F32, Q4K, Q6K, Q8_0};
    let moe = arch == "qwen3moe";
    let h = TINY_HIDDEN;
    let (heads, kv_heads, head_dim) = (4usize, 2usize, 64usize);
    let (experts, ff) = (TINY_EXPERTS as usize, 256usize);
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
        ),
        ("output_norm.weight".into(), norm(h, next())),
        (
            "output.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 0.2, Q6K),
        ),
    ];
    for l in 0..layers {
        let p = format!("blk.{l}");
        let mut put = |name: &str, t: QTensor| tensors.push((format!("{p}.{name}.weight"), t));
        put("attn_norm", norm(h, next()));
        put(
            "attn_q",
            quantized(&[heads * head_dim, h], next(), 0.1, Q4K),
        );
        put(
            "attn_k",
            quantized(&[kv_heads * head_dim, h], next(), 0.1, Q4K),
        );
        put(
            "attn_v",
            quantized(&[kv_heads * head_dim, h], next(), 0.1, Q6K),
        );
        put(
            "attn_output",
            quantized(&[h, heads * head_dim], next(), 0.1, Q4K),
        );
        if arch != "llama" {
            put("attn_q_norm", norm(head_dim, next()));
            put("attn_k_norm", norm(head_dim, next()));
        }
        put("ffn_norm", norm(h, next()));
        if moe {
            put("ffn_gate_inp", quantized(&[experts, h], next(), 0.5, F32));
            put(
                "ffn_gate_exps",
                quantized(&[experts, ff, h], next(), 0.1, Q4K),
            );
            put(
                "ffn_up_exps",
                quantized(&[experts, ff, h], next(), 0.1, Q4K),
            );
            put(
                "ffn_down_exps",
                quantized(&[experts, h, ff], next(), 0.1, Q6K),
            );
        } else {
            put("ffn_gate", quantized(&[ff, h], next(), 0.1, Q4K));
            put("ffn_up", quantized(&[ff, h], next(), 0.1, Q4K));
            put("ffn_down", quantized(&[h, ff], next(), 0.1, Q6K));
        }
    }

    use gguf_file::Value;
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    let mut keys = vec![
        ("block_count", Value::U32(layers)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        ("attention.head_count_kv", Value::U32(kv_heads as u32)),
        ("attention.key_length", Value::U32(head_dim as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("rope.freq_base", Value::F32(1e6)),
        ("context_length", Value::U32(4096)),
    ];
    if moe {
        keys.extend([
            ("expert_count", Value::U32(TINY_EXPERTS)),
            ("expert_used_count", Value::U32(TINY_USED)),
            ("expert_feed_forward_length", Value::U32(ff as u32)),
        ]);
    } else {
        keys.push(("feed_forward_length", Value::U32(ff as u32)));
    }
    for (key, value) in keys {
        metadata.push((format!("{arch}.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// Trunk blocks of a tiny sigmoid-routed MoE model (GLM-4.5-Air or MiniCPM5).
#[allow(clippy::too_many_arguments)]
fn tiny_sigmoid_moe_blocks(
    seed: &mut u64,
    h: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    experts: usize,
    ff: usize,
    dense_ff: usize,
    separate_attn_gate: bool,
    qkv_bias: bool,
    post_attention_norm: bool,
) -> Vec<(String, QTensor)> {
    use GgmlDType::{F32, Q8_0};
    let mut next = || {
        *seed += 1;
        *seed
    };
    let mut tensors = Vec::new();
    for l in 0..TINY_LAYERS {
        let p = format!("blk.{l}");
        let mut put = |name: &str, t: QTensor| tensors.push((format!("{p}.{name}"), t));
        put("attn_norm.weight", norm(h, next()));
        put(
            "attn_q.weight",
            quantized(&[heads * head_dim, h], next(), 0.1, Q8_0),
        );
        put(
            "attn_k.weight",
            quantized(&[kv_heads * head_dim, h], next(), 0.1, Q8_0),
        );
        put(
            "attn_v.weight",
            quantized(&[kv_heads * head_dim, h], next(), 0.1, Q8_0),
        );
        put(
            "attn_output.weight",
            quantized(&[h, heads * head_dim], next(), 0.1, Q8_0),
        );
        if separate_attn_gate {
            put(
                "attn_gate.weight",
                quantized(&[heads * head_dim, h], next(), 0.1, Q8_0),
            );
        }
        if qkv_bias {
            put(
                "attn_q.bias",
                quantized(&[heads * head_dim], next(), 0.1, F32),
            );
            put(
                "attn_k.bias",
                quantized(&[kv_heads * head_dim], next(), 0.1, F32),
            );
            put(
                "attn_v.bias",
                quantized(&[kv_heads * head_dim], next(), 0.1, F32),
            );
        }
        if post_attention_norm {
            put("post_attention_norm.weight", norm(h, next()));
        } else {
            put("ffn_norm.weight", norm(h, next()));
        }
        if l == 0 {
            for (name, shape) in [
                ("ffn_gate", [dense_ff, h]),
                ("ffn_up", [dense_ff, h]),
                ("ffn_down", [h, dense_ff]),
            ] {
                put(
                    &format!("{name}.weight"),
                    quantized(&shape, next(), 0.1, Q8_0),
                );
            }
        } else {
            put(
                "ffn_gate_inp.weight",
                quantized(&[experts, h], next(), 0.5, F32),
            );
            put("exp_probs_b.bias", quantized(&[experts], next(), 0.1, F32));
            for (name, shape) in [
                ("ffn_gate_exps", [experts, ff, h]),
                ("ffn_up_exps", [experts, ff, h]),
                ("ffn_down_exps", [experts, h, ff]),
            ] {
                put(
                    &format!("{name}.weight"),
                    quantized(&shape, next(), 0.1, Q8_0),
                );
            }
            for (name, shape) in [
                ("ffn_gate_shexp", [ff, h]),
                ("ffn_up_shexp", [ff, h]),
                ("ffn_down_shexp", [h, ff]),
            ] {
                put(
                    &format!("{name}.weight"),
                    quantized(&shape, next(), 0.1, Q8_0),
                );
            }
        }
    }
    tensors
}

/// The bytes of a GGUF file holding a `glm4moe` (GLM-4.5-Air shaped) model,
/// scaled down: 2 trunk layers (1 dense, 1 mixture-of-experts), hidden size
/// 256, 4 query heads of 64 (2 key/value heads), biases on q/k/v, RoPE on the
/// first 32 dimensions of each head, `post_attention_norm` after the attention
/// residual, 8 experts of 256 with 4 used and one shared, and a vocabulary of
/// 32. `block_count` includes an MTP layer that has no trunk tensors here, as
/// in the real model. Matrices are Q8_0, biases, norms and the router F32.
pub fn tiny_glm4moe_gguf() -> Vec<u8> {
    use GgmlDType::Q8_0;
    let h = TINY_HIDDEN;
    let (heads, kv_heads, head_dim, rope) = (4usize, 2usize, 64usize, 32usize);
    let (experts, ff, dense_ff) = (TINY_EXPERTS as usize, 256usize, 256usize);
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
        ),
        ("output_norm.weight".into(), norm(h, next())),
        (
            "output.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 0.2, Q8_0),
        ),
    ];
    tensors.extend(tiny_sigmoid_moe_blocks(
        &mut seed, h, heads, kv_heads, head_dim, experts, ff, dense_ff, false, true, true,
    ));

    use gguf_file::Value;
    let arch = "glm4moe";
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    for (key, value) in [
        ("block_count", Value::U32(TINY_LAYERS + 1)),
        ("nextn_predict_layers", Value::U32(1)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        ("attention.head_count_kv", Value::U32(kv_heads as u32)),
        ("attention.key_length", Value::U32(head_dim as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("rope.dimension_count", Value::U32(rope as u32)),
        ("rope.freq_base", Value::F32(1e6)),
        ("context_length", Value::U32(4096)),
        ("leading_dense_block_count", Value::U32(1)),
        ("feed_forward_length", Value::U32(dense_ff as u32)),
        ("expert_count", Value::U32(TINY_EXPERTS)),
        ("expert_used_count", Value::U32(TINY_USED)),
        ("expert_shared_count", Value::U32(1)),
        ("expert_feed_forward_length", Value::U32(ff as u32)),
        ("expert_gating_func", Value::U32(2)),
        ("expert_weights_scale", Value::F32(1.8)),
        ("expert_weights_norm", Value::Bool(true)),
    ] {
        metadata.push((format!("{arch}.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// Layers of the tiny gpt-oss model: two sliding blocks and two full ones.
pub const TINY_GPT_OSS_LAYERS: u32 = 4;
/// Experts of the tiny gpt-oss model, and how many each position uses.
pub const TINY_GPT_OSS_EXPERTS: u32 = 4;
const TINY_GPT_OSS_USED: u32 = 2;

/// The bytes of a GGUF file holding a `gpt-oss` (gpt-oss-20b shaped) model,
/// scaled down: 4 blocks, hidden size 256, 4 query heads of 64 (2 key/value
/// heads), a window of 3 (the GGUF has no pattern: even blocks slide), YaRN
/// over an original context of 16 (the model takes 64), biases on q, k, v and
/// the attention output, a sink per head, `post_attention_norm`, 4 experts of
/// 256 with 2 used, a bias on the router and three on every expert, and a
/// vocabulary of 32. Experts are MXFP4, matrices Q8_0; biases, norms, sinks and
/// the router F32.
pub fn tiny_gpt_oss_gguf() -> Vec<u8> {
    use GgmlDType::{F32, Mxfp4, Q8_0};
    let h = TINY_HIDDEN;
    let (heads, kv_heads, head_dim) = (4usize, 2usize, 64usize);
    let (experts, ff) = (TINY_GPT_OSS_EXPERTS as usize, 256usize);
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
        ),
        ("output_norm.weight".into(), norm(h, next())),
        (
            "output.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 0.2, Q8_0),
        ),
    ];
    for l in 0..TINY_GPT_OSS_LAYERS {
        let p = format!("blk.{l}");
        let mut put = |name: &str, t: QTensor| tensors.push((format!("{p}.{name}"), t));
        put("attn_norm.weight", norm(h, next()));
        put(
            "attn_q.weight",
            quantized(&[heads * head_dim, h], next(), 0.1, Q8_0),
        );
        put(
            "attn_k.weight",
            quantized(&[kv_heads * head_dim, h], next(), 0.1, Q8_0),
        );
        put(
            "attn_v.weight",
            quantized(&[kv_heads * head_dim, h], next(), 0.1, Q8_0),
        );
        put(
            "attn_output.weight",
            quantized(&[h, heads * head_dim], next(), 0.1, Q8_0),
        );
        for (name, len) in [
            ("attn_q.bias", heads * head_dim),
            ("attn_k.bias", kv_heads * head_dim),
            ("attn_v.bias", kv_heads * head_dim),
            ("attn_output.bias", h),
            ("attn_sinks.weight", heads),
        ] {
            put(name, quantized(&[len], next(), 0.5, F32));
        }
        put("post_attention_norm.weight", norm(h, next()));
        put(
            "ffn_gate_inp.weight",
            quantized(&[experts, h], next(), 0.5, F32),
        );
        put("ffn_gate_inp.bias", quantized(&[experts], next(), 0.5, F32));
        for (name, shape) in [
            ("ffn_gate_exps", [experts, ff, h]),
            ("ffn_up_exps", [experts, ff, h]),
            ("ffn_down_exps", [experts, h, ff]),
        ] {
            put(
                &format!("{name}.weight"),
                quantized(&shape, next(), 0.1, Mxfp4),
            );
            put(
                &format!("{name}.bias"),
                quantized(&[experts, shape[1]], next(), 0.5, F32),
            );
        }
    }

    use gguf_file::Value;
    let arch = "gpt-oss";
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    for (key, value) in [
        ("block_count", Value::U32(TINY_GPT_OSS_LAYERS)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        ("attention.head_count_kv", Value::U32(kv_heads as u32)),
        ("attention.key_length", Value::U32(head_dim as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.sliding_window", Value::U32(3)),
        ("rope.freq_base", Value::F32(150_000.0)),
        ("rope.scaling.type", Value::String("yarn".into())),
        ("rope.scaling.factor", Value::F32(32.0)),
        ("rope.scaling.original_context_length", Value::U32(16)),
        ("rope.scaling.yarn_beta_fast", Value::F32(32.0)),
        ("rope.scaling.yarn_beta_slow", Value::F32(1.0)),
        ("context_length", Value::U32(64)),
        ("expert_count", Value::U32(TINY_GPT_OSS_EXPERTS)),
        ("expert_used_count", Value::U32(TINY_GPT_OSS_USED)),
        ("expert_feed_forward_length", Value::U32(ff as u32)),
    ] {
        metadata.push((format!("{arch}.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// Hidden size of the tiny Muse Glimmer model: two Q8_0 blocks.
pub const TINY_GLIMMER_HIDDEN: usize = 64;

/// The bytes of a GGUF file holding a `muse-glimmer` model, scaled down: 4
/// blocks (three sliding with a window of 3, then a full one), hidden size 64, 4
/// query heads of 16 (2 key/value heads), a QK norm, `attn_gate`, four norms per
/// block, a dense SwiGLU of 128, a logit scale of 0.5 and a soft cap of 20, and a
/// vocabulary of 32. The token table is Q8_0; matrices and norms are F32, so that
/// one row and many give the same bits (quantized matmuls round activations).
pub fn tiny_muse_glimmer_gguf() -> Vec<u8> {
    use GgmlDType::{F32, Q8_0};
    let h = TINY_GLIMMER_HIDDEN;
    let (heads, kv_heads, head_dim, ff) = (4usize, 2usize, 16usize, 128usize);
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
        ),
        ("output_norm.weight".into(), norm(h, next())),
        (
            "output.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 0.5, F32),
        ),
    ];
    for l in 0..4 {
        let p = format!("blk.{l}");
        let mut put = |name: &str, t: QTensor| tensors.push((format!("{p}.{name}.weight"), t));
        for name in [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
        ] {
            put(name, norm(h, next()));
        }
        for name in ["attn_q_norm", "attn_k_norm"] {
            put(name, norm(head_dim, next()));
        }
        for (name, shape) in [
            ("attn_q", [heads * head_dim, h]),
            ("attn_k", [kv_heads * head_dim, h]),
            ("attn_v", [kv_heads * head_dim, h]),
            ("attn_gate", [heads * head_dim, h]),
            ("attn_output", [h, heads * head_dim]),
            ("ffn_gate", [ff, h]),
            ("ffn_up", [ff, h]),
            ("ffn_down", [h, ff]),
        ] {
            put(name, quantized(&shape, next(), 0.2, F32));
        }
    }

    use gguf_file::Value;
    let arch = "muse-glimmer";
    let pattern = [true, true, true, false].map(Value::Bool).to_vec();
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    for (key, value) in [
        ("block_count", Value::U32(4)),
        ("embedding_length", Value::U32(h as u32)),
        ("feed_forward_length", Value::U32(ff as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        ("attention.head_count_kv", Value::U32(kv_heads as u32)),
        ("attention.key_length", Value::U32(head_dim as u32)),
        ("attention.value_length", Value::U32(head_dim as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.sliding_window", Value::U32(3)),
        ("attention.sliding_window_pattern", Value::Array(pattern)),
        ("rope.freq_base", Value::F32(500_000.0)),
        ("rope.freq_base_swa", Value::F32(500_000.0)),
        ("rope.dimension_count", Value::U32(head_dim as u32)),
        ("logit_scale", Value::F32(0.5)),
        ("final_logit_softcapping", Value::F32(20.0)),
        ("context_length", Value::U32(4096)),
    ] {
        metadata.push((format!("{arch}.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// The bytes of a GGUF file holding a `minicpm5_moe` (MiniCPM5-15B-A2.5B shaped)
/// model, scaled down: 2 trunk layers (1 dense, 1 mixture-of-experts), hidden
/// size 256, 2 query heads of 128 (2 key/value heads), gated attention via
/// `attn_gate`, RoPE on the full head, 8 experts of 256 with 4 used and one
/// shared expert without a shared gate, and a vocabulary of 32. Matrices are
/// Q8_0; norms, the router and the expert bias are F32.
pub fn tiny_minicpm5_gguf() -> Vec<u8> {
    use GgmlDType::Q8_0;
    let h = TINY_HIDDEN;
    let (heads, kv_heads, head_dim) = (2usize, 2usize, 128usize);
    let (experts, ff, dense_ff) = (TINY_EXPERTS as usize, 256usize, 256usize);
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
        ),
        ("output_norm.weight".into(), norm(h, next())),
        (
            "output.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 0.2, Q8_0),
        ),
    ];
    tensors.extend(tiny_sigmoid_moe_blocks(
        &mut seed, h, heads, kv_heads, head_dim, experts, ff, dense_ff, true, false, false,
    ));

    use gguf_file::Value;
    let arch = "minicpm5_moe";
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    for (key, value) in [
        ("block_count", Value::U32(TINY_LAYERS)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        ("attention.head_count_kv", Value::U32(kv_heads as u32)),
        ("attention.key_length", Value::U32(head_dim as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("rope.freq_base", Value::F32(10000.0)),
        ("context_length", Value::U32(4096)),
        ("leading_dense_block_count", Value::U32(1)),
        ("feed_forward_length", Value::U32(dense_ff as u32)),
        ("expert_count", Value::U32(TINY_EXPERTS)),
        ("expert_used_count", Value::U32(TINY_USED)),
        ("expert_shared_count", Value::U32(1)),
        ("expert_feed_forward_length", Value::U32(ff as u32)),
        ("expert_gating_func", Value::U32(2)),
        ("expert_weights_scale", Value::F32(3.66)),
        ("expert_weights_norm", Value::Bool(true)),
    ] {
        metadata.push((format!("{arch}.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// Layers of the tiny `gemma4` models.
pub const TINY_GEMMA4_LAYERS: usize = 6;

/// The bytes of a GGUF file holding a dense `gemma4` model like the Nemotron
/// Bolt E4B, scaled down: 6 layers (sliding window of 4 on layers 0, 1, 3 and
/// 4), hidden size 16, 2 query heads of 8 (4 on sliding layers) and one
/// key/value head, a feed-forward of 32 then 64 per layer, the last 3 layers
/// reading the keys of layers 1 (sliding) and 2 (full), per-layer embeddings
/// of 4 values, a vocabulary of 32 and a head tied to the embeddings. Every
/// tensor is F32 (a hidden size of 16 fits no quantized block).
pub fn tiny_gemma4_dense_gguf() -> Vec<u8> {
    tiny_gemma4_gguf(false)
}

/// The bytes of a GGUF file holding a `gemma4` MoE model like the Gemma 4
/// 26B-A4B, scaled down: 6 layers, hidden size 16, 4 query heads, a key/value
/// head count of 2, 2, 1, 2, 2, 1, a dense feed-forward of 32 in parallel with
/// 4 experts of 32 (2 used, gate and up fused, a scale per expert), no shared
/// keys and no per-layer embeddings, and no `attn_v` on the full-attention
/// layers (2 and 5).
pub fn tiny_gemma4_moe_gguf() -> Vec<u8> {
    tiny_gemma4_gguf(true)
}

fn tiny_gemma4_gguf(moe: bool) -> Vec<u8> {
    use GgmlDType::{F32, Q5_1};
    let h = 16usize;
    let layers = TINY_GEMMA4_LAYERS;
    let (full_dim, swa_dim) = (8usize, 4usize);
    let heads = if moe { 4usize } else { 2 };
    let swa = [true, true, false, true, true, false];
    let kv_heads: Vec<usize> = if moe {
        vec![2, 2, 1, 2, 2, 1]
    } else {
        vec![1; layers]
    };
    let ple = if moe { 0usize } else { 4 };
    let shared = if moe { 0u32 } else { 3 };
    let (experts, expert_ff) = (4usize, 32usize);
    let mut seed = 100u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 1.0, F32),
        ),
        ("output_norm.weight".into(), norm(h, next())),
        (
            "rope_freqs.weight".into(),
            QTensor::quantize(
                &Tensor::new(&[1f32, 1.0, 1e30, 1e30], &Device::Cpu).unwrap(),
                F32,
            )
            .unwrap(),
        ),
    ];
    if ple > 0 {
        tensors.extend([
            (
                "per_layer_token_embd.weight".into(),
                quantized(&[TINY_VOCAB, ple * layers], next(), 1.0, F32),
            ),
            (
                "per_layer_model_proj.weight".into(),
                quantized(&[ple * layers, h], next(), 0.3, F32),
            ),
            ("per_layer_proj_norm.weight".into(), norm(ple, next())),
        ]);
    }
    for l in 0..layers {
        let p = format!("blk.{l}");
        let dim = if swa[l] { swa_dim } else { full_dim };
        let kv = kv_heads[l];
        let ff = if moe || l < 3 { 32usize } else { 64 };
        let mut put = |name: &str, t: QTensor| tensors.push((format!("{p}.{name}.weight"), t));
        put("attn_norm", norm(h, next()));
        put("attn_q", quantized(&[heads * dim, h], next(), 0.3, F32));
        put("attn_k", quantized(&[kv * dim, h], next(), 0.3, F32));
        // The full-attention layers of the MoE model have no value projection.
        if !(moe && !swa[l]) {
            put("attn_v", quantized(&[kv * dim, h], next(), 0.3, F32));
        }
        put(
            "attn_output",
            quantized(&[h, heads * dim], next(), 0.3, F32),
        );
        put("attn_q_norm", norm(dim, next()));
        put("attn_k_norm", norm(dim, next()));
        put("post_attention_norm", norm(h, next()));
        put("ffn_norm", norm(h, next()));
        put("ffn_gate", quantized(&[ff, h], next(), 0.3, F32));
        put("ffn_up", quantized(&[ff, h], next(), 0.3, F32));
        put("ffn_down", quantized(&[h, ff], next(), 0.3, F32));
        put("post_ffw_norm", norm(h, next()));
        let scale = QTensor::quantize(
            &Tensor::new(&[0.6f32 + 0.1 * l as f32], &Device::Cpu).unwrap(),
            F32,
        );
        put("layer_output_scale", scale.unwrap());
        if ple > 0 {
            put("inp_gate", quantized(&[ple, h], next(), 0.3, F32));
            put("proj", quantized(&[h, ple], next(), 0.3, F32));
            put("post_norm", norm(h, next()));
        }
        if moe {
            put("pre_ffw_norm_2", norm(h, next()));
            put("post_ffw_norm_1", norm(h, next()));
            put("post_ffw_norm_2", norm(h, next()));
            put("ffn_gate_inp", quantized(&[experts, h], next(), 0.5, F32));
            put(
                "ffn_gate_up_exps",
                quantized(&[experts, 2 * expert_ff, h], next(), 0.3, F32),
            );
            put(
                "ffn_down_exps",
                quantized(&[experts, h, expert_ff], next(), 0.3, Q5_1),
            );
        }
    }
    if moe {
        for l in 0..layers {
            let scale = values(&[h], next(), 0.2).affine(1.0, 1.0).unwrap();
            tensors.push((
                format!("blk.{l}.ffn_gate_inp.scale"),
                QTensor::quantize(&scale, F32).unwrap(),
            ));
            let per_expert = Tensor::new(&[0.8f32, 1.2, 1.0, 1.5], &Device::Cpu).unwrap();
            tensors.push((
                format!("blk.{l}.ffn_down_exps.scale"),
                QTensor::quantize(&per_expert, F32).unwrap(),
            ));
        }
    }

    use gguf_file::Value;
    let u32s = |xs: &[usize]| Value::Array(xs.iter().map(|&x| Value::I32(x as i32)).collect());
    let ffs: Vec<usize> = (0..layers)
        .map(|l| if moe || l < 3 { 32 } else { 64 })
        .collect();
    let mut metadata: Vec<(String, Value)> = vec![(
        "general.architecture".into(),
        Value::String("gemma4".into()),
    )];
    let mut keys = vec![
        ("block_count", Value::U32(layers as u32)),
        ("context_length", Value::U32(256)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        ("rope.freq_base", Value::F32(1e6)),
        ("rope.freq_base_swa", Value::F32(1e4)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("attention.key_length", Value::U32(full_dim as u32)),
        ("attention.value_length", Value::U32(full_dim as u32)),
        ("attention.key_length_swa", Value::U32(swa_dim as u32)),
        ("attention.value_length_swa", Value::U32(swa_dim as u32)),
        ("rope.dimension_count", Value::U32(full_dim as u32)),
        ("rope.dimension_count_swa", Value::U32(swa_dim as u32)),
        ("final_logit_softcapping", Value::F32(30.0)),
        ("attention.sliding_window", Value::U32(4)),
        ("attention.shared_kv_layers", Value::U32(shared)),
        ("embedding_length_per_layer_input", Value::U32(ple as u32)),
        (
            "attention.sliding_window_pattern",
            Value::Array(swa.iter().map(|&b| Value::Bool(b)).collect()),
        ),
    ];
    if moe {
        keys.extend([
            ("attention.head_count_kv", u32s(&kv_heads)),
            ("feed_forward_length", Value::U32(32)),
            ("expert_count", Value::U32(experts as u32)),
            ("expert_used_count", Value::U32(2)),
            ("expert_feed_forward_length", Value::U32(expert_ff as u32)),
        ]);
    } else {
        keys.extend([
            ("attention.head_count_kv", Value::U32(1)),
            ("feed_forward_length", u32s(&ffs)),
        ]);
    }
    for (key, value) in keys {
        metadata.push((format!("gemma4.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// Blocks of the tiny `nemotron_h_moe` model: Mamba2, mixture-of-experts,
/// full attention and mixture-of-experts.
pub const TINY_NEMOTRON_LAYERS: u32 = 4;

/// The bytes of a GGUF file holding a `nemotron_h_moe`
/// (Nemotron-3.5-Lightning-30B-A3B shaped) model, scaled down:
/// [`TINY_NEMOTRON_LAYERS`] blocks whose kind comes from the per-layer arrays
/// (key/value heads over zero: full attention; feed-forward length over zero:
/// mixture of experts; both zero: Mamba2), hidden size 256, one attention
/// block with 4 query heads of 64 (2 key/value heads, no RoPE), one Mamba2
/// block with 4 heads of 64 (inner 256), a state of 32, 2 groups and a
/// convolution of 4, two mixture-of-experts blocks with 8 gateless relu²
/// experts of 256 (4 used) and a shared one of 512, and a vocabulary of 32.
/// Matrices are Q8_0; norms, the convolution, the SSM parameters, the router
/// and its bias are F32.
pub fn tiny_nemotron_h_gguf() -> Vec<u8> {
    use GgmlDType::{F32, Q8_0};
    let h = TINY_HIDDEN;
    let layers = TINY_NEMOTRON_LAYERS as usize;
    let (heads, head_dim) = (4usize, 64usize);
    let (m_heads, state, groups, kernel) = (4usize, 32usize, 2usize, 4usize);
    let inner = m_heads * head_dim;
    let channels = inner + 2 * groups * state;
    let experts = TINY_EXPERTS as usize;
    let (expert_ff, shared_ff) = (256usize, 512usize);
    // As llama.cpp reads them: attention where the key/value heads are over
    // zero, experts where the feed-forward length is, Mamba2 where neither is.
    let kv = [0usize, 0, 2, 0];
    let ff = [0usize, expert_ff, 0, expert_ff];
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
        ),
        ("output_norm.weight".into(), norm(h, next())),
        (
            "output.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 0.2, Q8_0),
        ),
    ];
    for l in 0..layers {
        let p = format!("blk.{l}");
        let mut put = |name: &str, t: QTensor| tensors.push((format!("{p}.{name}"), t));
        put("attn_norm.weight", norm(h, next()));
        if ff[l] > 0 {
            put(
                "ffn_gate_inp.weight",
                quantized(&[experts, h], next(), 0.5, F32),
            );
            put("exp_probs_b.bias", quantized(&[experts], next(), 0.1, F32));
            for (name, shape) in [
                ("ffn_up_exps", [experts, expert_ff, h]),
                ("ffn_down_exps", [experts, h, expert_ff]),
            ] {
                put(
                    &format!("{name}.weight"),
                    quantized(&shape, next(), 0.1, Q8_0),
                );
            }
            for (name, shape) in [
                ("ffn_up_shexp", [shared_ff, h]),
                ("ffn_down_shexp", [h, shared_ff]),
            ] {
                put(
                    &format!("{name}.weight"),
                    quantized(&shape, next(), 0.1, Q8_0),
                );
            }
        } else if kv[l] > 0 {
            let kv_heads = kv[l];
            for (name, shape) in [
                ("attn_q", [heads * head_dim, h]),
                ("attn_k", [kv_heads * head_dim, h]),
                ("attn_v", [kv_heads * head_dim, h]),
                ("attn_output", [h, heads * head_dim]),
            ] {
                put(
                    &format!("{name}.weight"),
                    quantized(&shape, next(), 0.1, Q8_0),
                );
            }
        } else {
            put(
                "ssm_in.weight",
                quantized(&[inner + channels + m_heads, h], next(), 0.1, Q8_0),
            );
            put(
                "ssm_conv1d.weight",
                quantized(&[channels, kernel], next(), 0.5, F32),
            );
            put("ssm_conv1d.bias", quantized(&[channels], next(), 0.1, F32));
            put("ssm_dt.bias", quantized(&[m_heads], next(), 1.0, F32));
            // Negative, as the GGUF holds `-exp(A_log)`.
            let a = (values(&[m_heads, 1], next(), 0.5).abs().unwrap() * -1.0).unwrap();
            put("ssm_a", QTensor::quantize(&a, F32).unwrap());
            put(
                "ssm_d",
                QTensor::quantize(&values(&[m_heads, 1], next(), 0.5), F32).unwrap(),
            );
            // One weight per group and value: (groups, inner / groups).
            let gate_norm = (values(&[groups, inner / groups], next(), 0.1) + 1.0).unwrap();
            put(
                "ssm_norm.weight",
                QTensor::quantize(&gate_norm, F32).unwrap(),
            );
            put("ssm_out.weight", quantized(&[h, inner], next(), 0.1, Q8_0));
        }
    }

    use gguf_file::Value;
    let arch = "nemotron_h_moe";
    let i32s = |xs: &[usize]| Value::Array(xs.iter().map(|&x| Value::I32(x as i32)).collect());
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    for (key, value) in [
        ("block_count", Value::U32(layers as u32)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        ("attention.head_count_kv", i32s(&kv)),
        ("attention.key_length", Value::U32(head_dim as u32)),
        ("attention.value_length", Value::U32(head_dim as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("rope.dimension_count", Value::U32(32)),
        ("rope.freq_base", Value::F32(10000.0)),
        ("context_length", Value::U32(4096)),
        ("feed_forward_length", i32s(&ff)),
        ("expert_count", Value::U32(TINY_EXPERTS)),
        ("expert_used_count", Value::U32(TINY_USED)),
        ("expert_shared_count", Value::U32(1)),
        ("expert_feed_forward_length", Value::U32(expert_ff as u32)),
        (
            "expert_shared_feed_forward_length",
            Value::U32(shared_ff as u32),
        ),
        ("expert_weights_scale", Value::F32(2.5)),
        ("expert_weights_norm", Value::Bool(true)),
        ("ssm.conv_kernel", Value::U32(kernel as u32)),
        ("ssm.group_count", Value::U32(groups as u32)),
        ("ssm.inner_size", Value::U32(inner as u32)),
        ("ssm.state_size", Value::U32(state as u32)),
        ("ssm.time_step_rank", Value::U32(m_heads as u32)),
    ] {
        metadata.push((format!("{arch}.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// The bytes of a GGUF file holding a `hy_v3` (Hy3 shaped) model, scaled down: 2
/// trunk layers (1 dense, 1 mixture-of-experts) plus an MTP block that has no
/// tensors here, hidden size 256, 4 query heads of 128 (2 key/value heads, so q
/// projects to twice the hidden size), a norm on q and on k, RoPE on the full
/// head, 8 experts of 256 with 4 used, one shared expert without a shared gate,
/// and a router bias named `exp_probs_b` (no `.bias`). Like the real GGUF it
/// declares neither `leading_dense_block_count`, `expert_shared_count` nor
/// `rope.dimension_count`. Matrices are Q8_0; norms, the router and the bias are F32.
pub fn tiny_hy3_gguf() -> Vec<u8> {
    use GgmlDType::Q8_0;
    let h = TINY_HIDDEN;
    let (heads, kv_heads, head_dim) = (4usize, 2usize, 128usize);
    let (experts, ff, dense_ff) = (TINY_EXPERTS as usize, 256usize, 256usize);
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
        ),
        ("output_norm.weight".into(), norm(h, next())),
        (
            "output.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 0.2, Q8_0),
        ),
    ];
    let blocks = tiny_sigmoid_moe_blocks(
        &mut seed, h, heads, kv_heads, head_dim, experts, ff, dense_ff, false, false, false,
    );
    for (name, tensor) in blocks {
        let block = name.strip_suffix(".attn_norm.weight").map(str::to_owned);
        tensors.push((name.replace("exp_probs_b.bias", "exp_probs_b"), tensor));
        if let Some(block) = block {
            for n in ["attn_q_norm", "attn_k_norm"] {
                seed += 1;
                tensors.push((format!("{block}.{n}.weight"), norm(head_dim, seed)));
            }
        }
    }

    use gguf_file::Value;
    let arch = "hy_v3";
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    for (key, value) in [
        ("block_count", Value::U32(TINY_LAYERS + 1)),
        ("nextn_predict_layers", Value::U32(1)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        ("attention.head_count_kv", Value::U32(kv_heads as u32)),
        ("attention.key_length", Value::U32(head_dim as u32)),
        ("attention.value_length", Value::U32(head_dim as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("rope.freq_base", Value::F32(11_158_840.0)),
        ("context_length", Value::U32(4096)),
        ("feed_forward_length", Value::U32(dense_ff as u32)),
        ("expert_count", Value::U32(TINY_EXPERTS)),
        ("expert_used_count", Value::U32(TINY_USED)),
        ("expert_feed_forward_length", Value::U32(ff as u32)),
        ("expert_shared_feed_forward_length", Value::U32(ff as u32)),
        ("expert_gating_func", Value::U32(2)),
        ("expert_weights_scale", Value::F32(2.826)),
        ("expert_weights_norm", Value::Bool(true)),
    ] {
        metadata.push((format!("{arch}.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// The bytes of a GGUF file holding a `maxwell-moe` (Maxwell-V1-Flash shaped) model,
/// scaled down: 2 layers (1 dense, 1 mixture-of-experts), hidden size 256, 4 query
/// heads of 128 (2 key/value heads) with a norm on q and k, RoPE on the whole head,
/// 8 experts of 256 with 4 used and one shared, sigmoid routing, four mHC streams
/// per block, and an indexer that the engine ignores.
pub fn tiny_maxwell_moe_gguf() -> Vec<u8> {
    use GgmlDType::{F32, Q8_0};
    let h = TINY_HIDDEN;
    let (heads, kv_heads, head_dim) = (4usize, 2usize, 128usize);
    let (experts, ff, dense_ff) = (TINY_EXPERTS as usize, 256usize, 256usize);
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
        ),
        ("output_norm.weight".into(), norm(h, next())),
        (
            "output.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 0.2, Q8_0),
        ),
        (
            "output_hc_fn.weight".into(),
            quantized(&[4, 4 * h], next(), 0.1, F32),
        ),
        (
            "output_hc_base.weight".into(),
            quantized(&[4], next(), 0.5, F32),
        ),
        (
            "output_hc_scale.weight".into(),
            quantized(&[1], next(), 1.0, F32),
        ),
    ];
    let blocks = tiny_sigmoid_moe_blocks(
        &mut seed, h, heads, kv_heads, head_dim, experts, ff, dense_ff, false, false, false,
    );
    for (name, tensor) in blocks {
        let block = name.strip_suffix(".attn_norm.weight").map(str::to_owned);
        tensors.push((name, tensor));
        if let Some(block) = block {
            for n in ["attn_q_norm", "attn_k_norm"] {
                seed += 1;
                tensors.push((format!("{block}.{n}.weight"), norm(head_dim, seed)));
            }
            for kind in ["attn", "ffn"] {
                let mut put = |part: &str, shape: &[usize], scale: f32, dtype: GgmlDType| {
                    seed += 1;
                    tensors.push((
                        format!("{block}.hc_{kind}_{part}.weight"),
                        quantized(shape, seed, scale, dtype),
                    ));
                };
                put("fn", &[24, 4 * h], 0.1, Q8_0);
                put("base", &[24], 0.5, F32);
                put("scale", &[3], 1.0, F32);
            }
        }
    }

    use gguf_file::Value;
    let arch = "maxwell-moe";
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    for (key, value) in [
        ("block_count", Value::U32(TINY_LAYERS)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        ("attention.head_count_kv", Value::U32(kv_heads as u32)),
        ("attention.key_length", Value::U32(head_dim as u32)),
        ("attention.value_length", Value::U32(head_dim as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("attention.indexer.top_k", Value::U32(16)),
        ("rope.freq_base", Value::F32(20_000_000.0)),
        ("rope.dimension_count", Value::U32(head_dim as u32)),
        ("context_length", Value::U32(4096)),
        ("leading_dense_block_count", Value::U32(1)),
        ("feed_forward_length", Value::U32(dense_ff as u32)),
        ("expert_count", Value::U32(TINY_EXPERTS)),
        ("expert_used_count", Value::U32(TINY_USED)),
        ("expert_shared_count", Value::U32(1)),
        ("expert_feed_forward_length", Value::U32(ff as u32)),
        ("expert_shared_feed_forward_length", Value::U32(ff as u32)),
        ("expert_gating_func", Value::U32(2)),
        ("expert_weights_scale", Value::F32(1.0)),
        ("expert_weights_norm", Value::Bool(true)),
        ("hyper_connection.count", Value::U32(4)),
        ("hyper_connection.epsilon", Value::F32(1e-6)),
        ("hyper_connection.sinkhorn_iterations", Value::U32(20)),
    ] {
        metadata.push((format!("{arch}.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// Layers of [`tiny_qwen35_gguf`]: three with linear attention, then one with
/// full attention.
pub const TINY_QWEN35_LAYERS: u32 = 4;

/// The bytes of a GGUF file holding a `qwen35moe` (Qwen3.5-35B-A3B shaped)
/// model, scaled down: [`TINY_QWEN35_LAYERS`] layers (three linear, one full),
/// hidden size 256, full attention with 4 query heads of 64 (2 key/value
/// heads, RoPE on 32 dimensions, a gate in `attn_q`), linear attention with 2
/// key heads and 4 value heads of 32 (convolution of 4), 8 experts of 256 with
/// 4 used and a gated shared expert, a vocabulary of 32. Matrices are Q8_0;
/// norms, the conv filters, the router and the gates are F32.
pub fn tiny_qwen35_gguf() -> Vec<u8> {
    tiny_qwen35_like(
        "qwen35moe",
        4,
        Some((TINY_EXPERTS, TINY_USED)),
        None,
        256,
        false,
        None,
    )
}

/// [`tiny_qwen35_gguf`] with the same weights, but `attn_qkv` and `attn_gate`
/// fused in one tensor, and `ssm_beta` and `ssm_alpha` in another (Qwen4).
pub fn tiny_qwen35_gguf_merged() -> Vec<u8> {
    tiny_qwen35_like(
        "qwen35moe",
        4,
        Some((TINY_EXPERTS, TINY_USED)),
        None,
        256,
        true,
        None,
    )
}

/// [`tiny_qwen35_gguf`] without the tensors named `blk.N.{tensor}.weight`.
pub fn tiny_qwen35_gguf_without(tensor: &str) -> Vec<u8> {
    tiny_qwen35_like(
        "qwen35moe",
        4,
        Some((TINY_EXPERTS, TINY_USED)),
        None,
        256,
        false,
        Some(tensor),
    )
}

/// The bytes of a GGUF file holding a dense `qwen35` (Qwen3.8-27B shaped)
/// model, scaled down: [`TINY_QWEN35_LAYERS`] layers (three linear, one full),
/// hidden size 256, full attention with 4 query heads of 64 (2 key/value
/// heads, RoPE on 32 dimensions, a gate in `attn_q` typed `swish` to exercise
/// the SiLU branch; the real GGUF declares none, which reads as sigmoid),
/// linear attention with 2 key heads and 6 value heads of 32 (three value
/// heads per key head, convolution of 4), a dense feed-forward of 256 and a
/// vocabulary of 32. Matrices are Q8_0; norms and the conv filters are F32.
pub fn tiny_qwen35_dense_gguf() -> Vec<u8> {
    tiny_qwen35_like("qwen35", 6, None, Some("swish"), 256, false, None)
}

/// The bytes of a GGUF file holding a wide `qwen35moe` (Qwen3.5-122B-A10B shaped)
/// model, scaled down: [`TINY_QWEN35_LAYERS`] layers (three linear, one full),
/// hidden size 256, linear attention with 2 key heads and 8 value heads of 32
/// (four value heads per key head, convolution of 4), 8 experts of 512 with
/// 4 used and a gated shared expert, a vocabulary of 32. Matrices are Q8_0;
/// norms, the conv filters, the router and the gates are F32.
pub fn tiny_qwen35_wide_gguf() -> Vec<u8> {
    tiny_qwen35_like(
        "qwen35moe",
        8,
        Some((TINY_EXPERTS, TINY_USED)),
        None,
        512,
        false,
        None,
    )
}

/// The bytes of a GGUF file holding a `qwen35moe` (Qwen3.5-397B-A17B shaped)
/// model, scaled down: the wide geometry of [`tiny_qwen35_wide_gguf`] but with
/// 512 experts of 32 (10 used) and a gated shared expert, so a router index can
/// go past 255.
pub fn tiny_qwen35_many_experts_gguf() -> Vec<u8> {
    tiny_qwen35_like("qwen35moe", 8, Some((512, 10)), None, 32, false, None)
}

/// A `sensenova_loop` model (SenseNova-Loop-9B shaped) scaled down: the dense
/// geometry of [`tiny_qwen35_dense_gguf`] in six logical layers over four
/// blocks (0, 1, 2 and 5), and a NextN block 6. The loop runs blocks 1 and 2
/// twice (layers 1..5), and both have mHC of two streams; a full-attention
/// layer every second one.
pub fn tiny_sensenova_gguf() -> Vec<u8> {
    tiny_qwen35_like("sensenova_loop", 6, None, None, 256, false, None)
}

/// The `sensenova_loop.*` keys the loop and the mHC add, in a model of `blocks`
/// (the last is NextN, full attention) with a full-attention layer every `interval`.
fn tiny_sensenova_entries(blocks: usize, interval: usize) -> Vec<(&'static str, gguf_file::Value)> {
    use gguf_file::Value::{self, Array, Bool, U32};
    vec![
        ("loop.start", U32(1)),
        ("loop.end", U32(3)),
        ("loop.count", U32(2)),
        ("hyper_connection.start", U32(1)),
        ("hyper_connection.end", U32(3)),
        ("hyper_connection.count", U32(2)),
        ("hyper_connection.sinkhorn_iterations", U32(20)),
        ("hyper_connection.fixed_identity", Bool(false)),
        ("hyper_connection.pre_scale", Value::F32(1.0)),
        (
            "attention.recurrent_layers",
            Array(
                (0..blocks)
                    .map(|i| Bool(i + 1 < blocks && (i + 1) % interval != 0))
                    .collect(),
            ),
        ),
    ]
}

/// The metadata of the real SenseNova-Loop-9B GGUF (`sensenova_loop`), as read
/// from its header.
pub fn sensenova_metadata() -> std::collections::HashMap<String, gguf_file::Value> {
    use gguf_file::Value::{self, String as Str, U32};
    let mut m = std::collections::HashMap::new();
    m.insert("general.architecture".into(), Str("sensenova_loop".into()));
    let mut put = |key: &str, v: Value| {
        m.insert(format!("sensenova_loop.{key}"), v);
    };
    for (key, v) in [
        ("block_count", 57),
        ("nextn_predict_layers", 1),
        ("embedding_length", 4096),
        ("context_length", 524_288),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 4),
        ("attention.key_length", 256),
        ("rope.dimension_count", 64),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 16),
        ("ssm.time_step_rank", 32),
        ("ssm.inner_size", 4096),
        ("full_attention_interval", 4),
        ("feed_forward_length", 12288),
    ] {
        put(key, U32(v));
    }
    put("attention.layer_norm_rms_epsilon", Value::F32(1e-6));
    put("rope.freq_base", Value::F32(1e7));
    put("rope.scaling.type", Str("yarn".into()));
    put("rope.scaling.factor", Value::F32(2.0));
    put("rope.scaling.original_context_length", U32(262_144));
    for (key, v) in tiny_sensenova_entries(57, 4) {
        put(key, v);
    }
    // The real loop and mHC ranges, and the nextn block's full attention.
    for (key, v) in [
        ("loop.start", 4),
        ("loop.end", 28),
        ("hyper_connection.start", 4),
        ("hyper_connection.end", 28),
    ] {
        put(key, U32(v));
    }
    m
}

/// The shared bytes of [`tiny_qwen35_gguf`], [`tiny_qwen35_dense_gguf`] and
/// [`tiny_qwen35_wide_gguf`]: a `qwen35*` model of architecture `arch` with
/// `v_heads` value heads in each linear block, experts (or a dense feed-forward
/// when `moe` is `None`) of `ff` with a gated shared expert, `moe` being the
/// experts and the used ones, and the gate of the full attention typed
/// `gate_type` when given. `merged` fuses the linear block's projections as
/// Qwen4 does; `omit` leaves out the tensors named `blk.N.{omit}.weight`.
fn tiny_qwen35_like(
    arch: &str,
    v_heads: usize,
    moe: Option<(u32, u32)>,
    gate_type: Option<&str>,
    ff: usize,
    merged: bool,
    omit: Option<&str>,
) -> Vec<u8> {
    use GgmlDType::{F32, Q8_0};
    let h = TINY_HIDDEN;
    let looped = arch == "sensenova_loop";
    // The tiny `sensenova_loop` has blocks 0, 1, 2 (the loop runs 1..3 twice) and 5,
    // a full-attention block every second layer, and the NextN block 6.
    let blocks: Vec<usize> = if looped {
        vec![0, 1, 2, 5, 6]
    } else {
        (0..TINY_QWEN35_LAYERS as usize).collect()
    };
    let interval = if looped {
        2
    } else {
        TINY_QWEN35_LAYERS as usize
    };
    let (heads, kv_heads, head_dim, rope) = (4usize, 2usize, 64usize, 32usize);
    let (k_heads, state, kernel) = (2usize, 32usize, 4usize);
    let inner = v_heads * state;
    let channels = 2 * k_heads * state + inner;
    let (experts_n, used_n) = moe.unwrap_or((TINY_EXPERTS, TINY_USED));
    let experts = experts_n as usize;
    let moe = moe.is_some();
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
        ),
        ("output_norm.weight".into(), norm(h, next())),
        (
            "output.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 0.2, Q8_0),
        ),
    ];
    for &l in &blocks {
        let p = format!("blk.{l}");
        let mut put = |name: &str, t: QTensor| tensors.push((format!("{p}.{name}"), t));
        put("attn_norm.weight", norm(h, next()));
        put("post_attention_norm.weight", norm(h, next()));
        if looped && (1..3).contains(&l) {
            for which in ["attn", "ffn"] {
                put(
                    &format!("hc_{which}_fn.weight"),
                    quantized(&[8, 2 * h], next(), 0.3, F32),
                );
                put(
                    &format!("hc_{which}_fn.bias"),
                    quantized(&[8], next(), 0.3, F32),
                );
            }
        }
        if looped && l == 6 {
            for (name, shape) in [
                ("enorm", vec![h]),
                ("hnorm", vec![h]),
                ("shared_head_norm", vec![h]),
            ] {
                put(&format!("nextn.{name}.weight"), norm(shape[0], next()));
            }
            put(
                "nextn.eh_proj.weight",
                quantized(&[h, 2 * h], next(), 0.1, Q8_0),
            );
        }
        if (l + 1) % interval == 0 || l == 6 {
            put(
                "attn_q.weight",
                quantized(&[2 * heads * head_dim, h], next(), 0.1, Q8_0),
            );
            put(
                "attn_k.weight",
                quantized(&[kv_heads * head_dim, h], next(), 0.1, Q8_0),
            );
            put(
                "attn_v.weight",
                quantized(&[kv_heads * head_dim, h], next(), 0.1, Q8_0),
            );
            put(
                "attn_output.weight",
                quantized(&[h, heads * head_dim], next(), 0.1, Q8_0),
            );
            put("attn_q_norm.weight", norm(head_dim, next()));
            put("attn_k_norm.weight", norm(head_dim, next()));
        } else {
            let mut pair = |names: (&str, &str), fused: &str, rows: (usize, usize)| {
                let first = values(&[rows.0, h], next(), 0.1);
                let second = values(&[rows.1, h], next(), 0.1);
                let q = |t: &Tensor| QTensor::quantize(t, Q8_0).unwrap();
                if merged {
                    put(
                        &format!("{fused}.weight"),
                        q(&Tensor::cat(&[&first, &second], 0).unwrap()),
                    );
                } else {
                    put(&format!("{}.weight", names.0), q(&first));
                    put(&format!("{}.weight", names.1), q(&second));
                }
            };
            pair(
                ("attn_qkv", "attn_gate"),
                "attn_qkv_gate",
                (channels, inner),
            );
            pair(
                ("ssm_beta", "ssm_alpha"),
                "ssm_beta_alpha",
                (v_heads, v_heads),
            );
            put(
                "ssm_conv1d.weight",
                quantized(&[channels, kernel], next(), 0.5, F32),
            );
            put("ssm_dt.bias", quantized(&[v_heads], next(), 1.0, F32));
            // Negative, as the GGUF holds `-exp(A_log)`.
            let a = (values(&[v_heads], next(), 0.5).abs().unwrap() * -1.0).unwrap();
            put("ssm_a", QTensor::quantize(&a, F32).unwrap());
            put("ssm_norm.weight", norm(state, next()));
            put("ssm_out.weight", quantized(&[h, inner], next(), 0.1, Q8_0));
        }
        if moe {
            put(
                "ffn_gate_inp.weight",
                quantized(&[experts, h], next(), 0.5, F32),
            );
            put(
                "ffn_gate_inp_shexp.weight",
                quantized(&[h], next(), 0.5, F32),
            );
            for (name, shape) in [
                ("ffn_gate_exps", [experts, ff, h]),
                ("ffn_up_exps", [experts, ff, h]),
                ("ffn_down_exps", [experts, h, ff]),
            ] {
                put(
                    &format!("{name}.weight"),
                    quantized(&shape, next(), 0.1, Q8_0),
                );
            }
            for (name, shape) in [
                ("ffn_gate_shexp", [ff, h]),
                ("ffn_up_shexp", [ff, h]),
                ("ffn_down_shexp", [h, ff]),
            ] {
                put(
                    &format!("{name}.weight"),
                    quantized(&shape, next(), 0.1, Q8_0),
                );
            }
        } else {
            for (name, shape) in [
                ("ffn_gate.weight", [ff, h]),
                ("ffn_up.weight", [ff, h]),
                ("ffn_down.weight", [h, ff]),
            ] {
                put(name, quantized(&shape, next(), 0.1, Q8_0));
            }
        }
    }

    use gguf_file::Value;
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    let layers = if looped { 7 } else { TINY_QWEN35_LAYERS };
    let mut entries = vec![
        ("block_count", Value::U32(layers)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        ("attention.head_count_kv", Value::U32(kv_heads as u32)),
        ("attention.key_length", Value::U32(head_dim as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
    ];
    if let Some(gate_type) = gate_type {
        entries.push((
            "attention.output_gate_type",
            Value::String(gate_type.into()),
        ));
    }
    entries.extend([
        ("rope.dimension_count", Value::U32(rope as u32)),
        ("rope.freq_base", Value::F32(1e6)),
        ("context_length", Value::U32(4096)),
    ]);
    if moe {
        entries.extend([
            ("expert_count", Value::U32(experts_n)),
            ("expert_used_count", Value::U32(used_n)),
            ("expert_feed_forward_length", Value::U32(ff as u32)),
        ]);
    } else {
        entries.push(("feed_forward_length", Value::U32(ff as u32)));
    }
    entries.extend([
        ("ssm.conv_kernel", Value::U32(kernel as u32)),
        ("ssm.state_size", Value::U32(state as u32)),
        ("ssm.group_count", Value::U32(k_heads as u32)),
        ("ssm.time_step_rank", Value::U32(v_heads as u32)),
        ("ssm.inner_size", Value::U32(inner as u32)),
        ("full_attention_interval", Value::U32(interval as u32)),
    ]);
    if looped {
        entries.extend(tiny_sensenova_entries(layers as usize, interval));
        entries.push(("nextn_predict_layers", Value::U32(1)));
    }
    for (key, value) in entries {
        metadata.push((format!("{arch}.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors
        .iter()
        .filter(|(n, _)| omit.is_none_or(|o| !n.ends_with(&format!(".{o}.weight"))))
        .map(|(n, t)| (n.as_str(), t))
        .collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// Hidden size of [`tiny_qwen4exp_gguf`]; small because every tensor is F32.
pub const TINY_QWEN4_HIDDEN: usize = 32;
/// Hyper-connection streams of the tiny `qwen4exp` models.
pub const TINY_QWEN4_STREAMS: usize = 2;
/// Rank of the hyper-connection gates of the tiny `qwen4exp` models.
pub const TINY_QWEN4_RANK: usize = 32;
/// Table rows of each head of the tiny PLE: vocabularies of primes.
pub const TINY_PLE_VOCABS: [u64; 4] = [11, 13, 17, 19];
/// The end-of-sequence token of the tiny PLE's n-gram hash.
pub const TINY_PLE_EOS: u32 = 7;

/// A `qwen4exp` (Qwen4-35B-A3B shaped) model without the PLE, scaled down:
/// four blocks (three linear, one full), hidden size 32 in two
/// hyper-connection streams of rank 32, 4 experts of 32 with 2 used and a gated
/// shared expert, fused linear projections, a vocabulary of 32. Matrices are Q8_0; norms, the convolutions, the router and its gates are F32.
pub fn tiny_qwen4exp_gguf() -> Vec<u8> {
    tiny_qwen4exp(false)
}

/// [`tiny_qwen4exp_gguf`] plus the PLE in block 1: n-grams of 3 hashed to 2
/// rows per size (4 heads of 32 values, so 128 columns), a convolution of 2
/// (reading 3 inputs back), a table of 60 rows in IQ4_NL and EOS 7.
pub fn tiny_qwen4exp_ple_gguf() -> Vec<u8> {
    tiny_qwen4exp(true)
}

fn tiny_qwen4exp(ple: bool) -> Vec<u8> {
    use GgmlDType::{F32, Q8_0};
    let (h, s, rank) = (TINY_QWEN4_HIDDEN, TINY_QWEN4_STREAMS, TINY_QWEN4_RANK);
    let hc = s * h;
    let (heads, kv_heads, head_dim, rope) = (4usize, 2usize, 8usize, 4usize);
    let (k_heads, v_heads, state, kernel) = (2usize, 4usize, 8usize, 4usize);
    let inner = v_heads * state;
    let channels = 2 * k_heads * state + inner;
    let (experts, used, ff) = (4usize, 2usize, 32usize);
    let seed = std::cell::Cell::new(100u64);
    let next = || {
        seed.set(seed.get() + 1);
        seed.get()
    };
    let q = |shape: &[usize], scale: f32| quantized(shape, next(), scale, Q8_0);
    let f = |shape: &[usize], scale: f32| quantized(shape, next(), scale, F32);
    let mut tensors: Vec<(String, QTensor)> = vec![
        ("token_embd.weight".into(), q(&[TINY_VOCAB, h], 1.0)),
        ("output.weight".into(), q(&[TINY_VOCAB, h], 0.5)),
        ("output_hc_norm.weight".into(), norm(hc, 7)),
        ("output_hc_down.weight".into(), q(&[rank, hc], 0.3)),
        ("output_hc_up.weight".into(), q(&[hc, rank], 0.3)),
    ];
    for l in 0..4usize {
        let p = format!("blk.{l}");
        let mut put = |name: &str, t: QTensor| tensors.push((format!("{p}.{name}"), t));
        for which in ["attn", "ffn"] {
            put(&format!("hc_{which}_norm.weight"), norm(hc, 20 + l as u64));
            put(&format!("hc_{which}_up.weight"), q(&[hc, rank], 0.3));
            put(
                &format!("hc_{which}_down_inject.weight"),
                q(&[rank + s, hc], 0.3),
            );
        }
        if l == 3 {
            put("attn_q.weight", q(&[2 * heads * head_dim, h], 0.3));
            put("attn_k.weight", q(&[kv_heads * head_dim, h], 0.3));
            put("attn_v.weight", q(&[kv_heads * head_dim, h], 0.3));
            put("attn_output.weight", q(&[h, heads * head_dim], 0.3));
            put("attn_q_norm.weight", norm(head_dim, 30));
            put("attn_k_norm.weight", norm(head_dim, 31));
        } else {
            put("attn_qkv_gate.weight", q(&[channels + inner, h], 0.3));
            put("ssm_beta_alpha.weight", q(&[2 * v_heads, h], 0.3));
            put("ssm_conv1d.weight", f(&[channels, kernel], 0.5));
            put("ssm_dt.bias", f(&[v_heads], 1.0));
            let a = (values(&[v_heads], 32 + l as u64, 0.5).abs().unwrap() * -1.0).unwrap();
            put("ssm_a", QTensor::quantize(&a, F32).unwrap());
            put("ssm_norm.weight", norm(state, 33));
            put("ssm_out.weight", q(&[h, inner], 0.3));
        }
        put("ffn_gate_inp.weight", f(&[experts, h], 0.5));
        put("ffn_gate_inp_shexp.weight", f(&[h], 0.5));
        for (name, shape) in [
            ("ffn_gate_exps", [experts, ff, h]),
            ("ffn_up_exps", [experts, ff, h]),
            ("ffn_down_exps", [experts, h, ff]),
        ] {
            put(&format!("{name}.weight"), q(&shape, 0.3));
        }
        for (name, shape) in [
            ("ffn_gate_shexp", [ff, h]),
            ("ffn_up_shexp", [ff, h]),
            ("ffn_down_shexp", [h, ff]),
        ] {
            put(&format!("{name}.weight"), q(&shape, 0.3));
        }
        if ple && l == 1 {
            put("ple_key.weight", q(&[hc, 128], 0.3));
            put("ple_value.weight", q(&[h, 128], 0.3));
            for name in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                put(&format!("{name}.weight"), norm(hc, 40));
            }
            put("ple_conv1d.weight", f(&[hc, 2], 0.7));
        }
    }
    let rows: usize = TINY_PLE_VOCABS.iter().sum::<u64>() as usize;
    if ple {
        // IQ4_NL blocks by hand: a small f16 scale, then 16 bytes of nibbles.
        let mut raw = Vec::new();
        for i in 0..rows {
            raw.extend(half::f16::from_f32(0.01 + 0.002 * (i % 7) as f32).to_le_bytes());
            raw.extend((0..16u32).map(|j| ((i as u32 * 5 + j * 3) % 251) as u8));
        }
        let table = candle_core::quantized::ggml_file::qtensor_from_ggml(
            GgmlDType::IQ4_NL,
            &raw,
            vec![rows, 32],
            &Device::Cpu,
        )
        .unwrap();
        tensors.push(("per_layer_token_embd.weight".into(), table));
    }

    use gguf_file::Value::{self, Array, Bool, I32, U32, U64};
    let mut metadata: Vec<(String, Value)> = vec![(
        "general.architecture".into(),
        Value::String("qwen4exp".into()),
    )];
    let mut entries = vec![
        ("block_count", U32(4)),
        ("embedding_length", U32(h as u32)),
        ("attention.head_count", U32(heads as u32)),
        ("attention.head_count_kv", U32(kv_heads as u32)),
        ("attention.key_length", U32(head_dim as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("rope.dimension_count", U32(rope as u32)),
        ("rope.freq_base", Value::F32(1e6)),
        ("context_length", U32(4096)),
        ("expert_count", U32(experts as u32)),
        ("expert_used_count", U32(used as u32)),
        ("expert_feed_forward_length", U32(ff as u32)),
        ("ssm.conv_kernel", U32(kernel as u32)),
        ("ssm.state_size", U32(state as u32)),
        ("ssm.group_count", U32(k_heads as u32)),
        ("ssm.time_step_rank", U32(v_heads as u32)),
        ("ssm.inner_size", U32(inner as u32)),
        ("full_attention_interval", U32(4)),
        ("hyper_connection.count", U32(s as u32)),
        ("hyper_connection.low_rank", U32(rank as u32)),
        ("attention.indexer.top_k", U32(2048)),
        (
            "attention.recurrent_layers",
            Array(vec![Bool(true), Bool(true), Bool(true), Bool(false)]),
        ),
        (
            "attention.compress_ratios",
            Array(vec![I32(0), I32(0), I32(0), I32(4)]),
        ),
    ];
    if ple {
        let offsets: Vec<u64> = TINY_PLE_VOCABS
            .iter()
            .scan(0, |at, v| {
                let o = *at;
                *at += v;
                Some(o)
            })
            .collect();
        entries.extend([
            ("ple.layers", Array(vec![I32(1)])),
            ("ple.ngram_size", U32(3)),
            ("ple.heads_per_ngram", U32(2)),
            ("ple.conv_kernel", U32(2)),
            ("ple.eos_token_id", U32(TINY_PLE_EOS)),
            ("embedding_length_per_layer_input", U32(32)),
            (
                "ple.layer_multipliers",
                Array(
                    [
                        0x9E37_79B9_7F4A_7C15u64,
                        0xC2B2_AE3D_27D4_EB4F,
                        0x1656_67B1_9E37_79F9,
                    ]
                    .iter()
                    .map(|&m| U64(m))
                    .collect(),
                ),
            ),
            (
                "ple.head_offsets",
                Array(offsets.into_iter().map(U64).collect()),
            ),
            (
                "ple.head_vocab_sizes",
                Array(TINY_PLE_VOCABS.iter().map(|&v| U64(v)).collect()),
            ),
        ]);
    }
    for (key, value) in entries {
        metadata.push((format!("qwen4exp.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// The metadata of the real Qwen4-35B-A3B GGUF (`qwen4exp`), as read from its header.
pub fn qwen4exp_metadata() -> std::collections::HashMap<String, gguf_file::Value> {
    use gguf_file::Value::{self, Array, Bool, I32, String as Str, U32, U64};
    let mut m = std::collections::HashMap::new();
    m.insert("general.architecture".into(), Str("qwen4exp".into()));
    let mut put = |key: &str, v: Value| {
        m.insert(format!("qwen4exp.{key}"), v);
    };
    for (key, v) in [
        ("block_count", 40),
        ("embedding_length", 2048),
        ("context_length", 1_048_576),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("rope.dimension_count", 64),
        ("expert_count", 256),
        ("expert_used_count", 8),
        ("expert_feed_forward_length", 512),
        ("expert_shared_feed_forward_length", 512),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 16),
        ("ssm.time_step_rank", 32),
        ("ssm.inner_size", 4096),
        ("full_attention_interval", 4),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 256),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 8),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 248_044),
        ("embedding_length_per_layer_input", 128),
    ] {
        put(key, U32(v));
    }
    put("attention.layer_norm_rms_epsilon", Value::F32(1e-6));
    put("rope.freq_base", Value::F32(1e7));
    let recurrent = (0..40).map(|i| Bool((i + 1) % 4 != 0)).collect();
    put("attention.recurrent_layers", Array(recurrent));
    let ratios = (0..40)
        .map(|i| I32(if (i + 1) % 4 == 0 { 4 } else { 0 }))
        .collect();
    put("attention.compress_ratios", Array(ratios));
    put("ple.layers", Array(vec![I32(1)]));
    let u64s = |v: &[u64]| Array(v.iter().map(|&x| U64(x)).collect());
    put(
        "ple.layer_multipliers",
        u64s(&[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]),
    );
    put(
        "ple.head_offsets",
        u64s(&[
            0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
            90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
        ]),
    );
    put(
        "ple.head_vocab_sizes",
        u64s(&[
            10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
            10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
        ]),
    );
    m
}

/// The bytes of a GGUF file holding a `deepseek2` (GLM-4.7-Flash shaped)
/// model, scaled down: 2 layers (0 dense, 1 mixture-of-experts), hidden size
/// 256, 4 heads with multi-head latent attention (query rank 64, key/value
/// rank 64, 64 + 32 key dims, 64 value dims), 8 experts of 128 with 4 used and
/// one shared, a dense feed-forward of 256, a vocabulary of 32. Matrices are
/// Q8_0; norms, the expert bias and the router are F32. Shapes are in candle
/// order, tensor names as in the real header.
pub fn tiny_mla_gguf() -> Vec<u8> {
    use GgmlDType::{F32, Q8_0};
    let h = TINY_HIDDEN;
    let heads = 4usize;
    let (q_lora, kv_lora, nope, rope, value) = (64usize, 64usize, 64usize, 32usize, 64usize);
    let (experts, ff, dense_ff) = (TINY_EXPERTS as usize, 128usize, 256usize);
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
        ),
        ("output_norm.weight".into(), norm(h, next())),
        (
            "output.weight".into(),
            quantized(&[TINY_VOCAB, h], next(), 0.2, Q8_0),
        ),
    ];
    for l in 0..TINY_LAYERS {
        let p = format!("blk.{l}");
        let mut put = |name: &str, t: QTensor| tensors.push((format!("{p}.{name}"), t));
        put("attn_norm.weight", norm(h, next()));
        put(
            "attn_q_a.weight",
            quantized(&[q_lora, h], next(), 0.1, Q8_0),
        );
        put("attn_q_a_norm.weight", norm(q_lora, next()));
        put(
            "attn_q_b.weight",
            quantized(&[heads * (nope + rope), q_lora], next(), 0.1, Q8_0),
        );
        put(
            "attn_kv_a_mqa.weight",
            quantized(&[kv_lora + rope, h], next(), 0.1, Q8_0),
        );
        put("attn_kv_a_norm.weight", norm(kv_lora, next()));
        put(
            "attn_k_b.weight",
            quantized(&[heads, kv_lora, nope], next(), 0.1, Q8_0),
        );
        put(
            "attn_v_b.weight",
            quantized(&[heads, value, kv_lora], next(), 0.1, Q8_0),
        );
        put(
            "attn_output.weight",
            quantized(&[h, heads * value], next(), 0.1, Q8_0),
        );
        put("ffn_norm.weight", norm(h, next()));
        if l == 0 {
            put(
                "ffn_gate.weight",
                quantized(&[dense_ff, h], next(), 0.1, Q8_0),
            );
            put(
                "ffn_up.weight",
                quantized(&[dense_ff, h], next(), 0.1, Q8_0),
            );
            put(
                "ffn_down.weight",
                quantized(&[h, dense_ff], next(), 0.1, Q8_0),
            );
        } else {
            put(
                "ffn_gate_inp.weight",
                quantized(&[experts, h], next(), 0.5, F32),
            );
            put("exp_probs_b.bias", quantized(&[experts], next(), 0.1, F32));
            for (name, shape) in [
                ("ffn_gate_exps", [experts, ff, h]),
                ("ffn_up_exps", [experts, ff, h]),
                ("ffn_down_exps", [experts, h, ff]),
            ] {
                put(
                    &format!("{name}.weight"),
                    quantized(&shape, next(), 0.1, Q8_0),
                );
            }
            for (name, shape) in [
                ("ffn_gate_shexp", [ff, h]),
                ("ffn_up_shexp", [ff, h]),
                ("ffn_down_shexp", [h, ff]),
            ] {
                put(
                    &format!("{name}.weight"),
                    quantized(&shape, next(), 0.1, Q8_0),
                );
            }
        }
    }

    use gguf_file::Value;
    let arch = "deepseek2";
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    for (key, value) in [
        ("block_count", Value::U32(TINY_LAYERS)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        ("attention.head_count_kv", Value::U32(1)),
        // The absorbed form llama.cpp stores: one latent "head" of
        // kv_lora + rope keys and kv_lora values.
        ("attention.key_length", Value::U32((kv_lora + rope) as u32)),
        ("attention.value_length", Value::U32(kv_lora as u32)),
        ("attention.key_length_mla", Value::U32((nope + rope) as u32)),
        ("attention.value_length_mla", Value::U32(value as u32)),
        ("attention.q_lora_rank", Value::U32(q_lora as u32)),
        ("attention.kv_lora_rank", Value::U32(kv_lora as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("rope.dimension_count", Value::U32(rope as u32)),
        ("rope.freq_base", Value::F32(1e6)),
        ("context_length", Value::U32(4096)),
        ("leading_dense_block_count", Value::U32(1)),
        ("feed_forward_length", Value::U32(dense_ff as u32)),
        ("expert_count", Value::U32(TINY_EXPERTS)),
        ("expert_used_count", Value::U32(TINY_USED)),
        ("expert_shared_count", Value::U32(1)),
        ("expert_feed_forward_length", Value::U32(ff as u32)),
        ("expert_group_count", Value::U32(1)),
        ("expert_group_used_count", Value::U32(1)),
        ("expert_gating_func", Value::U32(2)),
        ("expert_weights_scale", Value::F32(1.8)),
        ("expert_weights_norm", Value::Bool(true)),
    ] {
        metadata.push((format!("{arch}.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// Hidden size of [`tiny_glm5_next_gguf`]: one Q8_0 block.
pub const TINY_GLM5_HIDDEN: usize = 32;

/// The bytes of a GGUF file holding a `glm5-next` (GLM-5.3-Flash shaped) model,
/// scaled down: four blocks (three with KDA and a dense feed-forward, then one with
/// sparse attention and experts), hidden size 32 in four hyper-connection streams
/// (20 Sinkhorn iterations), two heads of KDA with 32 values each (convolution of 4,
/// decay bounded at -5), latent attention without RoPE (query rank 32, latent 4,
/// 4 key and 16 value dimensions per head), an indexer of 2 heads of 4 over pools
/// of 2 positions that keeps 2 positions' worth (one pool), 4 experts of 32 with 2
/// used and one shared, SwiGLU limited at 10, and a vocabulary of 32. Matrices are
/// Q8_0 (a row of them gives the same bits alone or in a batch); the 3-D latent
/// projections, the filters, the norms and the biases are F32. Shapes are in candle
/// order, tensor names as in the real header.
pub fn tiny_glm5_next_gguf() -> Vec<u8> {
    tiny_glm5_next(false)
}

/// [`tiny_glm5_next_gguf`] with a NextN block after the trunk, as the real file has:
/// `blk.4` holds sparse attention and experts but no hyper-connections, plus
/// `nextn.eh_proj` (hidden, 2 * hidden), `nextn.enorm`, `nextn.hnorm` and
/// `nextn.shared_head_norm`. `block_count` is 5 and `nextn_predict_layers` 1; the
/// per-block arrays have five entries, the NextN block's SwiGLU limit being 6.
pub fn tiny_glm5_next_mtp_gguf() -> Vec<u8> {
    tiny_glm5_next(true)
}

fn tiny_glm5_next(nextn: bool) -> Vec<u8> {
    use GgmlDType::{F32, Q8_0};
    use gguf_file::Value;
    use std::cell::{Cell, RefCell};
    let h = TINY_GLM5_HIDDEN;
    let (heads, kda_dim, kernel) = (2usize, 32usize, 4usize);
    let inner = heads * kda_dim;
    let (q_lora, kv_lora, nope, value) = (32usize, 4usize, 4usize, 16usize);
    let (iheads, ikey, kpool) = (2usize, 4usize, 2usize);
    let (experts, ff, dense_ff) = (4usize, 32usize, 64usize);
    let layers = 4usize;
    let seed = Cell::new(0u64);
    let next = || {
        seed.set(seed.get() + 1);
        seed.get()
    };
    let tensors = RefCell::new(Vec::<(String, QTensor)>::new());
    let add = |name: String, t: QTensor| tensors.borrow_mut().push((name, t));
    let weight = |name: String, shape: &[usize], scale: f32, dtype: GgmlDType| {
        add(name, quantized(shape, next(), scale, dtype));
    };
    add(
        "token_embd.weight".into(),
        quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
    );
    add("output_norm.weight".into(), norm(h, next()));
    add(
        "output.weight".into(),
        quantized(&[TINY_VOCAB, h], next(), 0.5, Q8_0),
    );
    for l in 0..layers + usize::from(nextn) {
        let p = format!("blk.{l}");
        let named = |name: &str| format!("{p}.{name}");
        // Matrices (`m`) in Q8_0, everything else (`f`) in F32.
        let m = |name: &str, shape: &[usize]| weight(named(name), shape, 0.3, Q8_0);
        let f = |name: &str, shape: &[usize], scale: f32| weight(named(name), shape, scale, F32);
        // The NextN block has no hyper-connections.
        if l < layers {
            for kind in ["attn", "ffn"] {
                m(&format!("hc_{kind}_fn.weight"), &[24, 4 * h]);
                f(&format!("hc_{kind}_base.weight"), &[24], 0.5);
                f(&format!("hc_{kind}_scale.weight"), &[3], 1.0);
            }
        }
        add(named("attn_norm.weight"), norm(h, next()));
        add(named("ffn_norm.weight"), norm(h, next()));
        if l < 3 {
            m("attn_q.weight", &[inner, h]);
            m("attn_k.weight", &[inner, h]);
            m("attn_v.weight", &[inner, h]);
            m("attn_output.weight", &[h, inner]);
            for qkv in ["q", "k", "v"] {
                f(
                    &format!("ssm_conv1d_{qkv}.weight"),
                    &[inner, 1, kernel],
                    0.5,
                );
            }
            m("ssm_f_a.weight", &[kda_dim, h]);
            m("ssm_f_b.weight", &[inner, kda_dim]);
            m("ssm_g_a.weight", &[kda_dim, h]);
            m("ssm_g_b.weight", &[inner, kda_dim]);
            m("ssm_beta.weight", &[heads, h]);
            f("ssm_dt.bias", &[inner], 0.5);
            // Negative, as the GGUF holds `-exp(A_log)`.
            let a = (values(&[heads], next(), 0.5).abs().unwrap() * -1.0).unwrap();
            add(named("ssm_a"), QTensor::quantize(&a, F32).unwrap());
            add(named("ssm_norm.weight"), norm(kda_dim, next()));
            m("ffn_gate.weight", &[dense_ff, h]);
            m("ffn_up.weight", &[dense_ff, h]);
            m("ffn_down.weight", &[h, dense_ff]);
        } else {
            m("attn_q_a.weight", &[q_lora, h]);
            add(named("attn_q_a_norm.weight"), norm(q_lora, next()));
            add(named("attn_kv_a_norm.weight"), norm(kv_lora, next()));
            add(named("indexer.k_norm.weight"), norm(ikey, next()));
            f("indexer.k_norm.bias", &[ikey], 0.1);
            f("attn_k_b.weight", &[heads, kv_lora, nope], 0.3);
            f("attn_v_b.weight", &[heads, value, kv_lora], 0.3);
            f("indexer_compressor_ape.weight", &[kpool, ikey], 0.3);
            f("exp_probs_b.bias", &[experts], 0.1);
            for (name, shape) in [
                ("attn_q_b.weight", vec![heads * nope, q_lora]),
                ("attn_kv_a_mqa.weight", vec![kv_lora, h]),
                ("attn_output.weight", vec![h, heads * value]),
                ("indexer.attn_k.weight", vec![ikey, h]),
                ("indexer.attn_q_b.weight", vec![iheads * ikey, q_lora]),
                ("indexer.proj.weight", vec![iheads, h]),
                ("indexer_compressor_gate.weight", vec![ikey, h]),
                ("ffn_gate_inp.weight", vec![experts, h]),
                ("ffn_gate_exps.weight", vec![experts, ff, h]),
                ("ffn_up_exps.weight", vec![experts, ff, h]),
                ("ffn_down_exps.weight", vec![experts, h, ff]),
                ("ffn_gate_shexp.weight", vec![ff, h]),
                ("ffn_up_shexp.weight", vec![ff, h]),
                ("ffn_down_shexp.weight", vec![h, ff]),
            ] {
                m(name, &shape);
            }
            if l == layers {
                m("nextn.eh_proj.weight", &[h, 2 * h]);
                add(named("nextn.enorm.weight"), norm(h, next()));
                add(named("nextn.hnorm.weight"), norm(h, next()));
                add(named("nextn.shared_head_norm.weight"), norm(h, next()));
            }
        }
    }
    let tensors = tensors.into_inner();

    let arch = "glm5-next";
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    let floats = |limit: f32| {
        let mut limits = vec![Value::F32(limit); layers];
        if nextn {
            limits.push(Value::F32(6.0));
        }
        Value::Array(limits)
    };
    let blocks = layers + usize::from(nextn);
    for (key, value) in [
        ("block_count", Value::U32(blocks as u32)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        (
            "attention.head_count_kv",
            Value::Array(
                [0u32, 0, 0, 1, 1][..blocks]
                    .iter()
                    .map(|&n| Value::U32(n))
                    .collect(),
            ),
        ),
        ("attention.key_length", Value::U32(kv_lora as u32)),
        ("attention.value_length", Value::U32(kv_lora as u32)),
        ("attention.key_length_mla", Value::U32(nope as u32)),
        ("attention.value_length_mla", Value::U32(value as u32)),
        ("attention.q_lora_rank", Value::U32(q_lora as u32)),
        ("attention.kv_lora_rank", Value::U32(kv_lora as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.layer_norm_epsilon", Value::F32(1e-6)),
        ("attention.indexer.head_count", Value::U32(iheads as u32)),
        ("attention.indexer.key_length", Value::U32(ikey as u32)),
        ("attention.indexer.top_k", Value::U32(2)),
        ("attention.indexer.kpool", Value::U32(kpool as u32)),
        ("kda.head_dim", Value::U32(kda_dim as u32)),
        ("kda.gate_lower_bound", Value::F32(-5.0)),
        ("ssm.conv_kernel", Value::U32(kernel as u32)),
        ("hyper_connection.count", Value::U32(4)),
        ("hyper_connection.epsilon", Value::F32(1e-6)),
        ("hyper_connection.sinkhorn_iterations", Value::U32(20)),
        ("rope.dimension_count", Value::U32(0)),
        ("context_length", Value::U32(64)),
        ("leading_dense_block_count", Value::U32(3)),
        ("feed_forward_length", Value::U32(dense_ff as u32)),
        ("expert_count", Value::U32(experts as u32)),
        ("expert_used_count", Value::U32(2)),
        ("expert_shared_count", Value::U32(1)),
        ("expert_feed_forward_length", Value::U32(ff as u32)),
        ("expert_shared_feed_forward_length", Value::U32(ff as u32)),
        ("expert_gating_func", Value::U32(2)),
        ("expert_weights_scale", Value::F32(2.5)),
        ("expert_weights_norm", Value::Bool(true)),
        ("swiglu_clamp_exp", floats(10.0)),
        ("swiglu_clamp_shexp", floats(10.0)),
    ] {
        metadata.push((format!("{arch}.{key}"), value));
    }
    if nextn {
        metadata.push((format!("{arch}.nextn_predict_layers"), Value::U32(1)));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// Hidden size of [`tiny_raon1_gguf`]: one Q8_0 block.
pub const TINY_RAON_HIDDEN: usize = 32;

/// The bytes of a GGUF file holding a `raon1` (Raon-1-mini shaped) model, scaled down:
/// four blocks (0-2 with RDA, 3 with gated NoPE latent attention; 0 dense, 1-3 with
/// experts), hidden size 32 in four hyper-connection streams mixed with Raon's
/// Helmert chart, two RDA heads of 32 (convolution of 4, forget gate bounded at -5,
/// write-gate rank 8), latent attention with 4 NoPE and 4 unrotated "rope" key
/// dimensions, 16 value dimensions and an output gate, SiTU activations, 4 experts of
/// 32 with 2 used and one shared, and effort steering on block 2. Matrices are Q8_0;
/// the 3-D latent projections, filters, norms and biases are F32.
pub fn tiny_raon1_gguf() -> Vec<u8> {
    use GgmlDType::{F32, Q8_0};
    use gguf_file::Value;
    use std::cell::{Cell, RefCell};
    let h = TINY_RAON_HIDDEN;
    let (heads, rda_dim, kernel, rank) = (2usize, 32usize, 4usize, 8usize);
    let inner = heads * rda_dim;
    let (q_lora, kv_lora, nope, rope, value) = (32usize, 4usize, 4usize, 4usize, 16usize);
    let (experts, ff, dense_ff) = (4usize, 32usize, 64usize);
    let layers = 4usize;
    let seed = Cell::new(0u64);
    let next = || {
        seed.set(seed.get() + 1);
        seed.get()
    };
    let tensors = RefCell::new(Vec::<(String, QTensor)>::new());
    let add = |name: String, t: QTensor| tensors.borrow_mut().push((name, t));
    let weight = |name: String, shape: &[usize], scale: f32, dtype: GgmlDType| {
        add(name, quantized(shape, next(), scale, dtype));
    };
    add(
        "token_embd.weight".into(),
        quantized(&[TINY_VOCAB, h], next(), 1.0, Q8_0),
    );
    add("output_norm.weight".into(), norm(h, next()));
    add(
        "output.weight".into(),
        quantized(&[TINY_VOCAB, h], next(), 0.5, Q8_0),
    );
    for l in 0..layers {
        let p = format!("blk.{l}");
        let named = |name: &str| format!("{p}.{name}");
        let m = |name: &str, shape: &[usize]| weight(named(name), shape, 0.3, Q8_0);
        let f = |name: &str, shape: &[usize], scale: f32| weight(named(name), shape, scale, F32);
        for kind in ["attn", "ffn"] {
            m(&format!("hc_{kind}_fn.weight"), &[17, 4 * h]);
            f(&format!("hc_{kind}_base.weight"), &[17], 0.5);
            f(&format!("hc_{kind}_scale.weight"), &[4], 1.0);
        }
        add(named("attn_norm.weight"), norm(h, next()));
        add(named("ffn_norm.weight"), norm(h, next()));
        if l < 3 {
            m("attn_q.weight", &[inner, h]);
            m("attn_k.weight", &[inner, h]);
            m("attn_v.weight", &[inner, h]);
            m("attn_output.weight", &[h, inner]);
            for qkv in ["q", "k", "v"] {
                f(
                    &format!("ssm_conv1d_{qkv}.weight"),
                    &[inner, 1, kernel],
                    0.5,
                );
            }
            m("ssm_f_a.weight", &[rank, h]);
            // Eight columns do not fill a Q8_0 block.
            f("ssm_f_b.weight", &[inner, rank], 0.3);
            m("ssm_g.weight", &[inner, h]);
            m("ssm_beta.weight", &[heads, h]);
            m("ssm_rda.weight", &[heads, h]);
            f("ssm_dt.bias", &[inner], 0.5);
            // Negative, as the GGUF holds `-exp(A_log)`.
            let a = (values(&[heads], next(), 0.5).abs().unwrap() * -1.0).unwrap();
            add(named("ssm_a"), QTensor::quantize(&a, F32).unwrap());
            add(named("ssm_norm.weight"), norm(rda_dim, next()));
        } else {
            m("attn_q_a.weight", &[q_lora, h]);
            add(named("attn_q_a_norm.weight"), norm(q_lora, next()));
            add(named("attn_kv_a_norm.weight"), norm(kv_lora, next()));
            f("attn_k_b.weight", &[heads, kv_lora, nope], 0.3);
            f("attn_v_b.weight", &[heads, value, kv_lora], 0.3);
            m("attn_q_b.weight", &[heads * (nope + rope), q_lora]);
            m("attn_kv_a_mqa.weight", &[kv_lora + rope, h]);
            m("attn_gate.weight", &[heads * value, h]);
            m("attn_output.weight", &[h, heads * value]);
        }
        if l == 0 {
            m("ffn_gate.weight", &[dense_ff, h]);
            m("ffn_up.weight", &[dense_ff, h]);
            m("ffn_down.weight", &[h, dense_ff]);
        } else {
            f("exp_probs_b.bias", &[experts], 0.1);
            for (name, shape) in [
                ("ffn_gate_inp.weight", vec![experts, h]),
                ("ffn_gate_exps.weight", vec![experts, ff, h]),
                ("ffn_up_exps.weight", vec![experts, ff, h]),
                ("ffn_down_exps.weight", vec![experts, h, ff]),
                ("ffn_gate_shexp.weight", vec![ff, h]),
                ("ffn_up_shexp.weight", vec![ff, h]),
                ("ffn_down_shexp.weight", vec![h, ff]),
            ] {
                m(name, &shape);
            }
        }
        if l == 2 {
            f("ffn_effort_steer.weight", &[h], 0.5);
        }
    }
    let tensors = tensors.into_inner();

    let arch = "raon1";
    let mut metadata: Vec<(String, Value)> =
        vec![("general.architecture".into(), Value::String(arch.into()))];
    for (key, value) in [
        ("block_count", Value::U32(layers as u32)),
        ("embedding_length", Value::U32(h as u32)),
        ("attention.head_count", Value::U32(heads as u32)),
        (
            "attention.head_count_kv",
            Value::Array([0u32, 0, 0, 1].map(Value::U32).to_vec()),
        ),
        ("attention.key_length", Value::U32((nope + rope) as u32)),
        ("attention.value_length", Value::U32(value as u32)),
        ("attention.key_length_mla", Value::U32((nope + rope) as u32)),
        ("attention.value_length_mla", Value::U32(value as u32)),
        ("attention.q_lora_rank", Value::U32(q_lora as u32)),
        ("attention.kv_lora_rank", Value::U32(kv_lora as u32)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.latent_norm_rms_epsilon", Value::F32(1e-6)),
        ("kda.head_dim", Value::U32(rda_dim as u32)),
        ("kda.gate_lower_bound", Value::F32(-5.0)),
        ("ssm.conv_kernel", Value::U32(kernel as u32)),
        ("ssm.time_step_rank", Value::U32(rank as u32)),
        ("hyper_connection.count", Value::U32(4)),
        ("hyper_connection.epsilon", Value::F32(1e-5)),
        ("hyper_connection.magnitude", Value::F32(2.0)),
        ("activation.situ_beta", Value::F32(4.0)),
        ("activation.situ_linear_beta", Value::F32(25.0)),
        (
            "reasoning_effort.alpha",
            Value::Array([0.3f32, 0.1, 0.05].map(Value::F32).to_vec()),
        ),
        ("reasoning_effort.layers", Value::Array(vec![Value::U32(2)])),
        ("rope.dimension_count", Value::U32(rope as u32)),
        ("context_length", Value::U32(64)),
        ("leading_dense_block_count", Value::U32(1)),
        ("feed_forward_length", Value::U32(dense_ff as u32)),
        ("expert_count", Value::U32(experts as u32)),
        ("expert_used_count", Value::U32(2)),
        ("expert_shared_count", Value::U32(1)),
        ("expert_feed_forward_length", Value::U32(ff as u32)),
        ("expert_gating_func", Value::U32(2)),
        ("expert_weights_scale", Value::F32(1.0)),
        ("expert_weights_norm", Value::Bool(true)),
    ] {
        metadata.push((format!("{arch}.{key}"), value));
    }
    let metadata: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &metadata, &tensors).unwrap();
    buf.into_inner()
}

/// The bytes of a safetensors file shaped like the shard of GLM-4.7-Flash
/// that holds its MTP layer: the tiny `deepseek2` model's (`tiny_mla_gguf`)
/// as block `layer`, with Hugging Face names, in BF16 but for the router bias
/// (F32). Its attention and feed-forward are block 1 of the tiny model,
/// rounded to BF16, with `kv_b_proj` rebuilt from its `attn_k_b` and
/// `attn_v_b`; `enorm`, `hnorm`, `eh_proj` and `shared_head.norm` are its own.
pub fn tiny_mtp_safetensors(layer: u32) -> Vec<u8> {
    use candle_core::{DType, IndexOp};
    let gguf = tiny_mla_gguf();
    let mut reader = Cursor::new(&gguf);
    let content = gguf_file::Content::read(&mut reader).unwrap();
    let mut block1 = |name: &str| {
        content
            .tensor(&mut reader, &format!("blk.1.{name}"), &Device::Cpu)
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap()
    };
    let p = format!("model.layers.{layer}");
    let mut tensors: Vec<(String, Tensor, DType)> = Vec::new();
    for (hf, gguf) in [
        ("input_layernorm", "attn_norm"),
        ("self_attn.q_a_proj", "attn_q_a"),
        ("self_attn.q_a_layernorm", "attn_q_a_norm"),
        ("self_attn.q_b_proj", "attn_q_b"),
        ("self_attn.kv_a_proj_with_mqa", "attn_kv_a_mqa"),
        ("self_attn.kv_a_layernorm", "attn_kv_a_norm"),
        ("self_attn.o_proj", "attn_output"),
        ("post_attention_layernorm", "ffn_norm"),
        ("mlp.gate", "ffn_gate_inp"),
        ("mlp.shared_experts.gate_proj", "ffn_gate_shexp"),
        ("mlp.shared_experts.up_proj", "ffn_up_shexp"),
        ("mlp.shared_experts.down_proj", "ffn_down_shexp"),
    ] {
        let t = block1(&format!("{gguf}.weight"));
        tensors.push((format!("{p}.{hf}.weight"), t, DType::BF16));
    }
    tensors.push((
        format!("{p}.mlp.gate.e_score_correction_bias"),
        block1("exp_probs_b.bias"),
        DType::F32,
    ));
    // Per head: its key rows without RoPE (k_b[h] transposed), then its value rows.
    let (k_b, v_b) = (block1("attn_k_b.weight"), block1("attn_v_b.weight"));
    let kv_b = Tensor::cat(&[&k_b.transpose(1, 2).unwrap(), &v_b], 1)
        .unwrap()
        .flatten(0, 1)
        .unwrap();
    tensors.push((format!("{p}.self_attn.kv_b_proj.weight"), kv_b, DType::BF16));
    for part in ["gate", "up", "down"] {
        let all = block1(&format!("ffn_{part}_exps.weight"));
        for e in 0..TINY_EXPERTS as usize {
            let name = format!("{p}.mlp.experts.{e}.{part}_proj.weight");
            tensors.push((name, all.i(e).unwrap(), DType::BF16));
        }
    }
    let h = TINY_HIDDEN;
    let norm = |seed| (values(&[h], seed, 0.1) + 1.0).unwrap();
    for (name, t) in [
        ("enorm", norm(501)),
        ("hnorm", norm(502)),
        ("eh_proj", values(&[h, 2 * h], 503, 0.1)),
        ("shared_head.norm", norm(504)),
    ] {
        tensors.push((format!("{p}.{name}.weight"), t, DType::BF16));
    }
    safetensors(&tensors)
}

/// The bytes of a safetensors file shaped like the shard of GLM-4.5-Air that
/// holds its MTP layer: the tiny `glm4moe` model's (`tiny_glm4moe_gguf`) as
/// block `layer`, with Hugging Face names. Its attention and feed-forward are
/// block 1 of the tiny model, rounded to BF16, in the same order the real
/// safetensors and candle's GGUF reader use; the MTP's own tensors are those of
/// `tiny_mtp_safetensors`.
pub fn tiny_glm4moe_mtp_safetensors(layer: u32) -> Vec<u8> {
    use candle_core::{DType, IndexOp};
    let gguf = tiny_glm4moe_gguf();
    let mut reader = Cursor::new(&gguf);
    let content = gguf_file::Content::read(&mut reader).unwrap();
    let mut block1 = |name: &str| {
        content
            .tensor(&mut reader, &format!("blk.1.{name}"), &Device::Cpu)
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap()
    };
    let p = format!("model.layers.{layer}");
    let mut tensors: Vec<(String, Tensor, DType)> = Vec::new();
    for (hf, gguf) in [
        ("input_layernorm", "attn_norm"),
        ("self_attn.q_proj", "attn_q"),
        ("self_attn.k_proj", "attn_k"),
        ("self_attn.v_proj", "attn_v"),
        ("self_attn.o_proj", "attn_output"),
        ("post_attention_layernorm", "post_attention_norm"),
        ("mlp.gate", "ffn_gate_inp"),
        ("mlp.shared_experts.gate_proj", "ffn_gate_shexp"),
        ("mlp.shared_experts.up_proj", "ffn_up_shexp"),
        ("mlp.shared_experts.down_proj", "ffn_down_shexp"),
    ] {
        tensors.push((
            format!("{p}.{hf}.weight"),
            block1(&format!("{gguf}.weight")),
            DType::BF16,
        ));
    }
    for (hf, gguf) in [
        ("q_proj", "attn_q.bias"),
        ("k_proj", "attn_k.bias"),
        ("v_proj", "attn_v.bias"),
    ] {
        tensors.push((
            format!("{p}.self_attn.{hf}.bias"),
            block1(gguf),
            DType::BF16,
        ));
    }
    tensors.push((
        format!("{p}.mlp.gate.e_score_correction_bias"),
        block1("exp_probs_b.bias"),
        DType::F32,
    ));
    for part in ["gate", "up", "down"] {
        let all = block1(&format!("ffn_{part}_exps.weight"));
        for e in 0..TINY_EXPERTS as usize {
            let name = format!("{p}.mlp.experts.{e}.{part}_proj.weight");
            tensors.push((name, all.i(e).unwrap().contiguous().unwrap(), DType::BF16));
        }
    }
    let h = TINY_HIDDEN;
    let norm = |seed| (values(&[h], seed, 0.1) + 1.0).unwrap();
    for (name, t) in [
        ("enorm", norm(601)),
        ("hnorm", norm(602)),
        ("eh_proj", values(&[h, 2 * h], 603, 0.1)),
        ("shared_head.norm", norm(604)),
    ] {
        tensors.push((format!("{p}.{name}.weight"), t, DType::BF16));
    }
    safetensors(&tensors)
}

/// The bytes of a safetensors file shaped like the MTP layer of Qwen3.5/3.6:
/// one `qwen35moe` block (the full-attention variant: gated GQA, q/k norms and
/// a shared expert with its own gate) and the MTP's own tensors (`fc`, two
/// pre-fc norms, the shared head norm). The block tensors are block
/// `TINY_QWEN35_LAYERS - 1` (the only full-attention one) of `tiny_qwen35_gguf`,
/// rounded to BF16; the MTP's own are random. Names follow the Hugging Face
/// layout: `mtp.layers.0.*` for the block, `mtp.*` for the MTP's own.
pub fn tiny_qwen35_mtp_safetensors() -> Vec<u8> {
    use candle_core::{DType, IndexOp};
    let gguf = tiny_qwen35_gguf();
    let mut reader = Cursor::new(&gguf);
    let content = gguf_file::Content::read(&mut reader).unwrap();
    // The full-attention block (the last of the four).
    let block = TINY_QWEN35_LAYERS - 1;
    let mut b = |name: &str| {
        content
            .tensor(&mut reader, &format!("blk.{block}.{name}"), &Device::Cpu)
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap()
    };
    let p = "mtp.layers.0";
    let mut tensors: Vec<(String, Tensor, DType)> = Vec::new();
    for (hf, gguf) in [
        ("input_layernorm", "attn_norm"),
        ("self_attn.q_proj", "attn_q"),
        ("self_attn.k_proj", "attn_k"),
        ("self_attn.v_proj", "attn_v"),
        ("self_attn.o_proj", "attn_output"),
        ("self_attn.q_norm", "attn_q_norm"),
        ("self_attn.k_norm", "attn_k_norm"),
        ("post_attention_layernorm", "post_attention_norm"),
        ("mlp.gate", "ffn_gate_inp"),
        ("mlp.shared_expert.gate_proj", "ffn_gate_shexp"),
        ("mlp.shared_expert.up_proj", "ffn_up_shexp"),
        ("mlp.shared_expert.down_proj", "ffn_down_shexp"),
        ("mlp.shared_expert_gate", "ffn_gate_inp_shexp"),
    ] {
        tensors.push((
            format!("{p}.{hf}.weight"),
            b(&format!("{gguf}.weight")),
            DType::BF16,
        ));
    }
    for part in ["gate", "up", "down"] {
        let all = b(&format!("ffn_{part}_exps.weight"));
        for e in 0..TINY_EXPERTS as usize {
            let name = format!("{p}.mlp.experts.{e}.{part}_proj.weight");
            tensors.push((name, all.i(e).unwrap().contiguous().unwrap(), DType::BF16));
        }
    }
    let h = TINY_HIDDEN;
    let norm = |seed| (values(&[h], seed, 0.1) + 1.0).unwrap();
    for (name, t) in [
        ("pre_fc_norm_embedding", norm(701)),
        ("pre_fc_norm_hidden", norm(702)),
        ("fc", values(&[h, 2 * h], 703, 0.1)),
        ("norm", norm(704)),
    ] {
        tensors.push((format!("mtp.{name}.weight"), t, DType::BF16));
    }
    safetensors(&tensors)
}

/// A safetensors file of `tensors`, each stored in its type (BF16 or F32).
fn safetensors(tensors: &[(String, Tensor, candle_core::DType)]) -> Vec<u8> {
    use candle_core::DType;
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, t, dtype) in tensors {
        let start = data.len();
        let flat = t.flatten_all().unwrap();
        match dtype {
            DType::BF16 => {
                for x in flat
                    .to_dtype(DType::BF16)
                    .unwrap()
                    .to_vec1::<half::bf16>()
                    .unwrap()
                {
                    data.extend(x.to_le_bytes());
                }
            }
            DType::F32 => {
                for x in flat.to_vec1::<f32>().unwrap() {
                    data.extend(x.to_le_bytes());
                }
            }
            other => panic!("{other:?} is not written here"),
        }
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": if *dtype == DType::BF16 { "BF16" } else { "F32" },
                "shape": t.dims(),
                "data_offsets": [start, data.len()],
            }),
        );
    }
    let json = serde_json::Value::Object(header).to_string();
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend(json.as_bytes());
    file.extend(data);
    file
}

/// Bytes (a tiny model's, say) in a file of their own in the temporary
/// directory, deleted on drop. `tag` tells apart the files of one process.
pub struct TempFile(pub std::path::PathBuf);

impl TempFile {
    pub fn new(tag: &str, bytes: &[u8]) -> Self {
        let name = format!("iamule-{tag}-{}.gguf", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}

/// A GGUF written to a temporary file, with the config read from its metadata.
pub struct TinyGguf {
    file: TempFile,
    pub cfg: crate::stage::ModelConfig,
}

impl TinyGguf {
    pub fn new(tag: &str, bytes: &[u8]) -> Self {
        use crate::source::TensorSource;
        let file = TempFile::new(tag, bytes);
        let cfg = crate::stage::ModelConfig::from_metadata(
            crate::source::GgufFile::open(&file.0).unwrap().metadata(),
        )
        .unwrap();
        Self { file, cfg }
    }

    /// A fresh reader of the file.
    pub fn source(&self) -> crate::source::GgufFile {
        crate::source::GgufFile::open(&self.file.0).unwrap()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A tiny model's bytes in a file of their own (the file lives as long as the
/// `TempFile`), opened, with its configuration.
#[cfg(test)]
fn open_tiny(
    tag: &str,
    gguf: &[u8],
) -> (TempFile, crate::source::GgufFile, crate::stage::ModelConfig) {
    static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let file = TempFile::new(&format!("{tag}-{n}"), gguf);
    let source = crate::source::GgufFile::open(&file.0).unwrap();
    let cfg =
        crate::stage::ModelConfig::from_metadata(crate::source::TensorSource::metadata(&source))
            .unwrap();
    (file, source, cfg)
}

/// The tiny `glm5-next` model, opened.
#[cfg(test)]
pub(crate) fn open_tiny_glm5_next(
    tag: &str,
) -> (TempFile, crate::source::GgufFile, crate::stage::ModelConfig) {
    open_tiny(tag, &tiny_glm5_next_gguf())
}

/// The tiny `glm5-next` model with a NextN block, opened.
#[cfg(test)]
pub(crate) fn open_tiny_glm5_next_mtp(
    tag: &str,
) -> (TempFile, crate::source::GgufFile, crate::stage::ModelConfig) {
    open_tiny(tag, &tiny_glm5_next_mtp_gguf())
}

/// The tiny `sensenova_loop` model, opened.
#[cfg(test)]
pub(crate) fn open_tiny_sensenova(
    tag: &str,
) -> (TempFile, crate::source::GgufFile, crate::stage::ModelConfig) {
    open_tiny(tag, &tiny_sensenova_gguf())
}

/// The tiny `raon1` model, opened.
#[cfg(test)]
pub(crate) fn open_tiny_raon1(
    tag: &str,
) -> (TempFile, crate::source::GgufFile, crate::stage::ModelConfig) {
    open_tiny(tag, &tiny_raon1_gguf())
}

/// Checks `got` against `want` row by row, within `1e-4 * (1 + |want|)`.
#[cfg(test)]
pub(crate) fn assert_close(got: &[Vec<f32>], want: &[Vec<f32>]) {
    assert_eq!(got.len(), want.len());
    for (t, (got, want)) in got.iter().zip(want).enumerate() {
        for (c, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4 * (1.0 + w.abs()),
                "position {t}, channel {c}: {g} against {w}"
            );
        }
    }
}

/// The HTTP client of the tests that read from Hugging Face: the system's
/// certificates, as the executable does (see `models::http` in `iamule`).
#[cfg(test)]
pub(crate) fn http_agent() -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    ureq::Agent::config_builder()
        .tls_config(tls)
        .build()
        .new_agent()
}

/// `n` rows of `width` values in `[-1, 1]`, deterministic and varied: input
/// for an expert.
pub fn rows(n: usize, width: usize, seed: u64) -> Tensor {
    values(&[n, width], seed + 1000, 1.0)
}

/// The bits of an f32 tensor, to compare two ways of computing the same thing.
pub fn bits(t: &Tensor) -> Vec<u32> {
    let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    v.iter().map(|x| x.to_bits()).collect()
}

/// A toy model whose prediction depends on every position cached before it,
/// so a continuation that skips or repeats one gives other tokens. The sloppy
/// one (a draft) is wrong whenever the right answer is divisible by 5. Logs
/// `(offset, tokens)` of every call and takes `delay` polls to answer, as a
/// call over the network would, so a draft gets time to run ahead.
pub struct SumLm {
    pub cache: Vec<u32>,
    pub sent: Vec<(usize, usize)>,
    sloppy: bool,
    delay: usize,
}

impl SumLm {
    pub fn new(sloppy: bool, delay: usize) -> Self {
        Self {
            cache: Vec::new(),
            sent: Vec::new(),
            sloppy,
            delay,
        }
    }
}

impl crate::GreedyLm for SumLm {
    async fn argmax(&mut self, tokens: &[u32], offset: usize) -> anyhow::Result<Vec<u32>> {
        anyhow::ensure!(
            offset <= self.cache.len(),
            "offset {offset} beyond cache {}",
            self.cache.len()
        );
        for _ in 0..self.delay {
            yield_now().await;
        }
        self.sent.push((offset, tokens.len()));
        self.cache.truncate(offset);
        let mut out = Vec::with_capacity(tokens.len());
        for &t in tokens {
            self.cache.push(t);
            let sum: u32 = self.cache.iter().sum();
            let right = (sum * 7 + self.cache.len() as u32) % 101;
            out.push(if self.sloppy && right.is_multiple_of(5) {
                0
            } else {
                right
            });
        }
        Ok(out)
    }
}

/// The state [`HiddenSumLm`] gives a position: the sum of the tokens up to it
/// and how many there are, from which its prediction follows.
pub type SumState = (u32, u32);

/// [`SumLm`] as a target that hands its final states to a draft
/// ([`HiddenDraft::absorb`]) chunk by chunk, as a chain of nodes would: a
/// position's state is its [`SumState`], as a hidden state of 2 values.
pub struct HiddenSumLm<D> {
    pub inner: SumLm,
    pub draft: std::sync::Arc<std::sync::Mutex<D>>,
}

impl<D: HiddenDraft> crate::GreedyLm for HiddenSumLm<D> {
    async fn argmax(&mut self, tokens: &[u32], offset: usize) -> anyhow::Result<Vec<u32>> {
        let mut predicted = Vec::new();
        for (c, chunk) in tokens.chunks(crate::CHUNK).enumerate() {
            let at = offset + c * crate::CHUNK;
            predicted = self.inner.argmax(chunk, at).await?;
            let mut sum: u32 = self.inner.cache[..at].iter().sum();
            let mut states = Vec::with_capacity(2 * chunk.len());
            for (p, &t) in (at..).zip(chunk) {
                sum += t;
                states.extend([sum as f32, (p + 1) as f32]);
            }
            let hidden = Tensor::from_vec(states, (1, chunk.len(), 2), &Device::Cpu)?;
            let first = c * crate::CHUNK;
            let next = &tokens[first + 1..(first + chunk.len() + 1).min(tokens.len())];
            self.draft
                .lock()
                .map_err(|_| anyhow::anyhow!("the draft panicked"))?
                .absorb(at, &hidden, next)?;
        }
        // Only the last chunk's predictions (see `GreedyLm`).
        Ok(predicted)
    }
}

/// A draft for [`HiddenSumLm`]: from a position's state and the token after
/// it, it works out what the target predicts next, and proposes that passed
/// through `guess` (the identity for a draft that is always right). It
/// fails when used otherwise than an MTP can be: a chunk that leaves a gap
/// in what it computed, a proposal from a state it no longer has.
pub struct SumDraft {
    guess: fn(u32) -> u32,
    /// What it computed, by position: the state and the token after it, as
    /// an MTP's cache holds them (chained proposals left out).
    pub computed: Vec<(SumState, u32)>,
    /// The last chunk absorbed: its first position and its states.
    last: (usize, Vec<SumState>),
    /// `(offset, rows, next tokens)` of every chunk absorbed.
    pub absorbed: Vec<(usize, usize, usize)>,
}

impl SumDraft {
    pub fn new(guess: fn(u32) -> u32) -> Self {
        Self {
            guess,
            computed: Vec::new(),
            last: (0, Vec::new()),
            absorbed: Vec::new(),
        }
    }
}

impl HiddenDraft for SumDraft {
    fn absorb(&mut self, offset: usize, hidden: &Tensor, next: &[u32]) -> anyhow::Result<()> {
        anyhow::ensure!(
            offset <= self.computed.len(),
            "a chunk at {offset}, with {} positions computed",
            self.computed.len()
        );
        let states: Vec<SumState> = hidden
            .squeeze(0)?
            .to_vec2::<f32>()?
            .iter()
            .map(|row| (row[0] as u32, row[1] as u32))
            .collect();
        anyhow::ensure!(
            next.len() == states.len() || next.len() + 1 == states.len(),
            "{} next tokens for {} positions",
            next.len(),
            states.len()
        );
        self.absorbed.push((offset, states.len(), next.len()));
        self.computed.truncate(offset);
        self.computed
            .extend(states.iter().copied().zip(next.iter().copied()));
        self.last = (offset, states);
        Ok(())
    }

    fn propose(&mut self, valid: usize, next: u32, k: usize) -> anyhow::Result<Vec<u32>> {
        let (from, states) = &self.last;
        anyhow::ensure!(
            valid <= self.computed.len() && (*from..from + states.len()).contains(&valid),
            "a proposal from {valid}: {} computed, the last chunk at {from}..{}",
            self.computed.len(),
            from + states.len()
        );
        let (mut sum, mut len) = states[valid - from];
        self.computed.truncate(valid);
        self.computed.push(((sum, len), next));
        let mut token = next;
        let mut proposed = Vec::with_capacity(k);
        for _ in 0..k {
            sum += token;
            len += 1;
            token = (self.guess)((sum * 7 + len) % 101);
            proposed.push(token);
        }
        Ok(proposed)
    }
}

/// Lets other tasks run once, without depending on a runtime.
async fn yield_now() {
    let mut yielded = false;
    std::future::poll_fn(|cx| {
        if yielded {
            std::task::Poll::Ready(())
        } else {
            yielded = true;
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    })
    .await
}

/// The process's GPU (a build with `cuda`, on a PC with one).
#[cfg(feature = "cuda")]
pub fn gpu() -> Device {
    let gpu = crate::stage_device().unwrap();
    assert!(gpu.is_cuda(), "no usable NVIDIA GPU");
    gpu
}

/// How far one part (an expert, a block, the MTP) computed on a GPU may be from the
/// same part on the CPU, as a share of the largest value the CPU gives: candle's CUDA
/// kernels quantize the activations to Q8_1 where the CPU's use Q8_0 or Q8_K. A whole
/// model adds up more (`GPU_TOLERANCE` in `iamule`'s node tests, 0.12).
pub const GPU_PART_TOLERANCE: f32 = 0.05;

/// The largest difference between `got` and `want`, over the largest value of `want`
/// (both in absolute value), wherever each one is: how far a GPU's result is from the
/// CPU's.
pub fn relative_gap(want: &Tensor, got: &Tensor) -> f32 {
    let values = |t: &Tensor| -> Vec<f32> {
        (t.to_device(&Device::Cpu).unwrap())
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    };
    let (want, got) = (values(want), values(got));
    assert_eq!(want.len(), got.len(), "the two results differ in shape");
    let gap = (want.iter().zip(&got)).fold(0f32, |m, (w, g)| m.max((w - g).abs()));
    let scale = want.iter().fold(0f32, |m, w| m.max(w.abs()));
    gap / scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_gemma4_fixtures_are_valid_gguf() {
        for bytes in [tiny_gemma4_dense_gguf(), tiny_gemma4_moe_gguf()] {
            let content = gguf_file::Content::read(&mut Cursor::new(bytes)).unwrap();
            let arch = content.metadata["general.architecture"]
                .to_string()
                .unwrap();
            assert_eq!(arch, "gemma4");
            assert!(content.tensor_infos.contains_key("rope_freqs.weight"));
        }
    }
}
