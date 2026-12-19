//! Hyper-connections of Qwen4 (`qwen4exp`): the residual is `streams` parallel
//! copies of the hidden state. Before each sublayer a mixer norms every stream,
//! gates it with a low-rank projection of all of them together and averages
//! them into the sublayer's input; after it, `combine` adds the sublayer's
//! output back into every stream with a weight of its own. The mixer in front
//! of the LM head replaces the final norm. This is `build_hc_mix` and
//! `build_hc_combine` of `llama.cpp`.

use anyhow::{Result, ensure};
use candle_core::{D, DType, Tensor};

use crate::source::TensorSource;
use crate::stage::{Linear, ModelConfig, dequantized};

/// RMS norm of each stream of `x` (b, l, streams, hidden), times `weight`.
pub(crate) fn stream_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    Ok(x.broadcast_div(&rms)?.broadcast_mul(weight)?)
}

/// The norm weight `name` of every stream, as (streams, hidden).
pub(crate) fn stream_weight(
    source: &mut dyn TensorSource,
    name: &str,
    streams: usize,
    hidden: usize,
) -> Result<Tensor> {
    let t = dequantized(source, name)?;
    ensure!(
        t.elem_count() == streams * hidden,
        "{name} has {} values, expected {}",
        t.elem_count(),
        streams * hidden
    );
    Ok(t.reshape((streams, hidden))?)
}

/// One mixer: `prefix` is `blk.N.hc_attn`, `blk.N.hc_ffn` or `output_hc`.
#[derive(Clone)]
pub(crate) struct HcMixer {
    /// (streams, hidden): the norm weight of every stream.
    gamma: Tensor,
    /// The whole residual → `low_rank` rows, plus (when `inject`) `streams` more.
    down: Linear,
    /// `low_rank` → the whole residual, the gate of every value.
    up: Linear,
    /// Whether `down` also gives the scatter logits of `combine`.
    inject: bool,
    pub(crate) streams: usize,
    pub(crate) hidden: usize,
    low_rank: usize,
    eps: f64,
}

impl HcMixer {
    /// Reads `{prefix}_norm.weight`, `{prefix}_up.weight` and
    /// `{prefix}_down_inject.weight` (`inject`) or `{prefix}_down.weight`.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        prefix: &str,
        inject: bool,
    ) -> Result<Self> {
        let dims = cfg
            .hyper
            .ok_or_else(|| anyhow::anyhow!("the model has no hyper-connections"))?;
        let low_rank = dims
            .low_rank()
            .ok_or_else(|| anyhow::anyhow!("the model's hyper-connections are not low-rank"))?;
        let (streams, hidden) = (dims.streams, cfg.hidden_size);
        let gamma = stream_weight(source, &format!("{prefix}_norm.weight"), streams, hidden)?;
        let down_name = if inject {
            format!("{prefix}_down_inject.weight")
        } else {
            format!("{prefix}_down.weight")
        };
        let down = Linear::load(source, &down_name)?;
        let up = Linear::load(source, &format!("{prefix}_up.weight"))?;
        Ok(Self {
            gamma,
            down,
            up,
            inject,
            streams,
            hidden,
            low_rank,
            eps: cfg.rms_norm_eps,
        })
    }

    /// `wide` is (b, l, streams * hidden). Returns the mixed (b, l, hidden)
    /// and, when the mixer has inject rows, the (b, l, streams) scatter logits.
    pub(crate) fn mix(&self, wide: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let (b, l, width) = wide.dims3()?;
        let (s, h) = (self.streams, self.hidden);
        ensure!(
            width == s * h,
            "a hyper-connection mixer takes {} columns, got {width}",
            s * h
        );
        let x = wide.to_dtype(DType::F32)?.reshape((b, l, s, h))?;
        let xn = stream_norm(&x, &self.gamma, self.eps)?;
        let flat = xn.reshape((b, l, s * h))?;

        let lo_inject = (self.down.forward(&flat)? / s as f64)?;
        let lo = lo_inject
            .narrow(D::Minus1, 0, self.low_rank)?
            .contiguous()?;
        let inject = if self.inject {
            Some(
                lo_inject
                    .narrow(D::Minus1, self.low_rank, s)?
                    .contiguous()?,
            )
        } else {
            None
        };
        let gate = self.up.forward(&candle_nn::ops::silu(&lo)?)?;
        let gate = candle_nn::ops::sigmoid(&gate.reshape((b, l, s, h))?)?;
        let mixed = (xn * gate)?.mean(2)?;
        Ok((mixed, inject))
    }
}

/// `wide[s] + out * 2 * sigmoid(inject[s])` for every stream `s`: `wide` is
/// (b, l, streams * hidden), `out` (b, l, hidden), `inject` (b, l, streams).
pub(crate) fn combine(
    wide: &Tensor,
    out: &Tensor,
    inject: &Tensor,
    streams: usize,
) -> Result<Tensor> {
    let (b, l, width) = wide.dims3()?;
    ensure!(
        width.is_multiple_of(streams),
        "a residual of {width} columns does not split into {streams} streams"
    );
    let hidden = width / streams;
    let weight = (candle_nn::ops::sigmoid(inject)? * 2.0)?.unsqueeze(D::Minus1)?;
    let scattered = out.unsqueeze(2)?.broadcast_mul(&weight)?;
    let wide = wide.reshape((b, l, streams, hidden))?;
    Ok((wide + scattered)?.reshape((b, l, width))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{
        TINY_QWEN4_HIDDEN as H, TINY_QWEN4_RANK, TINY_QWEN4_STREAMS as S, TinyGguf, bits, rows,
        tiny_qwen4exp_gguf,
    };
    use candle_core::Device;

    fn mixer(tiny: &TinyGguf, prefix: &str, inject: bool) -> HcMixer {
        HcMixer::load(&mut tiny.source(), &tiny.cfg, prefix, inject).unwrap()
    }

    fn wide(l: usize, seed: u64) -> Tensor {
        rows(l, S * H, seed).unsqueeze(0).unwrap()
    }

    #[test]
    fn a_mixer_matches_a_hand_computed_step() {
        let tiny = TinyGguf::new("hc-mixer", &tiny_qwen4exp_gguf());
        let mixer = mixer(&tiny, "blk.2.hc_ffn", true);
        let rank = TINY_QWEN4_RANK;
        let gamma: Vec<f32> = dequantized(&mut tiny.source(), "blk.2.hc_ffn_norm.weight")
            .unwrap()
            .to_vec1()
            .unwrap();
        let x = wide(3, 5);
        let (mixed, inject) = mixer.mix(&x).unwrap();
        let (mixed, inject) = (
            mixed.squeeze(0).unwrap().to_vec2::<f32>().unwrap(),
            inject
                .unwrap()
                .squeeze(0)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap(),
        );
        // The matrix products are the mixer's own (they quantize their input);
        // everything around them is redone by hand.
        let project = |lin: &Linear, v: &[f32]| -> Vec<f32> {
            let t = Tensor::new(v, &Device::Cpu)
                .unwrap()
                .reshape((1, 1, v.len()))
                .unwrap();
            lin.forward(&t)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap()
        };
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        for (t, row) in x
            .squeeze(0)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap()
            .iter()
            .enumerate()
        {
            let mut xn = vec![0f32; S * H];
            for s in 0..S {
                let part = &row[s * H..(s + 1) * H];
                let rms = (part.iter().map(|v| v * v).sum::<f32>() / H as f32 + 1e-6).sqrt();
                for i in 0..H {
                    xn[s * H + i] = part[i] / rms * gamma[s * H + i];
                }
            }
            let lo_inject: Vec<f32> = project(&mixer.down, &xn)
                .iter()
                .map(|v| v / S as f32)
                .collect();
            let lo: Vec<f32> = lo_inject[..rank].iter().map(|&v| silu(v)).collect();
            let gate = project(&mixer.up, &lo);
            for s in 0..S {
                assert!((inject[t][s] - lo_inject[rank + s]).abs() < 1e-5);
            }
            for i in 0..H {
                let mean: f32 = (0..S)
                    .map(|s| xn[s * H + i] * sigmoid(gate[s * H + i]))
                    .sum::<f32>()
                    / S as f32;
                assert!(
                    (mixed[t][i] - mean).abs() < 1e-5,
                    "position {t}, column {i}: {} against {mean}",
                    mixed[t][i]
                );
            }
        }
    }

    #[test]
    fn a_mixer_gives_a_row_the_same_bits_alone_or_in_a_batch() {
        let tiny = TinyGguf::new("hc-batch", &tiny_qwen4exp_gguf());
        let mixer = mixer(&tiny, "blk.1.hc_ffn", true);
        let x = wide(6, 9);
        let (whole, inject) = mixer.mix(&x).unwrap();
        let inject = inject.unwrap();
        for t in 0..6 {
            let (one, one_inject) = mixer.mix(&x.narrow(1, t, 1).unwrap()).unwrap();
            assert_eq!(
                bits(&one),
                bits(&whole.narrow(1, t, 1).unwrap().contiguous().unwrap())
            );
            assert_eq!(
                bits(&one_inject.unwrap()),
                bits(&inject.narrow(1, t, 1).unwrap().contiguous().unwrap())
            );
        }
    }

    #[test]
    fn the_head_mixer_has_no_inject() {
        let tiny = TinyGguf::new("hc-head", &tiny_qwen4exp_gguf());
        let (mixed, inject) = mixer(&tiny, "output_hc", false).mix(&wide(2, 3)).unwrap();
        assert_eq!(mixed.dims(), [1, 2, H]);
        assert!(inject.is_none());
    }

    #[test]
    fn a_mixer_refuses_the_wrong_width() {
        let tiny = TinyGguf::new("hc-width", &tiny_qwen4exp_gguf());
        let err = mixer(&tiny, "blk.0.hc_attn", true)
            .mix(&rows(2, H, 1).unsqueeze(0).unwrap())
            .unwrap_err()
            .to_string();
        assert!(err.contains(&format!("{}", S * H)), "{err}");
    }

    #[test]
    fn combine_refuses_a_width_that_does_not_split_into_streams() {
        let x = Tensor::zeros((1, 1, S * H + 1), DType::F32, &Device::Cpu).unwrap();
        let out = Tensor::ones((1, 1, H), DType::F32, &Device::Cpu).unwrap();
        let inject = Tensor::zeros((1, 1, S), DType::F32, &Device::Cpu).unwrap();
        let err = combine(&x, &out, &inject, S).unwrap_err().to_string();
        assert!(err.contains("does not split"), "{err}");
    }

    #[test]
    fn combine_with_zero_inject_is_a_plain_residual_add() {
        // 2 * sigmoid(0) == 1: every stream gets `wide[s] + out`.
        let x = wide(3, 7);
        let out = rows(3, H, 8).unsqueeze(0).unwrap();
        let zero = Tensor::zeros((1, 3, S), DType::F32, &Device::Cpu).unwrap();
        let got = combine(&x, &out, &zero, S).unwrap();
        let copies = vec![&out; S];
        let want = (&x + Tensor::cat(&copies, D::Minus1).unwrap()).unwrap();
        assert_eq!(bits(&got), bits(&want));
    }

    #[test]
    fn combine_scatters_with_a_weight_per_stream() {
        let x = Tensor::zeros((1, 1, S * H), DType::F32, &Device::Cpu).unwrap();
        let out = Tensor::ones((1, 1, H), DType::F32, &Device::Cpu).unwrap();
        let inject = Tensor::new(&[[[0f32, 100.0]]], &Device::Cpu).unwrap();
        let got: Vec<f32> = combine(&x, &out, &inject, S)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert!(got[..H].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!(got[H..].iter().all(|&v| (v - 2.0).abs() < 1e-4));
    }
}
