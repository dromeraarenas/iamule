//! KDA, the linear attention of `glm5-next` (Kimi Delta Attention): a delta rule
//! like Qwen3.5's, but the state decays per component of the key, not per head,
//! and q, k and v each have a convolution of their own. Like a gated delta net a
//! block keeps a fixed state, not keys and values. Computing it is what llama.cpp
//! calls `build_kda_layer`.
//!
//! RDA (`raon1`, Raon delta attention) is the same layer with two differences: the
//! output gate is one full-rank projection (`ssm_g`), and a write gate of its own
//! (`ssm_rda`) makes the delta rule erase with `sigmoid(beta)` but write with
//! `sigmoid(beta + delta)`.

use anyhow::{Result, ensure};
use candle_core::{D, DType, Device, Tensor};

use crate::kv::{LayerState, MAX_MARKS, Recurrent};
use crate::linear_attn::{Beta, causal_conv, commit_state, delta_rule, l2_norm, softplus};
use crate::source::TensorSource;
use crate::stage::{KdaDims, Linear, ModelConfig, dequantized_shaped};

/// Epsilon of the L2 norm of q and k (the one of the reference, not the RMS one).
const L2_EPS: f64 = 1e-6;

/// The projection of the output gate: low-rank in KDA, full-rank in RDA.
#[derive(Clone)]
enum OutGate {
    /// x → head_dim → inner.
    LowRank(Linear, Linear),
    /// x → inner.
    Full(Linear),
}

impl OutGate {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::LowRank(a, b) => b.forward(&a.forward(x)?),
            Self::Full(g) => g.forward(x),
        }
    }
}

#[derive(Clone)]
pub(crate) struct KdaAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    /// (3 * inner, kernel): the filters of q, k and v one after the other.
    conv: Tensor,
    /// x → head_dim → inner: the logits of the decay gate.
    f_a: Linear,
    f_b: Linear,
    /// The gate of the output.
    gate: OutGate,
    /// x → one `beta` logit per head.
    beta: Linear,
    /// x → one write-gate logit per head (RDA only).
    write: Option<Linear>,
    out: Linear,
    /// Per head, already negative (`-exp(A_log)`).
    a: Tensor,
    /// Bias of the decay logits, `inner`.
    dt_bias: Tensor,
    /// Weight of the norm of the output of each head.
    norm: Tensor,
    dims: KdaDims,
    heads: usize,
    eps: f32,
}

impl KdaAttention {
    /// The attention of block `layer`, whose tensors are `blk.{layer}.attn_{q,k,v,output}`
    /// and `blk.{layer}.ssm_*`.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        layer: usize,
    ) -> Result<Self> {
        let dims = cfg
            .kda
            .ok_or_else(|| anyhow::anyhow!("the model has no KDA attention"))?;
        let heads = cfg.num_heads();
        let inner = heads * dims.head_dim;
        let p = format!("blk.{layer}");
        let filters = ["q", "k", "v"]
            .into_iter()
            .map(|which| {
                let filter = dequantized_shaped(
                    source,
                    &format!("{p}.ssm_conv1d_{which}.weight"),
                    &[inner, 1, dims.conv_kernel],
                )?;
                Ok(filter.reshape((inner, dims.conv_kernel))?)
            })
            .collect::<Result<Vec<_>>>()?;
        let linear = |source: &mut dyn TensorSource, name: &str| -> Result<Linear> {
            Linear::load(source, &format!("{p}.{name}.weight"))
        };
        Ok(Self {
            q: linear(source, "attn_q")?,
            k: linear(source, "attn_k")?,
            v: linear(source, "attn_v")?,
            conv: Tensor::cat(&filters, 0)?,
            f_a: linear(source, "ssm_f_a")?,
            f_b: linear(source, "ssm_f_b")?,
            gate: if dims.rda {
                OutGate::Full(linear(source, "ssm_g")?)
            } else {
                OutGate::LowRank(linear(source, "ssm_g_a")?, linear(source, "ssm_g_b")?)
            },
            beta: linear(source, "ssm_beta")?,
            write: dims.rda.then(|| linear(source, "ssm_rda")).transpose()?,
            out: linear(source, "attn_output")?,
            a: dequantized_shaped(source, &format!("{p}.ssm_a"), &[heads])?,
            dt_bias: dequantized_shaped(source, &format!("{p}.ssm_dt.bias"), &[inner])?,
            norm: dequantized_shaped(source, &format!("{p}.ssm_norm.weight"), &[dims.head_dim])?,
            dims,
            heads,
            eps: cfg.rms_norm_eps(),
        })
    }

    /// `x` (1, l, hidden) at `offset` → (1, l, hidden). `cache` is this layer's
    /// entry in the conversation's `KvCache`: its state must have folded in exactly
    /// `offset` positions.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        cache: &mut Option<LayerState>,
    ) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        ensure!(b == 1, "KDA runs one conversation at a time");
        let (heads, width) = (self.heads, self.dims.head_dim);
        let inner = heads * width;
        let held = crate::kv::recurrent_at(cache, offset, || self.empty_state(x.device()))?;

        // What this call starts from: the state before it, kept as marks when
        // the call is short enough to roll back inside it.
        let keep = l <= MAX_MARKS;
        let project =
            |linear: &Linear| -> Result<Tensor> { Ok(linear.forward(x)?.to_dtype(DType::F32)?) };
        let qkv = Tensor::cat(
            &[project(&self.q)?, project(&self.k)?, project(&self.v)?],
            2,
        )?;
        let (mixed, conv) = causal_conv(&qkv, &self.conv, &held.conv)?;
        let head_rows = |from: usize| -> Result<Tensor> {
            Ok(mixed
                .narrow(D::Minus1, from * inner, inner)?
                .contiguous()?
                .reshape((l, heads, width))?)
        };
        let q = (l2_norm(&head_rows(0)?, L2_EPS)? / (width as f64).sqrt())?;
        let k = l2_norm(&head_rows(1)?, L2_EPS)?;
        let v = head_rows(2)?;
        let g = self.decay(x)?;
        let beta_logits = project(&self.beta)?;
        let erase = candle_nn::ops::sigmoid(&beta_logits)?.squeeze(0)?;
        // RDA writes with `sigmoid(beta + delta)`, a gate of its own.
        let write = self
            .write
            .as_ref()
            .map(|w| -> Result<Tensor> {
                Ok(candle_nn::ops::sigmoid(&(&beta_logits + project(w)?)?)?.squeeze(0)?)
            })
            .transpose()?;
        let beta = match &write {
            Some(write) => Beta::Split {
                erase: &erase,
                write,
            },
            None => Beta::Same(&erase),
        };

        // The state changes only when the whole call has succeeded.
        let mut delta = held.delta.clone();
        let (answers, deltas) = delta_rule(&mut delta, &q, &k, &v, &g, beta, keep)?;
        let gate = self.gate.forward(x)?.to_dtype(DType::F32)?;
        commit_state(held, offset, delta, deltas, conv, &qkv)?;

        // RMS norm of each head, gated by sigmoid of the output gate.
        let answers = candle_nn::ops::rms_norm(&answers.contiguous()?, &self.norm, self.eps)?;
        let gated = (answers * candle_nn::ops::sigmoid(&gate.reshape((l, heads, width))?)?)?;
        self.out.forward(&gated.reshape((1, l, inner))?)
    }

    /// The decay of each component of each head's key at each position, (l, heads,
    /// head_dim), in `(-inf, 0)`: how much of the state a position keeps is `exp(g)`.
    /// With a lower bound `b`, `b * sigmoid(-(logit * a))` stays in `(b, 0)`;
    /// without one, `softplus(logit) * a`.
    fn decay(&self, x: &Tensor) -> Result<Tensor> {
        let (_, l, _) = x.dims3()?;
        let (heads, width) = (self.heads, self.dims.head_dim);
        let logits = self
            .f_b
            .forward(&self.f_a.forward(x)?)?
            .to_dtype(DType::F32)?
            .broadcast_add(&self.dt_bias)?;
        let a = self.a.reshape((1, heads, 1))?;
        Ok(match self.dims.gate_lower_bound {
            Some(bound) => {
                let logits = logits.reshape((l, heads, width))?.broadcast_mul(&a)?;
                (candle_nn::ops::sigmoid(&(logits * -1.0)?)? * bound as f64)?
            }
            None => softplus(&logits)?
                .reshape((l, heads, width))?
                .broadcast_mul(&a)?,
        })
    }

    fn empty_state(&self, device: &Device) -> Result<Recurrent> {
        let (heads, width, kernel) = (self.heads, self.dims.head_dim, self.dims.conv_kernel);
        Ok(Recurrent {
            conv: Tensor::zeros((kernel - 1, 3 * heads * width), DType::F32, device)?,
            delta: Tensor::zeros((heads, width, width), DType::F32, device)?,
            len: 0,
            marks: None,
            ple: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::BEYOND_LAST_CALL;
    use crate::testing::{
        TINY_GLM5_HIDDEN, TINY_RAON_HIDDEN, assert_close, bits, open_tiny_glm5_next,
        open_tiny_raon1, rows,
    };

    fn tiny() -> KdaAttention {
        let (_file, mut source, cfg) = open_tiny_glm5_next("kda");
        KdaAttention::load(&mut source, &cfg, 0).unwrap()
    }

    fn tiny_rda() -> KdaAttention {
        let (_file, mut source, cfg) = open_tiny_raon1("rda");
        KdaAttention::load(&mut source, &cfg, 0).unwrap()
    }

    fn input(n: usize, seed: u64) -> Tensor {
        rows(n, TINY_GLM5_HIDDEN, seed).unsqueeze(0).unwrap()
    }

    fn rda_input(n: usize, seed: u64) -> Tensor {
        rows(n, TINY_RAON_HIDDEN, seed).unsqueeze(0).unwrap()
    }

    fn column(t: &Tensor) -> Vec<Vec<f32>> {
        t.squeeze(0).unwrap().to_vec2().unwrap()
    }

    /// What the block gives for `x`, position after position, in plain scalar
    /// loops from its own projections: the convolutions, the norms, the gates, the
    /// delta rule and the gated output norm, written as the model defines them.
    fn by_hand(attn: &KdaAttention, x: &Tensor) -> Vec<Vec<f32>> {
        let (heads, w) = (attn.heads, attn.dims.head_dim);
        let inner = heads * w;
        let kernel = attn.dims.conv_kernel;
        let l = x.dim(1).unwrap();
        let project = |lin: &Linear, x: &Tensor| column(&lin.forward(x).unwrap());
        let (q, k, v) = (
            project(&attn.q, x),
            project(&attn.k, x),
            project(&attn.v, x),
        );
        let f = project(&attn.f_b, &attn.f_a.forward(x).unwrap());
        let g2 = column(&attn.gate.forward(x).unwrap());
        let beta = project(&attn.beta, x);
        let delta = attn.write.as_ref().map(|w| project(w, x));
        let filters: Vec<Vec<f32>> = attn.conv.to_vec2().unwrap();
        let dt: Vec<f32> = attn.dt_bias.to_vec1().unwrap();
        let a: Vec<f32> = attn.a.to_vec1().unwrap();
        let norm: Vec<f32> = attn.norm.to_vec1().unwrap();
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());

        // Channel `c` of 0..3*inner is q, k, then v; its input at each position.
        let input = |t: usize, c: usize| match c / inner {
            0 => q[t][c],
            1 => k[t][c - inner],
            _ => v[t][c - 2 * inner],
        };
        let conv: Vec<Vec<f32>> = (0..l)
            .map(|t| {
                (0..3 * inner)
                    .map(|c| {
                        let sum: f32 = (0..kernel)
                            .map(|j| {
                                let at = t as isize - (kernel - 1 - j) as isize;
                                if at < 0 {
                                    0.0
                                } else {
                                    filters[c][j] * input(at as usize, c)
                                }
                            })
                            .sum();
                        silu(sum)
                    })
                    .collect()
            })
            .collect();

        let mut state = vec![vec![vec![0f32; w]; w]; heads];
        let mut out = Vec::new();
        for t in 0..l {
            let unit = |from: usize| -> Vec<f32> {
                let v = &conv[t][from..from + w];
                let n = (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                v.iter().map(|x| x / n).collect()
            };
            let mut row = vec![0f32; inner];
            for h in 0..heads {
                let qh: Vec<f32> = unit(h * w).iter().map(|x| x / (w as f32).sqrt()).collect();
                let kh = unit(inner + h * w);
                let vh = &conv[t][2 * inner + h * w..2 * inner + (h + 1) * w];
                let b = sigmoid(beta[t][h]);
                // RDA writes with its own gate; KDA with the one it erases with.
                let write = match &delta {
                    Some(d) => sigmoid(beta[t][h] + d[t][h]),
                    None => b,
                };
                for i in 0..w {
                    let logit = f[t][h * w + i] + dt[h * w + i];
                    let g = match attn.dims.gate_lower_bound {
                        Some(bound) => bound * sigmoid(-(logit * a[h])),
                        None => (1.0 + logit.exp()).ln() * a[h],
                    };
                    for s in state[h][i].iter_mut() {
                        *s *= g.exp();
                    }
                }
                let guess: Vec<f32> = (0..w)
                    .map(|j| (0..w).map(|i| state[h][i][j] * kh[i]).sum())
                    .collect();
                for i in 0..w {
                    for j in 0..w {
                        state[h][i][j] += kh[i] * (vh[j] * write - guess[j] * b);
                    }
                }
                let answer: Vec<f32> = (0..w)
                    .map(|j| (0..w).map(|i| state[h][i][j] * qh[i]).sum())
                    .collect();
                let rms = (answer.iter().map(|x| x * x).sum::<f32>() / w as f32 + 1e-5).sqrt();
                for j in 0..w {
                    row[h * w + j] = answer[j] / rms * norm[j] * sigmoid(g2[t][h * w + j]);
                }
            }
            out.push(row);
        }
        let rows = Tensor::new(out.concat(), &Device::Cpu)
            .unwrap()
            .reshape((1, l, inner))
            .unwrap();
        column(&attn.out.forward(&rows).unwrap())
    }

    fn assert_matches_by_hand(attn: &KdaAttention, x: &Tensor) {
        let want = by_hand(attn, x);
        let got = column(&attn.forward(x, 0, &mut None).unwrap());
        assert_close(&got, &want);
    }

    #[test]
    fn a_kda_block_matches_a_hand_computed_step() {
        assert_matches_by_hand(&tiny(), &input(5, 3));
    }

    #[test]
    fn an_rda_block_matches_a_hand_computed_step() {
        assert_matches_by_hand(&tiny_rda(), &rda_input(5, 3));
    }

    #[test]
    fn an_rda_write_gate_stays_finite_for_extreme_logits() {
        // Erase gate ~0 (beta -120), write gate ~1 (beta + delta = 0): a ratio of the
        // two would overflow f32.
        let at = |v: f32| Tensor::new(&[[v]], &Device::Cpu).unwrap();
        let sigmoid = |t: Tensor| candle_nn::ops::sigmoid(&t).unwrap();
        let (erase, write) = (sigmoid(at(-120.0)), sigmoid(at(0.0)));
        let ones = |n: usize| Tensor::ones((1, 1, n), DType::F32, &Device::Cpu).unwrap();
        let mut state = Tensor::zeros((1, 2, 2), DType::F32, &Device::Cpu).unwrap();
        let (answers, _) = delta_rule(
            &mut state,
            &ones(2),
            &ones(2),
            &ones(2),
            &at(0.0)
                .unsqueeze(2)
                .unwrap()
                .broadcast_as((1, 1, 2))
                .unwrap(),
            Beta::Split {
                erase: &erase,
                write: &write,
            },
            false,
        )
        .unwrap();
        let state: Vec<f32> = state.flatten_all().unwrap().to_vec1().unwrap();
        assert!(state.iter().all(|v| v.is_finite()), "{state:?}");
        assert!(state.iter().all(|v| (v - 0.5).abs() < 1e-6), "{state:?}");
        let answers: Vec<f32> = answers.flatten_all().unwrap().to_vec1().unwrap();
        assert!(answers.iter().all(|v| v.is_finite()), "{answers:?}");
    }

    #[test]
    fn an_rda_write_gate_moves_the_output() {
        let attn = tiny_rda();
        let x = rda_input(4, 8);
        let with = attn.forward(&x, 0, &mut None).unwrap();
        // Without the write gate (delta = 0) the block writes with its erase gate.
        let mut plain = attn.clone();
        plain.write = None;
        let without = plain.forward(&x, 0, &mut None).unwrap();
        assert_ne!(bits(&with), bits(&without));
    }

    #[test]
    fn rda_is_the_same_one_token_at_a_time_or_in_a_chunk() {
        let attn = tiny_rda();
        let x = rda_input(6, 5);
        let whole = attn.forward(&x, 0, &mut None).unwrap();
        let mut cache = None;
        let steps: Vec<Tensor> = (0..6)
            .map(|t| {
                attn.forward(&x.narrow(1, t, 1).unwrap(), t, &mut cache)
                    .unwrap()
            })
            .collect();
        assert_eq!(bits(&whole), bits(&Tensor::cat(&steps, 1).unwrap()));
    }

    #[test]
    fn an_rda_rollback_equals_recomputing() {
        let attn = tiny_rda();
        let x = rda_input(6, 7);
        let mut cache = None;
        attn.forward(&x, 0, &mut cache).unwrap();
        crate::kv::truncate_layer(&mut cache, 4).unwrap();
        let again = attn
            .forward(&x.narrow(1, 4, 2).unwrap(), 4, &mut cache)
            .unwrap();
        let original = attn.forward(&x, 0, &mut None).unwrap();
        assert_eq!(bits(&again), bits(&original.narrow(1, 4, 2).unwrap()));
    }

    #[test]
    fn a_kda_gate_decays_each_key_component_on_its_own() {
        // A state of ones, three key components, two values; nothing learned (beta 0).
        let mut state = Tensor::ones((1, 3, 2), DType::F32, &Device::Cpu).unwrap();
        let zeros = |n: usize| Tensor::zeros((1, 1, n), DType::F32, &Device::Cpu).unwrap();
        let g = Tensor::new(&[[[-5f32, 0.0, 0.0]]], &Device::Cpu).unwrap();
        let (_, _) = delta_rule(
            &mut state,
            &zeros(3),
            &zeros(3),
            &zeros(2),
            &g,
            Beta::Same(&Tensor::zeros((1, 1), DType::F32, &Device::Cpu).unwrap()),
            false,
        )
        .unwrap();
        let rows: Vec<Vec<f32>> = state.squeeze(0).unwrap().to_vec2().unwrap();
        let shrunk = (-5f32).exp();
        assert!((rows[0][0] - shrunk).abs() < 1e-7 && (rows[0][1] - shrunk).abs() < 1e-7);
        assert_eq!(rows[1], [1.0, 1.0]);
        assert_eq!(rows[2], [1.0, 1.0]);
    }

    #[test]
    fn a_kda_gate_with_a_lower_bound_stays_inside_it() {
        let attn = tiny();
        let x = (input(6, 4) * 100.0).unwrap();
        let g = attn.decay(&x).unwrap();
        assert_eq!(g.dims(), [6, attn.heads, attn.dims.head_dim]);
        for value in g.flatten_all().unwrap().to_vec1::<f32>().unwrap() {
            assert!((-5.0..=0.0).contains(&value), "{value}");
        }
    }

    #[test]
    fn a_kda_without_a_lower_bound_uses_softplus() {
        let mut attn = tiny();
        attn.dims.gate_lower_bound = None;
        assert_matches_by_hand(&attn, &input(5, 6));
        // Softplus times a negative `a` is never positive.
        let g = attn.decay(&(input(4, 2) * 100.0).unwrap()).unwrap();
        let values = g.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(values.iter().all(|&v| v <= 0.0));
    }

    #[test]
    fn kda_is_the_same_one_token_at_a_time_or_in_a_chunk() {
        let attn = tiny();
        let x = input(6, 5);
        let whole = attn.forward(&x, 0, &mut None).unwrap();

        let mut cache = None;
        let steps: Vec<Tensor> = (0..6)
            .map(|t| {
                attn.forward(&x.narrow(1, t, 1).unwrap(), t, &mut cache)
                    .unwrap()
            })
            .collect();
        assert_eq!(bits(&whole), bits(&Tensor::cat(&steps, 1).unwrap()));
        assert_eq!(crate::kv::cached_len(&cache), 6);

        let mut cache = None;
        let first = attn
            .forward(&x.narrow(1, 0, 2).unwrap(), 0, &mut cache)
            .unwrap();
        let second = attn
            .forward(&x.narrow(1, 2, 4).unwrap(), 2, &mut cache)
            .unwrap();
        assert_eq!(
            bits(&whole),
            bits(&Tensor::cat(&[first, second], 1).unwrap())
        );
    }

    #[test]
    fn a_kda_block_rolls_back_only_within_its_marks() {
        let attn = tiny();
        let x = input(4, 9);
        let mut cache = None;
        attn.forward(&x, 0, &mut cache).unwrap();
        // Inside the last call of 4: rollback to 2 is fine.
        attn.forward(&x.narrow(1, 2, 1).unwrap(), 2, &mut cache)
            .unwrap();
        assert_eq!(crate::kv::cached_len(&cache), 3);
        // A call longer than `MAX_MARKS` keeps no marks: rollback fails.
        attn.forward(&input(MAX_MARKS + 5, 13), 3, &mut cache)
            .unwrap();
        let len = crate::kv::cached_len(&cache);
        let err = crate::kv::truncate_layer(&mut cache, len - 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains(BEYOND_LAST_CALL), "{err}");
    }

    #[test]
    fn a_kda_rollback_equals_recomputing() {
        let attn = tiny();
        let x = input(6, 7);
        let state = |cache: &Option<LayerState>| match cache {
            Some(LayerState::Recurrent(r)) => (bits(&r.conv), bits(&r.delta), r.len),
            _ => panic!("a KDA layer kept its state"),
        };
        let mut cache = None;
        attn.forward(&x, 0, &mut cache).unwrap();
        // Two positions back, then the same two again.
        crate::kv::truncate_layer(&mut cache, 4).unwrap();
        let mut fresh = None;
        attn.forward(&x.narrow(1, 0, 4).unwrap(), 0, &mut fresh)
            .unwrap();
        assert_eq!(state(&cache), state(&fresh));
        let again = attn
            .forward(&x.narrow(1, 4, 2).unwrap(), 4, &mut cache)
            .unwrap();
        let original = attn.forward(&x, 0, &mut None).unwrap();
        assert_eq!(bits(&again), bits(&original.narrow(1, 4, 2).unwrap()));
    }
}
