//! Mamba2 blocks of Nemotron-3.5-Lightning (`nemotron_h_moe`). Instead of the
//! keys and values of every position, a block keeps a fixed state: the last
//! inputs its causal convolution needs and, per head, a matrix the selective
//! scan updates one position at a time. Computing it is what `llama.cpp`
//! calls `build_layer_ssm` of a Mamba2 block: the projection is split into
//! the gate `z`, the convolved `x | B | C` and the step `dt`; the state
//! decays by `exp(dt·A)`, grows with `dt·x ⊗ B` and answers `C·state`; the
//! answer, plus `D·x`, is gated by `silu(z)` and RMS-normed per group.

use anyhow::{Result, ensure};
use candle_core::{D, DType, Device, Tensor};

use crate::kv::{LayerState, Recurrent};
use crate::linear_attn::softplus;
use crate::source::TensorSource;
use crate::stage::{Linear, dequantized};

/// Dimensions of the Mamba2 blocks of a `nemotron_h_moe` model, read from its
/// `ssm.*` keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mamba2Dims {
    /// Values a block mixes per position: `heads * head_dim`, also the width
    /// of the gate `z`.
    pub inner: usize,
    /// Width of `B` and `C` per group, and of a row of the scan state.
    pub state: usize,
    /// Groups that share `B` and `C`: the first `heads / groups` heads read
    /// group 0, and so on.
    pub groups: usize,
    /// Width of the causal convolution over the positions.
    pub conv_kernel: usize,
    /// Heads of the scan: the `dt` rank (`ssm.time_step_rank`).
    pub heads: usize,
}

impl Mamba2Dims {
    /// Rows of the scan state of a head.
    pub fn head_dim(&self) -> usize {
        self.inner / self.heads
    }

    /// Channels the convolution runs on: `x`, then `B` and `C` per group.
    pub fn conv_channels(&self) -> usize {
        self.inner + 2 * self.groups * self.state
    }

    /// Bytes of fixed state one block takes, however long the conversation
    /// is: the convolution inputs and the scan state, in f32.
    pub fn state_bytes(&self) -> u64 {
        let conv = (self.conv_kernel - 1) * self.conv_channels();
        let delta = self.heads * self.head_dim() * self.state;
        (conv + delta) as u64 * 4
    }
}

#[derive(Clone)]
pub(crate) struct Mamba2 {
    /// x → z | x | B | C | dt, side by side.
    ssm_in: Linear,
    /// (channels, kernel): one filter per channel.
    conv: Tensor,
    /// Bias of the convolution, per channel.
    conv_bias: Tensor,
    /// Bias of `dt`, per head.
    dt_bias: Tensor,
    /// Per head, already negative (`-exp(A_log)`).
    a: Tensor,
    /// Per head: the skip connection `D` of the scan.
    d: Tensor,
    /// Weight of the grouped output norm, (groups, inner / groups).
    norm: Tensor,
    out: Linear,
    dims: Mamba2Dims,
    eps: f64,
}

impl Mamba2 {
    /// The mixer of Mamba2 block `layer`, whose tensors are `blk.{layer}.ssm_*`.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        dims: Mamba2Dims,
        eps: f64,
        layer: usize,
    ) -> Result<Self> {
        let p = format!("blk.{layer}");
        // A tensor dequantized to f32, checked against its expected shape.
        let shaped = |source: &mut dyn TensorSource, name: &str, want: &[usize]| {
            let t = dequantized(source, &format!("{p}.{name}"))?;
            ensure!(
                t.dims() == want,
                "{p}.{name} is {:?}, expected {want:?}",
                t.dims()
            );
            Ok::<_, anyhow::Error>(t)
        };
        let (channels, per_group) = (dims.conv_channels(), dims.inner / dims.groups);
        let ssm_out = source.tensor(&format!("{p}.ssm_out.weight"))?;
        ensure!(
            ssm_out.shape().dims().last() == Some(&dims.inner),
            "{p}.ssm_out.weight is {:?}, expected {} inputs",
            ssm_out.shape(),
            dims.inner
        );
        let ssm_in = source.tensor(&format!("{p}.ssm_in.weight"))?;
        let wide = channels + dims.inner + dims.heads;
        ensure!(
            ssm_in.shape().dims().first() == Some(&wide),
            "{p}.ssm_in.weight is {:?}, expected {wide} values out (2*inner + 2*groups*state + heads)",
            ssm_in.shape()
        );
        let conv = shaped(source, "ssm_conv1d.weight", &[channels, dims.conv_kernel])?;
        let conv_bias = shaped(source, "ssm_conv1d.bias", &[channels])?;
        let dt_bias = shaped(source, "ssm_dt.bias", &[dims.heads])?;
        let norm = shaped(source, "ssm_norm.weight", &[dims.groups, per_group])?;
        // `ssm_a` and `ssm_d` have no `.weight` suffix and are stored as
        // column vectors of one entry per head.
        let a = shaped(source, "ssm_a", &[dims.heads, 1])?.reshape((dims.heads,))?;
        let d = shaped(source, "ssm_d", &[dims.heads, 1])?.reshape((dims.heads,))?;
        Ok(Self {
            ssm_in: Linear::new(ssm_in)?,
            conv,
            conv_bias,
            dt_bias,
            a,
            d,
            norm,
            out: Linear::new(ssm_out)?,
            dims,
            eps,
        })
    }

    /// `x` (1, l, hidden) at `offset` → (1, l, hidden). `cache` is this
    /// layer's entry in the conversation's `KvCache`: its state must have
    /// folded in exactly `offset` positions.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        offset: usize,
        cache: &mut Option<LayerState>,
    ) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        ensure!(b == 1, "mamba2 runs one conversation at a time");
        let held = crate::kv::recurrent_at(cache, offset, || self.empty_state(x.device()))?;
        let dims = &self.dims;
        let (inner, state, groups, heads) = (dims.inner, dims.state, dims.groups, dims.heads);
        let head_dim = dims.head_dim();
        let channels = dims.conv_channels();

        let projected = self.ssm_in.forward(x)?.to_dtype(DType::F32)?.squeeze(0)?;
        let z = projected.narrow(1, 0, inner)?;
        let xbc = projected.narrow(1, inner, channels)?;
        let dt = projected.narrow(1, inner + channels, heads)?;

        // The state changes only when the whole call has succeeded.
        let (mixed, conv) = self.convolve(&xbc, held)?;
        let x = mixed.narrow(1, 0, inner)?.reshape((l, heads, head_dim))?;
        let wide_b = groups * state;
        // The group of head `h` is `h / (heads / groups)`: the heads of a
        // group are consecutive.
        let spread = |m: Tensor| -> Result<Tensor> {
            Ok(m.reshape((l, groups, 1, state))?
                .broadcast_as((l, groups, heads / groups, state))?
                .contiguous()?
                .reshape((l, heads, state))?)
        };
        let b_mat = spread(mixed.narrow(1, inner, wide_b)?)?;
        let c_mat = spread(mixed.narrow(1, inner + wide_b, wide_b)?)?;
        let dt = softplus(&dt.broadcast_add(&self.dt_bias)?)?; // (l, heads)

        // What does not depend on the state, for every position at once.
        let decay = dt
            .broadcast_mul(&self.a.unsqueeze(0)?)?
            .exp()?
            .reshape((l, heads, 1, 1))?;
        let x_dt = x.broadcast_mul(&dt.unsqueeze(2)?)?; // (l, heads, head_dim)
        let skip = x.broadcast_mul(&self.d.reshape((1, heads, 1))?)?;

        let mut scan = held.delta.clone();
        // Shaped once for the broadcasts and the matmul of every position.
        let x_dt = x_dt.unsqueeze(3)?; // (l, heads, head_dim, 1)
        let b_row = b_mat.unsqueeze(2)?; // (l, heads, 1, state)
        let c_col = c_mat.unsqueeze(3)?; // (l, heads, state, 1)
        let mut ys = Vec::with_capacity(l);
        for t in 0..l {
            scan = (scan.broadcast_mul(&decay.get(t)?)?
                + x_dt.get(t)?.broadcast_mul(&b_row.get(t)?)?)?;
            let y_t = scan.matmul(&c_col.get(t)?)?.squeeze(2)?;
            ys.push((y_t + skip.get(t)?)?);
        }

        // Gated by silu(z), then the RMS norm of each group.
        let y = Tensor::stack(&ys, 0)?.reshape((l, inner))?;
        let y = (y * candle_nn::ops::silu(&z)?)?;
        let y = y.reshape((l, groups, inner / groups))?;
        let y = rms_norm(&y, &self.norm, self.eps)?;
        let out = self.out.forward(&y.reshape((1, l, inner))?)?;

        // Commit the recurrent state only after the entire call succeeded.
        held.delta = scan;
        held.len = offset + l;
        held.conv = conv;
        Ok(out)
    }

    /// A layer that has seen nothing. A Mamba2 layer keeps no marks: a
    /// rollback inside the last call fails and the conversation starts again
    /// from zero.
    fn empty_state(&self, device: &Device) -> Result<Recurrent> {
        let dims = &self.dims;
        Ok(Recurrent {
            conv: Tensor::zeros(
                (dims.conv_kernel - 1, dims.conv_channels()),
                DType::F32,
                device,
            )?,
            delta: Tensor::zeros(
                (dims.heads, dims.head_dim(), dims.state),
                DType::F32,
                device,
            )?,
            len: 0,
            marks: None,
            ple: None,
        })
    }

    /// The causal convolution of `inputs` (l, channels) over the positions,
    /// plus its bias, then silu: row `t` takes the `kernel` rows ending at
    /// `t`, the first ones from the state. The state keeps the last
    /// `kernel - 1` inputs. Returns the convolved rows and the new state,
    /// which the caller keeps only once the whole call has succeeded.
    fn convolve(&self, inputs: &Tensor, held: &Recurrent) -> Result<(Tensor, Tensor)> {
        let (sum, conv) =
            crate::kv::causal_conv(&held.conv, inputs, &self.conv, self.dims.conv_kernel)?;
        let out = candle_nn::ops::silu(&sum.broadcast_add(&self.conv_bias)?)?;
        Ok((out, conv))
    }
}

/// The RMS norm of Mamba2, per group: `y / sqrt(mean(y²) + eps) * weight`
/// over the last dimension of `y` (l, groups, inner / groups), with one
/// `weight` row per group.
fn rms_norm(y: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let ms = y.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(y.broadcast_div(&(ms + eps)?.sqrt()?)?
        .broadcast_mul(weight)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::GgufFile;
    use crate::testing::{TINY_HIDDEN, TempFile, bits, rows, tiny_nemotron_h_gguf};

    const DIMS: Mamba2Dims = Mamba2Dims {
        inner: 256,
        state: 32,
        groups: 2,
        conv_kernel: 4,
        heads: 4,
    };

    fn load_with(dims: Mamba2Dims, device: &Device) -> Result<Mamba2> {
        static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let file = TempFile::new(&format!("mamba2-{n}"), &tiny_nemotron_h_gguf());
        let mut source = GgufFile::open(&file.0).unwrap();
        let mut source = crate::source::OnDevice {
            inner: &mut source,
            device,
        };
        Mamba2::load(&mut source, dims, 1e-5, 0)
    }

    fn tiny(device: &Device) -> Mamba2 {
        load_with(DIMS, device).unwrap()
    }

    #[test]
    fn mamba2_rejects_ssm_in_of_wrong_width() {
        let err = load_with(Mamba2Dims { heads: 8, ..DIMS }, &Device::Cpu)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("blk.0.ssm_in.weight is [644,"), "{err}");
        assert!(err.contains("expected 648 values out"), "{err}");
    }

    #[test]
    fn mamba2_rejects_ssm_out_of_wrong_width() {
        let err = load_with(Mamba2Dims { inner: 128, ..DIMS }, &Device::Cpu)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("blk.0.ssm_out.weight is ["), "{err}");
        assert!(err.contains(", 256], expected 128 inputs"), "{err}");
    }

    fn input(n: usize, seed: u64) -> Tensor {
        rows(n, TINY_HIDDEN, seed).unsqueeze(0).unwrap()
    }

    fn column(t: &Tensor) -> Vec<Vec<f32>> {
        t.squeeze(0).unwrap().to_vec2().unwrap()
    }

    /// What the block gives for `x`, position after position, in plain scalar
    /// loops from its own projections: the convolution, the selective scan
    /// and the gated group norm, written as the model defines them. The
    /// output projection is the one thing not redone by hand.
    fn by_hand(m: &Mamba2, x: &Tensor) -> Vec<Vec<f32>> {
        let d = m.dims;
        let (inner, heads, hd, st, g) = (d.inner, d.heads, d.head_dim(), d.state, d.groups);
        let channels = d.conv_channels();
        let l = x.dim(1).unwrap();
        let proj = column(&m.ssm_in.forward(x).unwrap());
        let filters: Vec<Vec<f32>> = m.conv.to_vec2().unwrap();
        let conv_bias: Vec<f32> = m.conv_bias.to_vec1().unwrap();
        let dt_bias: Vec<f32> = m.dt_bias.to_vec1().unwrap();
        let a: Vec<f32> = m.a.to_vec1().unwrap();
        let dvec: Vec<f32> = m.d.to_vec1().unwrap();
        let normw: Vec<Vec<f32>> = m.norm.to_vec2().unwrap();
        let silu = |v: f32| v / (1.0 + (-v).exp());

        // The convolution input of position t - (kernel - 1) + j, zero before 0.
        let conv: Vec<Vec<f32>> = (0..l)
            .map(|t| {
                (0..channels)
                    .map(|c| {
                        let mut sum = conv_bias[c];
                        for (j, &filter) in filters[c].iter().enumerate().take(d.conv_kernel) {
                            let at = t as isize - (d.conv_kernel - 1 - j) as isize;
                            if at >= 0 {
                                sum += filter * proj[at as usize][inner + c];
                            }
                        }
                        silu(sum)
                    })
                    .collect()
            })
            .collect();

        let mut scan = vec![vec![vec![0f32; st]; hd]; heads];
        let mut out = Vec::new();
        for t in 0..l {
            let mut y = vec![0f32; inner];
            for h in 0..heads {
                let gidx = h / (heads / g);
                let x_h = &conv[t][h * hd..(h + 1) * hd];
                let b_h = &conv[t][inner + gidx * st..inner + (gidx + 1) * st];
                let c_h = &conv[t][inner + g * st + gidx * st..inner + g * st + (gidx + 1) * st];
                let raw = proj[t][inner + channels + h] + dt_bias[h];
                let dt = if raw > 20.0 {
                    raw
                } else {
                    (1.0 + raw.exp()).ln()
                };
                let decay = (dt * a[h]).exp();
                for i in 0..hd {
                    for s in 0..st {
                        scan[h][i][s] = scan[h][i][s] * decay + x_h[i] * dt * b_h[s];
                    }
                    let mut acc = x_h[i] * dvec[h];
                    for s in 0..st {
                        acc += scan[h][i][s] * c_h[s];
                    }
                    y[h * hd + i] = acc;
                }
            }
            for (i, v) in y.iter_mut().enumerate() {
                *v *= silu(proj[t][i]);
            }
            let per = inner / g;
            for group in 0..g {
                let ms: f32 = y[group * per..(group + 1) * per]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    / per as f32;
                let inv = 1.0 / (ms + m.eps as f32).sqrt();
                for i in 0..per {
                    y[group * per + i] *= inv * normw[group][i];
                }
            }
            out.push(y);
        }
        let y = Tensor::new(out.concat(), &Device::Cpu)
            .unwrap()
            .reshape((1, l, inner))
            .unwrap();
        column(&m.out.forward(&y).unwrap())
    }

    #[test]
    fn a_mamba2_block_matches_a_hand_computed_step() {
        let m = tiny(&Device::Cpu);
        let x = input(5, 3);
        let want = by_hand(&m, &x);
        let got = column(&m.forward(&x, 0, &mut None).unwrap());
        assert_eq!(got.len(), want.len());
        for (t, (got, want)) in got.iter().zip(&want).enumerate() {
            for (c, (g, w)) in got.iter().zip(want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-4 * (1.0 + w.abs()),
                    "position {t}, channel {c}: {g} against {w}"
                );
            }
        }
    }

    #[test]
    fn mamba2_chunked_prefill_matches_token_by_token() {
        let m = tiny(&Device::Cpu);
        let x = input(7, 5);
        let whole = m.forward(&x, 0, &mut None).unwrap();

        let mut cache = None;
        let steps: Vec<Tensor> = (0..7)
            .map(|t| {
                m.forward(&x.narrow(1, t, 1).unwrap(), t, &mut cache)
                    .unwrap()
            })
            .collect();
        assert_eq!(bits(&whole), bits(&Tensor::cat(&steps, 1).unwrap()));
        assert_eq!(crate::kv::cached_len(&cache), 7);
    }

    #[test]
    fn mamba2_state_survives_split_prompt() {
        let m = tiny(&Device::Cpu);
        let x = input(7, 11);
        let state = |cache: &Option<LayerState>| match cache.as_ref() {
            Some(LayerState::Recurrent(r)) => (bits(&r.conv), bits(&r.delta), r.len),
            _ => panic!("a mamba2 layer kept its state"),
        };

        let mut whole_cache = None;
        let whole = m.forward(&x, 0, &mut whole_cache).unwrap();

        let mut cache = None;
        let first = m
            .forward(&x.narrow(1, 0, 3).unwrap(), 0, &mut cache)
            .unwrap();
        let second = m
            .forward(&x.narrow(1, 3, 4).unwrap(), 3, &mut cache)
            .unwrap();
        assert_eq!(
            bits(&whole),
            bits(&Tensor::cat(&[first, second], 1).unwrap())
        );
        assert_eq!(state(&whole_cache), state(&cache));
    }

    /// A Mamba2 layer keeps no marks: a rollback inside the last call is
    /// beyond it, and a call at zero starts the conversation again.
    #[test]
    fn mamba2_rolls_back_only_to_where_it_is() {
        let m = tiny(&Device::Cpu);
        let x = input(4, 9);
        let mut cache = None;
        m.forward(&x, 0, &mut cache).unwrap();
        // Where it is: nothing to do.
        m.forward(&x.narrow(1, 3, 1).unwrap(), 4, &mut cache)
            .unwrap();
        assert_eq!(crate::kv::cached_len(&cache), 5);
        // Inside the last call: beyond it.
        let err = crate::kv::truncate_layer(&mut cache, 2)
            .unwrap_err()
            .to_string();
        assert!(err.contains(crate::kv::BEYOND_LAST_CALL), "{err}");
        // From 0 it starts again.
        m.forward(&x, 0, &mut cache).unwrap();
        assert_eq!(crate::kv::cached_len(&cache), 4);
    }
}
