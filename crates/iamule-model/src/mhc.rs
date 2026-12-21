//! Hyper-connections (mHC) of `glm5-next`: between blocks the hidden state is
//! `streams` vectors, not one. Before each sublayer (attention, feed-forward) a
//! small linear layer reads all of them and decides how to weigh them into the
//! sublayer's input (`pre`), how much of the sublayer's output each stream gets
//! (`post`) and how the old streams mix into the new ones (`comb`, made doubly
//! stochastic by a few Sinkhorn iterations). What llama.cpp builds in
//! `build_hc_pre`, `build_hc_sinkhorn` and `build_hc_post`. `raon1` builds `comb`
//! another way, on the Helmert basis (see [`Comb::Helmert`]).
//!
//! The streams travel as one tensor `(1, positions, streams * hidden)`: stream
//! `s` is the slice `s * hidden..(s + 1) * hidden` of the last axis.

use anyhow::{Result, ensure};
use candle_core::quantized::QTensor;
use candle_core::{D, DType, Device, Tensor};

use crate::linear_attn::softplus;
use crate::source::TensorSource;
use crate::stage::{
    HyperDims, HyperMixing, Linear, ModelConfig, SENSENOVA_STREAMS, dequantized_shaped,
};

/// Mixes per call: `streams` for `pre`, `streams` for `post`, then `streams²` for
/// `comb` (Sinkhorn) or `(streams - 1)²` Helmert coordinates (Raon).
fn mixes(dims: &HyperDims) -> usize {
    let n = dims.streams;
    match dims.mixing {
        HyperMixing::Helmert { .. } => 2 * n + (n - 1) * (n - 1),
        _ => (2 + n) * n,
    }
}

/// How the streams' mixing matrix is built from its mixes, and the arithmetic that
/// goes with it.
#[derive(Clone)]
enum Comb {
    /// `glm5-next`, `maxwell-moe`: a softmax made doubly stochastic by Sinkhorn
    /// iterations. `dsv4`: the norm divides by `sqrt(mean) + eps`, not `sqrt(mean + rms_eps)`.
    Sinkhorn {
        iterations: usize,
        eps: f64,
        dsv4: bool,
    },
    /// `raon1`: `E = Q Z Qᵀ` of the `(n-1)²` mixes `Z` on the Helmert basis `Q`,
    /// `Phi = B + E / (1 + rho)` with `rho = max(0, max(-E / B))` (doubly stochastic),
    /// `H = I + gamma (Phi - I)`, `gamma = sigmoid(eta)`, `eta` the fourth value of
    /// `scale`. `pre` has no epsilon, `post` is scaled by `magnitude`.
    Helmert {
        /// `(n, n-1)`.
        basis: Tensor,
        /// `B = (I + 11ᵀ/n) / 2`, `(n, n)`.
        chart: Tensor,
        eye: Tensor,
        eps: f64,
        magnitude: f64,
        /// The gate of the residual mixing.
        gamma: f64,
    },
}

/// The orthonormal Helmert basis `Q` (`n` x `n-1`, `QᵀQ = I`, `Qᵀ1 = 0`): column
/// `k - 1` is 1 in rows `0..k`, `-k` in row `k` and 0 below, over `sqrt(k (k + 1))`.
fn helmert_basis(n: usize, device: &Device) -> Result<Tensor> {
    let mut q = vec![0f32; n * (n - 1)];
    for k in 1..n {
        let norm = ((k * (k + 1)) as f32).sqrt();
        for row in 0..k {
            q[row * (n - 1) + k - 1] = 1.0 / norm;
        }
        q[k * (n - 1) + k - 1] = -(k as f32) / norm;
    }
    Ok(Tensor::from_vec(q, (n, n - 1), device)?)
}

/// One hyper-connection of a block (`blk.N.hc_attn_*` or `blk.N.hc_ffn_*`).
#[derive(Clone)]
pub(crate) struct HyperConnection {
    /// `(mixes, streams * hidden)`: the streams, normalized, to the mixes.
    fn_: Linear,
    /// `(mixes,)`.
    base: Tensor,
    /// How much each group of mixes (`pre`, `post`, `comb`) takes of `fn_`.
    scale: [f32; 3],
    streams: usize,
    comb: Comb,
    rms_eps: f64,
}

/// What `mix` decided for one call: how the sublayer's output and the old streams
/// become the new streams.
pub(crate) struct Mix {
    /// `(positions, streams)`: the share of the sublayer's output each stream gets.
    post: Tensor,
    /// `(positions, src, dst)`: how much of stream `src` goes into stream `dst`.
    comb: Tensor,
}

impl HyperConnection {
    /// The connection `kind` ("attn" or "ffn") of block `layer`.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        layer: usize,
        kind: &str,
    ) -> Result<Self> {
        let dims = cfg
            .hyper
            .ok_or_else(|| anyhow::anyhow!("the model has no hyper-connections"))?;
        let name = |part: &str| format!("blk.{layer}.hc_{kind}_{part}.weight");
        let want = [mixes(&dims), cfg.residual_width()];
        let weights = shaped_weights(source, &name("fn"), want)?;
        let vector = |source: &mut dyn TensorSource, part: &str, len: usize| {
            dequantized_shaped(source, &name(part), &[len])
        };
        let base = vector(source, "base", want[0])?;
        // Raon has a fourth value, the logit of the residual mixing's gate.
        let helmert = matches!(dims.mixing, HyperMixing::Helmert { .. });
        let values = vector(source, "scale", if helmert { 4 } else { 3 })?.to_vec1::<f32>()?;
        let scale = [values[0], values[1], values[2]];
        let comb = match dims.mixing {
            HyperMixing::Helmert { eps, magnitude } => {
                let (n, device) = (dims.streams, base.device());
                let eye = Tensor::eye(n, DType::F32, device)?;
                let chart = ((&eye + 1.0 / n as f64)? * 0.5)?;
                Comb::Helmert {
                    basis: helmert_basis(n, device)?,
                    chart,
                    eye,
                    eps,
                    magnitude,
                    gamma: 1.0 / (1.0 + (-values[3] as f64).exp()),
                }
            }
            _ => {
                let (iterations, eps) = dims.sinkhorn().ok_or_else(|| {
                    anyhow::anyhow!("the model's hyper-connections are not Sinkhorn")
                })?;
                Comb::Sinkhorn {
                    iterations,
                    eps,
                    dsv4: dims.is_dsv4(),
                }
            }
        };
        Ok(Self {
            fn_: Linear::new(weights)?,
            base,
            scale,
            streams: dims.streams,
            comb,
            rms_eps: cfg.rms_norm_eps,
        })
    }

    /// `streams` (1, n, streams * hidden) → the sublayer's input (1, n, hidden)
    /// and the mix for `merge`.
    pub(crate) fn mix(&self, streams: &Tensor) -> Result<(Tensor, Mix)> {
        let (b, n, width) = streams.dims3()?;
        ensure!(b == 1, "hyper-connections run one conversation at a time");
        let count = self.streams;
        let hidden = hidden_of(width, count)?;
        let flat = streams.reshape((n, width))?;
        // RMS norm without a weight over all the streams' values.
        let mean_square = flat.sqr()?.mean_keepdim(D::Minus1)?;
        let rms = match &self.comb {
            Comb::Sinkhorn {
                eps, dsv4: true, ..
            } => (mean_square.sqrt()? + *eps)?,
            Comb::Sinkhorn { .. } => (mean_square + self.rms_eps)?.sqrt()?,
            Comb::Helmert { eps, .. } => (mean_square + *eps)?.sqrt()?,
        };
        let raw = self
            .fn_
            .forward(&flat.broadcast_div(&rms)?.unsqueeze(0)?)?
            .squeeze(0)?;
        let part = |from: usize, len: usize, scale: f32| -> Result<Tensor> {
            Ok((raw.narrow(1, from, len)? * scale as f64)?
                .broadcast_add(&self.base.narrow(0, from, len)?)?)
        };
        let pre = candle_nn::ops::sigmoid(&part(0, count, self.scale[0])?)?;
        let post = candle_nn::ops::sigmoid(&part(count, count, self.scale[1])?)?;
        let (pre, post, comb) = match &self.comb {
            Comb::Sinkhorn {
                iterations, eps, ..
            } => {
                // Index `dst + count * src` of the flat mix: (n, src, dst).
                let comb =
                    part(2 * count, count * count, self.scale[2])?.reshape((n, count, count))?;
                (
                    (pre + *eps)?,
                    (post * 2.0)?,
                    sinkhorn(&comb, *iterations, *eps)?,
                )
            }
            Comb::Helmert {
                basis,
                chart,
                eye,
                magnitude,
                gamma,
                ..
            } => {
                let m = count - 1;
                let z = part(2 * count, m * m, self.scale[2])?.reshape((n, m, m))?;
                let comb = helmert_comb(&z, basis, chart, eye, *gamma)?;
                (pre, (post * *magnitude)?, comb)
            }
        };

        // The streams, weighed by `pre` and added one after the other.
        let mut input: Option<Tensor> = None;
        for s in 0..count {
            let stream = flat.narrow(1, s * hidden, hidden)?;
            let weighed = stream.broadcast_mul(&pre.narrow(1, s, 1)?)?;
            input = Some(match input {
                Some(sum) => (sum + weighed)?,
                None => weighed,
            });
        }
        let input = input.expect("a connection has streams").unsqueeze(0)?;
        Ok((input, Mix { post, comb }))
    }

    /// The new streams (1, n, streams * hidden) from the sublayer's output `h`
    /// (1, n, hidden) and the streams it read: `new[dst] = post[dst] * h +
    /// sum over src of comb[src][dst] * old[src]`.
    pub(crate) fn merge(&self, h: &Tensor, streams: &Tensor, mix: &Mix) -> Result<Tensor> {
        let (_, n, width) = streams.dims3()?;
        let count = self.streams;
        let hidden = hidden_of(width, count)?;
        let (h, flat) = (h.squeeze(0)?, streams.reshape((n, width))?);
        let olds = (0..count)
            .map(|src| flat.narrow(1, src * hidden, hidden))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let mut merged = Vec::with_capacity(count);
        for dst in 0..count {
            let mut cur = h.broadcast_mul(&mix.post.narrow(1, dst, 1)?)?;
            for (src, old) in olds.iter().enumerate() {
                let share = mix.comb.narrow(1, src, 1)?.narrow(2, dst, 1)?.squeeze(2)?;
                cur = (cur + old.broadcast_mul(&share)?)?;
            }
            merged.push(cur);
        }
        Ok(Tensor::cat(&merged, 1)?.unsqueeze(0)?)
    }
}

/// Logits of one router: 2 + 2 + 4.
const ROUTES: usize = 8;

/// RMS epsilon of the router input of `sensenova_loop`, fixed by the reference
/// (not the model's norm epsilon).
const TWO_STREAM_RMS_EPS: f64 = 1e-6;

/// One mHC router of `sensenova_loop` (`blk.N.hc_attn_fn.*` or `blk.N.hc_ffn_fn.*`):
/// two streams, a router of 8 logits (a sigmoid weight of each stream into the
/// sublayer's input, two sigmoid shares of its output, and the four logits of the
/// streams' mixing, made doubly stochastic by a fixed number of Sinkhorn
/// iterations). What llama.cpp builds in `build_route` and `build_merge` of
/// `sensenova-loop.cpp`.
#[derive(Clone)]
pub(crate) struct TwoStreamRouter {
    /// `(2 * hidden, 8)`.
    weight: Tensor,
    /// `(8,)`.
    bias: Tensor,
    iterations: usize,
    pre_scale: f64,
}

/// What `route` decided for one call.
pub(crate) struct Route {
    /// `(positions, 2)`: the share of the sublayer's output each stream gets.
    post: Tensor,
    /// `(positions, 4)`: `new[dst] = sum over src of mix[2 * dst + src] * old[src]`.
    mix: Tensor,
}

impl TwoStreamRouter {
    /// The router `kind` ("attn" or "ffn") of block `block`.
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        block: usize,
        kind: &str,
    ) -> Result<Self> {
        let visits = cfg
            .visits
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("the model has no sensenova_loop mHC"))?;
        let name = |part: &str| format!("blk.{block}.hc_{kind}_fn.{part}");
        let weight = dequantized_shaped(source, &name("weight"), &[ROUTES, 2 * cfg.hidden_size])?;
        let bias = dequantized_shaped(source, &name("bias"), &[ROUTES])?;
        Self::new(weight, bias, visits.sinkhorn_iterations, visits.pre_scale)
    }

    /// A router from its `(8, 2 * hidden)` weight and `(8,)` bias, f32.
    fn new(weight: Tensor, bias: Tensor, iterations: usize, pre_scale: f64) -> Result<Self> {
        Ok(Self {
            weight: weight.t()?.contiguous()?,
            bias,
            iterations,
            pre_scale,
        })
    }

    /// `streams` (1, n, 2 * hidden) → the sublayer's input (1, n, hidden) and
    /// the routes for `merge`.
    pub(crate) fn route(&self, streams: &Tensor) -> Result<(Tensor, Route)> {
        let (b, n, width) = streams.dims3()?;
        ensure!(b == 1, "hyper-connections run one conversation at a time");
        let hidden = hidden_of(width, SENSENOVA_STREAMS)?;
        let flat = streams.reshape((n, width))?;
        let rms = (flat.sqr()?.mean_keepdim(D::Minus1)? + TWO_STREAM_RMS_EPS)?.sqrt()?;
        let logits = flat
            .broadcast_div(&rms)?
            .matmul(&self.weight)?
            .broadcast_add(&self.bias)?;
        let column = |i: usize| logits.narrow(1, i, 1);
        let weigh = |stream: usize| -> Result<Tensor> {
            Ok(flat
                .narrow(1, stream * hidden, hidden)?
                .broadcast_mul(&candle_nn::ops::sigmoid(&column(stream)?)?)?)
        };
        let mut input = (weigh(0)? + weigh(1)?)?;
        if self.pre_scale != 1.0 {
            input = (input * self.pre_scale)?;
        }
        let post = (candle_nn::ops::sigmoid(&logits.narrow(1, 2, 2)?)? * 2.0)?;
        let mix = pair_sinkhorn(&logits.narrow(1, 4, 4)?, self.iterations)?;
        Ok((input.unsqueeze(0)?, Route { post, mix }))
    }

    /// The new streams (1, n, 2 * hidden) from the sublayer's output `branch`
    /// (1, n, hidden) and the streams it read.
    pub(crate) fn merge(&self, streams: &Tensor, branch: &Tensor, route: &Route) -> Result<Tensor> {
        let (_, n, width) = streams.dims3()?;
        let hidden = hidden_of(width, SENSENOVA_STREAMS)?;
        let flat = streams.reshape((n, width))?;
        let (old_a, old_b) = (flat.narrow(1, 0, hidden)?, flat.narrow(1, hidden, hidden)?);
        let branch = branch.squeeze(0)?;
        let share = |t: &Tensor, i: usize| t.narrow(1, i, 1);
        let next = |dst: usize| -> Result<Tensor> {
            let mixed = (old_a.broadcast_mul(&share(&route.mix, 2 * dst)?)?
                + old_b.broadcast_mul(&share(&route.mix, 2 * dst + 1)?)?)?;
            Ok((mixed + branch.broadcast_mul(&share(&route.post, dst)?)?)?)
        };
        Ok(Tensor::cat(&[next(0)?, next(1)?], 1)?.unsqueeze(0)?)
    }
}

/// The four logits `mix` (n, 4) of a 2x2 mixing matrix (row `dst`, column `src`)
/// turned into one whose columns sum to one and whose rows sum to nearly one:
/// a softmax over each row, then `iterations` times the columns and the rows
/// divided out, in the log domain and in closed form, as llama.cpp's
/// `build_sinkhorn` does (the map is applied by squaring, so 20 iterations take
/// five steps). Returns the matrix, `(n, 4)` in the same order.
fn pair_sinkhorn(mix: &Tensor, iterations: usize) -> Result<Tensor> {
    let m = |i: usize| mix.narrow(1, i, 1);
    let d0 = (m(0)? - m(1)?)?;
    let d1 = (m(2)? - m(3)?)?;
    let mut a = (softplus(&d1.neg()?)? - softplus(&d0.neg()?)?)?;
    let mut b = (softplus(&d1)? - softplus(&d0)?)?;
    if iterations > 1 {
        let hi = (a.relu()? + b.relu()?)?;
        let lo = (a.neg()?.relu()? + b.neg()?.relu()?)?.neg()?;
        let range = (&hi - &lo)?;
        let ln2 = std::f64::consts::LN_2;
        let mut power = (softplus(&range.neg()?)?.neg()? + ln2)?;
        let mut sum: Option<Tensor> = None;
        let mut n = iterations - 1;
        while n != 0 {
            if n & 1 == 1 {
                sum = Some(match &sum {
                    Some(sum) => {
                        ((sum + softplus(&(&power - sum)?)?)?
                            - softplus(&(((sum + &power)?) - &range)?)?)?
                    }
                    None => power.clone(),
                });
            }
            if n > 1 {
                power = ((&power - softplus(&(((&power * 2.0)?) - &range)?)?)? + ln2)?;
            }
            n >>= 1;
        }
        let sum = sum.expect("at least one iteration");
        let shift = (softplus(&(&sum - &hi)?)? - softplus(&(&sum + &lo)?)?)?;
        a = (a + &shift)?;
        b = (b + &shift)?;
    }
    let sigmoid = |t: &Tensor| candle_nn::ops::sigmoid(t);
    Ok(Tensor::cat(
        &[
            sigmoid(&a)?,
            sigmoid(&b)?,
            sigmoid(&a.neg()?)?,
            sigmoid(&b.neg()?)?,
        ],
        1,
    )?)
}

/// The mixer in front of the head of `maxwell-moe` (`output_hc_*`): it weighs the
/// streams by a sigmoid of a projection of their RMS norm and adds them up.
#[derive(Clone)]
pub(crate) struct HyperHead {
    /// `(streams, streams * hidden)`.
    fn_: Linear,
    /// `(streams,)`.
    base: Tensor,
    scale: f32,
    streams: usize,
    eps: f64,
}

impl HyperHead {
    pub(crate) fn load(source: &mut dyn TensorSource, cfg: &ModelConfig) -> Result<Self> {
        let dims = cfg
            .hyper
            .ok_or_else(|| anyhow::anyhow!("the model has no hyper-connections"))?;
        let (_, eps) = dims
            .sinkhorn()
            .ok_or_else(|| anyhow::anyhow!("the model's hyper-connections are not Sinkhorn"))?;
        let weights = shaped_weights(
            source,
            "output_hc_fn.weight",
            [dims.streams, cfg.residual_width()],
        )?;
        let scale =
            dequantized_shaped(source, "output_hc_scale.weight", &[1])?.to_vec1::<f32>()?[0];
        Ok(Self {
            fn_: Linear::new(weights)?,
            base: dequantized_shaped(source, "output_hc_base.weight", &[dims.streams])?,
            scale,
            streams: dims.streams,
            eps,
        })
    }

    /// `streams` (1, n, streams * hidden) → (1, n, hidden).
    pub(crate) fn collapse(&self, streams: &Tensor) -> Result<Tensor> {
        let (b, n, width) = streams.dims3()?;
        ensure!(b == 1, "hyper-connections run one conversation at a time");
        let count = self.streams;
        let hidden = hidden_of(width, count)?;
        let flat = streams.reshape((n, width))?;
        // As the port's `build_hc_head`: `ggml_rms_norm` with the hyper-connection
        // epsilon, i.e. `sqrt(mean + eps)`, unlike the blocks' `sqrt(mean) + eps`.
        let rms = (flat.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?;
        let mixes = self
            .fn_
            .forward(&flat.broadcast_div(&rms)?.unsqueeze(0)?)?
            .squeeze(0)?;
        let weights =
            (candle_nn::ops::sigmoid(&(mixes * self.scale as f64)?.broadcast_add(&self.base)?)?
                + self.eps)?;
        Ok(flat
            .reshape((n, count, hidden))?
            .broadcast_mul(&weights.unsqueeze(2)?)?
            .sum(1)?
            .unsqueeze(0)?)
    }
}

/// The weight `name`, checked to be of shape `want`.
fn shaped_weights(source: &mut dyn TensorSource, name: &str, want: [usize; 2]) -> Result<QTensor> {
    let weights = source.tensor(name)?;
    ensure!(
        weights.shape().dims() == want,
        "{name} is {:?}, expected {want:?}",
        weights.shape().dims()
    );
    Ok(weights)
}

/// The values of one stream when `count` of them make up `width`.
fn hidden_of(width: usize, count: usize) -> Result<usize> {
    ensure!(
        count > 0 && width.is_multiple_of(count),
        "{count} streams do not make up {width} values"
    );
    Ok(width / count)
}

/// The mean of the streams: (1, n, count * hidden) → (1, n, hidden).
pub(crate) fn mean_of_streams(streams: &Tensor, count: usize) -> Result<Tensor> {
    let hidden = hidden_of(streams.dim(D::Minus1)?, count)?;
    let mut sum = streams.narrow(D::Minus1, 0, hidden)?;
    for s in 1..count {
        sum = (sum + streams.narrow(D::Minus1, s * hidden, hidden)?)?;
    }
    Ok((sum * (1.0 / count as f64))?)
}

/// Raon's mixing matrix from its Helmert coordinates `z` (n, m, m): `H[dst][src]` as
/// the reference defines it, stored as `(n, src, dst)` for `merge`.
fn helmert_comb(
    z: &Tensor,
    basis: &Tensor,
    chart: &Tensor,
    eye: &Tensor,
    gamma: f64,
) -> Result<Tensor> {
    let n = z.dim(0)?;
    let e = basis.broadcast_matmul(z)?.broadcast_matmul(&basis.t()?)?;
    // How far the chart's cell is overshot: the most negative `E / B` entry, if any.
    let rho = e
        .broadcast_div(chart)?
        .neg()?
        .flatten_from(1)?
        .max(1)?
        .relu()?
        .reshape((n, 1, 1))?;
    let phi = chart.broadcast_add(&e.broadcast_div(&(rho + 1.0)?)?)?;
    let h = eye.broadcast_add(&(phi.broadcast_sub(eye)? * gamma)?)?;
    Ok(h.transpose(1, 2)?.contiguous()?)
}

/// `comb` (n, src, dst), raw → doubly normalized: a softmax over `dst`, then
/// alternately the columns (sums over `src`) and the rows (sums over `dst`)
/// divided out, `eps` keeping every divisor off zero.
fn sinkhorn(comb: &Tensor, iterations: usize, eps: f64) -> Result<Tensor> {
    let over_src =
        |t: &Tensor| -> Result<Tensor> { Ok(t.broadcast_div(&(t.sum_keepdim(1)? + eps)?)?) };
    let over_dst =
        |t: &Tensor| -> Result<Tensor> { Ok(t.broadcast_div(&(t.sum_keepdim(2)? + eps)?)?) };
    let mut comb = (candle_nn::ops::softmax_last_dim(comb)? + eps)?;
    comb = over_src(&comb)?;
    for _ in 1..iterations {
        comb = over_src(&over_dst(&comb)?)?;
    }
    Ok(comb)
}

#[cfg(test)]
// The tests check matrices by row and column; indexing reads closer to the maths.
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use candle_core::Device;

    use crate::testing::{TINY_GLM5_HIDDEN, bits, open_tiny_glm5_next, rows, values};

    const H: usize = TINY_GLM5_HIDDEN;

    fn tiny(kind: &str) -> HyperConnection {
        let (_file, mut source, cfg) = open_tiny_glm5_next("hyper");
        HyperConnection::load(&mut source, &cfg, 0, kind).unwrap()
    }

    fn matrix(t: &Tensor) -> Vec<Vec<f32>> {
        t.to_vec2().unwrap()
    }

    /// The doubly normalized `comb` of one position, in plain loops: a softmax over
    /// `dst` of each `src` row, then `iterations` rounds of Sinkhorn.
    fn sinkhorn_by_hand(raw: &[Vec<f32>], iterations: usize, eps: f32) -> Vec<Vec<f32>> {
        let n = raw.len();
        let mut c: Vec<Vec<f32>> = raw
            .iter()
            .map(|row| {
                let max = row.iter().cloned().fold(f32::MIN, f32::max);
                let sum: f32 = row.iter().map(|v| (v - max).exp()).sum();
                row.iter().map(|v| (v - max).exp() / sum + eps).collect()
            })
            .collect();
        let columns = |c: &mut Vec<Vec<f32>>| {
            for dst in 0..n {
                let sum: f32 = (0..n).map(|src| c[src][dst]).sum::<f32>() + eps;
                (0..n).for_each(|src| c[src][dst] /= sum);
            }
        };
        let rows = |c: &mut Vec<Vec<f32>>| {
            for row in c.iter_mut() {
                let sum: f32 = row.iter().sum::<f32>() + eps;
                row.iter_mut().for_each(|v| *v /= sum);
            }
        };
        columns(&mut c);
        for _ in 1..iterations {
            rows(&mut c);
            columns(&mut c);
        }
        c
    }

    #[test]
    fn sinkhorn_rows_and_columns_sum_to_one() {
        let raw = values(&[3, 4, 4], 11, 2.0);
        let comb = sinkhorn(&raw, 20, 1e-6).unwrap();
        for position in comb.to_vec3::<f32>().unwrap() {
            for src in 0..4 {
                let row: f32 = position[src].iter().sum();
                let column: f32 = (0..4).map(|s| position[s][src]).sum();
                assert!((row - 1.0).abs() < 1e-4, "row {src} sums to {row}");
                assert!((column - 1.0).abs() < 1e-4, "column {src} sums to {column}");
            }
        }
    }

    #[test]
    fn one_sinkhorn_iteration_is_a_softmax_and_a_column_normalization() {
        let raw = values(&[1, 4, 4], 5, 1.5);
        let got = sinkhorn(&raw, 1, 1e-6).unwrap().squeeze(0).unwrap();
        let want = sinkhorn_by_hand(&matrix(&raw.squeeze(0).unwrap()), 1, 1e-6);
        for (got, want) in matrix(&got).iter().flatten().zip(want.iter().flatten()) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    #[test]
    fn a_hyper_connection_matches_a_hand_computed_step() {
        let connection = tiny("attn");
        let n = 3;
        let streams = values(&[1, n, 4 * H], 7, 1.0);
        let (input, mix) = connection.mix(&streams).unwrap();
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());

        let x = matrix(&streams.squeeze(0).unwrap());
        let base: Vec<f32> = connection.base.to_vec1().unwrap();
        let hand = connection.scale;
        let h = values(&[1, n, H], 8, 1.0);
        let merged = connection.merge(&h, &streams, &mix).unwrap();
        let (h, merged) = (
            matrix(&h.squeeze(0).unwrap()),
            matrix(&merged.squeeze(0).unwrap()),
        );
        let input = matrix(&input.squeeze(0).unwrap());

        // The matrix product is not redone by hand: its weights are quantized and so are
        // the activations it reads. The normalization in front of it is.
        let normalized: Vec<Vec<f32>> = x
            .iter()
            .map(|row| {
                let rms = (row.iter().map(|v| v * v).sum::<f32>() / (4 * H) as f32 + 1e-5).sqrt();
                row.iter().map(|v| v / rms).collect()
            })
            .collect();
        let normalized = Tensor::new(normalized.concat(), &Device::Cpu)
            .unwrap()
            .reshape((1, n, 4 * H))
            .unwrap();
        let all_mixes = matrix(
            &connection
                .fn_
                .forward(&normalized)
                .unwrap()
                .squeeze(0)
                .unwrap(),
        );
        for t in 0..n {
            let mixes = &all_mixes[t];
            let pre: Vec<f32> = (0..4)
                .map(|s| sigmoid(mixes[s] * hand[0] + base[s]) + 1e-6)
                .collect();
            let post: Vec<f32> = (0..4)
                .map(|s| 2.0 * sigmoid(mixes[4 + s] * hand[1] + base[4 + s]))
                .collect();
            let raw: Vec<Vec<f32>> = (0..4)
                .map(|src| {
                    (0..4)
                        .map(|dst| mixes[8 + dst + 4 * src] * hand[2] + base[8 + dst + 4 * src])
                        .collect()
                })
                .collect();
            let comb = sinkhorn_by_hand(&raw, 20, 1e-6);
            for i in 0..H {
                let want: f32 = (0..4).map(|s| pre[s] * x[t][s * H + i]).sum();
                assert!((input[t][i] - want).abs() < 1e-5, "input {t},{i}");
                for dst in 0..4 {
                    let want = post[dst] * h[t][i]
                        + (0..4)
                            .map(|src| comb[src][dst] * x[t][src * H + i])
                            .sum::<f32>();
                    let got = merged[t][dst * H + i];
                    assert!(
                        (got - want).abs() < 1e-4,
                        "merge {t},{dst},{i}: {got} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn identical_streams_average_to_themselves() {
        let x = rows(3, H, 4);
        let streams = Tensor::cat(&[&x, &x, &x, &x], 1)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let mean = mean_of_streams(&streams, 4).unwrap().squeeze(0).unwrap();
        assert_eq!(bits(&mean), bits(&x));
    }

    fn tiny_raon(kind: &str) -> HyperConnection {
        let (_file, mut source, cfg) = crate::testing::open_tiny_raon1("hyper-raon");
        HyperConnection::load(&mut source, &cfg, 0, kind).unwrap()
    }

    #[test]
    fn the_helmert_basis_is_orthonormal_and_sums_to_zero() {
        let q = matrix(&helmert_basis(4, &Device::Cpu).unwrap());
        assert_eq!((q.len(), q[0].len()), (4, 3));
        for a in 0..3 {
            let column_sum: f32 = (0..4).map(|r| q[r][a]).sum();
            assert!(column_sum.abs() < 1e-6, "column {a} sums to {column_sum}");
            for b in 0..3 {
                let dot: f32 = (0..4).map(|r| q[r][a] * q[r][b]).sum();
                let want = if a == b { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < 1e-6, "q{a}.q{b} = {dot}");
            }
        }
    }

    /// Raon's `H[dst][src]` of one position, in plain loops from the definition:
    /// `E = Q Z Qᵀ`, `rho = max(0, max(-E / B))`, `Phi = B + E / (1 + rho)`,
    /// `H = I + gamma (Phi - I)`.
    fn helmert_by_hand(z: &[Vec<f32>], q: &[Vec<f32>], gamma: f32) -> Vec<Vec<f32>> {
        let (n, m) = (4, 3);
        let chart = |i: usize, j: usize| 0.5 * (if i == j { 1.0 } else { 0.0 } + 1.0 / n as f32);
        let e: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        (0..m)
                            .map(|a| (0..m).map(|b| q[i][a] * z[a][b] * q[j][b]).sum::<f32>())
                            .sum()
                    })
                    .collect()
            })
            .collect();
        let rho = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| -e[i][j] / chart(i, j))
            .fold(0.0f32, f32::max);
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let eye = if i == j { 1.0 } else { 0.0 };
                        let phi = chart(i, j) + e[i][j] / (1.0 + rho);
                        eye + gamma * (phi - eye)
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn a_raon1_connection_matches_hand_computed_loops() {
        let connection = tiny_raon("attn");
        let n = 3;
        let streams = values(&[1, n, 4 * H], 7, 1.0);
        let (input, mix) = connection.mix(&streams).unwrap();
        let h = values(&[1, n, H], 8, 1.0);
        let merged = connection.merge(&h, &streams, &mix).unwrap();
        let x = matrix(&streams.squeeze(0).unwrap());
        let (h, merged, input) = (
            matrix(&h.squeeze(0).unwrap()),
            matrix(&merged.squeeze(0).unwrap()),
            matrix(&input.squeeze(0).unwrap()),
        );
        let base: Vec<f32> = connection.base.to_vec1().unwrap();
        let scale = connection.scale;
        let Comb::Helmert { gamma, .. } = connection.comb else {
            panic!("not a Helmert connection")
        };
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        // The matrix product is not redone by hand (quantized weights); the norm before it is.
        let normalized: Vec<Vec<f32>> = x
            .iter()
            .map(|row| {
                let rms = (row.iter().map(|v| v * v).sum::<f32>() / (4 * H) as f32 + 1e-5).sqrt();
                row.iter().map(|v| v / rms).collect()
            })
            .collect();
        let normalized = Tensor::new(normalized.concat(), &Device::Cpu)
            .unwrap()
            .reshape((1, n, 4 * H))
            .unwrap();
        let all = matrix(
            &connection
                .fn_
                .forward(&normalized)
                .unwrap()
                .squeeze(0)
                .unwrap(),
        );
        let q = matrix(&helmert_basis(4, &Device::Cpu).unwrap());
        for t in 0..n {
            let mixes = &all[t];
            let pre: Vec<f32> = (0..4)
                .map(|s| sigmoid(mixes[s] * scale[0] + base[s]))
                .collect();
            let post: Vec<f32> = (0..4)
                .map(|s| 2.0 * sigmoid(mixes[4 + s] * scale[1] + base[4 + s]))
                .collect();
            let z: Vec<Vec<f32>> = (0..3)
                .map(|a| {
                    (0..3)
                        .map(|b| mixes[8 + 3 * a + b] * scale[2] + base[8 + 3 * a + b])
                        .collect()
                })
                .collect();
            let hm = helmert_by_hand(&z, &q, gamma as f32);
            for i in 0..H {
                let want: f32 = (0..4).map(|s| pre[s] * x[t][s * H + i]).sum();
                assert!((input[t][i] - want).abs() < 1e-5, "input {t},{i}");
                for dst in 0..4 {
                    let want = post[dst] * h[t][i]
                        + (0..4)
                            .map(|src| hm[dst][src] * x[t][src * H + i])
                            .sum::<f32>();
                    let got = merged[t][dst * H + i];
                    assert!(
                        (got - want).abs() < 1e-4,
                        "merge {t},{dst},{i}: {got} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_raon1_mix_is_doubly_stochastic_and_not_symmetric() {
        let connection = tiny_raon("ffn");
        let streams = values(&[1, 4, 4 * H], 9, 2.0);
        let (_, mix) = connection.mix(&streams).unwrap();
        let mut asymmetric = false;
        for position in mix.comb.to_vec3::<f32>().unwrap() {
            for a in 0..4 {
                let row: f32 = position[a].iter().sum();
                let column: f32 = (0..4).map(|s| position[s][a]).sum();
                assert!((row - 1.0).abs() < 1e-5, "row {a} sums to {row}");
                assert!((column - 1.0).abs() < 1e-5, "column {a} sums to {column}");
                asymmetric |= (0..4).any(|b| (position[a][b] - position[b][a]).abs() > 1e-6);
            }
        }
        assert!(asymmetric, "the mixing matrix came out symmetric");
    }

    #[test]
    fn a_raon1_merge_with_a_zero_eta_gate_keeps_the_streams() {
        let mut connection = tiny_raon("attn");
        let Comb::Helmert { gamma, .. } = &mut connection.comb else {
            panic!("not a Helmert connection")
        };
        *gamma = 0.0;
        let streams = values(&[1, 3, 4 * H], 5, 1.0);
        let (_, mix) = connection.mix(&streams).unwrap();
        let zero = Tensor::zeros((1, 3, H), DType::F32, &Device::Cpu).unwrap();
        let merged = connection.merge(&zero, &streams, &mix).unwrap();
        let diff = (&merged - &streams)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-6, "{diff}");
    }

    #[test]
    fn a_hyper_connection_row_is_the_same_alone_or_in_a_chunk() {
        let connection = tiny("ffn");
        let n = 5;
        let streams = values(&[1, n, 4 * H], 21, 1.0);
        let h = values(&[1, n, H], 22, 1.0);
        let run = |streams: &Tensor, h: &Tensor| {
            let (input, mix) = connection.mix(streams).unwrap();
            (input, connection.merge(h, streams, &mix).unwrap())
        };
        let (input, merged) = run(&streams, &h);
        for t in 0..n {
            let (alone_in, alone) = run(
                &streams.narrow(1, t, 1).unwrap(),
                &h.narrow(1, t, 1).unwrap(),
            );
            assert_eq!(
                bits(&alone_in),
                bits(&input.narrow(1, t, 1).unwrap()),
                "input {t}"
            );
            assert_eq!(
                bits(&alone),
                bits(&merged.narrow(1, t, 1).unwrap()),
                "merge {t}"
            );
        }
    }

    #[test]
    fn the_maxwell_head_weighs_the_streams_by_a_sigmoid_of_their_projection() {
        use crate::source::{GgufFile, TensorSource};
        use crate::testing::{TempFile, tiny_maxwell_moe_gguf};
        let file = TempFile::new("maxwell-head", &tiny_maxwell_moe_gguf());
        let mut source = GgufFile::open(&file.0).unwrap();
        let cfg = ModelConfig::from_metadata(source.metadata()).unwrap();
        let head = HyperHead::load(&mut source, &cfg).unwrap();
        let h = cfg.hidden_size;
        let streams = values(&[1, 2, 4 * h], 3, 1.0);
        let got = head.collapse(&streams).unwrap();
        assert_eq!(got.dims(), [1, 2, h]);

        let fn_: Vec<Vec<f32>> = source
            .tensor("output_hc_fn.weight")
            .unwrap()
            .dequantize(&candle_core::Device::Cpu)
            .unwrap()
            .to_vec2()
            .unwrap();
        let mut vector = |name: &str| -> Vec<f32> {
            source
                .tensor(name)
                .unwrap()
                .dequantize(&candle_core::Device::Cpu)
                .unwrap()
                .to_vec1()
                .unwrap()
        };
        let (base, scale) = (
            vector("output_hc_base.weight"),
            vector("output_hc_scale.weight")[0],
        );
        let eps = cfg.hyper.unwrap().sinkhorn().unwrap().1 as f32;
        let got = got.squeeze(0).unwrap().to_vec2::<f32>().unwrap();
        for (pos, row) in streams
            .squeeze(0)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap()
            .iter()
            .enumerate()
        {
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32 + eps).sqrt();
            let mut want = vec![0f32; h];
            for s in 0..4 {
                let mix: f32 = fn_[s].iter().zip(row).map(|(w, v)| w * v / rms).sum();
                let weight = 1.0 / (1.0 + (-(mix * scale + base[s])).exp()) + eps;
                for k in 0..h {
                    want[k] += weight * row[s * h + k];
                }
            }
            for (g, w) in got[pos].iter().zip(&want) {
                assert!((g - w).abs() < 1e-4 * (1.0 + w.abs()), "{g} vs {w}");
            }
        }
    }

    fn router(weight: Vec<f32>, bias: Vec<f32>, iterations: usize) -> TwoStreamRouter {
        let hidden = weight.len() / ROUTES / 2;
        let weight = Tensor::from_vec(weight, (ROUTES, 2 * hidden), &Device::Cpu).unwrap();
        let bias = Tensor::from_vec(bias, ROUTES, &Device::Cpu).unwrap();
        TwoStreamRouter::new(weight, bias, iterations, 1.0).unwrap()
    }

    /// A router of hidden size 6 with arbitrary weights.
    fn random_router(iterations: usize) -> TwoStreamRouter {
        let weight = values(&[ROUTES, 12], 5, 0.6).flatten_all().unwrap();
        let bias = values(&[ROUTES], 6, 1.5);
        router(
            weight.to_vec1().unwrap(),
            bias.to_vec1().unwrap(),
            iterations,
        )
    }

    #[test]
    fn a_two_stream_route_is_doubly_stochastic() {
        let streams = values(&[1, 5, 12], 9, 1.0);
        let (_, route) = random_router(20).route(&streams).unwrap();
        for mix in matrix(&route.mix) {
            assert!((mix[0] + mix[1] - 1.0).abs() < 1e-5, "row 0 of {mix:?}");
            assert!((mix[2] + mix[3] - 1.0).abs() < 1e-5, "row 1 of {mix:?}");
            assert!((mix[0] + mix[2] - 1.0).abs() < 1e-5, "column 0 of {mix:?}");
            assert!((mix[1] + mix[3] - 1.0).abs() < 1e-5, "column 1 of {mix:?}");
        }
    }

    /// The 2x2 matrix of `logits` (row `dst`, column `src`) after a softmax over
    /// each row and `iterations` rounds of the columns divided out, then the
    /// rows and the columns again, in f64.
    fn plain_sinkhorn(logits: [f64; 4], iterations: usize) -> [f64; 4] {
        let mut p = [[0.0; 2]; 2];
        for dst in 0..2 {
            let row = [logits[2 * dst].exp(), logits[2 * dst + 1].exp()];
            let sum = row[0] + row[1];
            p[dst] = [row[0] / sum, row[1] / sum];
        }
        let columns = |p: &mut [[f64; 2]; 2]| {
            for src in 0..2 {
                let sum = p[0][src] + p[1][src];
                p[0][src] /= sum;
                p[1][src] /= sum;
            }
        };
        columns(&mut p);
        for _ in 1..iterations {
            for row in &mut p {
                let sum = row[0] + row[1];
                row[0] /= sum;
                row[1] /= sum;
            }
            columns(&mut p);
        }
        [p[0][0], p[0][1], p[1][0], p[1][1]]
    }

    #[test]
    fn two_stream_sinkhorn_matches_twenty_plain_iterations() {
        let logits = values(&[6, 4], 21, 2.5);
        for iterations in [1, 2, 3, 7, 20] {
            let mix = matrix(&pair_sinkhorn(&logits, iterations).unwrap());
            for (row, got) in matrix(&logits).iter().zip(&mix) {
                let want =
                    plain_sinkhorn([row[0], row[1], row[2], row[3]].map(f64::from), iterations);
                for (g, w) in got.iter().zip(want) {
                    assert!(
                        (f64::from(*g) - w).abs() < 1e-5,
                        "{iterations} iterations of {row:?}: {got:?} against {want:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn equal_streams_with_zero_router_stay_equal() {
        let router = router(vec![0.0; ROUTES * 12], vec![0.0; ROUTES], 20);
        let one = values(&[1, 3, 6], 3, 1.0);
        let streams = Tensor::cat(&[&one, &one], 2).unwrap();
        let (input, route) = router.route(&streams).unwrap();
        // Half of each stream, twice: the input is the stream itself.
        let diff = (input - &one).unwrap().abs().unwrap().max_all().unwrap();
        assert!(diff.to_scalar::<f32>().unwrap() < 1e-6);
        let branch = values(&[1, 3, 6], 4, 1.0);
        let merged = router.merge(&streams, &branch, &route).unwrap();
        let (a, b) = (
            merged.narrow(2, 0, 6).unwrap(),
            merged.narrow(2, 6, 6).unwrap(),
        );
        let diff = (&a - &b).unwrap().abs().unwrap().max_all().unwrap();
        assert!(diff.to_scalar::<f32>().unwrap() < 1e-6);
        // Each stream is itself plus the branch (the shares are 1, the mix 1/2).
        let want = (&one + &branch).unwrap();
        let diff = (a - want).unwrap().abs().unwrap().max_all().unwrap();
        assert!(diff.to_scalar::<f32>().unwrap() < 1e-5);
    }
}
