//! Per-layer token embeddings (PLE) of Qwen4 (`qwen4exp`). The tokens, hashed
//! in n-grams, pick rows of a table far too big for memory (160 M rows); one
//! block mixes them into the residual and adds a dilated causal convolution of
//! what it added. This is `build_inp_ple`, `build_ple` and the host-side hash
//! of `llama.cpp`.

use std::ops::Range;
use std::sync::Arc;

use anyhow::{Result, ensure};
use candle_core::quantized::ggml_file::qtensor_from_ggml;
use candle_core::{D, DType, Device, Tensor};

use crate::hyper::{stream_norm, stream_weight};
use crate::kv::{ConvTail, Recurrent};
use crate::layout::PLE_TABLE;
use crate::source::{RowTable, TensorSource};
use crate::stage::{Linear, ModelConfig, PleDims, dequantized};

/// Rows of the table for `context[range]`: `dims.heads()` per token, token by
/// token. `context[..range.start]` are the tokens before, read for the n-grams.
///
/// The n-gram of a token holds the token and the ones before it, up to `ngram`.
/// A missing predecessor, and everything before a predecessor that is the end
/// token, reads as the end token: the hash does not look across it. The
/// token's own end token does not cut its context.
pub(crate) fn rows(dims: &PleDims, context: &[u32], range: Range<usize>) -> Vec<u32> {
    let (groups, mut out) = (
        dims.heads_per_ngram,
        Vec::with_capacity(range.len() * dims.heads()),
    );
    let mut ctx = vec![0u32; dims.ngram];
    for p in range {
        ctx[0] = context[p];
        let mut cut = false;
        for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
            *slot = if cut || p < s {
                cut = true;
                dims.eos
            } else {
                let token = context[p - s];
                cut = token == dims.eos;
                token
            };
        }
        let mut mixed = 0u64;
        for (n, (&token, &m)) in ctx.iter().zip(&dims.multipliers).enumerate() {
            mixed ^= (token as u64).wrapping_mul(m);
            if n >= 1 {
                for g in 0..groups {
                    let h = (n - 1) * groups + g;
                    out.push((mixed % dims.head_vocab_sizes[h] + dims.head_offsets[h]) as u32);
                }
            }
        }
    }
    out
}

/// The table on disk and its hash: token ids → (1, tokens, `dims.width()`) f32.
#[derive(Clone)]
pub(crate) struct PleTable {
    dims: PleDims,
    table: Arc<dyn RowTable>,
}

impl PleTable {
    pub(crate) fn load(source: &mut dyn TensorSource, dims: &PleDims) -> Result<Self> {
        let table = source.row_table(PLE_TABLE)?;
        let (rows, width) = table.shape();
        ensure!(
            width == dims.head_width,
            "{PLE_TABLE} is {width} wide, the model's PLE rows {}",
            dims.head_width
        );
        let needed = dims
            .head_offsets
            .iter()
            .zip(&dims.head_vocab_sizes)
            .map(|(o, v)| o + v)
            .max()
            .unwrap_or(0);
        ensure!(
            rows as u64 >= needed,
            "{PLE_TABLE} has {rows} rows, its heads reach row {needed}"
        );
        Ok(Self {
            dims: dims.clone(),
            table,
        })
    }

    /// The rows of `context[range]`, side by side per token: (1, tokens, width).
    pub(crate) fn embed(
        &self,
        context: &[u32],
        range: Range<usize>,
        device: &Device,
    ) -> Result<Tensor> {
        let tokens = range.len();
        let wanted = rows(&self.dims, context, range);
        let raw = self.table.read(&wanted)?;
        let rows = qtensor_from_ggml(
            self.table.dtype(),
            &raw,
            vec![wanted.len(), self.dims.head_width],
            &Device::Cpu,
        )?
        .dequantize(device)?;
        Ok(rows.reshape((1, tokens, self.dims.width()))?)
    }
}

/// The PLE block: gates the table rows by the residual and adds them, plus a
/// dilated causal convolution of what it added.
#[derive(Clone)]
pub(crate) struct PleLayer {
    key: Linear,
    value: Linear,
    /// (streams, hidden): the weight of each stream's norm.
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    /// (streams * hidden, kernel): one filter per channel.
    conv: Tensor,
    dims: PleDims,
    streams: usize,
    hidden: usize,
    eps: f64,
}

impl PleLayer {
    pub(crate) fn load(
        source: &mut dyn TensorSource,
        cfg: &ModelConfig,
        layer: usize,
    ) -> Result<Self> {
        let (Some(dims), Some(hyper)) = (cfg.ple.clone(), cfg.hyper) else {
            anyhow::bail!("the model has no PLE");
        };
        let (streams, hidden) = (hyper.streams, cfg.hidden_size);
        let p = format!("blk.{layer}");
        let norm = |source: &mut dyn TensorSource, name: &str| -> Result<Tensor> {
            stream_weight(source, &format!("{p}.{name}.weight"), streams, hidden)
        };
        let conv = dequantized(source, &format!("{p}.ple_conv1d.weight"))?;
        ensure!(
            conv.dims() == [streams * hidden, dims.conv_kernel],
            "{p}.ple_conv1d.weight is {:?}, expected [{}, {}]",
            conv.dims(),
            streams * hidden,
            dims.conv_kernel
        );
        Ok(Self {
            key: Linear::load(source, &format!("{p}.ple_key.weight"))?,
            value: Linear::load(source, &format!("{p}.ple_value.weight"))?,
            norm_key: norm(source, "ple_norm_key")?,
            norm_query: norm(source, "ple_norm_query")?,
            norm_conv: norm(source, "ple_norm_conv")?,
            conv,
            dims,
            streams,
            hidden,
            eps: cfg.rms_norm_eps,
        })
    }

    /// The conversation's convolution tail in `state`, which has folded in
    /// `offset` positions: created with the state, and brought back to
    /// `offset` if a call that failed after it left it ahead.
    pub(crate) fn tail<'a>(
        &self,
        state: &'a mut Recurrent,
        offset: usize,
        device: &Device,
    ) -> Result<&'a mut ConvTail> {
        if state.ple.is_none() {
            ensure!(
                state.len == 0,
                "the PLE block has no convolution tail after {} positions",
                state.len
            );
            let channels = self.streams * self.hidden;
            state.ple = Some(ConvTail::new(self.dims.history(), channels, device)?);
        }
        let tail = state.ple.as_mut().expect("just created");
        if tail.len > offset {
            tail.drop_last(tail.len - offset)?;
        }
        ensure!(
            tail.len == offset,
            "the PLE convolution tail holds {} positions, the call starts at {offset}",
            tail.len
        );
        Ok(tail)
    }

    /// `wide` (1, l, streams * hidden), `rows` (1, l, `dims.width()`); `tail`
    /// holds the conversation's last convolution inputs. Returns the new
    /// residual, same shape as `wide`.
    pub(crate) fn forward(
        &self,
        wide: &Tensor,
        rows: &Tensor,
        tail: &mut ConvTail,
    ) -> Result<Tensor> {
        let (b, l, _) = wide.dims3()?;
        ensure!(b == 1, "the PLE runs one conversation at a time");
        let (s, h) = (self.streams, self.hidden);
        let wide = wide.to_dtype(DType::F32)?;
        let rows = rows.to_dtype(DType::F32)?;
        let key = self.key.forward(&rows)?.reshape((b, l, s, h))?;
        let value = self.value.forward(&rows)?;
        let key = stream_norm(&key, &self.norm_key, self.eps)?;
        let query = stream_norm(&wide.reshape((b, l, s, h))?, &self.norm_query, self.eps)?;

        // Per-stream dot product, then a signed square root before the sigmoid.
        let score = (key * query)?.sum(D::Minus1)?;
        let score = (score / (h as f64).sqrt())?;
        let magnitude = score.abs()?.clamp(1e-6, f64::INFINITY)?.sqrt()?;
        let gate = candle_nn::ops::sigmoid(&(score.sign()? * magnitude)?)?;
        let gated = value.unsqueeze(2)?.broadcast_mul(&gate.unsqueeze(3)?)?;

        let inputs = stream_norm(&gated, &self.norm_conv, self.eps)?.reshape((l, s * h))?;
        let conv = self.convolve(&inputs, tail)?;
        tail.push(&inputs)?;
        Ok(((wide + gated.reshape((b, l, s * h))?)? + conv.unsqueeze(0)?)?)
    }

    /// The depthwise causal convolution of `inputs` (l, channels), dilated by
    /// the n-gram size, then SiLU: tap `k` of position `t` reads the input
    /// `(kernel - 1 - k) * ngram` positions back, the first ones from the tail.
    fn convolve(&self, inputs: &Tensor, tail: &ConvTail) -> Result<Tensor> {
        let l = inputs.dim(0)?;
        let history = self.dims.history();
        let seq = Tensor::cat(&[&tail.last(history)?, inputs], 0)?;
        let mut sum: Option<Tensor> = None;
        for k in 0..self.dims.conv_kernel {
            let back = (self.dims.conv_kernel - 1 - k) * self.dims.ngram;
            let tap = seq
                .narrow(0, history - back, l)?
                .broadcast_mul(&self.conv.narrow(1, k, 1)?.t()?)?;
            sum = Some(match sum {
                Some(sum) => (sum + tap)?,
                None => tap,
            });
        }
        Ok(candle_nn::ops::silu(&sum.expect("a kernel has taps"))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{
        TINY_QWEN4_HIDDEN as H, TINY_QWEN4_STREAMS as S, TinyGguf, rows as random_rows,
        tiny_qwen4exp_ple_gguf,
    };

    /// The dimensions of the real Qwen4-35B-A3B GGUF.
    fn real_dims() -> PleDims {
        ModelConfig::from_metadata(&crate::testing::qwen4exp_metadata())
            .unwrap()
            .ple
            .unwrap()
    }

    #[test]
    fn the_ple_hash_matches_a_hand_computed_row() {
        // Real constants of the GGUF: tokens [.., 100, 200, 300], position of 300.
        let m: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
        let bi = (300u64.wrapping_mul(m[0])) ^ (200u64.wrapping_mul(m[1]));
        let tri = bi ^ 100u64.wrapping_mul(m[2]);
        let rows = rows(&real_dims(), &[100, 200, 300], 2..3);
        assert_eq!(rows.len(), 16);
        assert_eq!(rows[0] as u64, bi % 10_000_019);
        assert_eq!(rows[7] as u64, bi % 10_000_189 + 70_000_771);
        assert_eq!(rows[8] as u64, tri % 10_000_223 + 80_000_960);
        assert_eq!(rows[15] as u64, tri % 10_000_339 + 150_002_747);
    }

    #[test]
    fn the_ple_hash_resets_at_eos_and_at_the_start() {
        let d = real_dims(); // eos = 248044
        // First token: both predecessors read as EOS.
        assert_eq!(rows(&d, &[5], 0..1), rows(&d, &[248_044, 248_044, 5], 2..3));
        // An EOS one back hides what came before it.
        assert_eq!(
            rows(&d, &[9, 248_044, 5], 2..3),
            rows(&d, &[248_044, 248_044, 5], 2..3)
        );
        // The token's own EOS does not cut its context.
        assert_ne!(
            rows(&d, &[1, 2, 248_044], 2..3),
            rows(&d, &[248_044, 248_044, 248_044], 2..3)
        );
    }

    #[test]
    fn the_rows_of_a_chunk_do_not_depend_on_how_the_prompt_is_cut() {
        let d = real_dims();
        let ctx = [11, 22, 33, 44, 248_044, 66, 77, 88];
        let whole = rows(&d, &ctx, 0..8);
        let mut cut = rows(&d, &ctx, 0..2);
        cut.extend(rows(&d, &ctx, 2..8));
        assert_eq!(whole, cut);
        assert_eq!(whole.len(), 8 * 16);
    }

    fn tiny_ple(tag: &str) -> TinyGguf {
        TinyGguf::new(tag, &tiny_qwen4exp_ple_gguf())
    }

    fn flat(tiny: &TinyGguf, name: &str) -> Vec<f32> {
        dequantized(&mut tiny.source(), name)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    fn matrix(tiny: &TinyGguf, name: &str) -> Vec<Vec<f32>> {
        dequantized(&mut tiny.source(), name)
            .unwrap()
            .to_vec2()
            .unwrap()
    }

    #[test]
    fn the_table_gives_the_rows_the_hash_picks() {
        let tiny = tiny_ple("ple-table");
        let dims = tiny.cfg.ple.clone().unwrap();
        let table = PleTable::load(&mut tiny.source(), &dims).unwrap();
        let tokens = [3u32, 9, crate::testing::TINY_PLE_EOS, 1, 4];
        let got = table.embed(&tokens, 1..5, &Device::Cpu).unwrap();
        assert_eq!(got.dims(), [1, 4, dims.width()]);
        let whole = matrix(&tiny, PLE_TABLE);
        let picked = rows(&dims, &tokens, 1..5);
        let want: Vec<f32> = picked
            .iter()
            .flat_map(|&r| whole[r as usize].clone())
            .collect();
        assert_eq!(got.flatten_all().unwrap().to_vec1::<f32>().unwrap(), want);
    }

    #[test]
    fn a_table_too_short_for_its_heads_is_refused() {
        let tiny = tiny_ple("ple-short");
        let mut dims = tiny.cfg.ple.clone().unwrap();
        dims.head_vocab_sizes[3] += 1;
        let err = PleTable::load(&mut tiny.source(), &dims).err().unwrap();
        assert!(err.to_string().contains("rows"), "{err}");
    }

    #[test]
    fn a_ple_layer_matches_a_hand_computed_step() {
        let tiny = tiny_ple("ple-layer");
        let layer = PleLayer::load(&mut tiny.source(), &tiny.cfg, 1).unwrap();
        let dims = tiny.cfg.ple.clone().unwrap();
        let (kernel, dilation) = (dims.conv_kernel, dims.ngram);
        let l = 5;
        let wide = random_rows(l, S * H, 11).unsqueeze(0).unwrap();
        let table_rows = random_rows(l, dims.width(), 12).unsqueeze(0).unwrap();
        let mut tail = ConvTail::new(dims.history(), S * H, &Device::Cpu).unwrap();
        let got = layer.forward(&wide, &table_rows, &mut tail).unwrap();
        let got = got.squeeze(0).unwrap().to_vec2::<f32>().unwrap();

        let (gk, gq, gc) = (
            flat(&tiny, "blk.1.ple_norm_key.weight"),
            flat(&tiny, "blk.1.ple_norm_query.weight"),
            flat(&tiny, "blk.1.ple_norm_conv.weight"),
        );
        let filters = matrix(&tiny, "blk.1.ple_conv1d.weight");
        let x = wide.squeeze(0).unwrap().to_vec2::<f32>().unwrap();
        let e = table_rows.squeeze(0).unwrap().to_vec2::<f32>().unwrap();
        let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
        let norm = |v: &[f32], g: &[f32]| -> Vec<f32> {
            let rms = (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32 + 1e-6).sqrt();
            v.iter().zip(g).map(|(x, g)| x / rms * g).collect()
        };
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        let silu = |v: f32| v / (1.0 + (-v).exp());

        let (mut gated, mut inputs) = (vec![vec![0f32; S * H]; l], vec![vec![0f32; S * H]; l]);
        for t in 0..l {
            // The two projections are the layer's own (they quantize their input).
            let input = Tensor::new(&e[t][..], &Device::Cpu)
                .unwrap()
                .reshape((1, 1, dims.width()))
                .unwrap();
            let project = |lin: &Linear| -> Vec<f32> {
                lin.forward(&input)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1()
                    .unwrap()
            };
            let (key, value) = (project(&layer.key), project(&layer.value));
            for s in 0..S {
                let range = s * H..(s + 1) * H;
                let k = norm(&key[range.clone()], &gk[range.clone()]);
                let q = norm(&x[t][range.clone()], &gq[range.clone()]);
                let score = dot(&k, &q) / (H as f32).sqrt();
                let gate = sigmoid(score.signum() * score.abs().max(1e-6).sqrt());
                for i in 0..H {
                    gated[t][s * H + i] = value[i] * gate;
                }
                let n = norm(&gated[t][range.clone()], &gc[range.clone()]);
                inputs[t][range].copy_from_slice(&n);
            }
        }
        for t in 0..l {
            for c in 0..S * H {
                let conv: f32 = (0..kernel)
                    .map(|k| {
                        let back = ((kernel - 1 - k) * dilation) as isize;
                        let at = t as isize - back;
                        if at < 0 {
                            0.0
                        } else {
                            filters[c][k] * inputs[at as usize][c]
                        }
                    })
                    .sum();
                let want = x[t][c] + gated[t][c] + silu(conv);
                assert!(
                    (got[t][c] - want).abs() < 1e-4 * (1.0 + want.abs()),
                    "position {t}, column {c}: {} against {want}",
                    got[t][c]
                );
            }
        }
        assert_eq!(tail.len, l);
    }
}
