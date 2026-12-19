//! Attention of a decoding step straight from the f16 cache, on the CPU.
//!
//! Copying the whole cache to f32 for each call made a decoding step slower
//! the longer the conversation (a second per token at 4,000 positions in
//! Qwen3-4B). Here each key and value is read once per call, turned into f32
//! in a small buffer and used for every row and every head that shares it.
//! (Turning a whole chunk into f32 first, then going through it once per
//! query, measured 3× slower.)
//!
//! The keys go in chunks of [`KEY_CHUNK`], from key 0, spread over threads;
//! each chunk gives a partial softmax and the chunks are joined in their
//! order. So a row's bits depend only on its query and the keys it sees: not
//! on the other rows of the call, nor on the number of threads.
//!
//! The values may be narrower than the keys and read from their rows: in
//! latent attention a position keeps one row, whose start is also its value.

use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;

/// Keys per chunk: a unit of work for a thread.
const KEY_CHUNK: usize = 256;
/// Below this many positions the chunks are computed on the calling thread,
/// in the same order: with so few keys, handing work out to rayon costs more
/// than the work and collides with candle's own worker threads, which keep
/// spinning after each quantized matmul. The bits are the same either way.
const SERIAL_POSITIONS: usize = 512;
/// Chunks computed at once before being joined, so the partial results stay
/// small however long the conversation.
const CHUNKS_PER_ROUND: usize = 64;

/// Keys or values of one layer as `LayerKv` keeps them: position `j` of kv
/// head `h` starts at `data[h * head_stride + j * row_stride]`, and a call
/// reads the first `key_dim` or `value_dim` of it (latent attention's values
/// are the keys' data, read narrower). Positions past the call's are never
/// read.
#[derive(Clone, Copy)]
pub(crate) struct CachedHeads<'a> {
    pub data: &'a [f16],
    pub head_stride: usize,
    pub row_stride: usize,
}

impl CachedHeads<'_> {
    /// The first `out.len()` of position `j` of kv head `kv`, in f32.
    fn row_f32(&self, kv: usize, j: usize, out: &mut [f32]) {
        let row = &self.data[kv * self.head_stride + j * self.row_stride..][..out.len()];
        to_f32(row, out);
    }

    /// Positions `0..n` of `kv_heads` heads, `width` of each, are in `data`,
    /// the rows and the heads apart.
    fn assert_holds(&self, kv_heads: usize, n: usize, width: usize) {
        let head = (n - 1) * self.row_stride + width;
        assert!(self.row_stride >= width && self.head_stride >= head);
        assert!(self.data.len() >= (kv_heads - 1) * self.head_stride + head);
    }
}

/// `row` in f32, exactly (f16 → f32 loses nothing): eight at a time with the
/// CPU's own instruction when it has one, else by the `half` crate (which also
/// detects F16C, but calls the 8-wide conversion through a function pointer
/// with copies per chunk: that is why the local one is faster).
#[inline]
fn to_f32(row: &[f16], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") {
        // SAFETY: the CPU has F16C, just checked.
        return unsafe { to_f32_f16c(row, out) };
    }
    row.convert_to_f32_slice(out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn to_f32_f16c(row: &[f16], out: &mut [f32]) {
    use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm256_cvtph_ps, _mm256_storeu_ps};
    assert_eq!(row.len(), out.len());
    let eights = row.len() / 8 * 8;
    for i in (0..eights).step_by(8) {
        // SAFETY: `i + 8 <= len` for both slices, just asserted equal.
        unsafe {
            let h = _mm_loadu_si128(row.as_ptr().add(i).cast::<__m128i>());
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_cvtph_ps(h));
        }
    }
    for i in eights..row.len() {
        out[i] = row[i].to_f32();
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub heads: usize,
    pub kv_heads: usize,
    pub rows: usize,
    pub key_dim: usize,
    pub value_dim: usize,
}

impl Shape {
    /// Queries that read each kv head: every row of each head of its group.
    fn queries_per_kv(&self) -> usize {
        self.heads / self.kv_heads * self.rows
    }
}

/// `q` is (heads, rows, key_dim), row-major; row `i` is position `offset + i`
/// and sees keys `0..=offset + i`, so the cache holds `offset + rows`.
/// Head `h` reads kv head `h / (heads / kv_heads)`. Gives (heads, rows,
/// value_dim).
pub(crate) fn attend_cached(
    q: &[f32],
    k: CachedHeads,
    v: CachedHeads,
    shape: Shape,
    offset: usize,
    scale: f32,
) -> Vec<f32> {
    let Shape {
        heads,
        kv_heads,
        rows,
        key_dim,
        value_dim,
    } = shape;
    let n = offset + rows;
    assert!(rows > 0 && kv_heads > 0 && heads % kv_heads == 0);
    assert_eq!(q.len(), heads * rows * key_dim);
    k.assert_holds(kv_heads, n, key_dim);
    v.assert_holds(kv_heads, n, value_dim);
    let chunks = n.div_ceil(KEY_CHUNK);
    let task = Task {
        q,
        k,
        v,
        shape,
        offset,
        scale,
        #[cfg(target_arch = "x86_64")]
        avx2: std::arch::is_x86_feature_detected!("avx2"),
    };

    // Per kv head, one running state per query that reads it. The heads of a
    // group are consecutive, so the states are in the output's order.
    let mut states = vec![vec![None; shape.queries_per_kv()]; kv_heads];
    for round in (0..chunks).step_by(CHUNKS_PER_ROUND) {
        let in_round = CHUNKS_PER_ROUND.min(chunks - round);
        let each = |t: usize| task.chunk(t / in_round, round + t % in_round);
        let partials: Vec<Vec<Option<Partial>>> = if n < SERIAL_POSITIONS {
            (0..kv_heads * in_round).map(each).collect()
        } else {
            (0..kv_heads * in_round).into_par_iter().map(each).collect()
        };
        for (t, partial) in partials.into_iter().enumerate() {
            for (state, p) in states[t / in_round].iter_mut().zip(partial) {
                if let Some(p) = p {
                    join(state, p);
                }
            }
        }
    }

    // Every row sees key 0, in the first chunk.
    let mut out = Vec::with_capacity(heads * rows * value_dim);
    for state in states.into_iter().flatten() {
        let Partial { sum, acc, .. } = state.expect("every row sees key 0");
        out.extend(acc.into_iter().map(|a| a / sum));
    }
    out
}

/// The softmax of one query over some keys, not yet divided: the largest
/// score, the sum of the exponentials and the sum of the values they weigh.
#[derive(Clone)]
struct Partial {
    max: f32,
    sum: f32,
    acc: Vec<f32>,
}

/// Adds `p` (keys after those in `state`) to `state`.
fn join(state: &mut Option<Partial>, p: Partial) {
    let Some(s) = state else {
        *state = Some(p);
        return;
    };
    let max = s.max.max(p.max);
    let (a, b) = ((s.max - max).exp(), (p.max - max).exp());
    s.sum = s.sum * a + p.sum * b;
    for (x, y) in s.acc.iter_mut().zip(&p.acc) {
        *x = *x * a + y * b;
    }
    s.max = max;
}

struct Task<'a> {
    q: &'a [f32],
    k: CachedHeads<'a>,
    v: CachedHeads<'a>,
    shape: Shape,
    offset: usize,
    scale: f32,
    /// Detected once per call, not per row or per chunk.
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}

impl Task<'_> {
    /// Kv head `kv` over chunk `c`: one partial per query that reads it, in
    /// (head, row) order; `None` for a row that sees none of the chunk's keys.
    /// Compiled for AVX2 when the CPU has it: wider vectors, the same order
    /// of operations.
    fn chunk(&self, kv: usize, c: usize) -> Vec<Option<Partial>> {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: `attend_cached` detected AVX2 before handing out the chunks.
            return unsafe { self.chunk_avx2(kv, c) };
        }
        self.chunk_portable(kv, c)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn chunk_avx2(&self, kv: usize, c: usize) -> Vec<Option<Partial>> {
        self.chunk_portable(kv, c)
    }

    #[inline(always)]
    fn chunk_portable(&self, kv: usize, c: usize) -> Vec<Option<Partial>> {
        let Shape {
            rows,
            key_dim,
            value_dim,
            ..
        } = self.shape;
        let queries = self.shape.queries_per_kv();
        let start = c * KEY_CHUNK;
        let end = (start + KEY_CHUNK).min(self.offset + rows);
        let len = end - start;
        // Query `qi` is row `qi % rows`, which sees this many of the chunk's keys.
        let seen = |qi: usize| (self.offset + qi % rows + 1).min(end).saturating_sub(start);
        let qs = &self.q[kv * queries * key_dim..][..queries * key_dim];

        // Key `j` of the chunk is seen by the rows from `first(j)` on.
        let first = |j: usize| (start + j).saturating_sub(self.offset);
        let mut key = vec![0f32; key_dim];
        let mut scores = vec![0f32; queries * len];
        for j in 0..len {
            self.k.row_f32(kv, start + j, &mut key);
            for (qi, q) in qs.chunks_exact(key_dim).enumerate() {
                if qi % rows >= first(j) {
                    scores[qi * len + j] = dot(q, &key) * self.scale;
                }
            }
        }

        // Scores → exponentials, in place; the maximum and sum of each query.
        let mut partials = vec![None; queries];
        for (qi, partial) in partials.iter_mut().enumerate() {
            let s = &mut scores[qi * len..][..seen(qi)];
            if s.is_empty() {
                continue;
            }
            let max = s
                .iter()
                .fold(f32::NEG_INFINITY, |m, &x| if x > m { x } else { m });
            let mut sum = 0.0;
            for x in s.iter_mut() {
                *x = (*x - max).exp();
                sum += *x;
            }
            *partial = Some(Partial {
                max,
                sum,
                acc: vec![0.0; value_dim],
            });
        }

        let mut value = vec![0f32; value_dim];
        for j in 0..len {
            self.v.row_f32(kv, start + j, &mut value);
            for (qi, partial) in partials.iter_mut().enumerate() {
                if qi % rows < first(j) {
                    continue;
                }
                let (p, partial) = (scores[qi * len + j], partial.as_mut().expect("seen"));
                for (a, v) in partial.acc.iter_mut().zip(&value) {
                    *a += p * v;
                }
            }
        }
        partials
    }
}

/// Dot product summed always in the same order: eight running sums, one per
/// lane, added up at the end.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let ((a8, a_tail), (b8, b_tail)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    for (x, y) in a8.iter().zip(b8) {
        for l in 0..8 {
            lanes[l] += x[l] * y[l];
        }
    }
    let [l0, l1, l2, l3, l4, l5, l6, l7] = lanes;
    ((l0 + l4) + (l1 + l5)) + ((l2 + l6) + (l3 + l7)) + tail
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::*;

    #[derive(Clone, Copy, Debug)]
    struct Case {
        heads: usize,
        kv_heads: usize,
        dim: usize,
        offset: usize,
        rows: usize,
        /// Inputs within `[-scale, scale]`.
        scale: f32,
        /// `Some(width)`: the values are the first `width` of each key row,
        /// read from the keys' cache, as in latent attention.
        prefix: Option<usize>,
    }

    impl Case {
        fn value_dim(&self) -> usize {
            self.prefix.unwrap_or(self.dim)
        }
    }

    const fn case(heads: usize, kv_heads: usize, dim: usize, offset: usize, rows: usize) -> Case {
        Case {
            heads,
            kv_heads,
            dim,
            offset,
            rows,
            scale: 1.0,
            prefix: None,
        }
    }

    fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        crate::testing::values(&[n], seed, scale).to_vec1().unwrap()
    }

    /// A call's inputs; the cache has room for 37 positions more than it
    /// holds, per head.
    struct Inputs {
        case: Case,
        q: Vec<f32>,
        k: Vec<f16>,
        v: Vec<f16>,
        head_stride: usize,
    }

    impl Inputs {
        fn new(case: Case) -> Self {
            let head_stride = (case.offset + case.rows + 37) * case.dim;
            let cache = |seed| -> Vec<f16> {
                values(case.kv_heads * head_stride, seed, case.scale)
                    .into_iter()
                    .map(f16::from_f32)
                    .collect()
            };
            Self {
                case,
                q: values(case.heads * case.rows * case.dim, 1, case.scale),
                k: cache(2),
                v: cache(3),
                head_stride,
            }
        }

        /// The values' cache: their own, or the keys' when they are a prefix.
        fn values(&self) -> &[f16] {
            if self.case.prefix.is_some() {
                &self.k
            } else {
                &self.v
            }
        }

        /// `q` (heads, rows, dim) at `offset`, against this cache.
        fn attend_with(&self, q: &[f32], rows: usize, offset: usize) -> Vec<f32> {
            let c = self.case;
            let heads = |data| CachedHeads {
                data,
                head_stride: self.head_stride,
                row_stride: c.dim,
            };
            attend_cached(
                q,
                heads(&self.k),
                heads(self.values()),
                Shape {
                    heads: c.heads,
                    kv_heads: c.kv_heads,
                    rows,
                    key_dim: c.dim,
                    value_dim: c.value_dim(),
                },
                offset,
                scale_of(c.dim),
            )
        }

        fn attend(&self) -> Vec<f32> {
            self.attend_with(&self.q, self.case.rows, self.case.offset)
        }

        /// Row `i` of each head of a query or output (heads, rows, width).
        fn row(&self, of: &[f32], rows: usize, i: usize) -> Vec<f32> {
            let dim = of.len() / (self.case.heads * rows);
            (0..self.case.heads)
                .flat_map(|h| of[(h * rows + i) * dim..][..dim].to_vec())
                .collect()
        }
    }

    fn scale_of(dim: usize) -> f32 {
        1.0 / (dim as f32).sqrt()
    }

    /// Every row against every key it sees, with a whole softmax, in f64.
    fn naive(x: &Inputs) -> Vec<f32> {
        let Case {
            heads,
            kv_heads,
            dim,
            offset,
            rows,
            ..
        } = x.case;
        let (groups, value_dim) = (heads / kv_heads, x.case.value_dim());
        let scale = scale_of(dim) as f64;
        let at = |data: &[f16], kv: usize, j: usize, d: usize| {
            data[kv * x.head_stride + j * dim + d].to_f64()
        };
        let mut out = vec![0f32; heads * rows * value_dim];
        for h in 0..heads {
            let kv = h / groups;
            for i in 0..rows {
                let q = &x.q[(h * rows + i) * dim..][..dim];
                let scores: Vec<f64> = (0..=offset + i)
                    .map(|j| {
                        (0..dim)
                            .map(|d| q[d] as f64 * at(&x.k, kv, j, d))
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f64 = p.iter().sum();
                for d in 0..value_dim {
                    let o: f64 = p
                        .iter()
                        .enumerate()
                        .map(|(j, p)| p * at(x.values(), kv, j, d))
                        .sum();
                    out[(h * rows + i) * value_dim + d] = (o / sum) as f32;
                }
            }
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn matches_naive_attention() {
        for case in [
            case(8, 2, 16, 0, 1),             // a single key
            case(8, 2, 16, 255, 1),           // exactly one chunk visible
            case(8, 2, 16, 253, 5),           // rows ending in different chunks (256)
            case(2, 1, 8, 64 * 256 + 300, 2), // more than one round of chunks
            case(4, 4, 12, 2000, 16),         // groups of one, dim not a multiple of 8
            case(32, 8, 128, 5000, 3),        // Qwen3-4B shapes
            Case {
                scale: 30.0, // large scores
                ..case(8, 2, 16, 700, 4)
            },
        ] {
            let x = Inputs::new(case);
            let got = x.attend();
            assert!(got.iter().all(|x| x.is_finite()), "{case:?}");
            // The outputs are as large as the values: the error, relative to them.
            let diff = max_abs_diff(&got, &naive(&x));
            assert!(diff < 1e-5 * case.scale, "{case:?}: {diff}");
        }
    }

    #[test]
    fn values_read_as_a_prefix_of_the_keys_match_naive_attention() {
        // Latent attention: one key head of 96, the values its first 64.
        for rows in 1..=3 {
            let case = Case {
                prefix: Some(64),
                ..case(4, 1, 96, 300, rows)
            };
            let x = Inputs::new(case);
            let got = x.attend();
            assert_eq!(got.len(), 4 * rows * 64, "{case:?}");
            let diff = max_abs_diff(&got, &naive(&x));
            assert!(diff < 1e-5, "{case:?}: {diff}");
            // A row gives the same bits alone.
            let last = rows - 1;
            let alone = x.attend_with(&x.row(&x.q, rows, last), 1, 300 + last);
            assert_eq!(bits(&alone), bits(&x.row(&got, rows, last)), "{case:?}");
        }
    }

    #[test]
    fn a_row_is_the_same_alone_or_with_others() {
        // Rows 0–3 end in the chunk before key 1024, rows 4–15 in the next.
        let x = Inputs::new(case(8, 2, 16, 1020, 16));
        let batch = x.attend();
        for i in [0, 3, 4, 15] {
            let alone = x.attend_with(&x.row(&x.q, 16, i), 1, 1020 + i);
            assert_eq!(bits(&alone), bits(&x.row(&batch, 16, i)), "row {i}");
        }
    }

    #[test]
    fn threads_do_not_change_the_bits() {
        let x = Inputs::new(case(32, 8, 128, 5000, 3));
        let with = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| bits(&x.attend()))
        };
        assert_eq!(with(1), with(8));
    }

    #[test]
    fn short_and_long_calls_give_the_same_bits_as_threaded() {
        // A call sees `offset + 1` positions: below SERIAL_POSITIONS it runs on
        // the calling thread whatever the pool, from there on it spreads over
        // rayon. So the serial case is checked against a pool of 8 (which it
        // ignores) and the parallel one against 1 and 8 threads.
        for offset in [
            SERIAL_POSITIONS - 2,
            SERIAL_POSITIONS - 1,
            SERIAL_POSITIONS + 88,
        ] {
            let x = Inputs::new(case(32, 8, 128, offset, 1));
            let with = |threads| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| bits(&x.attend()))
            };
            // 511 positions are serial; 512 and 601 are parallel.
            assert_eq!(with(1), with(8), "offset {offset}");
            assert_eq!(bits(&x.attend()), with(8), "offset {offset}");
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn f16c_conversion_gives_the_bits_of_half_for_every_pattern() {
        if !std::arch::is_x86_feature_detected!("f16c") {
            return;
        }
        let all: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
        let mut got = vec![0f32; all.len()];
        // SAFETY: F16C was just detected.
        unsafe { to_f32_f16c(&all, &mut got) };
        for (h, g) in all.iter().zip(&got) {
            assert_eq!(
                g.to_bits(),
                h.to_f32().to_bits(),
                "pattern {:#06x}",
                h.to_bits()
            );
        }
    }

    #[test]
    fn stale_positions_past_the_cache_are_never_read() {
        let case = case(8, 2, 16, 600, 4);
        let held = (case.offset + case.rows) * case.dim;
        let fill = |value: f32| {
            let mut x = Inputs::new(case);
            let stride = x.head_stride;
            for data in [&mut x.k, &mut x.v] {
                for kv in 0..case.kv_heads {
                    data[kv * stride + held..(kv + 1) * stride].fill(f16::from_f32(value));
                }
            }
            bits(&x.attend())
        };
        assert_eq!(fill(f32::NAN), fill(0.0));
    }

    /// Only measures times: Qwen3-4B's attention with one token on this CPU.
    /// Run with `-- --ignored --nocapture --test-threads=1`.
    #[test]
    #[ignore]
    fn time_attend_decode() {
        use std::time::{Duration, Instant};

        let median = |times: &mut Vec<Duration>| -> f64 {
            times.sort_unstable();
            times[times.len() / 2].as_secs_f64() * 1e6
        };
        println!("\n| Positions | µs per layer (median) | ms/token (×36 layers) |");
        println!("|---:|---:|---:|");
        for positions in [30, 300, 1000, 4000] {
            let x = Inputs::new(case(32, 8, 128, positions - 1, 1));
            for _ in 0..5 {
                std::hint::black_box(x.attend());
            }
            let mut times = Vec::with_capacity(200);
            for _ in 0..200 {
                let t0 = Instant::now();
                std::hint::black_box(x.attend());
                times.push(t0.elapsed());
            }
            let us = median(&mut times);
            println!("| {positions} | {us:.1} | {:.2} |", us * 36.0 / 1000.0);
        }
    }
}
