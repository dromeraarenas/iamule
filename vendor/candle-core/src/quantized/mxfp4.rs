//! MXFP4 weights (ggml type 39), CPU only: 32 values share one E8M0 exponent and
//! each is an E2M1 nibble.
//! <https://github.com/ggml-org/llama.cpp/blob/b12835/ggml/src/ggml-common.h>

use super::k_quants::{BlockQ8_0, GgmlType, QK8_0};
use super::GgmlDType;

pub const QK_MXFP4: usize = 32;

/// The E2M1 values, doubled so they are integers (ggml's `kvalues_mxfp4`).
const KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockMxfp4 {
    pub e: u8,
    pub qs: [u8; QK_MXFP4 / 2],
}
const _: () = assert!(std::mem::size_of::<BlockMxfp4>() == 17);
const _: () = assert!(std::mem::align_of::<BlockMxfp4>() == 1);

/// 2^(x-128): the exponent byte as a half scale (the table above holds doubled values).
/// Bytes 0 and 1 are the denormals 2^-128 and 2^-127.
fn e8m0_to_fp32_half(x: u8) -> f32 {
    f32::from_bits(if x < 2 {
        0x0020_0000u32 << x
    } else {
        (x as u32 - 1) << 23
    })
}

/// Index of the table entry closest to `x / d` (the first one on a tie).
fn nearest(x: f32, d: f32) -> u8 {
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for (i, k) in KVALUES.iter().enumerate() {
        let err = (*k as f32 * d - x).abs();
        if err < best_err {
            best_err = err;
            best = i as u8;
        }
    }
    best
}

impl GgmlType for BlockMxfp4 {
    const DTYPE: GgmlDType = GgmlDType::Mxfp4;
    const BLCK_SIZE: usize = QK_MXFP4;
    type VecDotType = BlockQ8_0;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        debug_assert!(ys.len().is_multiple_of(QK_MXFP4));
        for (x, y) in xs.iter().zip(ys.chunks_exact_mut(QK_MXFP4)) {
            let d = e8m0_to_fp32_half(x.e);
            for j in 0..QK_MXFP4 / 2 {
                y[j] = KVALUES[(x.qs[j] & 0x0F) as usize] as f32 * d;
                y[j + QK_MXFP4 / 2] = KVALUES[(x.qs[j] >> 4) as usize] as f32 * d;
            }
        }
    }

    /// ggml's `quantize_row_mxfp4_ref`.
    fn from_float(xs: &[f32], ys: &mut [Self]) {
        debug_assert!(xs.len().is_multiple_of(QK_MXFP4));
        for (x, y) in xs.chunks_exact(QK_MXFP4).zip(ys.iter_mut()) {
            let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            y.e = if amax > 0.0 {
                (amax.log2().floor() - 2.0 + 127.0) as u8
            } else {
                0
            };
            let d = e8m0_to_fp32_half(y.e);
            for j in 0..QK_MXFP4 / 2 {
                y.qs[j] = nearest(x[j], d) | (nearest(x[j + QK_MXFP4 / 2], d) << 4);
            }
        }
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { vec_dot_avx2(n, xs, ys) };
        }
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(n.is_multiple_of(QK8_0));
        let mut sumf = 0f32;
        for (x, y) in xs.iter().zip(ys.iter()) {
            let mut sum_i = 0i32;
            for j in 0..QK_MXFP4 / 2 {
                let lo = KVALUES[(x.qs[j] & 0x0F) as usize] as i32;
                let hi = KVALUES[(x.qs[j] >> 4) as usize] as i32;
                sum_i += lo * y.qs[j] as i32 + hi * y.qs[j + QK_MXFP4 / 2] as i32;
            }
            sumf += sum_i as f32 * e8m0_to_fp32_half(x.e) * y.d.to_f32();
        }
        sumf
    }
}

/// The scalar routine's AVX2 twin: it adds the same integers per block; only the
/// order of the float sums differs.
///
/// # Safety
/// The CPU must support AVX2 and FMA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_avx2(n: usize, xs: &[BlockMxfp4], ys: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    debug_assert!(n.is_multiple_of(QK8_0));
    unsafe {
        let table = _mm_loadu_si128(KVALUES.as_ptr() as *const __m128i);
        let low_mask = _mm_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        for (x, y) in xs.iter().zip(ys.iter()) {
            let packed = _mm_loadu_si128(x.qs.as_ptr() as *const __m128i);
            let lo = _mm_shuffle_epi8(table, _mm_and_si128(packed, low_mask));
            let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(packed, 4), low_mask));
            let bx = _mm256_set_m128i(hi, lo);
            let by = _mm256_loadu_si256(y.qs.as_ptr() as *const __m256i);
            // |K| <= 12, so `maddubs` cannot saturate.
            let ax = _mm256_sign_epi8(bx, bx);
            let sy = _mm256_sign_epi8(by, bx);
            let sums = _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_maddubs_epi16(ax, sy));
            let d = _mm256_set1_ps(e8m0_to_fp32_half(x.e) * y.d.to_f32());
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sums), acc);
        }
        let high = _mm256_extractf128_ps(acc, 1);
        let sum = _mm_add_ps(high, _mm256_castps256_ps128(acc));
        let sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
        let sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
        _mm_cvtss_f32(sum)
    }
}
