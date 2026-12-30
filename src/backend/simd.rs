//! Runtime-detected SIMD dot-product kernels with automatic portable scalar fallback.
//!
//! Design goals:
//! - Feature detection is cached once (never queried inside inner block loops).
//! - Quantized `Q8_0` and `Q4_0` row kernels operate on `Q8_0`-quantized activations using
//!   AVX2 integer dot products (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`), reducing
//!   once per row instead of once per 32-element block.
//! - Every public slice entry point enforces matching lengths in release builds.

use std::sync::atomic::{AtomicU8, Ordering};

/// Cached CPU feature flag: `0 = unknown`, `1 = scalar`, `2 = avx2+fma`.
static SIMD_FLAG: AtomicU8 = AtomicU8::new(0);

/// Returns `true` when the host CPU supports both AVX2 and FMA (cached after first query).
#[inline]
pub fn has_avx2_fma() -> bool {
    match SIMD_FLAG.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            #[cfg(target_arch = "x86_64")]
            let ok = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma");
            #[cfg(not(target_arch = "x86_64"))]
            let ok = false;
            SIMD_FLAG.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }
}

/// Returns the active SIMD kernel name detected on this CPU at runtime.
pub fn active_simd_name() -> &'static str {
    if has_avx2_fma() {
        "avx2+fma (int8 maddubs + 8-wide fp32)"
    } else {
        "scalar (4-way unrolled)"
    }
}

/// Computes the dot product of two equal-length FP32 slices.
///
/// Enforces matching lengths in release builds to prevent out-of-bounds SIMD reads.
#[inline]
pub fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_f32_fast: slice length mismatch ({} != {})",
        a.len(),
        b.len()
    );

    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support on this CPU.
        return unsafe { dot_f32_avx2_fma(a, b) };
    }

    dot_f32_scalar(a, b)
}

/// Portable safe scalar dot product with 4-way unrolling.
#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let chunks_a = a.chunks_exact(4);
    let chunks_b = b.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();

    for (ca, cb) in chunks_a.zip(chunks_b) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }

    let mut sum = (s0 + s1) + (s2 + s3);
    for (&va, &vb) in rem_a.iter().zip(rem_b.iter()) {
        sum += va * vb;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let mut sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    sum128 = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sum128, sum128);
    sum128 = _mm_add_ss(sum128, shuf2);
    _mm_cvtss_f32(sum128)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = a.len();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while i + 16 <= len {
        let va0 = _mm256_loadu_ps(pa.add(i));
        let vb0 = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let va1 = _mm256_loadu_ps(pa.add(i + 8));
        let vb1 = _mm256_loadu_ps(pb.add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);

        i += 16;
    }

    while i + 8 <= len {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }

    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < len {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

/// Computes a single `Q8_0 × Q8_0` row dot product using AVX2 integer `maddubs_epi16`
/// (32 elements per instruction group, one horizontal reduction per row).
#[inline]
pub fn dot_row_q8_0_q8_0(
    w_blocks: &[crate::quant::Q8_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    assert_eq!(w_blocks.len(), x_blocks.len());
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_row_q8_0_q8_0_avx2_fma(w_blocks, x_blocks) };
    }
    dot_row_q8_0_q8_0_scalar(w_blocks, x_blocks)
}

#[inline]
pub fn dot_row_q8_0_q8_0_scalar(
    w_blocks: &[crate::quant::Q8_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    let mut sum = 0.0f32;
    for (wb, xb) in w_blocks.iter().zip(x_blocks.iter()) {
        let mut isum = 0i32;
        for i in 0..32 {
            isum += (wb.q[i] as i32) * (xb.q[i] as i32);
        }
        sum += (isum as f32) * (wb.scale * xb.scale);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_row_q8_0_q8_0_avx2_fma(
    w_blocks: &[crate::quant::Q8_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    use std::arch::x86_64::*;

    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();

    for (wb, xb) in w_blocks.iter().zip(x_blocks.iter()) {
        let vw = _mm256_loadu_si256(wb.q.as_ptr() as *const __m256i);
        let vx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);

        // Signed×signed via maddubs: |w| (unsigned) * sign(x, w) (signed).
        let ax = _mm256_sign_epi8(vw, vw);
        let sy = _mm256_sign_epi8(vx, vw);
        let p16 = _mm256_maddubs_epi16(ax, sy);
        let p32 = _mm256_madd_epi16(p16, ones);
        let d = _mm256_set1_ps(wb.scale * xb.scale);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), d, acc);
    }

    hsum256_ps(acc)
}

/// Computes a single `Q4_0 × Q8_0` row dot product using AVX2 integer `maddubs_epi16`
/// (32 4-bit weights unpacked per block, one horizontal reduction per row).
#[inline]
pub fn dot_row_q4_0_q8_0(
    w_blocks: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    assert_eq!(w_blocks.len(), x_blocks.len());
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_row_q4_0_q8_0_avx2_fma(w_blocks, x_blocks) };
    }
    dot_row_q4_0_q8_0_scalar(w_blocks, x_blocks)
}

#[inline]
pub fn dot_row_q4_0_q8_0_scalar(
    w_blocks: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    let mut sum = 0.0f32;
    for (wb, xb) in w_blocks.iter().zip(x_blocks.iter()) {
        let mut isum = 0i32;
        for i in 0..16 {
            let b = wb.qs[i];
            let lo = ((b & 0x0F) as i32) - 8;
            let hi = ((b >> 4) as i32) - 8;
            isum += lo * (xb.q[i] as i32) + hi * (xb.q[i + 16] as i32);
        }
        sum += (isum as f32) * (wb.scale * xb.scale);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_row_q4_0_q8_0_avx2_fma(
    w_blocks: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    use std::arch::x86_64::*;

    let mask = _mm_set1_epi8(0x0F);
    let bias = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();

    for (wb, xb) in w_blocks.iter().zip(x_blocks.iter()) {
        let raw = _mm_loadu_si128(wb.qs.as_ptr() as *const __m128i);
        let lo = _mm_and_si128(raw, mask);
        let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
        let qw_u8 = _mm256_set_m128i(hi, lo);
        let qw = _mm256_sub_epi8(qw_u8, bias);
        let qx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);

        let ax = _mm256_sign_epi8(qw, qw);
        let sy = _mm256_sign_epi8(qx, qw);
        let p16 = _mm256_maddubs_epi16(ax, sy);
        let p32 = _mm256_madd_epi16(p16, ones);
        let d = _mm256_set1_ps(wb.scale * xb.scale);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), d, acc);
    }

    hsum256_ps(acc)
}

/// Computes `y0 = W0·x` and `y1 = W1·x` simultaneously for `Q8_0 × Q8_0` (2-row tiling keeps `x` in registers).
#[inline]
pub fn dot_2rows_q8_0_q8_0(
    w0: &[crate::quant::Q8_0Block],
    w1: &[crate::quant::Q8_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> (f32, f32) {
    assert_eq!(w0.len(), x_blocks.len());
    assert_eq!(w1.len(), x_blocks.len());
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_2rows_q8_0_q8_0_avx2_fma(w0, w1, x_blocks) };
    }
    (
        dot_row_q8_0_q8_0_scalar(w0, x_blocks),
        dot_row_q8_0_q8_0_scalar(w1, x_blocks),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_2rows_q8_0_q8_0_avx2_fma(
    w0: &[crate::quant::Q8_0Block],
    w1: &[crate::quant::Q8_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> (f32, f32) {
    use std::arch::x86_64::*;

    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    for i in 0..x_blocks.len() {
        let xb = &x_blocks[i];
        let vx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);

        let b0 = &w0[i];
        let vw0 = _mm256_loadu_si256(b0.q.as_ptr() as *const __m256i);
        let p32_0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vx, vw0)),
            ones,
        );
        acc0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(p32_0),
            _mm256_set1_ps(b0.scale * xb.scale),
            acc0,
        );

        let b1 = &w1[i];
        let vw1 = _mm256_loadu_si256(b1.q.as_ptr() as *const __m256i);
        let p32_1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vx, vw1)),
            ones,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(p32_1),
            _mm256_set1_ps(b1.scale * xb.scale),
            acc1,
        );
    }

    (hsum256_ps(acc0), hsum256_ps(acc1))
}

/// Computes `y0 = W0·x` and `y1 = W1·x` simultaneously for `Q4_0 × Q8_0` (2-row tiling).
#[inline]
pub fn dot_2rows_q4_0_q8_0(
    w0: &[crate::quant::Q4_0Block],
    w1: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> (f32, f32) {
    assert_eq!(w0.len(), x_blocks.len());
    assert_eq!(w1.len(), x_blocks.len());
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_2rows_q4_0_q8_0_avx2_fma(w0, w1, x_blocks) };
    }
    (
        dot_row_q4_0_q8_0_scalar(w0, x_blocks),
        dot_row_q4_0_q8_0_scalar(w1, x_blocks),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_2rows_q4_0_q8_0_avx2_fma(
    w0: &[crate::quant::Q4_0Block],
    w1: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mask = _mm_set1_epi8(0x0F);
    let bias = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    for i in 0..x_blocks.len() {
        let xb = &x_blocks[i];
        let qx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);

        let b0 = &w0[i];
        let r0 = _mm_loadu_si128(b0.qs.as_ptr() as *const __m128i);
        let qw0 = _mm256_sub_epi8(
            _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask), _mm_and_si128(r0, mask)),
            bias,
        );
        let p32_0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_sign_epi8(qw0, qw0), _mm256_sign_epi8(qx, qw0)),
            ones,
        );
        acc0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(p32_0),
            _mm256_set1_ps(b0.scale * xb.scale),
            acc0,
        );

        let b1 = &w1[i];
        let r1 = _mm_loadu_si128(b1.qs.as_ptr() as *const __m128i);
        let qw1 = _mm256_sub_epi8(
            _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), mask), _mm_and_si128(r1, mask)),
            bias,
        );
        let p32_1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_sign_epi8(qw1, qw1), _mm256_sign_epi8(qx, qw1)),
            ones,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(p32_1),
            _mm256_set1_ps(b1.scale * xb.scale),
            acc1,
        );
    }

    (hsum256_ps(acc0), hsum256_ps(acc1))
}

/// Fast `Q8_0` single-block dot product with FP32 activations (kept for API compatibility).
#[inline]
pub fn dot_q8_0_f32_fast(q: &[i8; 32], x: &[f32; 32], scale: f32) -> f32 {
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_q8_0_f32_avx2_fma(q, x, scale) };
    }
    let mut sum = 0.0f32;
    for i in 0..32 {
        sum += (q[i] as f32) * x[i];
    }
    sum * scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_0_f32_avx2_fma(q: &[i8; 32], x: &[f32; 32], scale: f32) -> f32 {
    use std::arch::x86_64::*;

    let pq = q.as_ptr();
    let px = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    for chunk in 0..2 {
        let off_a = chunk * 16;
        let off_b = off_a + 8;

        let qf_a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pq.add(off_a) as *const __m128i
        )));
        acc0 = _mm256_fmadd_ps(qf_a, _mm256_loadu_ps(px.add(off_a)), acc0);

        let qf_b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pq.add(off_b) as *const __m128i
        )));
        acc1 = _mm256_fmadd_ps(qf_b, _mm256_loadu_ps(px.add(off_b)), acc1);
    }

    hsum256_ps(_mm256_add_ps(acc0, acc1)) * scale
}

/// Fast `Q4_0` single-block dot product with FP32 activations (kept for API compatibility).
#[inline]
pub fn dot_q4_0_f32_fast(qs: &[u8; 16], x: &[f32; 32], scale: f32) -> f32 {
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_q4_0_f32_avx2_fma(qs, x, scale) };
    }
    let mut sum = 0.0f32;
    for i in 0..16 {
        let b = qs[i];
        let lo = ((b & 0x0F) as i32) - 8;
        let hi = ((b >> 4) as i32) - 8;
        sum += (lo as f32) * x[i] + (hi as f32) * x[i + 16];
    }
    sum * scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_0_f32_avx2_fma(qs: &[u8; 16], x: &[f32; 32], scale: f32) -> f32 {
    use std::arch::x86_64::*;

    let raw = _mm_loadu_si128(qs.as_ptr() as *const __m128i);
    let mask = _mm_set1_epi8(0x0F);
    let bias = _mm_set1_epi8(8);

    let lo_bytes = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
    let hi_bytes = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias);

    let px = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    acc0 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_bytes)),
        _mm256_loadu_ps(px),
        acc0,
    );
    acc1 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_bytes, 8))),
        _mm256_loadu_ps(px.add(8)),
        acc1,
    );
    acc0 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_bytes)),
        _mm256_loadu_ps(px.add(16)),
        acc0,
    );
    acc1 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_bytes, 8))),
        _mm256_loadu_ps(px.add(24)),
        acc1,
    );

    hsum256_ps(_mm256_add_ps(acc0, acc1)) * scale
}

/// Fast `Q4_K × Q8_0` row dot product using GGML's 256-value super-blocks (zero FP32 weight expansion).
#[inline]
pub fn dot_row_q4_k_q8_0(
    w_blocks: &[crate::quant::Q4KBlock],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    assert_eq!(w_blocks.len() * 8, x_blocks.len());
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_row_q4_k_q8_0_avx2_fma(w_blocks, x_blocks) };
    }
    dot_row_q4_k_q8_0_scalar(w_blocks, x_blocks)
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[inline]
pub fn dot_row_q4_k_q8_0_scalar(
    w_blocks: &[crate::quant::Q4KBlock],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    let mut sum = 0.0f32;
    for (sb_idx, wb) in w_blocks.iter().enumerate() {
        let xb_slice = &x_blocks[sb_idx * 8..(sb_idx + 1) * 8];
        let mut is = 0usize;
        for j in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, &wb.scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, &wb.scales);
            let d1 = wb.d * sc1 as f32;
            let min1 = wb.dmin * m1 as f32;
            let d2 = wb.d * sc2 as f32;
            let min2 = wb.dmin * m2 as f32;

            let qslice = &wb.qs[j * 32..(j + 1) * 32];
            let xb0 = &xb_slice[j * 2];
            let xb1 = &xb_slice[j * 2 + 1];

            let mut dot0 = 0i32;
            let mut sumx0 = 0i32;
            let mut dot1 = 0i32;
            let mut sumx1 = 0i32;
            for l in 0..32 {
                let b = qslice[l];
                let x0 = xb0.q[l] as i32;
                let x1 = xb1.q[l] as i32;
                dot0 += (b & 0x0F) as i32 * x0;
                sumx0 += x0;
                dot1 += (b >> 4) as i32 * x1;
                sumx1 += x1;
            }
            sum += xb0.scale * (d1 * dot0 as f32 - min1 * sumx0 as f32);
            sum += xb1.scale * (d2 * dot1 as f32 - min2 * sumx1 as f32);
            is += 2;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_row_q4_k_q8_0_avx2_fma(
    w_blocks: &[crate::quant::Q4KBlock],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    use std::arch::x86_64::*;

    let mask = _mm256_set1_epi8(0x0F);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();

    for (sb_idx, wb) in w_blocks.iter().enumerate() {
        let xb_slice = &x_blocks[sb_idx * 8..(sb_idx + 1) * 8];
        let mut is = 0usize;
        for j in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, &wb.scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, &wb.scales);
            let qv = _mm256_loadu_si256(wb.qs.as_ptr().add(j * 32) as *const __m256i);
            let q_lo = _mm256_and_si256(qv, mask); // unsigned [0, 15]
            let q_hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);

            let xb0 = &xb_slice[j * 2];
            let vx0 = _mm256_loadu_si256(xb0.q.as_ptr() as *const __m256i);
            let dot0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, vx0), ones_i16);
            let sx0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, vx0), ones_i16);
            let d1 = _mm256_set1_ps(wb.d * sc1 as f32 * xb0.scale);
            let min1 = _mm256_set1_ps(wb.dmin * m1 as f32 * xb0.scale);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), d1, acc);
            acc = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(sx0), min1, acc);

            let xb1 = &xb_slice[j * 2 + 1];
            let vx1 = _mm256_loadu_si256(xb1.q.as_ptr() as *const __m256i);
            let dot1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, vx1), ones_i16);
            let sx1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, vx1), ones_i16);
            let d2 = _mm256_set1_ps(wb.d * sc2 as f32 * xb1.scale);
            let min2 = _mm256_set1_ps(wb.dmin * m2 as f32 * xb1.scale);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1), d2, acc);
            acc = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(sx1), min2, acc);

            is += 2;
        }
    }

    hsum256_ps(acc)
}

/// Fast `Q6_K × Q8_0` row dot product using GGML's 256-value super-blocks (zero FP32 expansion).
///
/// Crucial for modern GGUF models where `output.weight` is `Q6_K` (5× smaller than FP32).
#[inline]
pub fn dot_row_q6_k_q8_0(
    w_blocks: &[crate::quant::Q6KBlock],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    assert_eq!(w_blocks.len() * 8, x_blocks.len());
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_row_q6_k_q8_0_avx2_fma(w_blocks, x_blocks) };
    }
    dot_row_q6_k_q8_0_scalar(w_blocks, x_blocks)
}

#[inline]
pub fn dot_row_q6_k_q8_0_scalar(
    w_blocks: &[crate::quant::Q6KBlock],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    let mut sum = 0.0f32;
    for (sb_idx, wb) in w_blocks.iter().enumerate() {
        let xb_slice = &x_blocks[sb_idx * 8..(sb_idx + 1) * 8];
        let d = wb.d;
        for half in 0..2 {
            let ql_s = &wb.ql[half * 64..(half + 1) * 64];
            let qh_s = &wb.qh[half * 32..(half + 1) * 32];
            let sc_s = &wb.scales[half * 8..(half + 1) * 8];
            let base_xb = half * 4;

            for sub in 0..2 {
                let off = sub * 16;
                let mut s0 = 0i32;
                let mut s1 = 0i32;
                let mut s2 = 0i32;
                let mut s3 = 0i32;
                for l in off..off + 16 {
                    let q1 = (((ql_s[l] & 0x0F) as i32) | (((qh_s[l] >> 0) & 3) as i32) << 4) - 32;
                    let q2 = (((ql_s[l + 32] & 0x0F) as i32) | (((qh_s[l] >> 2) & 3) as i32) << 4) - 32;
                    let q3 = (((ql_s[l] >> 4) as i32) | (((qh_s[l] >> 4) & 3) as i32) << 4) - 32;
                    let q4 = (((ql_s[l + 32] >> 4) as i32) | (((qh_s[l] >> 6) & 3) as i32) << 4) - 32;
                    s0 += q1 * xb_slice[base_xb].q[l] as i32;
                    s1 += q2 * xb_slice[base_xb + 1].q[l] as i32;
                    s2 += q3 * xb_slice[base_xb + 2].q[l] as i32;
                    s3 += q4 * xb_slice[base_xb + 3].q[l] as i32;
                }
                sum += d * (sc_s[sub] as f32) * xb_slice[base_xb].scale * s0 as f32;
                sum += d * (sc_s[sub + 2] as f32) * xb_slice[base_xb + 1].scale * s1 as f32;
                sum += d * (sc_s[sub + 4] as f32) * xb_slice[base_xb + 2].scale * s2 as f32;
                sum += d * (sc_s[sub + 6] as f32) * xb_slice[base_xb + 3].scale * s3 as f32;
            }
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_row_q6_k_q8_0_avx2_fma(
    w_blocks: &[crate::quant::Q6KBlock],
    x_blocks: &[crate::quant::Q8_0Block],
) -> f32 {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_hi = _mm256_set1_epi8(0x03);
    let bias = _mm256_set1_epi8(32);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();

    for (sb_idx, wb) in w_blocks.iter().enumerate() {
        let xb_slice = &x_blocks[sb_idx * 8..(sb_idx + 1) * 8];
        let d = wb.d;
        for half in 0..2 {
            let ql_ptr = wb.ql.as_ptr().add(half * 64);
            let qh_ptr = wb.qh.as_ptr().add(half * 32);
            let sc_s = &wb.scales[half * 8..(half + 1) * 8];
            let base_xb = half * 4;

            let ql0 = _mm256_loadu_si256(ql_ptr as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql_ptr.add(32) as *const __m256i);
            let qh = _mm256_loadu_si256(qh_ptr as *const __m256i);

            let q1 = _mm256_sub_epi8(
                _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_lo),
                    _mm256_slli_epi16(_mm256_and_si256(qh, mask_hi), 4),
                ),
                bias,
            );
            let q2 = _mm256_sub_epi8(
                _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_lo),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), mask_hi), 4),
                ),
                bias,
            );
            let q3 = _mm256_sub_epi8(
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), mask_hi), 4),
                ),
                bias,
            );
            let q4 = _mm256_sub_epi8(
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), mask_hi), 4),
                ),
                bias,
            );

            // Each 32-element group spans two 16-element scales (low lane = sc[k], high lane = sc[k+1]).
            let qs = [q1, q2, q3, q4];
            for k in 0..4 {
                let xb = &xb_slice[base_xb + k];
                let vx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);
                let vw = qs[k];
                let p32 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_sign_epi8(vw, vw), _mm256_sign_epi8(vx, vw)),
                    ones,
                );
                let s0 = d * (sc_s[k * 2] as f32) * xb.scale;
                let s1 = d * (sc_s[k * 2 + 1] as f32) * xb.scale;
                let scale_v = _mm256_set_ps(s1, s1, s1, s1, s0, s0, s0, s0);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), scale_v, acc);
            }
        }
    }

    hsum256_ps(acc)
}
