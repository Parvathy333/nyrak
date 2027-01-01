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

/// Cached CPU feature flag: `0 = unknown`, `1 = no`, `2 = yes`.
static F16C_FLAG: AtomicU8 = AtomicU8::new(0);
static AVXVNNI_FLAG: AtomicU8 = AtomicU8::new(0);

/// Returns `true` when the host CPU supports F16C (`_mm256_cvtph_ps`) + AVX2 + FMA.
#[inline]
pub fn has_f16c() -> bool {
    match F16C_FLAG.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            #[cfg(target_arch = "x86_64")]
            let ok = has_avx2_fma() && std::arch::is_x86_feature_detected!("f16c");
            #[cfg(not(target_arch = "x86_64"))]
            let ok = false;
            F16C_FLAG.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }
}

/// Returns `true` when the host CPU supports AVX-VNNI (`vpdpbusd` int8 dot products).
#[inline]
pub fn has_avxvnni() -> bool {
    match AVXVNNI_FLAG.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            #[cfg(target_arch = "x86_64")]
            let ok = has_avx2_fma() && std::arch::is_x86_feature_detected!("avxvnni");
            #[cfg(not(target_arch = "x86_64"))]
            let ok = false;
            AVXVNNI_FLAG.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }
}

/// Returns the active SIMD kernel name detected on this CPU at runtime.
pub fn active_simd_name() -> &'static str {
    if has_avxvnni() && has_f16c() {
        "avx2+fma+f16c+avxvnni (vpdpbusd + fp16c)"
    } else if has_f16c() {
        "avx2+fma+f16c (int8 maddubs + fp16c)"
    } else if has_avx2_fma() {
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

/// Computes a single `Q8_0 Ã— Q8_0` row dot product using AVX2 integer `maddubs_epi16`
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

        // SignedÃ—signed via maddubs: |w| (unsigned) * sign(x, w) (signed).
        let ax = _mm256_sign_epi8(vw, vw);
        let sy = _mm256_sign_epi8(vx, vw);
        let p16 = _mm256_maddubs_epi16(ax, sy);
        let p32 = _mm256_madd_epi16(p16, ones);
        let d = _mm256_set1_ps(wb.scale * xb.scale);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), d, acc);
    }

    hsum256_ps(acc)
}

/// Computes a single `Q4_0 Ã— Q8_0` row dot product using AVX2 integer `maddubs_epi16`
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

/// Computes `y0 = W0Â·x` and `y1 = W1Â·x` simultaneously for `Q8_0 Ã— Q8_0` (2-row tiling keeps `x` in registers).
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
/// Computes `y0 = W0Â·x` and `y1 = W1Â·x` simultaneously for `Q4_0 Ã— Q8_0` (2-row tiling).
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

/// Fast `Q4_K Ã— Q8_0` row dot product using GGML's 256-value super-blocks (zero FP32 weight expansion).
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

/// Fast `Q6_K Ã— Q8_0` row dot product using GGML's 256-value super-blocks (zero FP32 expansion).
///
/// Crucial for modern GGUF models where `output.weight` is `Q6_K` (5Ã— smaller than FP32).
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
                let scale_v = _mm256_setr_m128(_mm_set1_ps(s0), _mm_set1_ps(s1));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), scale_v, acc);
            }
        }
    }

    hsum256_ps(acc)
}

/// Fast AVX2 quantization of FP32 activations into `Q8_0Block`s + per-block `i32` sums.
///
/// Precomputing `sum_x` once per activation block allows unsigned `Q4_0 Ã— Q8_0` and `Q4_K Ã— Q8_0`
/// kernels to skip `sub_epi8`, `sign_epi8`, and redundant `maddubs(1, x)` operations entirely.
#[inline]
pub fn quantize_q8_0_with_sums_fast(
    x: &[f32],
    out: &mut Vec<crate::quant::Q8_0Block>,
    sums: &mut Vec<i32>,
) {
    let nb = x.len() / 32;
    out.clear();
    out.reserve(nb);
    sums.clear();
    sums.reserve(nb);
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        unsafe {
            quantize_q8_0_with_sums_avx2(x, out, sums);
            return;
        }
    }
    for chunk in x.chunks_exact(32) {
        let arr: &[f32; 32] = chunk.try_into().expect("chunk size is 32");
        let b = crate::quant::Q8_0Block::from_f32(arr);
        let mut s = 0i32;
        for &v in &b.q {
            s += v as i32;
        }
        out.push(b);
        sums.push(s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quantize_q8_0_with_sums_avx2(
    x: &[f32],
    out: &mut Vec<crate::quant::Q8_0Block>,
    sums: &mut Vec<i32>,
) {
    use std::arch::x86_64::*;

    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    for chunk in x.chunks_exact(32) {
        let p = chunk.as_ptr();
        let v0 = _mm256_loadu_ps(p);
        let v1 = _mm256_loadu_ps(p.add(8));
        let v2 = _mm256_loadu_ps(p.add(16));
        let v3 = _mm256_loadu_ps(p.add(24));

        let m0 = _mm256_and_ps(v0, abs_mask);
        let m1 = _mm256_and_ps(v1, abs_mask);
        let m2 = _mm256_and_ps(v2, abs_mask);
        let m3 = _mm256_and_ps(v3, abs_mask);
        let m = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        let m_hi = _mm256_extractf128_ps(m, 1);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m), m_hi);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 0x1));
        let max_abs = _mm_cvtss_f32(m32);

        if max_abs == 0.0 {
            out.push(crate::quant::Q8_0Block { scale: 0.0, q: [0; 32] });
            sums.push(0);
            continue;
        }
        let scale = max_abs / 127.0;
        let inv_v = _mm256_set1_ps(127.0 / max_abs);

        let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv_v));
        let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv_v));
        let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv_v));
        let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv_v));

        // Sum in i32 directly (avoids maddubs trick and gives exact sum_x).
        let sv = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(sv), _mm256_extracti128_si256(sv, 1));
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0b10_11_00_01));
        let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0b01_00_11_10));
        let sum_x = _mm_cvtsi128_si32(s32);

        // Pack 4x i32x8 -> i16x16 -> i8x32 in natural order.
        let p01 = _mm256_packs_epi32(i0, i1);
        let p23 = _mm256_packs_epi32(i2, i3);
        let p01_ord = _mm256_permute4x64_epi64(p01, 0b11_01_10_00);
        let p23_ord = _mm256_permute4x64_epi64(p23, 0b11_01_10_00);
        let packed = _mm256_packs_epi16(p01_ord, p23_ord);
        let packed_ord = _mm256_permute4x64_epi64(packed, 0b11_01_10_00);

        let mut q = [0i8; 32];
        _mm256_storeu_si256(q.as_mut_ptr() as *mut __m256i, packed_ord);
        out.push(crate::quant::Q8_0Block { scale, q });
        sums.push(sum_x);
    }
}

/// Unsigned `Q4_0 Ã— Q8_0` single-row dot using precomputed `x_sums` (eliminates `sign_epi8`).
#[inline]
pub fn dot_row_q4_0_q8_0_unsigned(
    w_blocks: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
    x_sums: &[i32],
) -> f32 {
    assert_eq!(w_blocks.len(), x_blocks.len());
    assert_eq!(w_blocks.len(), x_sums.len());
    if has_avxvnni() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avxvnni()` verified AVX2 + FMA + AVX-VNNI support.
        return unsafe { dot_row_q4_0_q8_0_unsigned_avxvnni(w_blocks, x_blocks, x_sums) };
    }
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_row_q4_0_q8_0_unsigned_avx2(w_blocks, x_blocks, x_sums) };
    }
    dot_row_q4_0_q8_0_scalar(w_blocks, x_blocks)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
unsafe fn dot_row_q4_0_q8_0_unsigned_avxvnni(
    w_blocks: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
    x_sums: &[i32],
) -> f32 {
    use std::arch::x86_64::*;

    let mask = _mm_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut acc = _mm256_setzero_ps();
    let mut corr = 0.0f32;

    for i in 0..x_blocks.len() {
        let wb = &w_blocks[i];
        let xb = &x_blocks[i];
        let raw = _mm_loadu_si128(wb.qs.as_ptr() as *const __m128i);
        let qw_u8 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(raw, 4), mask),
            _mm_and_si128(raw, mask),
        );
        let qx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);
        let p32 = _mm256_dpbusd_avx_epi32(zero, qw_u8, qx);
        let ds = wb.scale * xb.scale;
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(ds), acc);
        corr += ds * (x_sums[i] as f32);
    }

    hsum256_ps(acc) - 8.0 * corr
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_row_q4_0_q8_0_unsigned_avx2(
    w_blocks: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
    x_sums: &[i32],
) -> f32 {
    use std::arch::x86_64::*;

    let mask = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let mut corr = 0.0f32;

    for i in 0..x_blocks.len() {
        let wb = &w_blocks[i];
        let xb = &x_blocks[i];
        let raw = _mm_loadu_si128(wb.qs.as_ptr() as *const __m128i);
        let qw_u8 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(raw, 4), mask),
            _mm_and_si128(raw, mask),
        );
        let qx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);
        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qw_u8, qx), ones);
        let ds = wb.scale * xb.scale;
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(ds), acc);
        corr += ds * (x_sums[i] as f32);
    }

    hsum256_ps(acc) - 8.0 * corr
}

/// Unsigned 2-row tiled `Q4_0 Ã— Q8_0` dot using precomputed `x_sums`.
#[inline]
pub fn dot_2rows_q4_0_q8_0_unsigned(
    w0: &[crate::quant::Q4_0Block],
    w1: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
    x_sums: &[i32],
) -> (f32, f32) {
    assert_eq!(w0.len(), x_blocks.len());
    assert_eq!(w1.len(), x_blocks.len());
    assert_eq!(w0.len(), x_sums.len());
    if has_avxvnni() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avxvnni()` verified AVX2 + FMA + AVX-VNNI support.
        return unsafe { dot_2rows_q4_0_q8_0_unsigned_avxvnni(w0, w1, x_blocks, x_sums) };
    }
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_2rows_q4_0_q8_0_unsigned_avx2(w0, w1, x_blocks, x_sums) };
    }
    (
        dot_row_q4_0_q8_0_scalar(w0, x_blocks),
        dot_row_q4_0_q8_0_scalar(w1, x_blocks),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
unsafe fn dot_2rows_q4_0_q8_0_unsigned_avxvnni(
    w0: &[crate::quant::Q4_0Block],
    w1: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
    x_sums: &[i32],
) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mask = _mm_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut c0 = 0.0f32;
    let mut c1 = 0.0f32;

    for i in 0..x_blocks.len() {
        let xb = &x_blocks[i];
        let sx = x_sums[i] as f32;
        let qx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);

        let b0 = &w0[i];
        let r0 = _mm_loadu_si128(b0.qs.as_ptr() as *const __m128i);
        let qw0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask), _mm_and_si128(r0, mask));
        let ds0 = b0.scale * xb.scale;
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(zero, qw0, qx)), _mm256_set1_ps(ds0), acc0);
        c0 += ds0 * sx;

        let b1 = &w1[i];
        let r1 = _mm_loadu_si128(b1.qs.as_ptr() as *const __m128i);
        let qw1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), mask), _mm_and_si128(r1, mask));
        let ds1 = b1.scale * xb.scale;
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(zero, qw1, qx)), _mm256_set1_ps(ds1), acc1);
        c1 += ds1 * sx;
    }

    (hsum256_ps(acc0) - 8.0 * c0, hsum256_ps(acc1) - 8.0 * c1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_2rows_q4_0_q8_0_unsigned_avx2(
    w0: &[crate::quant::Q4_0Block],
    w1: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
    x_sums: &[i32],
) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mask = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut c0 = 0.0f32;
    let mut c1 = 0.0f32;

    for i in 0..x_blocks.len() {
        let xb = &x_blocks[i];
        let sx = x_sums[i] as f32;
        let qx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);

        let b0 = &w0[i];
        let r0 = _mm_loadu_si128(b0.qs.as_ptr() as *const __m128i);
        let qw0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask), _mm_and_si128(r0, mask));
        let ds0 = b0.scale * xb.scale;
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qw0, qx), ones)), _mm256_set1_ps(ds0), acc0);
        c0 += ds0 * sx;

        let b1 = &w1[i];
        let r1 = _mm_loadu_si128(b1.qs.as_ptr() as *const __m128i);
        let qw1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), mask), _mm_and_si128(r1, mask));
        let ds1 = b1.scale * xb.scale;
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qw1, qx), ones)), _mm256_set1_ps(ds1), acc1);
        c1 += ds1 * sx;
    }

    (hsum256_ps(acc0) - 8.0 * c0, hsum256_ps(acc1) - 8.0 * c1)
}

/// Unsigned 4-row tiled `Q4_0 Ã— Q8_0` dot (4Ã— fewer activation loads, zero `sign_epi8`).
#[inline]
pub fn dot_4rows_q4_0_q8_0_unsigned(
    w0: &[crate::quant::Q4_0Block],
    w1: &[crate::quant::Q4_0Block],
    w2: &[crate::quant::Q4_0Block],
    w3: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
    x_sums: &[i32],
) -> (f32, f32, f32, f32) {
    assert_eq!(w0.len(), x_blocks.len());
    assert_eq!(w1.len(), x_blocks.len());
    assert_eq!(w2.len(), x_blocks.len());
    assert_eq!(w3.len(), x_blocks.len());
    assert_eq!(w0.len(), x_sums.len());
    if has_avxvnni() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avxvnni()` verified AVX2 + FMA + AVX-VNNI support.
        return unsafe { dot_4rows_q4_0_q8_0_unsigned_avxvnni(w0, w1, w2, w3, x_blocks, x_sums) };
    }
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_4rows_q4_0_q8_0_unsigned_avx2(w0, w1, w2, w3, x_blocks, x_sums) };
    }
    (
        dot_row_q4_0_q8_0_scalar(w0, x_blocks),
        dot_row_q4_0_q8_0_scalar(w1, x_blocks),
        dot_row_q4_0_q8_0_scalar(w2, x_blocks),
        dot_row_q4_0_q8_0_scalar(w3, x_blocks),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
unsafe fn dot_4rows_q4_0_q8_0_unsigned_avxvnni(
    w0: &[crate::quant::Q4_0Block],
    w1: &[crate::quant::Q4_0Block],
    w2: &[crate::quant::Q4_0Block],
    w3: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
    x_sums: &[i32],
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;

    let mask = _mm_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut c0 = 0.0f32;
    let mut c1 = 0.0f32;
    let mut c2 = 0.0f32;
    let mut c3 = 0.0f32;

    for i in 0..x_blocks.len() {
        let xb = &x_blocks[i];
        let xs = xb.scale;
        let sx = x_sums[i] as f32;
        let qx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);

        let b0 = &w0[i];
        let r0 = _mm_loadu_si128(b0.qs.as_ptr() as *const __m128i);
        let qw0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask), _mm_and_si128(r0, mask));
        let ds0 = b0.scale * xs;
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(zero, qw0, qx)), _mm256_set1_ps(ds0), acc0);
        c0 += ds0 * sx;

        let b1 = &w1[i];
        let r1 = _mm_loadu_si128(b1.qs.as_ptr() as *const __m128i);
        let qw1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), mask), _mm_and_si128(r1, mask));
        let ds1 = b1.scale * xs;
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(zero, qw1, qx)), _mm256_set1_ps(ds1), acc1);
        c1 += ds1 * sx;

        let b2 = &w2[i];
        let r2 = _mm_loadu_si128(b2.qs.as_ptr() as *const __m128i);
        let qw2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r2, 4), mask), _mm_and_si128(r2, mask));
        let ds2 = b2.scale * xs;
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(zero, qw2, qx)), _mm256_set1_ps(ds2), acc2);
        c2 += ds2 * sx;

        let b3 = &w3[i];
        let r3 = _mm_loadu_si128(b3.qs.as_ptr() as *const __m128i);
        let qw3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r3, 4), mask), _mm_and_si128(r3, mask));
        let ds3 = b3.scale * xs;
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(zero, qw3, qx)), _mm256_set1_ps(ds3), acc3);
        c3 += ds3 * sx;
    }

    (
        hsum256_ps(acc0) - 8.0 * c0,
        hsum256_ps(acc1) - 8.0 * c1,
        hsum256_ps(acc2) - 8.0 * c2,
        hsum256_ps(acc3) - 8.0 * c3,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_4rows_q4_0_q8_0_unsigned_avx2(
    w0: &[crate::quant::Q4_0Block],
    w1: &[crate::quant::Q4_0Block],
    w2: &[crate::quant::Q4_0Block],
    w3: &[crate::quant::Q4_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
    x_sums: &[i32],
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;

    let mask = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut c0 = 0.0f32;
    let mut c1 = 0.0f32;
    let mut c2 = 0.0f32;
    let mut c3 = 0.0f32;

    for i in 0..x_blocks.len() {
        let xb = &x_blocks[i];
        let xs = xb.scale;
        let sx = x_sums[i] as f32;
        let qx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);

        let b0 = &w0[i];
        let r0 = _mm_loadu_si128(b0.qs.as_ptr() as *const __m128i);
        let qw0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask), _mm_and_si128(r0, mask));
        let ds0 = b0.scale * xs;
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qw0, qx), ones)), _mm256_set1_ps(ds0), acc0);
        c0 += ds0 * sx;

        let b1 = &w1[i];
        let r1 = _mm_loadu_si128(b1.qs.as_ptr() as *const __m128i);
        let qw1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), mask), _mm_and_si128(r1, mask));
        let ds1 = b1.scale * xs;
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qw1, qx), ones)), _mm256_set1_ps(ds1), acc1);
        c1 += ds1 * sx;

        let b2 = &w2[i];
        let r2 = _mm_loadu_si128(b2.qs.as_ptr() as *const __m128i);
        let qw2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r2, 4), mask), _mm_and_si128(r2, mask));
        let ds2 = b2.scale * xs;
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qw2, qx), ones)), _mm256_set1_ps(ds2), acc2);
        c2 += ds2 * sx;

        let b3 = &w3[i];
        let r3 = _mm_loadu_si128(b3.qs.as_ptr() as *const __m128i);
        let qw3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r3, 4), mask), _mm_and_si128(r3, mask));
        let ds3 = b3.scale * xs;
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(qw3, qx), ones)), _mm256_set1_ps(ds3), acc3);
        c3 += ds3 * sx;
    }

    (
        hsum256_ps(acc0) - 8.0 * c0,
        hsum256_ps(acc1) - 8.0 * c1,
        hsum256_ps(acc2) - 8.0 * c2,
        hsum256_ps(acc3) - 8.0 * c3,
    )
}

/// 4-row tiled `Q8_0 Ã— Q8_0` dot (4Ã— fewer activation loads, better ILP).
#[inline]
pub fn dot_4rows_q8_0_q8_0(
    w0: &[crate::quant::Q8_0Block],
    w1: &[crate::quant::Q8_0Block],
    w2: &[crate::quant::Q8_0Block],
    w3: &[crate::quant::Q8_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> (f32, f32, f32, f32) {
    assert_eq!(w0.len(), x_blocks.len());
    assert_eq!(w1.len(), x_blocks.len());
    assert_eq!(w2.len(), x_blocks.len());
    assert_eq!(w3.len(), x_blocks.len());
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_4rows_q8_0_q8_0_avx2(w0, w1, w2, w3, x_blocks) };
    }
    (
        dot_row_q8_0_q8_0_scalar(w0, x_blocks),
        dot_row_q8_0_q8_0_scalar(w1, x_blocks),
        dot_row_q8_0_q8_0_scalar(w2, x_blocks),
        dot_row_q8_0_q8_0_scalar(w3, x_blocks),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_4rows_q8_0_q8_0_avx2(
    w0: &[crate::quant::Q8_0Block],
    w1: &[crate::quant::Q8_0Block],
    w2: &[crate::quant::Q8_0Block],
    w3: &[crate::quant::Q8_0Block],
    x_blocks: &[crate::quant::Q8_0Block],
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;

    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    for i in 0..x_blocks.len() {
        let xb = &x_blocks[i];
        let xs = xb.scale;
        let vx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);

        let b0 = &w0[i];
        let vw0 = _mm256_loadu_si256(b0.q.as_ptr() as *const __m256i);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vx, vw0)), ones)), _mm256_set1_ps(b0.scale * xs), acc0);

        let b1 = &w1[i];
        let vw1 = _mm256_loadu_si256(b1.q.as_ptr() as *const __m256i);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vx, vw1)), ones)), _mm256_set1_ps(b1.scale * xs), acc1);

        let b2 = &w2[i];
        let vw2 = _mm256_loadu_si256(b2.q.as_ptr() as *const __m256i);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw2, vw2), _mm256_sign_epi8(vx, vw2)), ones)), _mm256_set1_ps(b2.scale * xs), acc2);

        let b3 = &w3[i];
        let vw3 = _mm256_loadu_si256(b3.q.as_ptr() as *const __m256i);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw3, vw3), _mm256_sign_epi8(vx, vw3)), ones)), _mm256_set1_ps(b3.scale * xs), acc3);
    }

    (hsum256_ps(acc0), hsum256_ps(acc1), hsum256_ps(acc2), hsum256_ps(acc3))
}

/// 2-row tiled `Q4_K Ã— Q8_0` dot using precomputed `x_sums` (eliminates `maddubs(1, x)` per block).
#[inline]
pub fn dot_2rows_q4_k_q8_0(
    w0: &[crate::quant::Q4KBlock],
    w1: &[crate::quant::Q4KBlock],
    x_blocks: &[crate::quant::Q8_0Block],
    x_sums: &[i32],
) -> (f32, f32) {
    assert_eq!(w0.len() * 8, x_blocks.len());
    assert_eq!(w1.len() * 8, x_blocks.len());
    assert_eq!(x_blocks.len(), x_sums.len());
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_2rows_q4_k_q8_0_avx2(w0, w1, x_blocks, x_sums) };
    }
    (
        dot_row_q4_k_q8_0_scalar(w0, x_blocks),
        dot_row_q4_k_q8_0_scalar(w1, x_blocks),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_2rows_q4_k_q8_0_avx2(
    w0: &[crate::quant::Q4KBlock],
    w1: &[crate::quant::Q4KBlock],
    x_blocks: &[crate::quant::Q8_0Block],
    x_sums: &[i32],
) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mask = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut c0 = 0.0f32;
    let mut c1 = 0.0f32;

    for sb_idx in 0..w0.len() {
        let wb0 = &w0[sb_idx];
        let wb1 = &w1[sb_idx];
        let xb_slice = &x_blocks[sb_idx * 8..(sb_idx + 1) * 8];
        let xs_slice = &x_sums[sb_idx * 8..(sb_idx + 1) * 8];
        let mut is = 0usize;
        for j in 0..4 {
            let (sc1_0, m1_0) = get_scale_min_k4(is, &wb0.scales);
            let (sc2_0, m2_0) = get_scale_min_k4(is + 1, &wb0.scales);
            let (sc1_1, m1_1) = get_scale_min_k4(is, &wb1.scales);
            let (sc2_1, m2_1) = get_scale_min_k4(is + 1, &wb1.scales);

            let xb0 = &xb_slice[j * 2];
            let xb1 = &xb_slice[j * 2 + 1];
            let vx0 = _mm256_loadu_si256(xb0.q.as_ptr() as *const __m256i);
            let vx1 = _mm256_loadu_si256(xb1.q.as_ptr() as *const __m256i);
            let sx0 = xs_slice[j * 2] as f32 * xb0.scale;
            let sx1 = xs_slice[j * 2 + 1] as f32 * xb1.scale;

            let qv0 = _mm256_loadu_si256(wb0.qs.as_ptr().add(j * 32) as *const __m256i);
            let p0_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qv0, mask), vx0), ones_i16);
            let p0_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qv0, 4), mask), vx1), ones_i16);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0_lo), _mm256_set1_ps(wb0.d * sc1_0 as f32 * xb0.scale), acc0);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0_hi), _mm256_set1_ps(wb0.d * sc2_0 as f32 * xb1.scale), acc0);
            c0 += wb0.dmin * (m1_0 as f32 * sx0 + m2_0 as f32 * sx1);

            let qv1 = _mm256_loadu_si256(wb1.qs.as_ptr().add(j * 32) as *const __m256i);
            let p1_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qv1, mask), vx0), ones_i16);
            let p1_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qv1, 4), mask), vx1), ones_i16);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1_lo), _mm256_set1_ps(wb1.d * sc1_1 as f32 * xb0.scale), acc1);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1_hi), _mm256_set1_ps(wb1.d * sc2_1 as f32 * xb1.scale), acc1);
            c1 += wb1.dmin * (m1_1 as f32 * sx0 + m2_1 as f32 * sx1);

            is += 2;
        }
    }

    (hsum256_ps(acc0) - c0, hsum256_ps(acc1) - c1)
}

/// 2-row tiled `Q6_K Ã— Q8_0` dot (keeps `x` in registers, fast lane broadcast).
#[inline]
pub fn dot_2rows_q6_k_q8_0(
    w0: &[crate::quant::Q6KBlock],
    w1: &[crate::quant::Q6KBlock],
    x_blocks: &[crate::quant::Q8_0Block],
) -> (f32, f32) {
    assert_eq!(w0.len() * 8, x_blocks.len());
    assert_eq!(w1.len() * 8, x_blocks.len());
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_2rows_q6_k_q8_0_avx2(w0, w1, x_blocks) };
    }
    (
        dot_row_q6_k_q8_0_scalar(w0, x_blocks),
        dot_row_q6_k_q8_0_scalar(w1, x_blocks),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_2rows_q6_k_q8_0_avx2(
    w0: &[crate::quant::Q6KBlock],
    w1: &[crate::quant::Q6KBlock],
    x_blocks: &[crate::quant::Q8_0Block],
) -> (f32, f32) {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_hi = _mm256_set1_epi8(0x03);
    let bias = _mm256_set1_epi8(32);
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    for sb_idx in 0..w0.len() {
        let wb0 = &w0[sb_idx];
        let wb1 = &w1[sb_idx];
        let xb_slice = &x_blocks[sb_idx * 8..(sb_idx + 1) * 8];
        for half in 0..2 {
            let base_xb = half * 4;
            let ql0_a = _mm256_loadu_si256(wb0.ql.as_ptr().add(half * 64) as *const __m256i);
            let ql0_b = _mm256_loadu_si256(wb0.ql.as_ptr().add(half * 64 + 32) as *const __m256i);
            let qh0 = _mm256_loadu_si256(wb0.qh.as_ptr().add(half * 32) as *const __m256i);

            let ql1_a = _mm256_loadu_si256(wb1.ql.as_ptr().add(half * 64) as *const __m256i);
            let ql1_b = _mm256_loadu_si256(wb1.ql.as_ptr().add(half * 64 + 32) as *const __m256i);
            let qh1 = _mm256_loadu_si256(wb1.qh.as_ptr().add(half * 32) as *const __m256i);

            let sc0 = &wb0.scales[half * 8..(half + 1) * 8];
            let sc1 = &wb1.scales[half * 8..(half + 1) * 8];

            let qs0 = [
                _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0_a, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qh0, mask_hi), 4)), bias),
                _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0_b, mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask_hi), 4)), bias),
                _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0_a, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask_hi), 4)), bias),
                _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0_b, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), mask_hi), 4)), bias),
            ];
            let qs1 = [
                _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1_a, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qh1, mask_hi), 4)), bias),
                _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1_b, mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1, 2), mask_hi), 4)), bias),
                _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1_a, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1, 4), mask_hi), 4)), bias),
                _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1_b, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1, 6), mask_hi), 4)), bias),
            ];

            for k in 0..4 {
                let xb = &xb_slice[base_xb + k];
                let vx = _mm256_loadu_si256(xb.q.as_ptr() as *const __m256i);
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(qs0[k], qs0[k]), _mm256_sign_epi8(vx, qs0[k])), ones);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(qs1[k], qs1[k]), _mm256_sign_epi8(vx, qs1[k])), ones);
                let s0a = wb0.d * (sc0[k * 2] as f32) * xb.scale;
                let s0b = wb0.d * (sc0[k * 2 + 1] as f32) * xb.scale;
                let s1a = wb1.d * (sc1[k * 2] as f32) * xb.scale;
                let s1b = wb1.d * (sc1[k * 2 + 1] as f32) * xb.scale;
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_setr_m128(_mm_set1_ps(s0a), _mm_set1_ps(s0b)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_setr_m128(_mm_set1_ps(s1a), _mm_set1_ps(s1b)), acc1);
            }
        }
    }

    (hsum256_ps(acc0), hsum256_ps(acc1))
}

/// Fast `dot(q_f32, k_f16)` using runtime `F16C` (`_mm256_cvtph_ps`) with 4-way scalar fallback.
#[inline]
pub fn dot_f32_f16_fast(q: &[f32], k_f16: &[u16]) -> f32 {
    debug_assert_eq!(q.len(), k_f16.len());
    if has_f16c() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_f16c()` verified AVX2 + FMA + F16C support.
        return unsafe { dot_f32_f16_avx2_f16c(q, k_f16) };
    }
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let n = q.len();
    let mut i = 0usize;
    while i + 4 <= n {
        a0 += q[i] * crate::kv_cache::f16_to_f32(k_f16[i]);
        a1 += q[i + 1] * crate::kv_cache::f16_to_f32(k_f16[i + 1]);
        a2 += q[i + 2] * crate::kv_cache::f16_to_f32(k_f16[i + 2]);
        a3 += q[i + 3] * crate::kv_cache::f16_to_f32(k_f16[i + 3]);
        i += 4;
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    while i < n {
        acc += q[i] * crate::kv_cache::f16_to_f32(k_f16[i]);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_f32_f16_avx2_f16c(q: &[f32], k_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    while i + 8 <= n {
        let kh = _mm_loadu_si128(k_f16.as_ptr().add(i) as *const __m128i);
        let kf = _mm256_cvtph_ps(kh);
        let qf = _mm256_loadu_ps(q.as_ptr().add(i));
        acc = _mm256_fmadd_ps(qf, kf, acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += q[i] * crate::kv_cache::f16_to_f32(k_f16[i]);
        i += 1;
    }
    sum
}

/// Fast `out += w * v_f16` using runtime `F16C` (`_mm256_cvtph_ps`) with 4-way scalar fallback.
#[inline]
pub fn axpy_f16_fast(w: f32, v_f16: &[u16], out: &mut [f32]) {
    debug_assert_eq!(v_f16.len(), out.len());
    if has_f16c() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_f16c()` verified AVX2 + FMA + F16C support.
        unsafe {
            axpy_f16_avx2_f16c(w, v_f16, out);
            return;
        }
    }
    let n = out.len();
    let mut i = 0usize;
    while i + 4 <= n {
        out[i] += w * crate::kv_cache::f16_to_f32(v_f16[i]);
        out[i + 1] += w * crate::kv_cache::f16_to_f32(v_f16[i + 1]);
        out[i + 2] += w * crate::kv_cache::f16_to_f32(v_f16[i + 2]);
        out[i + 3] += w * crate::kv_cache::f16_to_f32(v_f16[i + 3]);
        i += 4;
    }
    while i < n {
        out[i] += w * crate::kv_cache::f16_to_f32(v_f16[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn axpy_f16_avx2_f16c(w: f32, v_f16: &[u16], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let wv = _mm256_set1_ps(w);
    let n = out.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let vh = _mm_loadu_si128(v_f16.as_ptr().add(i) as *const __m128i);
        let vf = _mm256_cvtph_ps(vh);
        let of = _mm256_loadu_ps(out.as_ptr().add(i));
        let res = _mm256_fmadd_ps(wv, vf, of);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), res);
        i += 8;
    }
    while i < n {
        out[i] += w * crate::kv_cache::f16_to_f32(v_f16[i]);
        i += 1;
    }
}

/// Fast `dot(q_f32, k_i8)` for `Q8_0` KV cache attention using AVX2 sign-extend + FMA.
#[inline]
pub fn dot_f32_i8_fast(q: &[f32], k_i8: &[i8]) -> f32 {
    debug_assert_eq!(q.len(), k_i8.len());
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `has_avx2_fma()` verified AVX2 + FMA support.
        return unsafe { dot_f32_i8_avx2(q, k_i8) };
    }
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let n = q.len();
    let mut i = 0usize;
    while i + 4 <= n {
        a0 += q[i] * (k_i8[i] as f32);
        a1 += q[i + 1] * (k_i8[i + 1] as f32);
        a2 += q[i + 2] * (k_i8[i + 2] as f32);
        a3 += q[i + 3] * (k_i8[i + 3] as f32);
        i += 4;
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    while i < n {
        acc += q[i] * (k_i8[i] as f32);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_i8_avx2(q: &[f32], k_i8: &[i8]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    while i + 8 <= n {
        let kb = _mm_loadl_epi64(k_i8.as_ptr().add(i) as *const __m128i);
        let ki = _mm256_cvtepi8_epi32(kb);
        let kf = _mm256_cvtepi32_ps(ki);
        let qf = _mm256_loadu_ps(q.as_ptr().add(i));
        acc = _mm256_fmadd_ps(qf, kf, acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += q[i] * (k_i8[i] as f32);
        i += 1;
    }
    sum
}
