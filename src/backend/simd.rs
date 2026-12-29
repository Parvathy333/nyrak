//! Runtime-detected SIMD dot-product kernels with automatic portable scalar fallback.

/// Computes the dot product of two equal-length FP32 slices.
///
/// On `x86_64` hosts supporting AVX2 + FMA, dispatches to an 8-wide SIMD kernel at runtime.
/// On all other CPUs (ARM, older x86, WASM), automatically falls back to safe 4-way unrolled scalar.
#[inline]
pub fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_f32_fast: slice length mismatch ({} != {})",
        a.len(),
        b.len()
    );

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: runtime check guarantees AVX2 + FMA support on this CPU.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }

    dot_f32_scalar(a, b)
}

/// Returns the active SIMD kernel name detected on this CPU at runtime.
pub fn active_simd_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return "avx2+fma (8-wide)";
        }
    }
    "scalar (4-way unrolled)"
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
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = a.len();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    let pa = a.as_ptr();
    let pb = b.as_ptr();

    // Process 16 floats per loop iteration across two independent accumulators
    // to hide FMA latency on modern out-of-order CPUs.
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

    let sum256 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(sum256, 1);
    let lo = _mm256_castps256_ps128(sum256);
    let mut sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    sum128 = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sum128, sum128);
    sum128 = _mm_add_ss(sum128, shuf2);
    let mut sum = _mm_cvtss_f32(sum128);

    while i < len {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

/// Fast `Q8_0` block dot product (`32` INT8 weights × `32` FP32 activations) × `scale`.
///
/// Uses AVX2 + FMA on supported `x86_64` CPUs with automatic safe scalar fallback.
#[inline]
pub fn dot_q8_0_f32_fast(q: &[i8; 32], x: &[f32; 32], scale: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: runtime check guarantees AVX2 + FMA support.
            return unsafe { dot_q8_0_f32_avx2_fma(q, x, scale) };
        }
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

    // 4 chunks of 8 elements = 32 elements total.
    for chunk in 0..2 {
        let off_a = chunk * 16;
        let off_b = off_a + 8;

        let q8_a = _mm_loadl_epi64(pq.add(off_a) as *const __m128i);
        let q32_a = _mm256_cvtepi8_epi32(q8_a);
        let qf_a = _mm256_cvtepi32_ps(q32_a);
        let xf_a = _mm256_loadu_ps(px.add(off_a));
        acc0 = _mm256_fmadd_ps(qf_a, xf_a, acc0);

        let q8_b = _mm_loadl_epi64(pq.add(off_b) as *const __m128i);
        let q32_b = _mm256_cvtepi8_epi32(q8_b);
        let qf_b = _mm256_cvtepi32_ps(q32_b);
        let xf_b = _mm256_loadu_ps(px.add(off_b));
        acc1 = _mm256_fmadd_ps(qf_b, xf_b, acc1);
    }

    let sum256 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(sum256, 1);
    let lo = _mm256_castps256_ps128(sum256);
    let mut sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    sum128 = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sum128, sum128);
    sum128 = _mm_add_ss(sum128, shuf2);
    _mm_cvtss_f32(sum128) * scale
}

/// Fast `Q4_0` block dot product (`16` packed bytes = `32` 4-bit weights × `32` FP32 activations).
///
/// Uses AVX2 + FMA on supported `x86_64` CPUs with automatic safe scalar fallback.
#[inline]
pub fn dot_q4_0_f32_fast(qs: &[u8; 16], x: &[f32; 32], scale: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: runtime check guarantees AVX2 + FMA support.
            return unsafe { dot_q4_0_f32_avx2_fma(qs, x, scale) };
        }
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

    // Unpack low nibbles -> indices 0..16, high nibbles -> indices 16..32 (signed [-8, 7]).
    let lo_bytes = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
    let hi_bytes = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias);

    let px = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    let lo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_bytes));
    acc0 = _mm256_fmadd_ps(lo0, _mm256_loadu_ps(px), acc0);

    let lo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_bytes, 8)));
    acc1 = _mm256_fmadd_ps(lo1, _mm256_loadu_ps(px.add(8)), acc1);

    let hi0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_bytes));
    acc0 = _mm256_fmadd_ps(hi0, _mm256_loadu_ps(px.add(16)), acc0);

    let hi1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_bytes, 8)));
    acc1 = _mm256_fmadd_ps(hi1, _mm256_loadu_ps(px.add(24)), acc1);

    let sum256 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(sum256, 1);
    let lo = _mm256_castps256_ps128(sum256);
    let mut sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    sum128 = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sum128, sum128);
    sum128 = _mm_add_ss(sum128, shuf2);
    _mm_cvtss_f32(sum128) * scale
}
