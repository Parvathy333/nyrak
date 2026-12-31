//! Configurable KV cache storage (`F32`, `F16`, and `Q8_0`) in 100% pure Rust.
//!
//! Reduces long-context KV cache RAM by 2x (`F16`) or ~3.76x (`Q8_0`) compared to FP32.

use crate::error::{NyrakError, Result};

/// Precision used to store Key/Value cache tensors per layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheType {
    /// Full 32-bit float (4 bytes/elem, exact baseline).
    #[default]
    F32,
    /// IEEE-754 half-float (2 bytes/elem, 2x smaller than F32).
    F16,
    /// Symmetric block-32 INT8 with FP16 scale (34 bytes per 32 elems, ~3.76x smaller than F32).
    Q8_0,
}

impl KvCacheType {
    /// Parses `f32`, `f16` (`fp16`), or `q8_0` (`q8`, `int8`).
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Some(Self::F32),
            "f16" | "fp16" => Some(Self::F16),
            "q8_0" | "q8" | "int8" => Some(Self::Q8_0),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }

    /// Estimated KV cache bytes per element (including scale metadata for `Q8_0`).
    pub fn bytes_per_elem(self) -> f64 {
        match self {
            Self::F32 => 4.0,
            Self::F16 => 2.0,
            Self::Q8_0 => 34.0 / 32.0,
        }
    }
}

/// Converts an `f32` to IEEE-754 binary16 bits (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 31 {
        return sign | 0x7C00; // overflow -> inf
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign; // underflow -> signed zero
        }
        let m = (mant | 0x0080_0000) >> (1 - h_exp);
        let round = (m & 0x0000_1000) != 0;
        let rounded = (m >> 13) + if round && ((m & 0x0000_0FFF) != 0 || ((m >> 13) & 1) != 0) { 1 } else { 0 };
        return sign | (rounded as u16);
    }
    let round_bit = 0x0000_1000;
    let rounded_mant = mant + round_bit;
    if (rounded_mant & 0x0080_0000) != 0 {
        let next_exp = h_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((h_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
}

/// Converts IEEE-754 binary16 bits back to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x001F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | (0xFFu32 << 23) | (mant << 13));
    }
    f32::from_bits(sign | (((exp + 112) as u32) << 23) | (mant << 13))
}

#[derive(Debug, Clone)]
enum CacheStorage {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Q8_0 {
        /// Per-token-per-head (or per-32-element block) FP16 scales.
        scales: Vec<u16>,
        /// Quantized int8 values `[context_len * kv_dim]`.
        quants: Vec<i8>,
        blocks_per_head: usize,
        block_size: usize,
    },
}

/// Single-layer Key/Value cache supporting `F32`, `F16`, or `Q8_0` storage.
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    dtype: KvCacheType,
    context_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    k: CacheStorage,
    v: CacheStorage,
}

impl LayerKvCache {
    pub fn new(
        dtype: KvCacheType,
        context_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let kv_dim = num_kv_heads * head_dim;
        let total = context_len * kv_dim;
        let make_storage = || match dtype {
            KvCacheType::F32 => CacheStorage::F32(vec![0.0; total]),
            KvCacheType::F16 => CacheStorage::F16(vec![0; total]),
            KvCacheType::Q8_0 => {
                let block_size = 32usize.min(head_dim.max(1));
                let blocks_per_head = (head_dim + block_size - 1) / block_size;
                CacheStorage::Q8_0 {
                    scales: vec![0; context_len * num_kv_heads * blocks_per_head],
                    quants: vec![0; total],
                    blocks_per_head,
                    block_size,
                }
            }
        };
        Self {
            dtype,
            context_len,
            num_kv_heads,
            head_dim,
            kv_dim,
            k: make_storage(),
            v: make_storage(),
        }
    }

    #[inline]
    pub fn dtype(&self) -> KvCacheType {
        self.dtype
    }

    /// Exact allocated bytes for both Key and Value buffers of this layer.
    pub fn byte_size(&self) -> usize {
        let side = |s: &CacheStorage| match s {
            CacheStorage::F32(v) => v.len() * 4,
            CacheStorage::F16(v) => v.len() * 2,
            CacheStorage::Q8_0 { scales, quants, .. } => scales.len() * 2 + quants.len(),
        };
        side(&self.k) + side(&self.v)
    }

    /// Stores one token's K and V vectors `[num_kv_heads * head_dim]` at position `pos`.
    #[inline]
    pub fn store(&mut self, pos: usize, k_vec: &[f32], v_vec: &[f32]) -> Result<()> {
        if pos >= self.context_len || k_vec.len() != self.kv_dim || v_vec.len() != self.kv_dim {
            return Err(NyrakError::OutOfBounds {
                context: "LayerKvCache::store",
                index: pos,
                len: self.context_len,
            });
        }
        store_one(&mut self.k, pos, self.num_kv_heads, self.head_dim, k_vec);
        store_one(&mut self.v, pos, self.num_kv_heads, self.head_dim, v_vec);
        Ok(())
    }

    /// Direct raw FP32 K/V slices when storage is `F32` (zero-overhead fast path).
    #[inline]
    pub fn as_f32_slices(&self) -> Option<(&[f32], &[f32])> {
        match (&self.k, &self.v) {
            (CacheStorage::F32(k), CacheStorage::F32(v)) => Some((k.as_slice(), v.as_slice())),
            _ => None,
        }
    }

    /// Computes causal attention over this cache (supports `F32`, `F16`, and `Q8_0`).
    #[allow(clippy::too_many_arguments)]
    pub fn causal_attention(
        &self,
        q: &[f32],
        seq_len: usize,
        num_heads: usize,
        scale: f32,
        softcap: Option<f32>,
        sliding_window: Option<usize>,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        let kv_group = num_heads / self.num_kv_heads;
        let hd = self.head_dim;
        let start_pos = match sliding_window {
            Some(w) if w > 0 && seq_len > w => seq_len - w,
            _ => 0,
        };

        for h in 0..num_heads {
            let q_head = &q[h * hd..(h + 1) * hd];
            let kv_h = h / kv_group;
            let mut max_score = f32::NEG_INFINITY;
            for t in start_pos..seq_len {
                let mut s = dot_cached(&self.k, t, kv_h, self.num_kv_heads, hd, q_head) * scale;
                if let Some(cap) = softcap {
                    s = cap * (s / cap).tanh();
                }
                scores[t] = s;
                if s > max_score {
                    max_score = s;
                }
            }
            let mut sum = 0.0f32;
            for s in &mut scores[start_pos..seq_len] {
                let e = (*s - max_score).exp();
                *s = e;
                sum += e;
            }
            let inv_sum = 1.0 / sum;
            for s in &mut scores[start_pos..seq_len] {
                *s *= inv_sum;
            }
            let out_head = &mut out[h * hd..(h + 1) * hd];
            out_head.fill(0.0);
            for t in start_pos..seq_len {
                let p = scores[t];
                axpy_cached(&self.v, t, kv_h, self.num_kv_heads, hd, p, out_head);
            }
        }
    }
}

#[inline]
fn store_one(
    storage: &mut CacheStorage,
    pos: usize,
    num_kv_heads: usize,
    head_dim: usize,
    src: &[f32],
) {
    let kv_dim = num_kv_heads * head_dim;
    let base = pos * kv_dim;
    match storage {
        CacheStorage::F32(dst) => {
            dst[base..base + kv_dim].copy_from_slice(src);
        }
        CacheStorage::F16(dst) => {
            let slice = &mut dst[base..base + kv_dim];
            for (d, &s) in slice.iter_mut().zip(src.iter()) {
                *d = f32_to_f16(s);
            }
        }
        CacheStorage::Q8_0 {
            scales,
            quants,
            blocks_per_head,
            block_size,
        } => {
            let bs = *block_size;
            let bph = *blocks_per_head;
            for h in 0..num_kv_heads {
                let h_src = &src[h * head_dim..(h + 1) * head_dim];
                let h_dst = &mut quants[base + h * head_dim..base + (h + 1) * head_dim];
                let s_base = (pos * num_kv_heads + h) * bph;
                for b in 0..bph {
                    let start = b * bs;
                    let end = (start + bs).min(head_dim);
                    let mut max_abs = 0.0f32;
                    for &v in &h_src[start..end] {
                        let a = v.abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                    if max_abs == 0.0 {
                        scales[s_base + b] = 0;
                        h_dst[start..end].fill(0);
                    } else {
                        let d = max_abs / 127.0;
                        let inv = 1.0 / d;
                        scales[s_base + b] = f32_to_f16(d);
                        for i in start..end {
                            h_dst[i] = (h_src[i] * inv).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn dot_cached(
    storage: &CacheStorage,
    t: usize,
    kv_h: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_head: &[f32],
) -> f32 {
    let base = (t * num_kv_heads + kv_h) * head_dim;
    match storage {
        CacheStorage::F32(k) => crate::backend::simd::dot_f32_fast(q_head, &k[base..base + head_dim]),
        CacheStorage::F16(k) => {
            let ks = &k[base..base + head_dim];
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let mut i = 0usize;
            while i + 4 <= head_dim {
                a0 += q_head[i] * f16_to_f32(ks[i]);
                a1 += q_head[i + 1] * f16_to_f32(ks[i + 1]);
                a2 += q_head[i + 2] * f16_to_f32(ks[i + 2]);
                a3 += q_head[i + 3] * f16_to_f32(ks[i + 3]);
                i += 4;
            }
            let mut acc = (a0 + a1) + (a2 + a3);
            while i < head_dim {
                acc += q_head[i] * f16_to_f32(ks[i]);
                i += 1;
            }
            acc
        }
        CacheStorage::Q8_0 {
            scales,
            quants,
            blocks_per_head,
            block_size,
        } => {
            let bs = *block_size;
            let bph = *blocks_per_head;
            let s_base = (t * num_kv_heads + kv_h) * bph;
            let qs = &quants[base..base + head_dim];
            let mut total = 0.0f32;
            for b in 0..bph {
                let start = b * bs;
                let end = (start + bs).min(head_dim);
                let d = f16_to_f32(scales[s_base + b]);
                let mut acc = 0.0f32;
                for i in start..end {
                    acc += q_head[i] * (qs[i] as f32);
                }
                total += acc * d;
            }
            total
        }
    }
}

#[inline]
fn axpy_cached(
    storage: &CacheStorage,
    t: usize,
    kv_h: usize,
    num_kv_heads: usize,
    head_dim: usize,
    weight: f32,
    out_head: &mut [f32],
) {
    let base = (t * num_kv_heads + kv_h) * head_dim;
    match storage {
        CacheStorage::F32(v) => {
            let vs = &v[base..base + head_dim];
            for i in 0..head_dim {
                out_head[i] += weight * vs[i];
            }
        }
        CacheStorage::F16(v) => {
            let vs = &v[base..base + head_dim];
            let mut i = 0usize;
            while i + 4 <= head_dim {
                out_head[i] += weight * f16_to_f32(vs[i]);
                out_head[i + 1] += weight * f16_to_f32(vs[i + 1]);
                out_head[i + 2] += weight * f16_to_f32(vs[i + 2]);
                out_head[i + 3] += weight * f16_to_f32(vs[i + 3]);
                i += 4;
            }
            while i < head_dim {
                out_head[i] += weight * f16_to_f32(vs[i]);
                i += 1;
            }
        }
        CacheStorage::Q8_0 {
            scales,
            quants,
            blocks_per_head,
            block_size,
        } => {
            let bs = *block_size;
            let bph = *blocks_per_head;
            let s_base = (t * num_kv_heads + kv_h) * bph;
            let qs = &quants[base..base + head_dim];
            for b in 0..bph {
                let start = b * bs;
                let end = (start + bs).min(head_dim);
                let wd = weight * f16_to_f32(scales[s_base + b]);
                for i in start..end {
                    out_head[i] += wd * (qs[i] as f32);
                }
            }
        }
    }
}
