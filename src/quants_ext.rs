//! Direct-RAM native GGML quantization support for `Q4_1`, `Q2_K`, `Q3_K`, `Q5_K`, and `IQ4_XS`.
//!
//! Stores tensors in their exact packed GGML block bytes (zero RAM bloat vs the `.gguf` file on disk)
//! so HuggingFace `Q4_K_M`, `Q5_K_M`, `Q3_K_M`, `Q2_K`, `Q4_1`, and `IQ4_XS` models load cleanly
//! without inflating weights to FP32.

use crate::backend::simd::dot_f32_fast;
use crate::error::{NyrakError, Result};
use crate::gguf::GgmlType;
use crate::kv_cache::f16_to_f32;
use crate::mmap::MmapBytes;

/// Non-linear 4-bit codebook from GGML `ggml-quants.c` (`kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantizes one GGML `Q4_1` block (32 elems, 20 bytes: `f16 d, f16 m, 16 qs`).
#[inline]
pub fn dequant_block_q4_1(block: &[u8], out: &mut [f32; 32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    for i in 0..16 {
        let b = block[4 + i];
        out[i] = (b & 0x0F) as f32 * d + m;
        out[i + 16] = (b >> 4) as f32 * d + m;
    }
}

/// Dequantizes one GGML `Q2_K` super-block (256 elems, 84 bytes: `16 scales, 64 qs, f16 d, f16 dmin`).
#[inline]
pub fn dequant_block_q2_k(block: &[u8], out: &mut [f32; 256]) {
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = f16_to_f32(u16::from_le_bytes([block[80], block[81]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[82], block[83]]));
    let mut y = 0usize;
    let mut is = 0usize;
    for n in 0..2 {
        let q = &qs[n * 32..(n + 1) * 32];
        for shift in [0u8, 2, 4, 6] {
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0x0F) as f32;
            let ml = dmin * (sc >> 4) as f32;
            for l in 0..16 {
                out[y] = dl * (((q[l] >> shift) & 3) as f32) - ml;
                y += 1;
            }
            let sc2 = scales[is];
            is += 1;
            let dl2 = d * (sc2 & 0x0F) as f32;
            let ml2 = dmin * (sc2 >> 4) as f32;
            for l in 0..16 {
                out[y] = dl2 * (((q[16 + l] >> shift) & 3) as f32) - ml2;
                y += 1;
            }
        }
    }
}

/// Dequantizes one GGML `Q3_K` super-block (256 elems, 110 bytes: `32 hmask, 64 qs, 12 scales, f16 d`).
#[inline]
pub fn dequant_block_q3_k(block: &[u8], out: &mut [f32; 256]) {
    let hmask = &block[0..32];
    let qs = &block[32..96];
    let mut aux = [0u32; 4];
    aux[0] = u32::from_le_bytes([block[96], block[97], block[98], block[99]]);
    aux[1] = u32::from_le_bytes([block[100], block[101], block[102], block[103]]);
    aux[2] = u32::from_le_bytes([block[104], block[105], block[106], block[107]]);
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let mut scales = [0i8; 16];
    for i in 0..4 {
        let bytes = aux[i].to_le_bytes();
        for j in 0..4 {
            scales[i * 4 + j] = bytes[j] as i8;
        }
    }

    let d_all = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));
    let mut y = 0usize;
    let mut is = 0usize;
    let mut m: u8 = 1;
    for n in 0..2 {
        let q = &qs[n * 32..(n + 1) * 32];
        for shift in [0u8, 2, 4, 6] {
            let dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let low = ((q[l] >> shift) & 3) as i32;
                let sub = if (hmask[l] & m) != 0 { 0 } else { 4 };
                out[y] = dl * (low - sub) as f32;
                y += 1;
            }
            let dl2 = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let low = ((q[16 + l] >> shift) & 3) as i32;
                let sub = if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                out[y] = dl2 * (low - sub) as f32;
                y += 1;
            }
            m <<= 1;
        }
    }
}

/// Dequantizes one GGML `Q5_K` super-block (256 elems, 176 bytes: `f16 d, f16 dmin, 12 scales, 32 qh, 128 qs`).
#[inline]
pub fn dequant_block_q5_k(block: &[u8], out: &mut [f32; 256]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let sc = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];

    let mut y = 0usize;
    let mut is = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for j in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, sc);
        let d1 = d * sc1 as f32;
        let min1 = dmin * m1 as f32;
        let (sc2, m2) = get_scale_min_k4(is + 1, sc);
        let d2 = d * sc2 as f32;
        let min2 = dmin * m2 as f32;
        let ql = &qs[j * 32..(j + 1) * 32];
        for l in 0..32 {
            let hi = if (qh[l] & u1) != 0 { 16u8 } else { 0 };
            out[y] = d1 * ((ql[l] & 0x0F) + hi) as f32 - min1;
            y += 1;
        }
        for l in 0..32 {
            let hi = if (qh[l] & u2) != 0 { 16u8 } else { 0 };
            out[y] = d2 * ((ql[l] >> 4) + hi) as f32 - min2;
            y += 1;
        }
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// Dequantizes one GGML `IQ4_XS` super-block (256 elems, 136 bytes: `f16 d, u16 scales_h, 4 scales_l, 128 qs`).
#[inline]
pub fn dequant_block_iq4_xs(block: &[u8], out: &mut [f32; 256]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs = &block[8..136];

    for ib in 0..8 {
        let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16)
            | (((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls as i32 - 32) as f32;
        let q = &qs[ib * 16..(ib + 1) * 16];
        let o = &mut out[ib * 32..(ib + 1) * 32];
        for j in 0..16 {
            let b = q[j];
            o[j] = dl * KVALUES_IQ4NL[(b & 0x0F) as usize] as f32;
            o[j + 16] = dl * KVALUES_IQ4NL[(b >> 4) as usize] as f32;
        }
    }
}

/// Backing bytes for zero-copy packed GGML tensors (OS `mmap` slice or owned `Vec<u8>`).
#[derive(Debug, Clone)]
enum ExtStorage {
    Owned(Vec<u8>),
    Mapped {
        mmap: MmapBytes,
        start: usize,
        len: usize,
    },
}

impl ExtStorage {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Mapped { mmap, start, len } => &mmap.as_slice()[*start..*start + *len],
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Owned(v) => v.len(),
            Self::Mapped { len, .. } => *len,
        }
    }
}

/// Direct packed-bytes quantized weight matrix for `Q4_1`, `Q2_K`, `Q3_K`, `Q5_K`, and `IQ4_XS`.
///
/// Backed directly by OS `mmap` pages when loaded from disk (zero heap copy, zero FP32 bloat).
#[derive(Debug, Clone)]
pub struct ExtQuantMatrix {
    dtype: GgmlType,
    rows: usize,
    cols: usize,
    block_elems: usize,
    block_bytes: usize,
    data: ExtStorage,
}

impl ExtQuantMatrix {
    pub fn from_raw_bytes(
        dtype: GgmlType,
        raw: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let (block_elems, block_bytes) = Self::validate(dtype, raw.len(), rows, cols)?;
        Ok(Self {
            dtype,
            rows,
            cols,
            block_elems,
            block_bytes,
            data: ExtStorage::Owned(raw.to_vec()),
        })
    }

    /// Zero-copy view directly over an OS memory-mapped GGUF tensor slice.
    pub fn from_mmap_slice(
        dtype: GgmlType,
        mmap: MmapBytes,
        start: usize,
        len: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let (block_elems, block_bytes) = Self::validate(dtype, len, rows, cols)?;
        let end = start.checked_add(len).ok_or_else(|| NyrakError::InvalidData {
            context: "ExtQuantMatrix::from_mmap_slice",
            message: "mmap slice range overflow".to_string(),
        })?;
        if end > mmap.len() {
            return Err(NyrakError::OutOfBounds {
                context: "ExtQuantMatrix::from_mmap_slice",
                index: end,
                len: mmap.len(),
            });
        }
        Ok(Self {
            dtype,
            rows,
            cols,
            block_elems,
            block_bytes,
            data: ExtStorage::Mapped { mmap, start, len },
        })
    }

    fn validate(dtype: GgmlType, byte_len: usize, rows: usize, cols: usize) -> Result<(usize, usize)> {
        if !Self::supports(dtype) {
            return Err(NyrakError::Unsupported("unsupported extended quant type"));
        }
        let (block_elems, block_bytes) = dtype.block_layout().ok_or(NyrakError::Unsupported(
            "unknown block layout for extended quant type",
        ))?;
        if cols == 0 || cols % block_elems != 0 {
            return Err(NyrakError::InvalidData {
                context: "ExtQuantMatrix::validate",
                message: format!("cols ({cols}) must be a multiple of {block_elems} for {dtype:?}"),
            });
        }
        let expected = rows
            .checked_mul(cols / block_elems)
            .and_then(|v| v.checked_mul(block_bytes))
            .ok_or_else(|| NyrakError::InvalidData {
                context: "ExtQuantMatrix::validate",
                message: format!("byte size overflow for {dtype:?} [{rows}, {cols}]"),
            })?;
        if byte_len != expected {
            return Err(NyrakError::ShapeMismatch {
                context: "ExtQuantMatrix::validate",
                expected: format!("{expected} bytes for {dtype:?} [{rows}, {cols}]"),
                got: format!("{byte_len} bytes"),
            });
        }
        Ok((block_elems, block_bytes))
    }

    #[inline]
    pub fn is_mapped(&self) -> bool {
        matches!(self.data, ExtStorage::Mapped { .. })
    }

    #[inline]
    pub fn supports(dtype: GgmlType) -> bool {
        matches!(
            dtype,
            GgmlType::Q4_1 | GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q5K | GgmlType::Iq4Xs
        )
    }

    #[inline]
    pub fn dtype(&self) -> GgmlType {
        self.dtype
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn byte_size(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        (self.cols / self.block_elems) * self.block_bytes
    }

    /// Dequantizes a single row into `out[0..cols]`.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.rows || out.len() != self.cols {
            return Err(NyrakError::OutOfBounds {
                context: "ExtQuantMatrix::dequantize_row",
                index: row,
                len: self.rows,
            });
        }
        let rb = self.row_bytes();
        let src = &self.data.as_slice()[row * rb..(row + 1) * rb];
        match self.dtype {
            GgmlType::Q4_1 => {
                for (b, chunk) in src.chunks_exact(20).enumerate() {
                    let dst = <&mut [f32; 32]>::try_from(&mut out[b * 32..(b + 1) * 32]).unwrap();
                    dequant_block_q4_1(chunk, dst);
                }
            }
            GgmlType::Q2K => {
                for (b, chunk) in src.chunks_exact(84).enumerate() {
                    let dst =
                        <&mut [f32; 256]>::try_from(&mut out[b * 256..(b + 1) * 256]).unwrap();
                    dequant_block_q2_k(chunk, dst);
                }
            }
            GgmlType::Q3K => {
                for (b, chunk) in src.chunks_exact(110).enumerate() {
                    let dst =
                        <&mut [f32; 256]>::try_from(&mut out[b * 256..(b + 1) * 256]).unwrap();
                    dequant_block_q3_k(chunk, dst);
                }
            }
            GgmlType::Q5K => {
                for (b, chunk) in src.chunks_exact(176).enumerate() {
                    let dst =
                        <&mut [f32; 256]>::try_from(&mut out[b * 256..(b + 1) * 256]).unwrap();
                    dequant_block_q5_k(chunk, dst);
                }
            }
            GgmlType::Iq4Xs => {
                for (b, chunk) in src.chunks_exact(136).enumerate() {
                    let dst =
                        <&mut [f32; 256]>::try_from(&mut out[b * 256..(b + 1) * 256]).unwrap();
                    dequant_block_iq4_xs(chunk, dst);
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Computes `dot(row, x)` by decoding one stack-local block at a time (zero heap allocations).
    #[inline]
    pub fn dot_row_f32(&self, row: usize, x: &[f32]) -> f32 {
        let rb = self.row_bytes();
        let src = &self.data.as_slice()[row * rb..(row + 1) * rb];
        let mut acc = 0.0f32;
        match self.dtype {
            GgmlType::Q4_1 => {
                let mut tmp = [0.0f32; 32];
                for (b, chunk) in src.chunks_exact(20).enumerate() {
                    dequant_block_q4_1(chunk, &mut tmp);
                    acc += dot_f32_fast(&tmp, &x[b * 32..(b + 1) * 32]);
                }
            }
            GgmlType::Q2K => {
                let mut tmp = [0.0f32; 256];
                for (b, chunk) in src.chunks_exact(84).enumerate() {
                    dequant_block_q2_k(chunk, &mut tmp);
                    acc += dot_f32_fast(&tmp, &x[b * 256..(b + 1) * 256]);
                }
            }
            GgmlType::Q3K => {
                let mut tmp = [0.0f32; 256];
                for (b, chunk) in src.chunks_exact(110).enumerate() {
                    dequant_block_q3_k(chunk, &mut tmp);
                    acc += dot_f32_fast(&tmp, &x[b * 256..(b + 1) * 256]);
                }
            }
            GgmlType::Q5K => {
                let mut tmp = [0.0f32; 256];
                for (b, chunk) in src.chunks_exact(176).enumerate() {
                    dequant_block_q5_k(chunk, &mut tmp);
                    acc += dot_f32_fast(&tmp, &x[b * 256..(b + 1) * 256]);
                }
            }
            GgmlType::Iq4Xs => {
                let mut tmp = [0.0f32; 256];
                for (b, chunk) in src.chunks_exact(136).enumerate() {
                    dequant_block_iq4_xs(chunk, &mut tmp);
                    acc += dot_f32_fast(&tmp, &x[b * 256..(b + 1) * 256]);
                }
            }
            _ => unreachable!(),
        }
        acc
    }
}
