use crate::backend::simd::{
    dot_2rows_q4_0_q8_0, dot_2rows_q4_0_q8_0_unsigned, dot_2rows_q4_k_q8_0, dot_2rows_q6_k_q8_0,
    dot_2rows_q8_0_q8_0, dot_4rows_q4_0_q8_0_unsigned, dot_4rows_q8_0_q8_0, dot_q4_0_f32_fast,
    dot_q8_0_f32_fast, dot_row_q4_0_q8_0, dot_row_q4_0_q8_0_unsigned, dot_row_q4_k_q8_0,
    dot_row_q6_k_q8_0, dot_row_q8_0_q8_0, quantize_q8_0_with_sums_fast,
};
use crate::error::{NyrakError, Result};

/// Block size for symmetric INT8 (`Q8_0`) quantization.
pub const Q8_0_BLOCK_SIZE: usize = 32;

/// Block size for symmetric 4-bit (`Q4_0`) quantization.
pub const Q4_0_BLOCK_SIZE: usize = 32;

/// Super-block size for GGML K-quants (`Q4_K`, `Q6_K`).
pub const QK_K: usize = 256;

/// Quantizes an FP32 activation slice into `Q8_0Block`s (reused across all rows of a matvec).
#[inline]
pub fn quantize_f32_to_q8_0(x: &[f32], out: &mut Vec<Q8_0Block>) -> Result<()> {
    if x.is_empty() || x.len() % Q8_0_BLOCK_SIZE != 0 {
        return Err(NyrakError::InvalidData {
            context: "quantize_f32_to_q8_0",
            message: format!(
                "activation len ({}) must be a positive multiple of {Q8_0_BLOCK_SIZE}",
                x.len()
            ),
        });
    }
    let nb = x.len() / Q8_0_BLOCK_SIZE;
    out.clear();
    out.reserve(nb);
    let mut sums = Vec::with_capacity(nb);
    quantize_q8_0_with_sums_fast(x, out, &mut sums);
    Ok(())
}

/// Quantizes FP32 activations into `Q8_0Block`s and precomputes per-block `i32` sums in one AVX2 pass.
#[inline]
pub fn quantize_f32_to_q8_0_with_sums(
    x: &[f32],
    out: &mut Vec<Q8_0Block>,
    sums: &mut Vec<i32>,
) -> Result<()> {
    if x.is_empty() || x.len() % Q8_0_BLOCK_SIZE != 0 {
        return Err(NyrakError::InvalidData {
            context: "quantize_f32_to_q8_0_with_sums",
            message: format!(
                "activation len ({}) must be a positive multiple of {Q8_0_BLOCK_SIZE}",
                x.len()
            ),
        });
    }
    quantize_q8_0_with_sums_fast(x, out, sums);
    Ok(())
}

/// One symmetric 4-bit (`Q4_0`) block representing 32 values packed into 16 bytes + FP32 scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q4_0Block {
    pub scale: f32,
    pub qs: [u8; Q4_0_BLOCK_SIZE / 2],
}

impl Q4_0Block {
    #[inline]
    pub fn from_f32(values: &[f32; Q4_0_BLOCK_SIZE]) -> Self {
        let mut max_abs = 0.0f32;
        for &v in values {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0.0 {
            return Self {
                scale: 0.0,
                qs: [0x88; Q4_0_BLOCK_SIZE / 2],
            };
        }
        let scale = max_abs / 7.0;
        let inv_scale = 1.0 / scale;
        let mut qs = [0u8; Q4_0_BLOCK_SIZE / 2];
        for i in 0..16 {
            let lo = ((values[i] * inv_scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
            let hi = ((values[i + 16] * inv_scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
            qs[i] = (lo & 0x0F) | ((hi & 0x0F) << 4);
        }
        Self { scale, qs }
    }

    #[inline]
    pub fn to_f32(&self, out: &mut [f32; Q4_0_BLOCK_SIZE]) {
        for i in 0..16 {
            let b = self.qs[i];
            let lo = ((b & 0x0F) as i32) - 8;
            let hi = ((b >> 4) as i32) - 8;
            out[i] = lo as f32 * self.scale;
            out[i + 16] = hi as f32 * self.scale;
        }
    }

    #[inline]
    pub fn dot_f32(&self, x: &[f32; Q4_0_BLOCK_SIZE]) -> f32 {
        dot_q4_0_f32_fast(&self.qs, x, self.scale)
    }
}

/// Row-major `Q4_0` quantized matrix `[rows, cols]` where `cols % 32 == 0`.
#[derive(Debug, Clone)]
pub struct Q4_0Matrix {
    rows: usize,
    cols: usize,
    blocks: Vec<Q4_0Block>,
}

impl Q4_0Matrix {
    pub fn from_f32(data: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if cols == 0 || cols % Q4_0_BLOCK_SIZE != 0 {
            return Err(NyrakError::InvalidData {
                context: "Q4_0Matrix::from_f32",
                message: format!("cols ({cols}) must be a positive multiple of {Q4_0_BLOCK_SIZE}"),
            });
        }
        let expected = rows.checked_mul(cols).ok_or_else(|| NyrakError::InvalidData {
            context: "Q4_0Matrix::from_f32",
            message: "matrix dimensions overflow".to_string(),
        })?;
        if data.len() != expected {
            return Err(NyrakError::ShapeMismatch {
                context: "Q4_0Matrix::from_f32",
                expected: format!("{expected} elements for [{rows}, {cols}]"),
                got: format!("{} elements", data.len()),
            });
        }
        let mut blocks = Vec::with_capacity(expected / Q4_0_BLOCK_SIZE);
        for chunk in data.chunks_exact(Q4_0_BLOCK_SIZE) {
            let arr: &[f32; Q4_0_BLOCK_SIZE] = chunk.try_into().expect("chunk size is 32");
            blocks.push(Q4_0Block::from_f32(arr));
        }
        Ok(Self { rows, cols, blocks })
    }

    pub fn from_blocks(rows: usize, cols: usize, blocks: Vec<Q4_0Block>) -> Result<Self> {
        if cols == 0 || cols % Q4_0_BLOCK_SIZE != 0 {
            return Err(NyrakError::InvalidData {
                context: "Q4_0Matrix::from_blocks",
                message: format!("cols ({cols}) must be a positive multiple of {Q4_0_BLOCK_SIZE}"),
            });
        }
        let expected_blocks = rows
            .checked_mul(cols / Q4_0_BLOCK_SIZE)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "Q4_0Matrix::from_blocks",
                message: "matrix dimensions overflow".to_string(),
            })?;
        if blocks.len() != expected_blocks {
            return Err(NyrakError::ShapeMismatch {
                context: "Q4_0Matrix::from_blocks",
                expected: format!("{expected_blocks} blocks for [{rows}, {cols}]"),
                got: format!("{} blocks", blocks.len()),
            });
        }
        Ok(Self { rows, cols, blocks })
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
    pub fn blocks_per_row(&self) -> usize {
        self.cols / Q4_0_BLOCK_SIZE
    }

    #[inline]
    pub fn row_blocks(&self, row: usize) -> &[Q4_0Block] {
        let bpr = self.blocks_per_row();
        let start = row * bpr;
        &self.blocks[start..start + bpr]
    }

    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.rows {
            return Err(NyrakError::OutOfBounds {
                context: "Q4_0Matrix::dequantize_row",
                index: row,
                len: self.rows,
            });
        }
        if out.len() != self.cols {
            return Err(NyrakError::ShapeMismatch {
                context: "Q4_0Matrix::dequantize_row",
                expected: format!("out len {}", self.cols),
                got: format!("out len {}", out.len()),
            });
        }
        let mut tmp = [0.0f32; Q4_0_BLOCK_SIZE];
        for (b_idx, block) in self.row_blocks(row).iter().enumerate() {
            block.to_f32(&mut tmp);
            let off = b_idx * Q4_0_BLOCK_SIZE;
            out[off..off + Q4_0_BLOCK_SIZE].copy_from_slice(&tmp);
        }
        Ok(())
    }

    pub fn byte_size(&self) -> usize {
        self.blocks.len() * (4 + Q4_0_BLOCK_SIZE / 2)
    }

    #[inline]
    pub fn dot_row_preq(&self, row: usize, x_q8: &[Q8_0Block], x_sums: &[i32]) -> f32 {
        let bpr = self.blocks_per_row();
        let s = row * bpr;
        dot_row_q4_0_q8_0_unsigned(&self.blocks[s..s + bpr], x_q8, x_sums)
    }

    #[inline]
    pub fn dot_4rows_preq(
        &self,
        row: usize,
        x_q8: &[Q8_0Block],
        x_sums: &[i32],
    ) -> (f32, f32, f32, f32) {
        let bpr = self.blocks_per_row();
        let s = row * bpr;
        dot_4rows_q4_0_q8_0_unsigned(
            &self.blocks[s..s + bpr],
            &self.blocks[s + bpr..s + 2 * bpr],
            &self.blocks[s + 2 * bpr..s + 3 * bpr],
            &self.blocks[s + 3 * bpr..s + 4 * bpr],
            x_q8,
            x_sums,
        )
    }
}

/// Computes `y = W * x` using unsigned `Q4_0 × Q8_0` 4-row tiled AVX2 integer dot products.
pub fn matvec_q4_0_range_fast(
    w: &Q4_0Matrix,
    x_q8: &[Q8_0Block],
    x_sums: &[i32],
    row_start: usize,
    y_out: &mut [f32],
) {
    let bpr = w.blocks_per_row();
    let mut r = 0usize;
    let count = y_out.len();
    while r + 4 <= count {
        let s0 = (row_start + r) * bpr;
        let (v0, v1, v2, v3) = dot_4rows_q4_0_q8_0_unsigned(
            &w.blocks[s0..s0 + bpr],
            &w.blocks[s0 + bpr..s0 + 2 * bpr],
            &w.blocks[s0 + 2 * bpr..s0 + 3 * bpr],
            &w.blocks[s0 + 3 * bpr..s0 + 4 * bpr],
            x_q8,
            x_sums,
        );
        y_out[r] = v0;
        y_out[r + 1] = v1;
        y_out[r + 2] = v2;
        y_out[r + 3] = v3;
        r += 4;
    }
    if r + 2 <= count {
        let s0 = (row_start + r) * bpr;
        let (v0, v1) = dot_2rows_q4_0_q8_0_unsigned(
            &w.blocks[s0..s0 + bpr],
            &w.blocks[s0 + bpr..s0 + 2 * bpr],
            x_q8,
            x_sums,
        );
        y_out[r] = v0;
        y_out[r + 1] = v1;
        r += 2;
    }
    if r < count {
        let s0 = (row_start + r) * bpr;
        y_out[r] = dot_row_q4_0_q8_0_unsigned(&w.blocks[s0..s0 + bpr], x_q8, x_sums);
    }
}

/// Computes `y = W * x` using `Q8_0`-quantized activations + 2-row tiled AVX2 integer dot products.
pub fn matvec_q4_0_range(w: &Q4_0Matrix, x_q8: &[Q8_0Block], row_start: usize, y_out: &mut [f32]) {
    let bpr = w.blocks_per_row();
    let mut r = 0usize;
    let count = y_out.len();
    while r + 2 <= count {
        let s0 = (row_start + r) * bpr;
        let s1 = s0 + bpr;
        let (v0, v1) = dot_2rows_q4_0_q8_0(
            &w.blocks[s0..s0 + bpr],
            &w.blocks[s1..s1 + bpr],
            x_q8,
        );
        y_out[r] = v0;
        y_out[r + 1] = v1;
        r += 2;
    }
    if r < count {
        let s0 = (row_start + r) * bpr;
        y_out[r] = dot_row_q4_0_q8_0(&w.blocks[s0..s0 + bpr], x_q8);
    }
}

/// Computes `y = W * x` where `W` is `Q4_0` `[rows, cols]` and `x` is FP32 `[cols]`.
pub fn matvec_q4_0(w: &Q4_0Matrix, x: &[f32], y: &mut [f32]) -> Result<()> {
    if x.len() != w.cols() || y.len() != w.rows() {
        return Err(NyrakError::ShapeMismatch {
            context: "matvec_q4_0",
            expected: format!("x len {}, y len {}", w.cols(), w.rows()),
            got: format!("x len {}, y len {}", x.len(), y.len()),
        });
    }
    let mut x_q8 = Vec::with_capacity(x.len() / Q8_0_BLOCK_SIZE);
    quantize_f32_to_q8_0(x, &mut x_q8)?;
    matvec_q4_0_range(w, &x_q8, 0, y);
    Ok(())
}

/// One symmetric INT8 quantization block representing 32 FP32 values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q8_0Block {
    pub scale: f32,
    pub q: [i8; Q8_0_BLOCK_SIZE],
}

impl Q8_0Block {
    #[inline]
    pub fn from_f32(values: &[f32; Q8_0_BLOCK_SIZE]) -> Self {
        let mut max_abs = 0.0f32;
        for &v in values {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0.0 {
            return Self {
                scale: 0.0,
                q: [0; Q8_0_BLOCK_SIZE],
            };
        }
        let scale = max_abs / 127.0;
        let inv_scale = 1.0 / scale;
        let mut q = [0i8; Q8_0_BLOCK_SIZE];
        for i in 0..Q8_0_BLOCK_SIZE {
            q[i] = (values[i] * inv_scale).round().clamp(-127.0, 127.0) as i8;
        }
        Self { scale, q }
    }

    #[inline]
    pub fn to_f32(&self, out: &mut [f32; Q8_0_BLOCK_SIZE]) {
        for i in 0..Q8_0_BLOCK_SIZE {
            out[i] = self.q[i] as f32 * self.scale;
        }
    }

    #[inline]
    pub fn dot_f32(&self, x: &[f32; Q8_0_BLOCK_SIZE]) -> f32 {
        dot_q8_0_f32_fast(&self.q, x, self.scale)
    }
}

/// Row-major `Q8_0` quantized matrix `[rows, cols]` where `cols % 32 == 0`.
#[derive(Debug, Clone)]
pub struct Q8_0Matrix {
    rows: usize,
    cols: usize,
    blocks: Vec<Q8_0Block>,
}

impl Q8_0Matrix {
    pub fn from_f32(data: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if cols == 0 || cols % Q8_0_BLOCK_SIZE != 0 {
            return Err(NyrakError::InvalidData {
                context: "Q8_0Matrix::from_f32",
                message: format!("cols ({cols}) must be a positive multiple of {Q8_0_BLOCK_SIZE}"),
            });
        }
        let expected = rows.checked_mul(cols).ok_or_else(|| NyrakError::InvalidData {
            context: "Q8_0Matrix::from_f32",
            message: "matrix dimensions overflow".to_string(),
        })?;
        if data.len() != expected {
            return Err(NyrakError::ShapeMismatch {
                context: "Q8_0Matrix::from_f32",
                expected: format!("{expected} elements for [{rows}, {cols}]"),
                got: format!("{} elements", data.len()),
            });
        }
        let mut blocks = Vec::with_capacity(expected / Q8_0_BLOCK_SIZE);
        for chunk in data.chunks_exact(Q8_0_BLOCK_SIZE) {
            let arr: &[f32; Q8_0_BLOCK_SIZE] = chunk.try_into().expect("chunk size is 32");
            blocks.push(Q8_0Block::from_f32(arr));
        }
        Ok(Self { rows, cols, blocks })
    }

    pub fn from_blocks(rows: usize, cols: usize, blocks: Vec<Q8_0Block>) -> Result<Self> {
        if cols == 0 || cols % Q8_0_BLOCK_SIZE != 0 {
            return Err(NyrakError::InvalidData {
                context: "Q8_0Matrix::from_blocks",
                message: format!("cols ({cols}) must be a positive multiple of {Q8_0_BLOCK_SIZE}"),
            });
        }
        let expected_blocks = rows
            .checked_mul(cols / Q8_0_BLOCK_SIZE)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "Q8_0Matrix::from_blocks",
                message: "matrix dimensions overflow".to_string(),
            })?;
        if blocks.len() != expected_blocks {
            return Err(NyrakError::ShapeMismatch {
                context: "Q8_0Matrix::from_blocks",
                expected: format!("{expected_blocks} blocks for [{rows}, {cols}]"),
                got: format!("{} blocks", blocks.len()),
            });
        }
        Ok(Self { rows, cols, blocks })
    }

    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.rows {
            return Err(NyrakError::OutOfBounds {
                context: "Q8_0Matrix::dequantize_row",
                index: row,
                len: self.rows,
            });
        }
        if out.len() != self.cols {
            return Err(NyrakError::ShapeMismatch {
                context: "Q8_0Matrix::dequantize_row",
                expected: format!("out len {}", self.cols),
                got: format!("out len {}", out.len()),
            });
        }
        let mut tmp = [0.0f32; Q8_0_BLOCK_SIZE];
        for (b_idx, block) in self.row_blocks(row).iter().enumerate() {
            block.to_f32(&mut tmp);
            let off = b_idx * Q8_0_BLOCK_SIZE;
            out[off..off + Q8_0_BLOCK_SIZE].copy_from_slice(&tmp);
        }
        Ok(())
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
    pub fn blocks_per_row(&self) -> usize {
        self.cols / Q8_0_BLOCK_SIZE
    }

    #[inline]
    pub fn row_blocks(&self, row: usize) -> &[Q8_0Block] {
        let bpr = self.blocks_per_row();
        let start = row * bpr;
        &self.blocks[start..start + bpr]
    }

    pub fn byte_size(&self) -> usize {
        self.blocks.len() * (4 + Q8_0_BLOCK_SIZE)
    }

    #[inline]
    pub fn dot_row_preq(&self, row: usize, x_q8: &[Q8_0Block]) -> f32 {
        let bpr = self.blocks_per_row();
        let s = row * bpr;
        dot_row_q8_0_q8_0(&self.blocks[s..s + bpr], x_q8)
    }

    #[inline]
    pub fn dot_4rows_preq(&self, row: usize, x_q8: &[Q8_0Block]) -> (f32, f32, f32, f32) {
        let bpr = self.blocks_per_row();
        let s = row * bpr;
        dot_4rows_q8_0_q8_0(
            &self.blocks[s..s + bpr],
            &self.blocks[s + bpr..s + 2 * bpr],
            &self.blocks[s + 2 * bpr..s + 3 * bpr],
            &self.blocks[s + 3 * bpr..s + 4 * bpr],
            x_q8,
        )
    }
}

/// Computes `y = W * x` using `Q8_0`-quantized activations + 4-row tiled AVX2 integer dot products.
pub fn matvec_q8_0_range(w: &Q8_0Matrix, x_q8: &[Q8_0Block], row_start: usize, y_out: &mut [f32]) {
    let bpr = w.blocks_per_row();
    let mut r = 0usize;
    let count = y_out.len();
    while r + 4 <= count {
        let s0 = (row_start + r) * bpr;
        let (v0, v1, v2, v3) = dot_4rows_q8_0_q8_0(
            &w.blocks[s0..s0 + bpr],
            &w.blocks[s0 + bpr..s0 + 2 * bpr],
            &w.blocks[s0 + 2 * bpr..s0 + 3 * bpr],
            &w.blocks[s0 + 3 * bpr..s0 + 4 * bpr],
            x_q8,
        );
        y_out[r] = v0;
        y_out[r + 1] = v1;
        y_out[r + 2] = v2;
        y_out[r + 3] = v3;
        r += 4;
    }
    if r + 2 <= count {
        let s0 = (row_start + r) * bpr;
        let (v0, v1) = dot_2rows_q8_0_q8_0(
            &w.blocks[s0..s0 + bpr],
            &w.blocks[s0 + bpr..s0 + 2 * bpr],
            x_q8,
        );
        y_out[r] = v0;
        y_out[r + 1] = v1;
        r += 2;
    }
    if r < count {
        let s0 = (row_start + r) * bpr;
        y_out[r] = dot_row_q8_0_q8_0(&w.blocks[s0..s0 + bpr], x_q8);
    }
}

/// Computes `y = W * x` where `W` is `Q8_0` `[rows, cols]` and `x` is FP32 `[cols]`.
pub fn matvec_q8_0(w: &Q8_0Matrix, x: &[f32], y: &mut [f32]) -> Result<()> {
    if x.len() != w.cols() || y.len() != w.rows() {
        return Err(NyrakError::ShapeMismatch {
            context: "matvec_q8_0",
            expected: format!("x len {}, y len {}", w.cols(), w.rows()),
            got: format!("x len {}, y len {}", x.len(), y.len()),
        });
    }
    let mut x_q8 = Vec::with_capacity(x.len() / Q8_0_BLOCK_SIZE);
    quantize_f32_to_q8_0(x, &mut x_q8)?;
    matvec_q8_0_range(w, &x_q8, 0, y);
    Ok(())
}

/// One GGML `Q4_K` super-block representing 256 quantized weights (zero FP32 expansion).
#[derive(Debug, Clone, Copy)]
pub struct Q4KBlock {
    pub d: f32,
    pub dmin: f32,
    pub scales: [u8; 12],
    pub qs: [u8; 128],
}

impl Q4KBlock {
    pub fn to_f32(&self, out: &mut [f32; QK_K]) {
        let get_sm = |j: usize| -> (u8, u8) {
            if j < 4 {
                (self.scales[j] & 63, self.scales[j + 4] & 63)
            } else {
                (
                    (self.scales[j + 4] & 0x0F) | ((self.scales[j - 4] >> 6) << 4),
                    (self.scales[j + 4] >> 4) | ((self.scales[j] >> 6) << 4),
                )
            }
        };
        let mut out_pos = 0usize;
        let mut is = 0usize;
        for j in 0..4 {
            let (sc1, m1) = get_sm(is);
            let (sc2, m2) = get_sm(is + 1);
            let d1 = self.d * sc1 as f32;
            let min1 = self.dmin * m1 as f32;
            let d2 = self.d * sc2 as f32;
            let min2 = self.dmin * m2 as f32;
            let qslice = &self.qs[j * 32..(j + 1) * 32];
            for &b in qslice {
                out[out_pos] = d1 * (b & 0x0F) as f32 - min1;
                out_pos += 1;
            }
            for &b in qslice {
                out[out_pos] = d2 * (b >> 4) as f32 - min2;
                out_pos += 1;
            }
            is += 2;
        }
    }
}

/// Row-major `Q4_K` quantized matrix `[rows, cols]` where `cols % 256 == 0`.
#[derive(Debug, Clone)]
pub struct Q4KMatrix {
    rows: usize,
    cols: usize,
    blocks: Vec<Q4KBlock>,
}

impl Q4KMatrix {
    pub fn from_blocks(rows: usize, cols: usize, blocks: Vec<Q4KBlock>) -> Result<Self> {
        if cols == 0 || cols % QK_K != 0 {
            return Err(NyrakError::InvalidData {
                context: "Q4KMatrix::from_blocks",
                message: format!("cols ({cols}) must be a positive multiple of {QK_K}"),
            });
        }
        let expected = rows
            .checked_mul(cols / QK_K)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "Q4KMatrix::from_blocks",
                message: "matrix dimensions overflow".to_string(),
            })?;
        if blocks.len() != expected {
            return Err(NyrakError::ShapeMismatch {
                context: "Q4KMatrix::from_blocks",
                expected: format!("{expected} super-blocks for [{rows}, {cols}]"),
                got: format!("{} super-blocks", blocks.len()),
            });
        }
        Ok(Self { rows, cols, blocks })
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
    pub fn blocks_per_row(&self) -> usize {
        self.cols / QK_K
    }

    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.rows {
            return Err(NyrakError::OutOfBounds {
                context: "Q4KMatrix::dequantize_row",
                index: row,
                len: self.rows,
            });
        }
        if out.len() != self.cols {
            return Err(NyrakError::ShapeMismatch {
                context: "Q4KMatrix::dequantize_row",
                expected: format!("out len {}", self.cols),
                got: format!("out len {}", out.len()),
            });
        }
        let bpr = self.blocks_per_row();
        let start = row * bpr;
        let mut tmp = [0.0f32; QK_K];
        for (i, block) in self.blocks[start..start + bpr].iter().enumerate() {
            block.to_f32(&mut tmp);
            out[i * QK_K..(i + 1) * QK_K].copy_from_slice(&tmp);
        }
        Ok(())
    }

    /// Packed byte footprint (2*4 scales + 12 scale bytes + 128 qs bytes ≈ 148 B/block).
    pub fn byte_size(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<Q4KBlock>()
    }

    #[inline]
    pub fn dot_row_preq(&self, row: usize, x_q8: &[Q8_0Block]) -> f32 {
        let bpr = self.blocks_per_row();
        let s = row * bpr;
        dot_row_q4_k_q8_0(&self.blocks[s..s + bpr], x_q8)
    }

    #[inline]
    pub fn dot_2rows_preq(&self, row: usize, x_q8: &[Q8_0Block], x_sums: &[i32]) -> (f32, f32) {
        let bpr = self.blocks_per_row();
        let s = row * bpr;
        dot_2rows_q4_k_q8_0(
            &self.blocks[s..s + bpr],
            &self.blocks[s + bpr..s + 2 * bpr],
            x_q8,
            x_sums,
        )
    }
}

/// Computes `y = W * x` using 2-row tiled `Q4_K × Q8_0` with precomputed `x_sums`.
pub fn matvec_q4_k_range_fast(
    w: &Q4KMatrix,
    x_q8: &[Q8_0Block],
    x_sums: &[i32],
    row_start: usize,
    y_out: &mut [f32],
) {
    let bpr = w.blocks_per_row();
    let mut r = 0usize;
    let count = y_out.len();
    while r + 2 <= count {
        let s0 = (row_start + r) * bpr;
        let (v0, v1) = dot_2rows_q4_k_q8_0(
            &w.blocks[s0..s0 + bpr],
            &w.blocks[s0 + bpr..s0 + 2 * bpr],
            x_q8,
            x_sums,
        );
        y_out[r] = v0;
        y_out[r + 1] = v1;
        r += 2;
    }
    if r < count {
        let s0 = (row_start + r) * bpr;
        y_out[r] = dot_row_q4_k_q8_0(&w.blocks[s0..s0 + bpr], x_q8);
    }
}

pub fn matvec_q4_k_range(w: &Q4KMatrix, x_q8: &[Q8_0Block], row_start: usize, y_out: &mut [f32]) {
    let bpr = w.blocks_per_row();
    for (r, out_val) in y_out.iter_mut().enumerate() {
        let start = (row_start + r) * bpr;
        *out_val = dot_row_q4_k_q8_0(&w.blocks[start..start + bpr], x_q8);
    }
}

pub fn matvec_q4_k(w: &Q4KMatrix, x: &[f32], y: &mut [f32]) -> Result<()> {
    if x.len() != w.cols() || y.len() != w.rows() {
        return Err(NyrakError::ShapeMismatch {
            context: "matvec_q4_k",
            expected: format!("x len {}, y len {}", w.cols(), w.rows()),
            got: format!("x len {}, y len {}", x.len(), y.len()),
        });
    }
    let mut x_q8 = Vec::with_capacity(x.len() / Q8_0_BLOCK_SIZE);
    quantize_f32_to_q8_0(x, &mut x_q8)?;
    matvec_q4_k_range(w, &x_q8, 0, y);
    Ok(())
}

/// One GGML `Q6_K` super-block representing 256 quantized weights (zero FP32 expansion).
#[derive(Debug, Clone, Copy)]
pub struct Q6KBlock {
    pub ql: [u8; 128],
    pub qh: [u8; 64],
    pub scales: [i8; 16],
    pub d: f32,
}

impl Q6KBlock {
    pub fn to_f32(&self, out: &mut [f32; QK_K]) {
        for n in (0..QK_K).step_by(128) {
            let ql_s = &self.ql[n / 2..n / 2 + 64];
            let qh_s = &self.qh[n / 4..n / 4 + 32];
            let sc_s = &self.scales[n / 16..n / 16 + 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_s[l] & 0x0F) as i32) | (((qh_s[l] >> 0) & 3) as i32) << 4) - 32;
                let q2 = (((ql_s[l + 32] & 0x0F) as i32) | (((qh_s[l] >> 2) & 3) as i32) << 4) - 32;
                let q3 = (((ql_s[l] >> 4) as i32) | (((qh_s[l] >> 4) & 3) as i32) << 4) - 32;
                let q4 = (((ql_s[l + 32] >> 4) as i32) | (((qh_s[l] >> 6) & 3) as i32) << 4) - 32;
                out[n + l] = self.d * (sc_s[is] as f32) * q1 as f32;
                out[n + l + 32] = self.d * (sc_s[is + 2] as f32) * q2 as f32;
                out[n + l + 64] = self.d * (sc_s[is + 4] as f32) * q3 as f32;
                out[n + l + 96] = self.d * (sc_s[is + 6] as f32) * q4 as f32;
            }
        }
    }
}

/// Row-major `Q6_K` quantized matrix `[rows, cols]` where `cols % 256 == 0`.
#[derive(Debug, Clone)]
pub struct Q6KMatrix {
    rows: usize,
    cols: usize,
    blocks: Vec<Q6KBlock>,
}

impl Q6KMatrix {
    pub fn from_blocks(rows: usize, cols: usize, blocks: Vec<Q6KBlock>) -> Result<Self> {
        if cols == 0 || cols % QK_K != 0 {
            return Err(NyrakError::InvalidData {
                context: "Q6KMatrix::from_blocks",
                message: format!("cols ({cols}) must be a positive multiple of {QK_K}"),
            });
        }
        let expected = rows
            .checked_mul(cols / QK_K)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "Q6KMatrix::from_blocks",
                message: "matrix dimensions overflow".to_string(),
            })?;
        if blocks.len() != expected {
            return Err(NyrakError::ShapeMismatch {
                context: "Q6KMatrix::from_blocks",
                expected: format!("{expected} super-blocks for [{rows}, {cols}]"),
                got: format!("{} super-blocks", blocks.len()),
            });
        }
        Ok(Self { rows, cols, blocks })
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
    pub fn blocks_per_row(&self) -> usize {
        self.cols / QK_K
    }

    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.rows {
            return Err(NyrakError::OutOfBounds {
                context: "Q6KMatrix::dequantize_row",
                index: row,
                len: self.rows,
            });
        }
        if out.len() != self.cols {
            return Err(NyrakError::ShapeMismatch {
                context: "Q6KMatrix::dequantize_row",
                expected: format!("out len {}", self.cols),
                got: format!("out len {}", out.len()),
            });
        }
        let bpr = self.blocks_per_row();
        let start = row * bpr;
        let mut tmp = [0.0f32; QK_K];
        for (i, block) in self.blocks[start..start + bpr].iter().enumerate() {
            block.to_f32(&mut tmp);
            out[i * QK_K..(i + 1) * QK_K].copy_from_slice(&tmp);
        }
        Ok(())
    }

    pub fn byte_size(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<Q6KBlock>()
    }

    #[inline]
    pub fn dot_row_preq(&self, row: usize, x_q8: &[Q8_0Block]) -> f32 {
        let bpr = self.blocks_per_row();
        let s = row * bpr;
        dot_row_q6_k_q8_0(&self.blocks[s..s + bpr], x_q8)
    }

    #[inline]
    pub fn dot_2rows_preq(&self, row: usize, x_q8: &[Q8_0Block]) -> (f32, f32) {
        let bpr = self.blocks_per_row();
        let s = row * bpr;
        dot_2rows_q6_k_q8_0(
            &self.blocks[s..s + bpr],
            &self.blocks[s + bpr..s + 2 * bpr],
            x_q8,
        )
    }
}

pub fn matvec_q6_k_range(w: &Q6KMatrix, x_q8: &[Q8_0Block], row_start: usize, y_out: &mut [f32]) {
    let bpr = w.blocks_per_row();
    let mut r = 0usize;
    let count = y_out.len();
    while r + 2 <= count {
        let s0 = (row_start + r) * bpr;
        let (v0, v1) = dot_2rows_q6_k_q8_0(
            &w.blocks[s0..s0 + bpr],
            &w.blocks[s0 + bpr..s0 + 2 * bpr],
            x_q8,
        );
        y_out[r] = v0;
        y_out[r + 1] = v1;
        r += 2;
    }
    if r < count {
        let s0 = (row_start + r) * bpr;
        y_out[r] = dot_row_q6_k_q8_0(&w.blocks[s0..s0 + bpr], x_q8);
    }
}

pub fn matvec_q6_k(w: &Q6KMatrix, x: &[f32], y: &mut [f32]) -> Result<()> {
    if x.len() != w.cols() || y.len() != w.rows() {
        return Err(NyrakError::ShapeMismatch {
            context: "matvec_q6_k",
            expected: format!("x len {}, y len {}", w.cols(), w.rows()),
            got: format!("x len {}, y len {}", x.len(), y.len()),
        });
    }
    let mut x_q8 = Vec::with_capacity(x.len() / Q8_0_BLOCK_SIZE);
    quantize_f32_to_q8_0(x, &mut x_q8)?;
    matvec_q6_k_range(w, &x_q8, 0, y);
    Ok(())
}
