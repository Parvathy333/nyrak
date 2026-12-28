use crate::backend::simd::{dot_q4_0_f32_fast, dot_q8_0_f32_fast};
use crate::error::{NyrakError, Result};

/// Block size for symmetric INT8 (`Q8_0`) quantization.
pub const Q8_0_BLOCK_SIZE: usize = 32;

/// Block size for symmetric 4-bit (`Q4_0`) quantization.
pub const Q4_0_BLOCK_SIZE: usize = 32;

/// One symmetric 4-bit (`Q4_0`) block representing 32 values packed into 16 bytes + FP32 scale.
///
/// GGML nibble layout:
/// - element `i` (`0..16`) uses the low nibble `(qs[i] & 0x0F) - 8`
/// - element `i + 16` (`16..32`) uses the high nibble `(qs[i] >> 4) - 8`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q4_0Block {
    pub scale: f32,
    pub qs: [u8; Q4_0_BLOCK_SIZE / 2],
}

impl Q4_0Block {
    /// Quantizes exactly 32 FP32 values into a `Q4_0Block`.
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
                qs: [0x88; Q4_0_BLOCK_SIZE / 2], // both nibbles = 8 => signed 0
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

    /// Dequantizes this block into `out`.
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

    /// Direct dot product between 4-bit quantized weights and FP32 activations.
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

    /// Approximate compressed storage size in bytes (4-byte scale + 16-byte packed payload).
    pub fn byte_size(&self) -> usize {
        self.blocks.len() * (4 + Q4_0_BLOCK_SIZE / 2)
    }
}

/// Computes `y = W * x` where `W` is `Q4_0` quantized `[rows, cols]` and `x` is FP32 `[cols]`.
pub fn matvec_q4_0(w: &Q4_0Matrix, x: &[f32], y: &mut [f32]) -> Result<()> {
    if x.len() != w.cols() || y.len() != w.rows() {
        return Err(NyrakError::ShapeMismatch {
            context: "matvec_q4_0",
            expected: format!("x len {}, y len {}", w.cols(), w.rows()),
            got: format!("x len {}, y len {}", x.len(), y.len()),
        });
    }
    for (row_idx, out_val) in y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (b_idx, block) in w.row_blocks(row_idx).iter().enumerate() {
            let offset = b_idx * Q4_0_BLOCK_SIZE;
            let x_arr: &[f32; Q4_0_BLOCK_SIZE] = x[offset..offset + Q4_0_BLOCK_SIZE]
                .try_into()
                .expect("slice size is 32");
            acc += block.dot_f32(x_arr);
        }
        *out_val = acc;
    }
    Ok(())
}

/// One symmetric INT8 quantization block representing 32 FP32 values.
///
/// Dequantization: `x[i] ≈ scale * q[i]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q8_0Block {
    pub scale: f32,
    pub q: [i8; Q8_0_BLOCK_SIZE],
}

impl Q8_0Block {
    /// Quantizes exactly 32 FP32 values into a `Q8_0Block`.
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

    /// Dequantizes this block into `out`.
    #[inline]
    pub fn to_f32(&self, out: &mut [f32; Q8_0_BLOCK_SIZE]) {
        for i in 0..Q8_0_BLOCK_SIZE {
            out[i] = self.q[i] as f32 * self.scale;
        }
    }

    /// Direct dot product between quantized weights and FP32 activations.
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
    /// Quantizes a contiguous row-major FP32 matrix `[rows, cols]`.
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

        let num_blocks = expected / Q8_0_BLOCK_SIZE;
        let mut blocks = Vec::with_capacity(num_blocks);
        for chunk in data.chunks_exact(Q8_0_BLOCK_SIZE) {
            let arr: &[f32; Q8_0_BLOCK_SIZE] = chunk.try_into().expect("chunk size is 32");
            blocks.push(Q8_0Block::from_f32(arr));
        }

        Ok(Self { rows, cols, blocks })
    }

    /// Builds a `Q8_0Matrix` directly from pre-quantized blocks without FP32 expansion.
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

    /// Extracts and dequantizes a single row into `out` (used for embedding lookups).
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
        let row_blocks = self.row_blocks(row);
        let mut tmp = [0.0f32; Q8_0_BLOCK_SIZE];
        for (b_idx, block) in row_blocks.iter().enumerate() {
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

    /// Approximate compressed storage size in bytes (4-byte scale + 32-byte payload per block).
    pub fn byte_size(&self) -> usize {
        self.blocks.len() * (4 + Q8_0_BLOCK_SIZE)
    }
}

/// Computes `y = W * x` where `W` is `Q8_0` quantized `[rows, cols]` and `x` is FP32 `[cols]`.
pub fn matvec_q8_0(w: &Q8_0Matrix, x: &[f32], y: &mut [f32]) -> Result<()> {
    if x.len() != w.cols() || y.len() != w.rows() {
        return Err(NyrakError::ShapeMismatch {
            context: "matvec_q8_0",
            expected: format!("x len {}, y len {}", w.cols(), w.rows()),
            got: format!("x len {}, y len {}", x.len(), y.len()),
        });
    }
    for (row_idx, out_val) in y.iter_mut().enumerate() {
        let row_blocks = w.row_blocks(row_idx);
        let mut acc = 0.0f32;
        for (b_idx, block) in row_blocks.iter().enumerate() {
            let offset = b_idx * Q8_0_BLOCK_SIZE;
            let x_arr: &[f32; Q8_0_BLOCK_SIZE] =
                x[offset..offset + Q8_0_BLOCK_SIZE].try_into().expect("slice size is 32");
            acc += block.dot_f32(x_arr);
        }
        *out_val = acc;
    }
    Ok(())
}
