use crate::backend::pool::SpinPool;
use crate::backend::simd::dot_f32_fast;
use crate::backend::{Backend, PreQuantQ8};
use crate::error::{NyrakError, Result};
use crate::quant::{
    self, quantize_f32_to_q8_0_with_sums, Q4KMatrix, Q4_0Matrix, Q6KMatrix, Q8_0Block, Q8_0Matrix,
};
use std::cell::RefCell;

/// Safe, pure-Rust CPU backend using a lock-free persistent `SpinPool` for parallel matvecs.
#[derive(Clone)]
pub struct CpuBackend {
    num_threads: usize,
    pool: Option<SpinPool>,
    x_q8_scratch: RefCell<Vec<Q8_0Block>>,
    x_sum_scratch: RefCell<Vec<i32>>,
}

impl std::fmt::Debug for CpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuBackend")
            .field("num_threads", &self.num_threads)
            .field("has_pool", &self.pool.is_some())
            .finish()
    }
}

impl CpuBackend {
    /// Creates a CPU backend using the requested number of worker threads (minimum 1).
    pub fn new(num_threads: usize) -> Self {
        let t = num_threads.max(1);
        let pool = if t > 1 { Some(SpinPool::new(t)) } else { None };
        Self {
            num_threads: t,
            pool,
            x_q8_scratch: RefCell::new(Vec::new()),
            x_sum_scratch: RefCell::new(Vec::new()),
        }
    }

    /// Creates a single-threaded CPU backend (deterministic baseline).
    pub fn single_threaded() -> Self {
        Self::new(1)
    }

    /// Creates a CPU backend using available hardware parallelism.
    pub fn auto() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self::new(threads)
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Dispatches disjoint row slices across the persistent `SpinPool` when beneficial.
    fn parallel_rows<F>(&self, rows: usize, cols: usize, y: &mut [f32], f: F)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        // Avoid waking SpinPool workers on small matrices (e.g. 576x576) where barrier latency dominates.
        const MIN_WORK: usize = 256 * 1024;
        let work = rows.saturating_mul(cols);
        let Some(pool) = self.pool.as_ref().filter(|_| work >= MIN_WORK && rows >= 16) else {
            f(0, y);
            return;
        };

        let useful_threads = (work / MIN_WORK).clamp(1, pool.num_threads());
        let chunk_rows = rows.div_ceil(useful_threads).max(8);
        // Align chunk_rows to multiple of 4 so 4-row tiled AVX2 kernels stay saturated.
        let chunk_rows = (chunk_rows + 3) & !3;
        let total_chunks = rows.div_ceil(chunk_rows);
        let y_ptr = y.as_mut_ptr() as usize;
        let y_len = y.len();

        pool.parallel_for(total_chunks, |chunk_idx| {
            let start = chunk_idx * chunk_rows;
            let len = (y_len - start).min(chunk_rows);
            // SAFETY: each `chunk_idx` owns a strictly disjoint `[start..start+len]` range in `y`.
            let slice = unsafe { std::slice::from_raw_parts_mut((y_ptr as *mut f32).add(start), len) };
            f(start, slice);
        });
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::auto()
    }
}

/// High-precision pure-Rust approximation of the Gauss error function `erf(x)`.
///
/// Uses Abramowitz & Stegun formula 7.1.26 (max absolute error < 1.5e-7).
#[inline]
pub fn erf_f32(x: f32) -> f32 {
    let x64 = x as f64;
    let sign = if x64 < 0.0 { -1.0 } else { 1.0 };
    let ax = x64.abs();

    const P: f64 = 0.3275911;
    const A1: f64 = 0.254829592;
    const A2: f64 = -0.284496736;
    const A3: f64 = 1.421413741;
    const A4: f64 = -1.453152027;
    const A5: f64 = 1.061405429;

    let t = 1.0 / (1.0 + P * ax);
    let poly = ((((A5 * t + A4) * t + A3) * t + A2) * t + A1) * t;
    let y = 1.0 - poly * (-ax * ax).exp();
    (sign * y) as f32
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    dot_f32_fast(a, b)
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        crate::backend::simd::active_simd_name()
    }

    fn matvec(&self, w: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
        let expected_w = rows.checked_mul(cols).ok_or_else(|| NyrakError::InvalidData {
            context: "matvec",
            message: "matrix dimensions overflow".to_string(),
        })?;
        if w.len() != expected_w || x.len() != cols || y.len() != rows {
            return Err(NyrakError::ShapeMismatch {
                context: "matvec",
                expected: format!("w [{rows}, {cols}], x [{cols}], y [{rows}]"),
                got: format!("w len {}, x len {}, y len {}", w.len(), x.len(), y.len()),
            });
        }

        self.parallel_rows(rows, cols, y, |start_row, y_chunk| {
            for (local_row, out_val) in y_chunk.iter_mut().enumerate() {
                let r = start_row + local_row;
                let row = &w[r * cols..(r + 1) * cols];
                *out_val = dot_f32(row, x);
            }
        });

        Ok(())
    }

    fn matvec_q8_0(&self, w: &Q8_0Matrix, x: &[f32], y: &mut [f32]) -> Result<()> {
        if x.len() != w.cols() || y.len() != w.rows() {
            return Err(NyrakError::ShapeMismatch {
                context: "matvec_q8_0",
                expected: format!("x len {}, y len {}", w.cols(), w.rows()),
                got: format!("x len {}, y len {}", x.len(), y.len()),
            });
        }
        let mut x_q8 = self.x_q8_scratch.borrow_mut();
        let mut x_sums = self.x_sum_scratch.borrow_mut();
        quantize_f32_to_q8_0_with_sums(x, &mut x_q8, &mut x_sums)?;
        let x_slice: &[Q8_0Block] = &x_q8;
        self.parallel_rows(w.rows(), w.cols(), y, |start, y_chunk| {
            quant::matvec_q8_0_range(w, x_slice, start, y_chunk);
        });
        Ok(())
    }

    fn matvec_q8_0_preq(&self, w: &Q8_0Matrix, x_q8: &PreQuantQ8, y: &mut [f32]) -> Result<()> {
        if x_q8.blocks.len() * 32 != w.cols() || y.len() != w.rows() {
            return Err(NyrakError::ShapeMismatch {
                context: "matvec_q8_0_preq",
                expected: format!("x len {}, y len {}", w.cols(), w.rows()),
                got: format!("x len {}, y len {}", x_q8.blocks.len() * 32, y.len()),
            });
        }
        let x_slice: &[Q8_0Block] = &x_q8.blocks;
        self.parallel_rows(w.rows(), w.cols(), y, |start, y_chunk| {
            quant::matvec_q8_0_range(w, x_slice, start, y_chunk);
        });
        Ok(())
    }

    fn matvec_q4_0(&self, w: &Q4_0Matrix, x: &[f32], y: &mut [f32]) -> Result<()> {
        if x.len() != w.cols() || y.len() != w.rows() {
            return Err(NyrakError::ShapeMismatch {
                context: "matvec_q4_0",
                expected: format!("x len {}, y len {}", w.cols(), w.rows()),
                got: format!("x len {}, y len {}", x.len(), y.len()),
            });
        }
        let mut x_q8 = self.x_q8_scratch.borrow_mut();
        let mut x_sums = self.x_sum_scratch.borrow_mut();
        quantize_f32_to_q8_0_with_sums(x, &mut x_q8, &mut x_sums)?;
        let x_slice: &[Q8_0Block] = &x_q8;
        let s_slice: &[i32] = &x_sums;
        self.parallel_rows(w.rows(), w.cols(), y, |start, y_chunk| {
            quant::matvec_q4_0_range_fast(w, x_slice, s_slice, start, y_chunk);
        });
        Ok(())
    }

    fn matvec_q4_0_preq(&self, w: &Q4_0Matrix, x_q8: &PreQuantQ8, y: &mut [f32]) -> Result<()> {
        if x_q8.blocks.len() * 32 != w.cols() || y.len() != w.rows() {
            return Err(NyrakError::ShapeMismatch {
                context: "matvec_q4_0_preq",
                expected: format!("x len {}, y len {}", w.cols(), w.rows()),
                got: format!("x len {}, y len {}", x_q8.blocks.len() * 32, y.len()),
            });
        }
        let x_slice: &[Q8_0Block] = &x_q8.blocks;
        let s_slice: &[i32] = &x_q8.sums;
        self.parallel_rows(w.rows(), w.cols(), y, |start, y_chunk| {
            quant::matvec_q4_0_range_fast(w, x_slice, s_slice, start, y_chunk);
        });
        Ok(())
    }

    fn matvec_q4_k(&self, w: &Q4KMatrix, x: &[f32], y: &mut [f32]) -> Result<()> {
        if x.len() != w.cols() || y.len() != w.rows() {
            return Err(NyrakError::ShapeMismatch {
                context: "matvec_q4_k",
                expected: format!("x len {}, y len {}", w.cols(), w.rows()),
                got: format!("x len {}, y len {}", x.len(), y.len()),
            });
        }
        let mut x_q8 = self.x_q8_scratch.borrow_mut();
        let mut x_sums = self.x_sum_scratch.borrow_mut();
        quantize_f32_to_q8_0_with_sums(x, &mut x_q8, &mut x_sums)?;
        let x_slice: &[Q8_0Block] = &x_q8;
        let s_slice: &[i32] = &x_sums;
        self.parallel_rows(w.rows(), w.cols(), y, |start, y_chunk| {
            quant::matvec_q4_k_range_fast(w, x_slice, s_slice, start, y_chunk);
        });
        Ok(())
    }

    fn matvec_q4_k_preq(&self, w: &Q4KMatrix, x_q8: &PreQuantQ8, y: &mut [f32]) -> Result<()> {
        if x_q8.blocks.len() * 32 != w.cols() || y.len() != w.rows() {
            return Err(NyrakError::ShapeMismatch {
                context: "matvec_q4_k_preq",
                expected: format!("x len {}, y len {}", w.cols(), w.rows()),
                got: format!("x len {}, y len {}", x_q8.blocks.len() * 32, y.len()),
            });
        }
        let x_slice: &[Q8_0Block] = &x_q8.blocks;
        let s_slice: &[i32] = &x_q8.sums;
        self.parallel_rows(w.rows(), w.cols(), y, |start, y_chunk| {
            quant::matvec_q4_k_range_fast(w, x_slice, s_slice, start, y_chunk);
        });
        Ok(())
    }

    fn matvec_q6_k(&self, w: &Q6KMatrix, x: &[f32], y: &mut [f32]) -> Result<()> {
        if x.len() != w.cols() || y.len() != w.rows() {
            return Err(NyrakError::ShapeMismatch {
                context: "matvec_q6_k",
                expected: format!("x len {}, y len {}", w.cols(), w.rows()),
                got: format!("x len {}, y len {}", x.len(), y.len()),
            });
        }
        let mut x_q8 = self.x_q8_scratch.borrow_mut();
        let mut x_sums = self.x_sum_scratch.borrow_mut();
        quantize_f32_to_q8_0_with_sums(x, &mut x_q8, &mut x_sums)?;
        let x_slice: &[Q8_0Block] = &x_q8;
        self.parallel_rows(w.rows(), w.cols(), y, |start, y_chunk| {
            quant::matvec_q6_k_range(w, x_slice, start, y_chunk);
        });
        Ok(())
    }

    fn parallel_dispatch(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        if count <= 1 {
            if count == 1 {
                f(0);
            }
            return;
        }
        if let Some(pool) = self.pool.as_ref() {
            pool.parallel_for(count, |idx| f(idx));
        } else {
            for i in 0..count {
                f(i);
            }
        }
    }

    fn matvec_q6_k_preq(&self, w: &Q6KMatrix, x_q8: &PreQuantQ8, y: &mut [f32]) -> Result<()> {
        if x_q8.blocks.len() * 32 != w.cols() || y.len() != w.rows() {
            return Err(NyrakError::ShapeMismatch {
                context: "matvec_q6_k_preq",
                expected: format!("x len {}, y len {}", w.cols(), w.rows()),
                got: format!("x len {}, y len {}", x_q8.blocks.len() * 32, y.len()),
            });
        }
        let x_slice: &[Q8_0Block] = &x_q8.blocks;
        self.parallel_rows(w.rows(), w.cols(), y, |start, y_chunk| {
            quant::matvec_q6_k_range(w, x_slice, start, y_chunk);
        });
        Ok(())
    }

    fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        let len_a = m.checked_mul(k).ok_or_else(|| NyrakError::InvalidData {
            context: "matmul",
            message: "dimension overflow (m * k)".to_string(),
        })?;
        let len_b = k.checked_mul(n).ok_or_else(|| NyrakError::InvalidData {
            context: "matmul",
            message: "dimension overflow (k * n)".to_string(),
        })?;
        let len_c = m.checked_mul(n).ok_or_else(|| NyrakError::InvalidData {
            context: "matmul",
            message: "dimension overflow (m * n)".to_string(),
        })?;
        if a.len() != len_a || b.len() != len_b || c.len() != len_c {
            return Err(NyrakError::ShapeMismatch {
                context: "matmul",
                expected: format!("a [{m}, {k}], b [{k}, {n}], c [{m}, {n}]"),
                got: format!("a len {}, b len {}, c len {}", a.len(), b.len(), c.len()),
            });
        }

        // i-p-j loop order keeps inner accesses contiguous across B and C (cache-friendly).
        c.fill(0.0);
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for (p, &a_ip) in a_row.iter().enumerate() {
                if a_ip == 0.0 {
                    continue;
                }
                let b_row = &b[p * n..(p + 1) * n];
                for (c_ij, &b_pj) in c_row.iter_mut().zip(b_row.iter()) {
                    *c_ij += a_ip * b_pj;
                }
            }
        }
        Ok(())
    }

    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
        let len = x.len();
        if len == 0 || weight.len() != len || out.len() != len {
            return Err(NyrakError::ShapeMismatch {
                context: "rmsnorm",
                expected: format!("non-empty matching slices of len {len}"),
                got: format!(
                    "x len {len}, weight len {}, out len {}",
                    weight.len(),
                    out.len()
                ),
            });
        }
        let mut ss = 0.0f32;
        for &v in x {
            ss += v * v;
        }
        let inv_rms = 1.0 / (ss / len as f32 + eps).sqrt();
        for i in 0..len {
            out[i] = x[i] * inv_rms * weight[i];
        }
        Ok(())
    }

    fn layernorm(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        eps: f32,
        out: &mut [f32],
    ) -> Result<()> {
        let len = x.len();
        if len == 0 || weight.len() != len || out.len() != len {
            return Err(NyrakError::ShapeMismatch {
                context: "layernorm",
                expected: format!("non-empty matching slices of len {len}"),
                got: format!(
                    "x len {len}, weight len {}, out len {}",
                    weight.len(),
                    out.len()
                ),
            });
        }
        if let Some(b) = bias {
            if b.len() != len {
                return Err(NyrakError::ShapeMismatch {
                    context: "layernorm",
                    expected: format!("bias len {len}"),
                    got: format!("bias len {}", b.len()),
                });
            }
        }

        let mean = x.iter().copied().sum::<f32>() / len as f32;
        let var = x
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / len as f32;
        let inv_std = 1.0 / (var + eps).sqrt();

        match bias {
            Some(b) => {
                for i in 0..len {
                    out[i] = (x[i] - mean) * inv_std * weight[i] + b[i];
                }
            }
            None => {
                for i in 0..len {
                    out[i] = (x[i] - mean) * inv_std * weight[i];
                }
            }
        }
        Ok(())
    }

    fn silu(&self, x: &mut [f32]) {
        for v in x.iter_mut() {
            let sig = 1.0 / (1.0 + (-*v).exp());
            *v *= sig;
        }
    }

    fn gelu_exact(&self, x: &mut [f32]) {
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
        for v in x.iter_mut() {
            *v = 0.5 * *v * (1.0 + erf_f32(*v * inv_sqrt_2));
        }
    }

    fn softmax(&self, x: &mut [f32]) -> Result<()> {
        if x.is_empty() {
            return Err(NyrakError::InvalidData {
                context: "softmax",
                message: "input slice is empty".to_string(),
            });
        }
        let mut max_val = x[0];
        for &v in &x[1..] {
            if v > max_val {
                max_val = v;
            }
        }
        let mut sum = 0.0f32;
        for v in x.iter_mut() {
            *v = (*v - max_val).exp();
            sum += *v;
        }
        let inv_sum = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv_sum;
        }
        Ok(())
    }

    fn rope(&self, vec: &mut [f32], pos: usize, head_dim: usize, theta: f32) -> Result<()> {
        if head_dim == 0 || head_dim % 2 != 0 || vec.len() % head_dim != 0 {
            return Err(NyrakError::InvalidData {
                context: "rope",
                message: format!(
                    "head_dim ({head_dim}) must be even and divide vec len ({})",
                    vec.len()
                ),
            });
        }
        let pos_f = pos as f32;
        for head in vec.chunks_exact_mut(head_dim) {
            // Standard GGML/llama.cpp interleaved RoPE pairing: (head[2*i], head[2*i+1]).
            for i in (0..head_dim).step_by(2) {
                let freq = pos_f / theta.powf(i as f32 / head_dim as f32);
                let (sin, cos) = freq.sin_cos();
                let x0 = head[i];
                let x1 = head[i + 1];
                head[i] = x0 * cos - x1 * sin;
                head[i + 1] = x0 * sin + x1 * cos;
            }
        }
        Ok(())
    }

    fn embedding_lookup(
        &self,
        table: &[f32],
        vocab_size: usize,
        dim: usize,
        token_id: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let expected = vocab_size
            .checked_mul(dim)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "embedding_lookup",
                message: "table dimensions overflow".to_string(),
            })?;
        if table.len() != expected || out.len() != dim {
            return Err(NyrakError::ShapeMismatch {
                context: "embedding_lookup",
                expected: format!("table [{vocab_size}, {dim}], out [{dim}]"),
                got: format!("table len {}, out len {}", table.len(), out.len()),
            });
        }
        if token_id >= vocab_size {
            return Err(NyrakError::OutOfBounds {
                context: "embedding_lookup",
                index: token_id,
                len: vocab_size,
            });
        }
        let start = token_id * dim;
        out.copy_from_slice(&table[start..start + dim]);
        Ok(())
    }

    fn causal_attention_step(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scores_scratch: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let expected_kv = seq_len * kv_dim;

        if seq_len == 0 || num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(NyrakError::InvalidData {
                context: "causal_attention_step",
                message: format!(
                    "invalid dims: seq_len={seq_len}, num_heads={num_heads}, num_kv_heads={num_kv_heads}"
                ),
            });
        }
        if q.len() != q_dim
            || out.len() != q_dim
            || k_cache.len() < expected_kv
            || v_cache.len() < expected_kv
            || scores_scratch.len() < seq_len
        {
            return Err(NyrakError::ShapeMismatch {
                context: "causal_attention_step",
                expected: format!(
                    "q/out len {q_dim}, kv_cache >= {expected_kv}, scores >= {seq_len}"
                ),
                got: format!(
                    "q {}, out {}, k {}, v {}, scores {}",
                    q.len(),
                    out.len(),
                    k_cache.len(),
                    v_cache.len(),
                    scores_scratch.len()
                ),
            });
        }

        let scale = 1.0 / (head_dim as f32).sqrt();
        let group_size = num_heads / num_kv_heads;
        let scores = &mut scores_scratch[..seq_len];

        for h in 0..num_heads {
            let kv_h = h / group_size;
            let q_head = &q[h * head_dim..(h + 1) * head_dim];
            let out_head = &mut out[h * head_dim..(h + 1) * head_dim];

            for (t, score) in scores.iter_mut().enumerate() {
                let k_offset = t * kv_dim + kv_h * head_dim;
                let k_head = &k_cache[k_offset..k_offset + head_dim];
                *score = dot_f32(q_head, k_head) * scale;
            }

            self.softmax(scores)?;

            out_head.fill(0.0);
            for (t, &weight) in scores.iter().enumerate() {
                let v_offset = t * kv_dim + kv_h * head_dim;
                let v_head = &v_cache[v_offset..v_offset + head_dim];
                for (o, &v) in out_head.iter_mut().zip(v_head.iter()) {
                    *o += weight * v;
                }
            }
        }

        Ok(())
    }
}
