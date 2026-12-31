pub mod cpu;
pub mod gpu;
pub mod pool;
pub mod simd;

use crate::error::Result;
use crate::quant::{Q4KMatrix, Q4_0Matrix, Q6KMatrix, Q8_0Block, Q8_0Matrix};

/// Pre-quantized activation vector (`Q8_0` blocks + precomputed `i32` block sums),
/// reused across parallel projections (`wq/wk/wv` and `w_gate/w_up`) to avoid re-quantizing.
#[derive(Debug, Clone, Default)]
pub struct PreQuantQ8 {
    pub blocks: Vec<Q8_0Block>,
    pub sums: Vec<i32>,
}

/// Hardware/kernel abstraction separating model architectures from execution kernels.
pub trait Backend {
    fn name(&self) -> &'static str;

    /// Quantizes `x` into reusable `PreQuantQ8` blocks + block sums.
    fn quantize_q8(&self, x: &[f32], out: &mut PreQuantQ8) -> Result<()> {
        crate::quant::quantize_f32_to_q8_0_with_sums(x, &mut out.blocks, &mut out.sums)
    }

    /// Matrix-vector multiply: `y[m] = sum_k W[m, k] * x[k]`.
    fn matvec(&self, w: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) -> Result<()>;

    /// Quantized matrix-vector multiply: `y = W_q8 * x`.
    fn matvec_q8_0(&self, w: &Q8_0Matrix, x: &[f32], y: &mut [f32]) -> Result<()>;

    /// Quantized matrix-vector multiply using pre-quantized activations.
    fn matvec_q8_0_preq(&self, w: &Q8_0Matrix, x_q8: &PreQuantQ8, y: &mut [f32]) -> Result<()> {
        let _ = (w, x_q8, y);
        Err(crate::error::NyrakError::Unsupported("matvec_q8_0_preq not implemented"))
    }

    /// Quantized matrix-vector multiply: `y = W_q4 * x`.
    fn matvec_q4_0(&self, w: &Q4_0Matrix, x: &[f32], y: &mut [f32]) -> Result<()>;

    /// Quantized matrix-vector multiply using pre-quantized activations (unsigned AVX2 path).
    fn matvec_q4_0_preq(&self, w: &Q4_0Matrix, x_q8: &PreQuantQ8, y: &mut [f32]) -> Result<()> {
        let _ = (w, x_q8, y);
        Err(crate::error::NyrakError::Unsupported("matvec_q4_0_preq not implemented"))
    }

    /// Quantized matrix-vector multiply: `y = W_q4_k * x`.
    fn matvec_q4_k(&self, w: &Q4KMatrix, x: &[f32], y: &mut [f32]) -> Result<()>;

    /// Quantized matrix-vector multiply using pre-quantized activations.
    fn matvec_q4_k_preq(&self, w: &Q4KMatrix, x_q8: &PreQuantQ8, y: &mut [f32]) -> Result<()> {
        let _ = (w, x_q8, y);
        Err(crate::error::NyrakError::Unsupported("matvec_q4_k_preq not implemented"))
    }

    /// Quantized matrix-vector multiply: `y = W_q6_k * x`.
    fn matvec_q6_k(&self, w: &Q6KMatrix, x: &[f32], y: &mut [f32]) -> Result<()>;

    /// Executes `count` indexed work items across the backend's thread pool in a SINGLE barrier.
    fn parallel_dispatch(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        for i in 0..count {
            f(i);
        }
    }

    /// Quantized matrix-vector multiply using pre-quantized activations.
    fn matvec_q6_k_preq(&self, w: &Q6KMatrix, x_q8: &PreQuantQ8, y: &mut [f32]) -> Result<()> {
        let _ = (w, x_q8, y);
        Err(crate::error::NyrakError::Unsupported("matvec_q6_k_preq not implemented"))
    }

    /// Matrix-matrix multiply: `c[m, n] = sum_k a[m, k] * b[k, n]`.
    fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()>;

    /// Root Mean Square normalization (Llama-family).
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<()>;

    /// Layer normalization with weight and optional bias (GPT-family).
    fn layernorm(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        eps: f32,
        out: &mut [f32],
    ) -> Result<()>;

    /// In-place SiLU activation: `x * sigmoid(x)`.
    fn silu(&self, x: &mut [f32]);

    /// In-place exact GELU activation: `0.5 * x * (1 + erf(x / sqrt(2)))`.
    fn gelu_exact(&self, x: &mut [f32]);

    /// In-place numerically stable softmax.
    fn softmax(&self, x: &mut [f32]) -> Result<()>;

    /// In-place Rotary Positional Embedding (RoPE) on a single head vector at `pos`.
    fn rope(&self, vec: &mut [f32], pos: usize, head_dim: usize, theta: f32) -> Result<()>;

    /// Looks up row `token_id` from embedding matrix `[vocab_size, dim]`.
    fn embedding_lookup(
        &self,
        table: &[f32],
        vocab_size: usize,
        dim: usize,
        token_id: usize,
        out: &mut [f32],
    ) -> Result<()>;

    /// Single-step multi-head / grouped-query causal attention over KV cache slices.
    ///
    /// - `q`: `[num_heads * head_dim]`
    /// - `k_cache`: `[seq_len * num_kv_heads * head_dim]`
    /// - `v_cache`: `[seq_len * num_kv_heads * head_dim]`
    /// - `out`: `[num_heads * head_dim]`
    /// - `scores_scratch`: reusable buffer of length `>= seq_len`
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;
}
