use crate::backend::{Backend, PreQuantQ8};
use crate::error::{NyrakError, Result};
use crate::gguf::{GgmlType, GgufFile};
use crate::kv_cache::{KvCacheType, LayerKvCache};
use crate::model::{Architecture, Model, ModelConfig};
use crate::quant::{Q4KMatrix, Q4_0Matrix, Q6KMatrix, Q8_0Matrix};
use crate::quants_ext::ExtQuantMatrix;

/// RoPE element pairing convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopeMode {
    /// GGML / Llama2 adjacent-pair rotation: `(x[2i], x[2i+1])`.
    #[default]
    Interleaved,
    /// Hugging Face / GPT-NeoX half-split rotation: `(x[i], x[i + rotary_dim/2])`.
    NeoX,
}

/// FFN gated activation function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FfnActivation {
    /// `silu(gate) * up` (Llama, Mistral, Qwen, Phi, DeepSeek, Mixtral).
    #[default]
    SwiGlu,
    /// `gelu_tanh(gate) * up` (Gemma, Gemma 2, Gemma 3).
    GeGlu,
}

/// MoE router scoring mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoeScoring {
    /// Softmax over all experts before top-k selection (Mixtral, Qwen2/3-MoE).
    #[default]
    Softmax,
    /// Sigmoid per expert (DeepSeek-V3/R1 auxiliary-loss-free routing).
    Sigmoid,
}

/// Matrix weight stored either as contiguous FP32 or compact quantized blocks in RAM.
#[derive(Debug, Clone)]
pub enum WeightMatrix {
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    Q8_0(Q8_0Matrix),
    Q4_0(Q4_0Matrix),
    Q4K(Q4KMatrix),
    Q6K(Q6KMatrix),
    /// Direct packed-bytes GGML matrix (`Q4_1`, `Q2_K`, `Q3_K`, `Q5_K`, `IQ4_XS`).
    Ext(ExtQuantMatrix),
}

impl WeightMatrix {
    pub fn from_f32(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        Self::F32 { data, rows, cols }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } => *rows,
            Self::Q8_0(m) => m.rows(),
            Self::Q4_0(m) => m.rows(),
            Self::Q4K(m) => m.rows(),
            Self::Q6K(m) => m.rows(),
            Self::Ext(m) => m.rows(),
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } => *cols,
            Self::Q8_0(m) => m.cols(),
            Self::Q4_0(m) => m.cols(),
            Self::Q4K(m) => m.cols(),
            Self::Q6K(m) => m.cols(),
            Self::Ext(m) => m.cols(),
        }
    }

    /// Approximate RAM footprint of this weight matrix in bytes.
    pub fn byte_size(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len() * std::mem::size_of::<f32>(),
            Self::Q8_0(m) => m.byte_size(),
            Self::Q4_0(m) => m.byte_size(),
            Self::Q4K(m) => m.byte_size(),
            Self::Q6K(m) => m.byte_size(),
            Self::Ext(m) => m.byte_size(),
        }
    }

    #[inline]
    pub fn matvec<B: Backend>(&self, backend: &B, x: &[f32], y: &mut [f32]) -> Result<()> {
        match self {
            Self::F32 { data, rows, cols } => backend.matvec(data, *rows, *cols, x, y),
            Self::Q8_0(m) => backend.matvec_q8_0(m, x, y),
            Self::Q4_0(m) => backend.matvec_q4_0(m, x, y),
            Self::Q4K(m) => backend.matvec_q4_k(m, x, y),
            Self::Q6K(m) => backend.matvec_q6_k(m, x, y),
            Self::Ext(m) => {
                if x.len() != m.cols() || y.len() != m.rows() {
                    return Err(NyrakError::ShapeMismatch {
                        context: "WeightMatrix::matvec(Ext)",
                        expected: format!("x {}, y {}", m.cols(), m.rows()),
                        got: format!("x {}, y {}", x.len(), y.len()),
                    });
                }
                let y_ptr = y.as_mut_ptr() as usize;
                let rows = m.rows();
                let r_chunk = 8usize;
                let n_tasks = (rows + r_chunk - 1) / r_chunk;
                backend.parallel_dispatch(n_tasks, &|task| {
                    let r0 = task * r_chunk;
                    let r1 = (r0 + r_chunk).min(rows);
                    for r in r0..r1 {
                        let v = m.dot_row_f32(r, x);
                        // SAFETY: disjoint row slices owned by each task.
                        unsafe {
                            *(y_ptr as *mut f32).add(r) = v;
                        }
                    }
                });
                Ok(())
            }
        }
    }

    /// Matrix-vector multiply reusing pre-quantized `PreQuantQ8` activations (avoids redundant quantizing).
    #[inline]
    pub fn matvec_preq<B: Backend>(
        &self,
        backend: &B,
        x: &[f32],
        x_q8: Option<&PreQuantQ8>,
        y: &mut [f32],
    ) -> Result<()> {
        match (self, x_q8) {
            (Self::F32 { data, rows, cols }, _) => backend.matvec(data, *rows, *cols, x, y),
            (Self::Q8_0(m), Some(q)) => backend.matvec_q8_0_preq(m, q, y),
            (Self::Q4_0(m), Some(q)) => backend.matvec_q4_0_preq(m, q, y),
            (Self::Q4K(m), Some(q)) => backend.matvec_q4_k_preq(m, q, y),
            (Self::Q6K(m), Some(q)) => backend.matvec_q6_k_preq(m, q, y),
            (Self::Ext(_), _) => self.matvec(backend, x, y),
            _ => self.matvec(backend, x, y),
        }
    }

    /// Single-threaded pre-quantized matvec (safe inside an outer `parallel_dispatch`, no `B: Sync` needed).
    #[inline]
    pub fn matvec_preq_single(
        &self,
        x: &[f32],
        x_q8: Option<&PreQuantQ8>,
        y: &mut [f32],
    ) -> Result<()> {
        match (self, x_q8) {
            (Self::F32 { data, rows, cols }, _) => {
                for r in 0..*rows {
                    let row = &data[r * cols..(r + 1) * cols];
                    y[r] = crate::backend::simd::dot_f32_fast(row, x);
                }
                Ok(())
            }
            (Self::Q8_0(m), Some(q)) => {
                crate::quant::matvec_q8_0_range(m, &q.blocks, 0, y);
                Ok(())
            }
            (Self::Q4_0(m), Some(q)) => {
                crate::quant::matvec_q4_0_range_fast(m, &q.blocks, &q.sums, 0, y);
                Ok(())
            }
            (Self::Q4K(m), Some(q)) => {
                crate::quant::matvec_q4_k_range_fast(m, &q.blocks, &q.sums, 0, y);
                Ok(())
            }
            (Self::Q6K(m), Some(q)) => {
                crate::quant::matvec_q6_k_range(m, &q.blocks, 0, y);
                Ok(())
            }
            (Self::Ext(m), _) => {
                for r in 0..m.rows() {
                    y[r] = m.dot_row_f32(r, x);
                }
                Ok(())
            }
            _ => Err(NyrakError::InvalidData {
                context: "WeightMatrix::matvec_preq_single",
                message: "missing pre-quantized activations for quantized matrix".to_string(),
            }),
        }
    }

    #[inline]
    pub fn is_quantized(&self) -> bool {
        matches!(
            self,
            Self::Q8_0(_) | Self::Q4_0(_) | Self::Q4K(_) | Self::Q6K(_)
        )
    }

    /// Computes `y_batch[b, r] = dot(W[r], x_batch[b])` reusing each weight row across `b_len` tokens.
    ///
    /// Computes a slice of output rows `[row_start..row_start+y.len()]` reusing pre-quantized activations.
    #[inline]
    pub fn matvec_preq_rows(
        &self,
        row_start: usize,
        x: &[f32],
        x_q8: Option<&PreQuantQ8>,
        y: &mut [f32],
    ) -> Result<()> {
        match (self, x_q8) {
            (Self::F32 { data, cols, .. }, _) => {
                for (i, out) in y.iter_mut().enumerate() {
                    let r = row_start + i;
                    let row = &data[r * cols..(r + 1) * cols];
                    *out = crate::backend::simd::dot_f32_fast(row, x);
                }
                Ok(())
            }
            (Self::Q8_0(m), Some(q)) => {
                crate::quant::matvec_q8_0_range(m, &q.blocks, row_start, y);
                Ok(())
            }
            (Self::Q4_0(m), Some(q)) => {
                crate::quant::matvec_q4_0_range_fast(m, &q.blocks, &q.sums, row_start, y);
                Ok(())
            }
            (Self::Q4K(m), Some(q)) => {
                crate::quant::matvec_q4_k_range_fast(m, &q.blocks, &q.sums, row_start, y);
                Ok(())
            }
            (Self::Q6K(m), Some(q)) => {
                crate::quant::matvec_q6_k_range(m, &q.blocks, row_start, y);
                Ok(())
            }
            (Self::Ext(m), _) => {
                for (i, out) in y.iter_mut().enumerate() {
                    *out = m.dot_row_f32(row_start + i, x);
                }
                Ok(())
            }
            _ => Err(NyrakError::InvalidData {
                context: "WeightMatrix::matvec_preq_rows",
                message: "missing pre-quantized activations for quantized matrix".to_string(),
            }),
        }
    }

    /// Keeps each weight row hot in L1/L2 cache during prompt prefill (`b_len`x fewer DRAM reads).
    pub fn matbatch_preq<B: Backend>(
        &self,
        backend: &B,
        x_batch: &[f32],
        x_q8_batch: &[PreQuantQ8],
        b_len: usize,
        y_batch: &mut [f32],
    ) -> Result<()> {
        let rows = self.rows();
        let cols = self.cols();
        if b_len == 0 {
            return Ok(());
        }
        if x_batch.len() != b_len * cols || y_batch.len() != b_len * rows {
            return Err(NyrakError::ShapeMismatch {
                context: "WeightMatrix::matbatch_preq",
                expected: format!("x_batch {}, y_batch {}", b_len * cols, b_len * rows),
                got: format!("x_batch {}, y_batch {}", x_batch.len(), y_batch.len()),
            });
        }
        let use_q8 = self.is_quantized() && cols % 32 == 0 && x_q8_batch.len() == b_len;
        if self.is_quantized() && !use_q8 {
            for b in 0..b_len {
                self.matvec(
                    backend,
                    &x_batch[b * cols..(b + 1) * cols],
                    &mut y_batch[b * rows..(b + 1) * rows],
                )?;
            }
            return Ok(());
        }

        let r_chunk = 8usize;
        let n_tasks = (rows + r_chunk - 1) / r_chunk;
        let y_ptr = y_batch.as_mut_ptr() as usize;
        backend.parallel_dispatch(n_tasks, &|task| {
            let r0 = task * r_chunk;
            let r1 = (r0 + r_chunk).min(rows);
            let mut r = r0;
            match self {
                Self::Q4_0(m) => {
                    while r + 4 <= r1 {
                        for b in 0..b_len {
                            let (v0, v1, v2, v3) =
                                m.dot_4rows_preq(r, &x_q8_batch[b].blocks, &x_q8_batch[b].sums);
                            let base = b * rows + r;
                            // SAFETY: tasks own disjoint row ranges `r0..r1`.
                            unsafe {
                                let p = (y_ptr as *mut f32).add(base);
                                *p = v0;
                                *p.add(1) = v1;
                                *p.add(2) = v2;
                                *p.add(3) = v3;
                            }
                        }
                        r += 4;
                    }
                    while r < r1 {
                        for b in 0..b_len {
                            let v = m.dot_row_preq(r, &x_q8_batch[b].blocks, &x_q8_batch[b].sums);
                            unsafe { *(y_ptr as *mut f32).add(b * rows + r) = v; }
                        }
                        r += 1;
                    }
                }
                Self::Q8_0(m) => {
                    while r + 4 <= r1 {
                        for b in 0..b_len {
                            let (v0, v1, v2, v3) = m.dot_4rows_preq(r, &x_q8_batch[b].blocks);
                            let base = b * rows + r;
                            unsafe {
                                let p = (y_ptr as *mut f32).add(base);
                                *p = v0;
                                *p.add(1) = v1;
                                *p.add(2) = v2;
                                *p.add(3) = v3;
                            }
                        }
                        r += 4;
                    }
                    while r < r1 {
                        for b in 0..b_len {
                            let v = m.dot_row_preq(r, &x_q8_batch[b].blocks);
                            unsafe { *(y_ptr as *mut f32).add(b * rows + r) = v; }
                        }
                        r += 1;
                    }
                }
                Self::Q4K(m) => {
                    while r + 2 <= r1 {
                        for b in 0..b_len {
                            let (v0, v1) =
                                m.dot_2rows_preq(r, &x_q8_batch[b].blocks, &x_q8_batch[b].sums);
                            let base = b * rows + r;
                            unsafe {
                                let p = (y_ptr as *mut f32).add(base);
                                *p = v0;
                                *p.add(1) = v1;
                            }
                        }
                        r += 2;
                    }
                    if r < r1 {
                        for b in 0..b_len {
                            let v = m.dot_row_preq(r, &x_q8_batch[b].blocks);
                            unsafe { *(y_ptr as *mut f32).add(b * rows + r) = v; }
                        }
                    }
                }
                Self::Q6K(m) => {
                    while r + 2 <= r1 {
                        for b in 0..b_len {
                            let (v0, v1) = m.dot_2rows_preq(r, &x_q8_batch[b].blocks);
                            let base = b * rows + r;
                            unsafe {
                                let p = (y_ptr as *mut f32).add(base);
                                *p = v0;
                                *p.add(1) = v1;
                            }
                        }
                        r += 2;
                    }
                    if r < r1 {
                        for b in 0..b_len {
                            let v = m.dot_row_preq(r, &x_q8_batch[b].blocks);
                            unsafe { *(y_ptr as *mut f32).add(b * rows + r) = v; }
                        }
                    }
                }
                Self::F32 { data, .. } => {
                    for rr in r0..r1 {
                        let row = &data[rr * cols..(rr + 1) * cols];
                        for b in 0..b_len {
                            let xb = &x_batch[b * cols..(b + 1) * cols];
                            let v = crate::backend::simd::dot_f32_fast(row, xb);
                            unsafe { *(y_ptr as *mut f32).add(b * rows + rr) = v; }
                        }
                    }
                }
                Self::Ext(m) => {
                    for rr in r0..r1 {
                        for b in 0..b_len {
                            let v = m.dot_row_f32(rr, &x_batch[b * cols..(b + 1) * cols]);
                            unsafe { *(y_ptr as *mut f32).add(b * rows + rr) = v; }
                        }
                    }
                }
            }
        });
        Ok(())
    }

    #[inline]
    pub fn embedding_lookup<B: Backend>(
        &self,
        backend: &B,
        token_id: usize,
        out: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::F32 { data, rows, cols } => {
                backend.embedding_lookup(data, *rows, *cols, token_id, out)
            }
            Self::Q8_0(m) => m.dequantize_row(token_id, out),
            Self::Q4_0(m) => m.dequantize_row(token_id, out),
            Self::Q4K(m) => m.dequantize_row(token_id, out),
            Self::Q6K(m) => m.dequantize_row(token_id, out),
            Self::Ext(m) => m.dequantize_row(token_id, out),
        }
    }
}

/// Optional shared expert weights used alongside routed MoE experts (Qwen2-MoE, DeepSeek-V2/V3/R1).
#[derive(Debug, Clone)]
pub struct SharedExpertWeights {
    pub w_gate: WeightMatrix,
    pub w_up: WeightMatrix,
    pub w_down: WeightMatrix,
    /// Optional sigmoid gate vector `[hidden_dim]` (`ffn_gate_inp_shexp.weight` in Qwen2-MoE).
    pub gate_inp: Option<Vec<f32>>,
}

impl SharedExpertWeights {
    pub fn byte_size(&self) -> usize {
        self.w_gate.byte_size()
            + self.w_up.byte_size()
            + self.w_down.byte_size()
            + self.gate_inp.as_ref().map(|v| v.len() * 4).unwrap_or(0)
    }

    pub fn ffn_dim(&self) -> usize {
        self.w_gate.rows()
    }
}

/// Sparse Mixture-of-Experts FFN weights (shared by Mixtral, Qwen2/3-MoE, Llama-4 text, DeepSeek2).
#[derive(Debug, Clone)]
pub struct MoeFfnWeights {
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_ffn_dim: usize,
    pub scoring: MoeScoring,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub router: WeightMatrix,
    /// Optional routing bias `[num_experts]` (`exp_probs_b.bias`, DeepSeek-V3/R1).
    pub router_bias: Option<Vec<f32>>,
    pub w_gate_exps: Vec<WeightMatrix>,
    pub w_up_exps: Vec<WeightMatrix>,
    pub w_down_exps: Vec<WeightMatrix>,
    pub shared: Option<SharedExpertWeights>,
}

impl MoeFfnWeights {
    pub fn byte_size(&self) -> usize {
        self.router.byte_size()
            + self.router_bias.as_ref().map(|v| v.len() * 4).unwrap_or(0)
            + self.w_gate_exps.iter().map(|w| w.byte_size()).sum::<usize>()
            + self.w_up_exps.iter().map(|w| w.byte_size()).sum::<usize>()
            + self.w_down_exps.iter().map(|w| w.byte_size()).sum::<usize>()
            + self.shared.as_ref().map(|s| s.byte_size()).unwrap_or(0)
    }
}

/// Weights for a Liquid AI LFM2 / LFM2.5 `shortconv` mixer block.
///
/// Computes:
/// - `[B, C, x] = in_proj(h)` (`[3 * hidden, hidden]`)
/// - Depthwise causal `conv1d` over `B * x` with kernel `conv_weight` (`[l_cache, hidden]` or `[hidden, l_cache]`)
/// - `out = out_proj(C * conv_out)` (`[hidden, hidden]`)
#[derive(Debug, Clone)]
pub struct ShortConvWeights {
    pub in_proj: WeightMatrix,
    /// Flattened `[hidden, l_cache]` row-major depthwise convolution taps.
    pub conv_weight: Vec<f32>,
    pub out_proj: WeightMatrix,
    pub l_cache: usize,
}

impl ShortConvWeights {
    pub fn byte_size(&self) -> usize {
        self.in_proj.byte_size() + self.conv_weight.len() * 4 + self.out_proj.byte_size()
    }
}

/// Optional per-layer extensions for Qwen2/3, Gemma1/2/3, Phi-3/4, LFM2/LFM2.5 (`shortconv`), and MoE models.
#[derive(Debug, Clone, Default)]
pub struct LlamaLayerExtras {
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub o_bias: Option<Vec<f32>>,
    /// Per-head RMSNorm weights `[head_dim]` (Qwen3, Gemma3, LFM2/LFM2.5).
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// Post-attention & post-FFN RMSNorm weights `[hidden_dim]` (Gemma2, Gemma3).
    pub post_attn_norm: Option<Vec<f32>>,
    pub post_ffw_norm: Option<Vec<f32>>,
    /// Optional sliding window size for this specific layer (None = full causal attention).
    pub sliding_window: Option<usize>,
    /// Optional per-layer RoPE theta override (Gemma3 local/global layers).
    pub rope_theta: Option<f32>,
    /// Optional sparse MoE FFN replacing dense `w_gate`/`w_up`/`w_down`.
    pub moe: Option<MoeFfnWeights>,
    /// Optional LFM2 / LFM2.5 `shortconv` mixer replacing GQA attention for this layer.
    pub shortconv: Option<ShortConvWeights>,
}

impl LlamaLayerExtras {
    pub fn byte_size(&self) -> usize {
        let opt_vec = |o: &Option<Vec<f32>>| o.as_ref().map(|v| v.len() * 4).unwrap_or(0);
        opt_vec(&self.q_bias)
            + opt_vec(&self.k_bias)
            + opt_vec(&self.v_bias)
            + opt_vec(&self.o_bias)
            + opt_vec(&self.q_norm)
            + opt_vec(&self.k_norm)
            + opt_vec(&self.post_attn_norm)
            + opt_vec(&self.post_ffw_norm)
            + self.moe.as_ref().map(|m| m.byte_size()).unwrap_or(0)
            + self.shortconv.as_ref().map(|s| s.byte_size()).unwrap_or(0)
    }
}

/// Optional model-wide extensions (head dim override, embedding scale, softcapping, GeGLU, etc.).
#[derive(Debug, Clone)]
pub struct LlamaModelOptions {
    /// Explicit per-head dimension when `head_dim != hidden_dim / num_heads` (Gemma2/3, Qwen3).
    pub head_dim: Option<usize>,
    /// Number of rotary dimensions per head (None = full `head_dim`, partial RoPE for Phi-3/4).
    pub rope_dim: Option<usize>,
    /// Multiplier applied to token embeddings (`sqrt(hidden_dim)` for Gemma1/2/3).
    pub emb_scale: f32,
    /// Custom attention dot-product scale (None = `1.0 / sqrt(head_dim)`).
    pub attn_scale: Option<f32>,
    /// Optional attention logit softcap `cap * tanh(x / cap)` (Gemma2).
    pub attn_softcap: Option<f32>,
    /// Optional final logit softcap `cap * tanh(x / cap)` (Gemma2).
    pub final_logit_softcap: Option<f32>,
    /// FFN gated activation (`SwiGlu` or `GeGlu`).
    pub ffn_activation: FfnActivation,
}

impl Default for LlamaModelOptions {
    fn default() -> Self {
        Self {
            head_dim: None,
            rope_dim: None,
            emb_scale: 1.0,
            attn_scale: None,
            attn_softcap: None,
            final_logit_softcap: None,
            ffn_activation: FfnActivation::SwiGlu,
        }
    }
}

/// Per-layer weights for a Llama-style / modern decoder block.
#[derive(Debug, Clone)]
pub struct LlamaLayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub ffn_norm: Vec<f32>,
    pub w_gate: WeightMatrix,
    pub w_up: WeightMatrix,
    pub w_down: WeightMatrix,
    pub extras: LlamaLayerExtras,
}

impl LlamaLayerWeights {
    pub fn byte_size(&self) -> usize {
        (self.attn_norm.len() + self.ffn_norm.len()) * 4
            + self.wq.byte_size()
            + self.wk.byte_size()
            + self.wv.byte_size()
            + self.wo.byte_size()
            + self.w_gate.byte_size()
            + self.w_up.byte_size()
            + self.w_down.byte_size()
            + self.extras.byte_size()
    }
}

/// Complete weights for a Llama-family / modern decoder-only model.
#[derive(Debug, Clone)]
pub struct LlamaWeights {
    pub token_emb: WeightMatrix,
    pub layers: Vec<LlamaLayerWeights>,
    pub output_norm: Vec<f32>,
    pub output: Option<WeightMatrix>,
}

impl LlamaWeights {
    pub fn byte_size(&self) -> usize {
        self.token_emb.byte_size()
            + self.output_norm.len() * 4
            + self.output.as_ref().map(|w| w.byte_size()).unwrap_or(0)
            + self.layers.iter().map(|l| l.byte_size()).sum::<usize>()
    }
}

#[derive(Debug, Clone)]
struct LlamaState {
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    moe_gate: Vec<f32>,
    moe_up: Vec<f32>,
    moe_tmp: Vec<f32>,
    moe_logits: Vec<f32>,
    moe_scores: Vec<f32>,
    moe_order: Vec<usize>,
    norm_tmp: Vec<f32>,
    sc_bcx: Vec<f32>,
    sc_y: Vec<f32>,
    scores: Vec<f32>,
    xb_q8: PreQuantQ8,
    /// KV cache allocated **only** for attention layers (`None` for shortconv layers!).
    kv_cache: Vec<Option<LayerKvCache>>,
    /// Rolling `[l_cache - 1, hidden_dim]` ring buffer allocated **only** for shortconv layers.
    shortconv_state: Vec<Option<Vec<f32>>>,
    kv_type: KvCacheType,
    /// Precomputed RoPE cos/sin table for `[context_len, rope_dim / 2]` (global theta).
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

impl LlamaState {
    fn new(
        cfg: &ModelConfig,
        layers: &[LlamaLayerWeights],
        head_dim: usize,
        rope_dim: usize,
        max_moe_ffn: usize,
        max_experts: usize,
        kv_type: KvCacheType,
    ) -> Self {
        let q_dim = cfg.num_heads * head_dim;
        let kv_dim = cfg.num_kv_heads * head_dim;
        let half = rope_dim / 2;
        let mut rope_cos = Vec::with_capacity(cfg.context_len * half);
        let mut rope_sin = Vec::with_capacity(cfg.context_len * half);
        for pos in 0..cfg.context_len {
            let pos_f = pos as f32;
            for i in 0..half {
                let freq = pos_f / cfg.rope_theta.powf((2 * i) as f32 / rope_dim as f32);
                let (s, c) = freq.sin_cos();
                rope_cos.push(c);
                rope_sin.push(s);
            }
        }
        let has_shortconv = layers.iter().any(|l| l.extras.shortconv.is_some());
        let kv_cache = layers
            .iter()
            .map(|l| {
                if l.extras.shortconv.is_some() {
                    None
                } else {
                    Some(LayerKvCache::new(
                        kv_type,
                        cfg.context_len,
                        cfg.num_kv_heads,
                        head_dim,
                    ))
                }
            })
            .collect();
        let shortconv_state = layers
            .iter()
            .map(|l| {
                l.extras.shortconv.as_ref().map(|sc| {
                    let keep = sc.l_cache.saturating_sub(1);
                    vec![0.0f32; keep * cfg.hidden_dim]
                })
            })
            .collect();
        Self {
            x: vec![0.0; cfg.hidden_dim],
            xb: vec![0.0; cfg.hidden_dim],
            xb2: vec![0.0; cfg.hidden_dim],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_out: vec![0.0; q_dim],
            hb: vec![0.0; cfg.ffn_dim],
            hb2: vec![0.0; cfg.ffn_dim],
            moe_gate: vec![0.0; max_moe_ffn],
            moe_up: vec![0.0; max_moe_ffn],
            moe_tmp: vec![0.0; cfg.hidden_dim],
            moe_logits: vec![0.0; max_experts],
            moe_scores: vec![0.0; max_experts],
            moe_order: Vec::with_capacity(max_experts),
            norm_tmp: vec![0.0; head_dim.max(cfg.hidden_dim)],
            sc_bcx: if has_shortconv { vec![0.0; 3 * cfg.hidden_dim] } else { Vec::new() },
            sc_y: if has_shortconv { vec![0.0; cfg.hidden_dim] } else { Vec::new() },
            scores: vec![0.0; cfg.context_len],
            xb_q8: PreQuantQ8::default(),
            kv_cache,
            shortconv_state,
            kv_type,
            rope_cos,
            rope_sin,
        }
    }

    fn set_kv_type(&mut self, cfg: &ModelConfig, head_dim: usize, kv_type: KvCacheType) {
        if self.kv_type == kv_type {
            return;
        }
        self.kv_type = kv_type;
        for slot in &mut self.kv_cache {
            if slot.is_some() {
                *slot = Some(LayerKvCache::new(
                    kv_type,
                    cfg.context_len,
                    cfg.num_kv_heads,
                    head_dim,
                ));
            }
        }
    }

    fn kv_cache_bytes(&self) -> usize {
        let kv: usize = self
            .kv_cache
            .iter()
            .filter_map(|c| c.as_ref().map(|x| x.byte_size()))
            .sum();
        let sc: usize = self
            .shortconv_state
            .iter()
            .filter_map(|s| s.as_ref().map(|v| v.len() * 4))
            .sum();
        kv + sc
    }

    fn reset(&mut self) {
        // Attention KV cache reset is zero-cost (causal attention only reads 0..=pos).
        // Shortconv rolling buffers must be zeroed between independent prompts.
        for s in self.shortconv_state.iter_mut().flatten() {
            s.fill(0.0);
        }
    }
}

/// Executes one token step of an LFM2 / LFM2.5 `shortconv` mixer block.
#[inline]
fn run_shortconv_step<B: Backend>(
    backend: &B,
    sc: &ShortConvWeights,
    conv_state: &mut [f32],
    xb: &[f32],
    bcx_buf: &mut [f32],
    y_buf: &mut [f32],
    out: &mut [f32],
) -> Result<()> {
    let dim = xb.len();
    let l = sc.l_cache;
    sc.in_proj.matvec(backend, xb, bcx_buf)?;
    let (b_vec, rest) = bcx_buf.split_at(dim);
    let (c_vec, x_vec) = rest.split_at(dim);
    let keep = l.saturating_sub(1);

    for d in 0..dim {
        let bx = b_vec[d] * x_vec[d];
        let taps = &sc.conv_weight[d * l..(d + 1) * l];
        let mut acc = 0.0f32;
        for k in 0..keep {
            acc += conv_state[k * dim + d] * taps[k];
        }
        acc += bx * taps[keep];
        // Roll state left and insert current `bx` at the newest slot.
        if keep > 0 {
            for k in 0..keep - 1 {
                conv_state[k * dim + d] = conv_state[(k + 1) * dim + d];
            }
            conv_state[(keep - 1) * dim + d] = bx;
        }
        y_buf[d] = c_vec[d] * acc;
    }
    sc.out_proj.matvec(backend, y_buf, out)
}

/// Applies RoPE using a precomputed `(cos, sin)` row for `pos` (zero `powf` / `sin_cos` overhead).
#[inline]
fn apply_rope_cached(
    vec: &mut [f32],
    head_dim: usize,
    rope_dim: usize,
    cos_row: &[f32],
    sin_row: &[f32],
    mode: RopeMode,
) {
    let half = rope_dim / 2;
    for head in vec.chunks_exact_mut(head_dim) {
        match mode {
            RopeMode::Interleaved => {
                for i in 0..half {
                    let c = cos_row[i];
                    let s = sin_row[i];
                    let x0 = head[2 * i];
                    let x1 = head[2 * i + 1];
                    head[2 * i] = x0 * c - x1 * s;
                    head[2 * i + 1] = x0 * s + x1 * c;
                }
            }
            RopeMode::NeoX => {
                for i in 0..half {
                    let c = cos_row[i];
                    let s = sin_row[i];
                    let x0 = head[i];
                    let x1 = head[i + half];
                    head[i] = x0 * c - x1 * s;
                    head[i + half] = x0 * s + x1 * c;
                }
            }
        }
    }
}

#[inline]
pub(crate) fn gelu_tanh_slice(x: &mut [f32]) {
    const SQRT_2_OVER_PI: f32 = 0.79788456;
    for v in x.iter_mut() {
        let t = (SQRT_2_OVER_PI * (*v + 0.044715 * (*v) * (*v) * (*v))).tanh();
        *v = 0.5 * *v * (1.0 + t);
    }
}

#[inline]
pub(crate) fn apply_activation(x: &mut [f32], activation: FfnActivation, backend: &impl Backend) {
    match activation {
        FfnActivation::SwiGlu => backend.silu(x),
        FfnActivation::GeGlu => gelu_tanh_slice(x),
    }
}

#[inline]
pub(crate) fn softcap_in_place(x: &mut [f32], cap: f32) {
    let inv = 1.0 / cap;
    for v in x.iter_mut() {
        *v = cap * (*v * inv).tanh();
    }
}

/// Applies RoPE (interleaved or NeoX half-split) on the first `rope_dim` elements of each head.
pub(crate) fn apply_rope_with_dim(
    vec: &mut [f32],
    pos: usize,
    head_dim: usize,
    rope_dim: usize,
    theta: f32,
    mode: RopeMode,
) -> Result<()> {
    if head_dim == 0 || rope_dim == 0 || rope_dim > head_dim || rope_dim % 2 != 0 {
        return Err(NyrakError::InvalidData {
            context: "apply_rope_with_dim",
            message: format!("invalid rope_dim ({rope_dim}) for head_dim ({head_dim})"),
        });
    }
    if vec.len() % head_dim != 0 {
        return Err(NyrakError::InvalidData {
            context: "apply_rope_with_dim",
            message: format!("vec len ({}) not divisible by head_dim ({head_dim})", vec.len()),
        });
    }
    let pos_f = pos as f32;
    let half = rope_dim / 2;
    for head in vec.chunks_exact_mut(head_dim) {
        match mode {
            RopeMode::Interleaved => {
                for i in (0..rope_dim).step_by(2) {
                    let freq = pos_f / theta.powf(i as f32 / rope_dim as f32);
                    let (sin, cos) = freq.sin_cos();
                    let x0 = head[i];
                    let x1 = head[i + 1];
                    head[i] = x0 * cos - x1 * sin;
                    head[i + 1] = x0 * sin + x1 * cos;
                }
            }
            RopeMode::NeoX => {
                for i in 0..half {
                    let freq = pos_f / theta.powf((2 * i) as f32 / rope_dim as f32);
                    let (sin, cos) = freq.sin_cos();
                    let x0 = head[i];
                    let x1 = head[i + half];
                    head[i] = x0 * cos - x1 * sin;
                    head[i + half] = x0 * sin + x1 * cos;
                }
            }
        }
    }
    Ok(())
}

/// Runs a sparse Mixture-of-Experts FFN step (shared by `LlamaModel` and `DeepSeek2Model`).
/// Pre-quantizes `x` to `Q8_0` ONCE and reuses across router + all active experts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_moe_ffn<B: Backend>(
    backend: &B,
    moe: &MoeFfnWeights,
    activation: FfnActivation,
    x: &[f32],
    out: &mut [f32],
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    tmp_buf: &mut [f32],
    logits_buf: &mut [f32],
) -> Result<()> {
    let mut scores = vec![0.0f32; moe.num_experts];
    let mut order = Vec::with_capacity(moe.num_experts);
    let mut x_q8 = PreQuantQ8::default();
    run_moe_ffn_cached(
        backend,
        moe,
        activation,
        x,
        out,
        gate_buf,
        up_buf,
        tmp_buf,
        logits_buf,
        &mut scores,
        &mut order,
        &mut x_q8,
    )
}

/// Zero-allocation, pre-quantized MoE FFN step reusing caller-owned scratch buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_moe_ffn_cached<B: Backend>(
    backend: &B,
    moe: &MoeFfnWeights,
    activation: FfnActivation,
    x: &[f32],
    out: &mut [f32],
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    tmp_buf: &mut [f32],
    logits_buf: &mut [f32],
    scores_buf: &mut [f32],
    order: &mut Vec<usize>,
    x_q8: &mut PreQuantQ8,
) -> Result<()> {
    let n_exp = moe.num_experts;
    let top_k = moe.top_k.min(n_exp);
    let mdim = moe.moe_ffn_dim;
    let dim = x.len();

    let can_preq = dim % 32 == 0;
    let q8_opt = if can_preq {
        backend.quantize_q8(x, x_q8)?;
        Some(&*x_q8)
    } else {
        None
    };

    let logits = &mut logits_buf[..n_exp];
    moe.router.matvec_preq(backend, x, q8_opt, logits)?;

    // Convert router logits to routing scores (softmax or sigmoid).
    let scores = &mut scores_buf[..n_exp];
    match moe.scoring {
        MoeScoring::Softmax => {
            scores.copy_from_slice(logits);
            backend.softmax(scores)?;
        }
        MoeScoring::Sigmoid => {
            for i in 0..n_exp {
                scores[i] = 1.0 / (1.0 + (-logits[i]).exp());
            }
        }
    }

    // Apply optional auxiliary-loss-free selection bias (DeepSeek-V3/R1, LFM2.5) for top-k ranking only.
    order.clear();
    order.extend(0..n_exp);
    order.sort_by(|&a, &b| {
        let sa = scores[a] + moe.router_bias.as_ref().map(|r| r[a]).unwrap_or(0.0);
        let sb = scores[b] + moe.router_bias.as_ref().map(|r| r[b]).unwrap_or(0.0);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate(top_k);

    let mut weight_sum = 0.0f32;
    for &idx in order.iter() {
        weight_sum += scores[idx];
    }
    let norm_denom = if moe.norm_weights && weight_sum > 0.0 {
        weight_sum
    } else {
        1.0
    };

    out.fill(0.0);
    for &idx in order.iter() {
        let w = (scores[idx] / norm_denom) * moe.weights_scale;
        let g = &mut gate_buf[..mdim];
        let u = &mut up_buf[..mdim];
        moe.w_gate_exps[idx].matvec_preq(backend, x, q8_opt, g)?;
        moe.w_up_exps[idx].matvec_preq(backend, x, q8_opt, u)?;
        apply_activation(g, activation, backend);
        for i in 0..mdim {
            g[i] *= u[i];
        }
        moe.w_down_exps[idx].matvec(backend, g, tmp_buf)?;
        for i in 0..dim {
            out[i] += w * tmp_buf[i];
        }
    }

    if let Some(sh) = &moe.shared {
        let sh_dim = sh.ffn_dim();
        let g = &mut gate_buf[..sh_dim];
        let u = &mut up_buf[..sh_dim];
        sh.w_gate.matvec(backend, x, g)?;
        sh.w_up.matvec(backend, x, u)?;
        apply_activation(g, activation, backend);
        for i in 0..sh_dim {
            g[i] *= u[i];
        }
        sh.w_down.matvec(backend, g, tmp_buf)?;
        let sh_scale = if let Some(gate_vec) = &sh.gate_inp {
            let mut dot = 0.0f32;
            for i in 0..dim.min(gate_vec.len()) {
                dot += gate_vec[i] * x[i];
            }
            1.0 / (1.0 + (-dot).exp())
        } else {
            1.0
        };
        for i in 0..dim {
            out[i] += sh_scale * tmp_buf[i];
        }
    }

    Ok(())
}

pub(crate) fn load_matrix_from_gguf(
    gguf: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<WeightMatrix> {
    let info = gguf.tensor_info(name).ok_or_else(|| NyrakError::InvalidData {
        context: "load_matrix_from_gguf",
        message: format!("missing tensor '{name}'"),
    })?;
    let expected_numel = rows.checked_mul(cols).ok_or_else(|| NyrakError::InvalidData {
        context: "load_matrix_from_gguf",
        message: format!("shape overflow for '{name}' [{rows}, {cols}]"),
    })?;
    if info.numel()? != expected_numel {
        return Err(NyrakError::ShapeMismatch {
            context: "load_matrix_from_gguf",
            expected: format!("{expected_numel} elements for '{name}' [{rows}, {cols}]"),
            got: format!("{} elements (dims {:?})", info.numel()?, info.dims),
        });
    }
    if info.dtype == GgmlType::Q8_0 && cols % 32 == 0 {
        return Ok(WeightMatrix::Q8_0(gguf.read_tensor_q8_0_matrix(name)?));
    }
    if info.dtype == GgmlType::Q4_0 && cols % 32 == 0 {
        return Ok(WeightMatrix::Q4_0(gguf.read_tensor_q4_0_matrix(name)?));
    }
    if info.dtype == GgmlType::Q4K && cols % 256 == 0 {
        return Ok(WeightMatrix::Q4K(gguf.read_tensor_q4_k_matrix(name)?));
    }
    if info.dtype == GgmlType::Q6K && cols % 256 == 0 {
        return Ok(WeightMatrix::Q6K(gguf.read_tensor_q6_k_matrix(name)?));
    }
    if ExtQuantMatrix::supports(info.dtype) {
        if let Some((block_elems, _)) = info.dtype.block_layout() {
            if cols % block_elems == 0 {
                return Ok(WeightMatrix::Ext(gguf.read_tensor_ext_matrix(name)?));
            }
        }
    }
    let data = gguf.read_tensor_as_f32(name)?;
    Ok(WeightMatrix::from_f32(data, rows, cols))
}

pub(crate) fn load_optional_vec(gguf: &GgufFile, name: &str) -> Result<Option<Vec<f32>>> {
    if gguf.tensor_info(name).is_some() {
        Ok(Some(gguf.read_tensor_as_f32(name)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn load_moe_layer_from_gguf(
    gguf: &GgufFile,
    prefix: &str,
    layer_idx: usize,
    hidden_dim: usize,
    num_experts: usize,
    top_k: usize,
    default_scoring: MoeScoring,
    default_norm: bool,
) -> Result<MoeFfnWeights> {
    let gate_exps_name = format!("blk.{layer_idx}.ffn_gate_exps.weight");
    let up_exps_name = format!("blk.{layer_idx}.ffn_up_exps.weight");
    let down_exps_name = format!("blk.{layer_idx}.ffn_down_exps.weight");
    let router_name = format!("blk.{layer_idx}.ffn_gate_inp.weight");

    let gate_info = gguf.tensor_info(&gate_exps_name).ok_or_else(|| NyrakError::InvalidData {
        context: "load_moe_layer_from_gguf",
        message: format!("missing tensor '{gate_exps_name}'"),
    })?;
    let moe_ffn_dim = gate_info.dims.get(1).copied().ok_or_else(|| NyrakError::InvalidData {
        context: "load_moe_layer_from_gguf",
        message: format!("invalid dims {:?} for '{gate_exps_name}'", gate_info.dims),
    })? as usize;

    let router = load_matrix_from_gguf(gguf, &router_name, num_experts, hidden_dim)?;
    let router_bias = load_optional_vec(gguf, &format!("blk.{layer_idx}.exp_probs_b.bias"))?;
    let w_gate_exps =
        gguf.read_tensor_quantized_slices(&gate_exps_name, num_experts, moe_ffn_dim, hidden_dim)?;
    let w_up_exps =
        gguf.read_tensor_quantized_slices(&up_exps_name, num_experts, moe_ffn_dim, hidden_dim)?;
    let w_down_exps =
        gguf.read_tensor_quantized_slices(&down_exps_name, num_experts, hidden_dim, moe_ffn_dim)?;

    let weights_scale = gguf
        .metadata
        .get(&format!("{prefix}.expert_weights_scale"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1.0);
    let norm_weights = gguf
        .metadata
        .get(&format!("{prefix}.expert_weights_norm"))
        .and_then(|v| match v {
            crate::gguf::GgufValue::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(default_norm);
    let scoring = gguf
        .metadata
        .get(&format!("{prefix}.expert_gating_func"))
        .and_then(|v| v.as_u64())
        .map(|id| if id == 2 { MoeScoring::Sigmoid } else { MoeScoring::Softmax })
        .unwrap_or(default_scoring);

    let sh_gate_name = format!("blk.{layer_idx}.ffn_gate_shexp.weight");
    let shared = if let Some(sh_info) = gguf.tensor_info(&sh_gate_name) {
        let sh_dim = sh_info.dims.get(1).copied().ok_or_else(|| NyrakError::InvalidData {
            context: "load_moe_layer_from_gguf",
            message: format!("invalid dims {:?} for '{sh_gate_name}'", sh_info.dims),
        })? as usize;
        Some(SharedExpertWeights {
            w_gate: load_matrix_from_gguf(gguf, &sh_gate_name, sh_dim, hidden_dim)?,
            w_up: load_matrix_from_gguf(
                gguf,
                &format!("blk.{layer_idx}.ffn_up_shexp.weight"),
                sh_dim,
                hidden_dim,
            )?,
            w_down: load_matrix_from_gguf(
                gguf,
                &format!("blk.{layer_idx}.ffn_down_shexp.weight"),
                hidden_dim,
                sh_dim,
            )?,
            gate_inp: load_optional_vec(gguf, &format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight"))?,
        })
    } else {
        None
    };

    Ok(MoeFfnWeights {
        num_experts,
        top_k,
        moe_ffn_dim,
        scoring,
        norm_weights,
        weights_scale,
        router,
        router_bias,
        w_gate_exps,
        w_up_exps,
        w_down_exps,
        shared,
    })
}

/// Complete modern decoder-only Transformer runtime parameterized by any `Backend`.
///
/// Covers Llama, Mistral, TinyLlama, SmolLM, Qwen2/2.5 (QKV biases), Qwen3 (Q/K RMSNorm),
/// Gemma/Gemma2/Gemma3 (emb scale, GeGLU, post-norms, softcap, SWA, dual RoPE theta),
/// Phi-3/4 (fused QKV/gate-up, partial RoPE), and sparse MoE (Mixtral, Qwen2/3-MoE, Llama-4 text).
pub struct LlamaModel<B: Backend> {
    config: ModelConfig,
    weights: LlamaWeights,
    options: LlamaModelOptions,
    state: LlamaState,
    backend: B,
    rope_mode: RopeMode,
}

impl<B: Backend> LlamaModel<B> {
    pub fn from_weights(config: ModelConfig, weights: LlamaWeights, backend: B) -> Result<Self> {
        Self::from_weights_with_options(config, weights, LlamaModelOptions::default(), backend)
    }

    pub fn from_weights_with_options(
        config: ModelConfig,
        weights: LlamaWeights,
        options: LlamaModelOptions,
        backend: B,
    ) -> Result<Self> {
        if config.hidden_dim == 0
            || config.num_heads == 0
            || config.num_kv_heads == 0
            || config.num_heads % config.num_kv_heads != 0
        {
            return Err(NyrakError::InvalidData {
                context: "LlamaModel::from_weights",
                message: "invalid head/hidden dimensions".to_string(),
            });
        }
        let head_dim = options.head_dim.unwrap_or_else(|| config.hidden_dim / config.num_heads);
        if head_dim == 0 || (options.head_dim.is_none() && config.hidden_dim % config.num_heads != 0)
        {
            return Err(NyrakError::InvalidData {
                context: "LlamaModel::from_weights",
                message: "invalid head_dim configuration".to_string(),
            });
        }
        if weights.layers.len() != config.num_layers {
            return Err(NyrakError::ShapeMismatch {
                context: "LlamaModel::from_weights",
                expected: format!("{} layers", config.num_layers),
                got: format!("{} layers", weights.layers.len()),
            });
        }

        let mut max_moe_ffn = 0usize;
        let mut max_experts = 0usize;
        for l in &weights.layers {
            if let Some(m) = &l.extras.moe {
                max_moe_ffn = max_moe_ffn.max(m.moe_ffn_dim);
                if let Some(sh) = &m.shared {
                    max_moe_ffn = max_moe_ffn.max(sh.ffn_dim());
                }
                max_experts = max_experts.max(m.num_experts);
            }
        }

        let rope_dim = options.rope_dim.unwrap_or(head_dim);
        let state = LlamaState::new(
            &config,
            &weights.layers,
            head_dim,
            rope_dim,
            max_moe_ffn,
            max_experts,
            KvCacheType::F32,
        );
        Ok(Self {
            config,
            weights,
            options,
            state,
            backend,
            rope_mode: RopeMode::Interleaved,
        })
    }

    pub fn set_rope_mode(&mut self, mode: RopeMode) {
        self.rope_mode = mode;
    }

    /// Reconfigures KV cache precision (`F32`, `F16`, or `Q8_0`), freeing the old buffer immediately.
    pub fn set_kv_type(&mut self, kv_type: KvCacheType) {
        let head_dim = self.options.head_dim.unwrap_or_else(|| self.config.head_dim());
        self.state.set_kv_type(&self.config, head_dim, kv_type);
    }

    /// Current KV cache precision.
    #[inline]
    pub fn kv_type(&self) -> KvCacheType {
        self.state.kv_type
    }

    /// Exact allocated byte size of all layers' KV caches.
    #[inline]
    pub fn kv_cache_bytes(&self) -> usize {
        self.state.kv_cache_bytes()
    }

    /// Returns total RAM footprint of loaded model weights in bytes.
    pub fn weights_byte_size(&self) -> usize {
        self.weights.byte_size()
    }

    /// Loads a standard Llama-architecture GGUF file, keeping quantized weights compact in RAM.
    pub fn from_gguf(gguf: &GgufFile, backend: B) -> Result<Self> {
        let prefix = gguf.architecture().unwrap_or("llama");
        Self::from_gguf_with_prefix(gguf, prefix, backend)
    }

    /// Loads any supported modern decoder GGUF model using its metadata key prefix.
    pub fn from_gguf_with_prefix(gguf: &GgufFile, prefix: &str, backend: B) -> Result<Self> {
        Self::from_gguf_with_prefix_and_ctx(gguf, prefix, None, backend)
    }

    /// Loads any supported modern decoder GGUF model with an optional `max_context_len` cap.
    ///
    /// Capping context avoids allocating huge 32K-128K KV caches when running smaller prompts.
    pub fn from_gguf_with_prefix_and_ctx(
        gguf: &GgufFile,
        prefix: &str,
        max_context_len: Option<usize>,
        backend: B,
    ) -> Result<Self> {
        let p = prefix.to_ascii_lowercase();
        let is_gemma = matches!(p.as_str(), "gemma" | "gemma2" | "gemma3");
        let is_gemma2 = p == "gemma2";
        let is_gemma3 = p == "gemma3";
        let is_phi = matches!(p.as_str(), "phi3" | "phi4");
        let is_lfm = matches!(p.as_str(), "lfm2moe" | "lfm2");
        let is_moe_arch = matches!(p.as_str(), "mixtral" | "qwen2moe" | "qwen3moe" | "lfm2moe");

        let get_opt_usize = |suffix: &str| -> Option<usize> {
            gguf.metadata
                .get(&format!("{prefix}.{suffix}"))
                .or_else(|| gguf.metadata.get(&format!("llama.{suffix}")))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        };
        let get_usize = |suffix: &str| -> Result<usize> {
            get_opt_usize(suffix).ok_or_else(|| NyrakError::InvalidData {
                context: "LlamaModel::from_gguf_with_prefix",
                message: format!("missing metadata '{prefix}.{suffix}'"),
            })
        };
        let get_opt_f32 = |suffix: &str| -> Option<f32> {
            gguf.metadata
                .get(&format!("{prefix}.{suffix}"))
                .or_else(|| gguf.metadata.get(&format!("llama.{suffix}")))
                .and_then(|v| v.as_f32())
        };

        let vocab_size = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                crate::gguf::GgufValue::Array(items) => Some(items.len()),
                _ => None,
            })
            .or_else(|| {
                gguf.tensor_info("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|v| v as usize)
            })
            .ok_or_else(|| NyrakError::InvalidData {
                context: "LlamaModel::from_gguf_with_prefix",
                message: "unable to determine vocab_size".to_string(),
            })?;

        let num_layers = get_usize("block_count")?;
        let hidden_dim = get_usize("embedding_length")?;
        let ffn_dim = get_opt_usize("feed_forward_length")
            .or_else(|| get_opt_usize("expert_feed_forward_length"))
            .unwrap_or(0);
        let num_heads = get_usize("attention.head_count")?;
        if hidden_dim == 0 || num_heads == 0 {
            return Err(NyrakError::InvalidData {
                context: "LlamaModel::from_gguf_with_prefix",
                message: format!("invalid hidden_dim ({hidden_dim}) / num_heads ({num_heads})"),
            });
        }
        let head_dim_override = get_opt_usize("attention.key_length");
        let head_dim = match head_dim_override {
            Some(hd) if hd > 0 => hd,
            _ => {
                if hidden_dim % num_heads != 0 {
                    return Err(NyrakError::InvalidData {
                        context: "LlamaModel::from_gguf_with_prefix",
                        message: format!(
                            "hidden_dim ({hidden_dim}) not divisible by num_heads ({num_heads}) and missing attention.key_length"
                        ),
                    });
                }
                hidden_dim / num_heads
            }
        };
        // Support per-layer `attention.head_count_kv` arrays (LFM2 / LFM2.5: 0 = shortconv, >0 = GQA).
        let kv_heads_arr: Option<Vec<usize>> = gguf
            .metadata
            .get(&format!("{prefix}.attention.head_count_kv"))
            .and_then(|v| match v {
                crate::gguf::GgufValue::Array(items) => Some(
                    items
                        .iter()
                        .map(|x| x.as_u64().unwrap_or(0) as usize)
                        .collect(),
                ),
                _ => None,
            });
        let num_kv_heads = if let Some(arr) = &kv_heads_arr {
            arr.iter()
                .copied()
                .find(|&h| h > 0)
                .unwrap_or(num_heads)
        } else {
            get_opt_usize("attention.head_count_kv").unwrap_or(num_heads)
        };
        if num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(NyrakError::InvalidData {
                context: "LlamaModel::from_gguf_with_prefix",
                message: format!(
                    "invalid num_kv_heads ({num_kv_heads}) for num_heads ({num_heads})"
                ),
            });
        }
        let l_cache = get_opt_usize("shortconv.l_cache").unwrap_or(3);

        let trained_ctx = get_opt_usize("context_length").unwrap_or(2048);
        let context_len = match max_context_len {
            Some(cap) if cap > 0 => cap.min(trained_ctx),
            _ => trained_ctx,
        };
        let norm_eps = get_opt_f32("attention.layer_norm_rms_epsilon")
            .unwrap_or(if is_gemma { 1e-6 } else { 1e-5 });
        let rope_theta = get_opt_f32("rope.freq_base").unwrap_or(if is_gemma3 {
            1_000_000.0
        } else {
            10_000.0
        });
        let rope_local_theta = get_opt_f32("rope.local_freq_base").or(if is_gemma3 {
            Some(10_000.0)
        } else {
            None
        });
        let rope_dim = get_opt_usize("rope.dimension_count").filter(|&d| d > 0 && d < head_dim);
        let sliding_window = get_opt_usize("attention.sliding_window").filter(|&w| w > 0);
        let attn_softcap = get_opt_f32("attn_logit_softcapping").filter(|&c| c > 0.0);
        let final_logit_softcap = get_opt_f32("final_logit_softcapping").filter(|&c| c > 0.0);
        let query_pre_attn_scalar = get_opt_f32("attention.query_pre_attn_scalar").filter(|&v| v > 0.0);

        let num_experts = get_opt_usize("expert_count").unwrap_or(0);
        let top_k = get_opt_usize("expert_used_count").unwrap_or(2).max(1);

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let token_emb = load_matrix_from_gguf(gguf, "token_embd.weight", vocab_size, hidden_dim)?;
        let output_norm = if gguf.tensor_info("output_norm.weight").is_some() {
            gguf.read_tensor_as_f32("output_norm.weight")?
        } else if gguf.tensor_info("token_embd_norm.weight").is_some() {
            gguf.read_tensor_as_f32("token_embd_norm.weight")?
        } else {
            return Err(NyrakError::InvalidData {
                context: "LlamaModel::from_gguf_with_prefix",
                message: "missing 'output_norm.weight' (and fallback 'token_embd_norm.weight')".to_string(),
            });
        };
        let (output, tie_embeddings) = if gguf.tensor_info("output.weight").is_some() {
            (
                Some(load_matrix_from_gguf(gguf, "output.weight", vocab_size, hidden_dim)?),
                false,
            )
        } else {
            (None, true)
        };

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let attn_norm = gguf.read_tensor_as_f32(&format!("blk.{i}.attn_norm.weight"))?;
            let ffn_norm = gguf.read_tensor_as_f32(&format!("blk.{i}.ffn_norm.weight"))?;

            let layer_kv_h = kv_heads_arr
                .as_ref()
                .and_then(|arr| arr.get(i).copied())
                .unwrap_or(num_kv_heads);
            let is_shortconv = layer_kv_h == 0
                || gguf
                    .tensor_info(&format!("blk.{i}.shortconv.in_proj.weight"))
                    .is_some();

            let empty_mat = || WeightMatrix::from_f32(Vec::new(), 0, 0);
            let (wq, wk, wv, wo, q_bias, k_bias, v_bias, o_bias, q_norm, k_norm, shortconv) =
                if is_shortconv {
                    if l_cache == 0 {
                        return Err(NyrakError::InvalidData {
                            context: "LlamaModel::from_gguf_with_prefix",
                            message: "invalid shortconv.l_cache (0): must be >= 1".to_string(),
                        });
                    }
                    let in_proj = load_matrix_from_gguf(
                        gguf,
                        &format!("blk.{i}.shortconv.in_proj.weight"),
                        3 * hidden_dim,
                        hidden_dim,
                    )?;
                    let conv_name = format!("blk.{i}.shortconv.conv.weight");
                    let conv_weight = gguf.read_tensor_as_f32(&conv_name)?;
                    let expected_conv = hidden_dim * l_cache;
                    if conv_weight.len() != expected_conv {
                        return Err(NyrakError::ShapeMismatch {
                            context: "LlamaModel::from_gguf_with_prefix",
                            expected: format!("{conv_name} len {expected_conv}"),
                            got: format!("len {}", conv_weight.len()),
                        });
                    }
                    let out_proj = load_matrix_from_gguf(
                        gguf,
                        &format!("blk.{i}.shortconv.out_proj.weight"),
                        hidden_dim,
                        hidden_dim,
                    )?;
                    (
                        empty_mat(),
                        empty_mat(),
                        empty_mat(),
                        empty_mat(),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        Some(ShortConvWeights {
                            in_proj,
                            conv_weight,
                            out_proj,
                            l_cache,
                        }),
                    )
                } else {
                    // Q/K/V weights: separate tensors OR fused `blk.i.attn_qkv.weight` (Phi-3/4).
                    let qkv_name = format!("blk.{i}.attn_qkv.weight");
                    let (wq, wk, wv, qb, kb, vb) =
                        if gguf.tensor_info(&format!("blk.{i}.attn_q.weight")).is_some() {
                            (
                                load_matrix_from_gguf(gguf, &format!("blk.{i}.attn_q.weight"), q_dim, hidden_dim)?,
                                load_matrix_from_gguf(gguf, &format!("blk.{i}.attn_k.weight"), kv_dim, hidden_dim)?,
                                load_matrix_from_gguf(gguf, &format!("blk.{i}.attn_v.weight"), kv_dim, hidden_dim)?,
                                load_optional_vec(gguf, &format!("blk.{i}.attn_q.bias"))?,
                                load_optional_vec(gguf, &format!("blk.{i}.attn_k.bias"))?,
                                load_optional_vec(gguf, &format!("blk.{i}.attn_v.bias"))?,
                            )
                        } else if gguf.tensor_info(&qkv_name).is_some() {
                            let total_qkv = q_dim + 2 * kv_dim;
                            let wq = gguf.read_tensor_row_slice(&qkv_name, total_qkv, hidden_dim, 0, q_dim)?;
                            let wk = gguf.read_tensor_row_slice(&qkv_name, total_qkv, hidden_dim, q_dim, kv_dim)?;
                            let wv = gguf.read_tensor_row_slice(
                                &qkv_name,
                                total_qkv,
                                hidden_dim,
                                q_dim + kv_dim,
                                kv_dim,
                            )?;
                            let fused_bias = load_optional_vec(gguf, &format!("blk.{i}.attn_qkv.bias"))?;
                            let (qb, kb, vb) = if let Some(b) = fused_bias {
                                if b.len() != total_qkv {
                                    return Err(NyrakError::ShapeMismatch {
                                        context: "LlamaModel::from_gguf_with_prefix",
                                        expected: format!("attn_qkv.bias len {total_qkv}"),
                                        got: format!("len {}", b.len()),
                                    });
                                }
                                (
                                    Some(b[0..q_dim].to_vec()),
                                    Some(b[q_dim..q_dim + kv_dim].to_vec()),
                                    Some(b[q_dim + kv_dim..].to_vec()),
                                )
                            } else {
                                (None, None, None)
                            };
                            (wq, wk, wv, qb, kb, vb)
                        } else {
                            return Err(NyrakError::InvalidData {
                                context: "LlamaModel::from_gguf_with_prefix",
                                message: format!("missing attention Q/K/V or attn_qkv tensors for layer {i}"),
                            });
                        };
                    let wo = load_matrix_from_gguf(gguf, &format!("blk.{i}.attn_output.weight"), hidden_dim, q_dim)?;
                    let ob = load_optional_vec(gguf, &format!("blk.{i}.attn_output.bias"))?;
                    let qn = load_optional_vec(gguf, &format!("blk.{i}.attn_q_norm.weight"))?;
                    let kn = load_optional_vec(gguf, &format!("blk.{i}.attn_k_norm.weight"))?;
                    (wq, wk, wv, wo, qb, kb, vb, ob, qn, kn, None)
                };
            let post_attn_norm = load_optional_vec(gguf, &format!("blk.{i}.post_attention_norm.weight"))?;
            let post_ffw_norm = load_optional_vec(gguf, &format!("blk.{i}.post_ffw_norm.weight"))?;

            // Check if this layer is MoE (`ffn_gate_exps.weight` exists) or dense.
            let is_layer_moe = num_experts > 0
                && gguf.tensor_info(&format!("blk.{i}.ffn_gate_exps.weight")).is_some();

            let (w_gate, w_up, w_down, moe) = if is_layer_moe {
                let moe_w = load_moe_layer_from_gguf(
                    gguf,
                    prefix,
                    i,
                    hidden_dim,
                    num_experts,
                    top_k,
                    if is_lfm { MoeScoring::Sigmoid } else { MoeScoring::Softmax },
                    true,
                )?;
                let empty = WeightMatrix::from_f32(Vec::new(), 0, 0);
                (empty.clone(), empty.clone(), empty, Some(moe_w))
            } else {
                let up_name = format!("blk.{i}.ffn_up.weight");
                let gate_name = format!("blk.{i}.ffn_gate.weight");
                let (wg, wu) = if gguf.tensor_info(&gate_name).is_some() {
                    (
                        load_matrix_from_gguf(gguf, &gate_name, ffn_dim, hidden_dim)?,
                        load_matrix_from_gguf(gguf, &up_name, ffn_dim, hidden_dim)?,
                    )
                } else {
                    // Fused Phi-3/4 `ffn_up.weight` of shape `[2 * ffn_dim, hidden_dim]`: [gate, up].
                    let total_up = 2 * ffn_dim;
                    (
                        gguf.read_tensor_row_slice(&up_name, total_up, hidden_dim, 0, ffn_dim)?,
                        gguf.read_tensor_row_slice(&up_name, total_up, hidden_dim, ffn_dim, ffn_dim)?,
                    )
                };
                let wd = load_matrix_from_gguf(
                    gguf,
                    &format!("blk.{i}.ffn_down.weight"),
                    hidden_dim,
                    ffn_dim,
                )?;
                (wg, wu, wd, None)
            };

            // Sliding window assignment: Gemma2 alternates every layer; Gemma3 uses 5 local : 1 global.
            let layer_swa = if let Some(w) = sliding_window {
                if is_gemma2 {
                    if i % 2 == 0 { Some(w) } else { None }
                } else if is_gemma3 {
                    if (i + 1) % 6 == 0 { None } else { Some(w) }
                } else {
                    Some(w)
                }
            } else {
                None
            };
            let layer_rope_theta = if is_gemma3 && layer_swa.is_some() {
                rope_local_theta
            } else {
                None
            };

            layers.push(LlamaLayerWeights {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                ffn_norm,
                w_gate,
                w_up,
                w_down,
                extras: LlamaLayerExtras {
                    q_bias,
                    k_bias,
                    v_bias,
                    o_bias,
                    q_norm,
                    k_norm,
                    post_attn_norm,
                    post_ffw_norm,
                    sliding_window: layer_swa,
                    rope_theta: layer_rope_theta,
                    moe,
                    shortconv,
                },
            });
        }

        let arch = if is_gemma {
            Architecture::Gemma
        } else if is_phi {
            Architecture::Phi
        } else if is_moe_arch || layers.iter().any(|l| l.extras.moe.is_some()) {
            Architecture::Moe
        } else {
            Architecture::Llama
        };

        let config = ModelConfig {
            architecture: arch,
            vocab_size,
            context_len,
            num_layers,
            hidden_dim,
            ffn_dim,
            num_heads,
            num_kv_heads,
            norm_eps,
            rope_theta,
            tie_embeddings,
        };
        let options = LlamaModelOptions {
            head_dim: Some(head_dim),
            rope_dim,
            emb_scale: if is_gemma { (hidden_dim as f32).sqrt() } else { 1.0 },
            attn_scale: query_pre_attn_scalar.map(|s| 1.0 / s.sqrt()),
            attn_softcap,
            final_logit_softcap,
            ffn_activation: if is_gemma {
                FfnActivation::GeGlu
            } else {
                FfnActivation::SwiGlu
            },
        };
        let weights = LlamaWeights {
            token_emb,
            layers,
            output_norm,
            output,
        };
        Self::from_weights_with_options(config, weights, options, backend)
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }
}

impl<B: Backend> Model for LlamaModel<B> {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn reset(&mut self) {
        self.state.reset();
    }

    fn forward_token(&mut self, token_id: usize, pos: usize, out_logits: &mut [f32]) -> Result<()> {
        self.forward_token_with_logits(token_id, pos, true, out_logits)
    }

    fn forward_token_with_logits(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        out_logits: &mut [f32],
    ) -> Result<()> {
        if pos >= self.config.context_len {
            return Err(NyrakError::OutOfBounds {
                context: "LlamaModel::forward_token",
                index: pos,
                len: self.config.context_len,
            });
        }
        if compute_logits && out_logits.len() != self.config.vocab_size {
            return Err(NyrakError::ShapeMismatch {
                context: "LlamaModel::forward_token",
                expected: format!("out_logits len {}", self.config.vocab_size),
                got: format!("out_logits len {}", out_logits.len()),
            });
        }

        let dim = self.config.hidden_dim;
        let ffn_dim = self.config.ffn_dim;
        let head_dim = self.options.head_dim.unwrap_or_else(|| self.config.head_dim());
        let rope_dim = self.options.rope_dim.unwrap_or(head_dim);
        let attn_scale = self.options.attn_scale.unwrap_or(1.0 / (head_dim as f32).sqrt());
        let seq_len = pos + 1;

        self.weights
            .token_emb
            .embedding_lookup(&self.backend, token_id, &mut self.state.x)?;
        if self.options.emb_scale != 1.0 {
            let s = self.options.emb_scale;
            for v in &mut self.state.x {
                *v *= s;
            }
        }

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            let ex = &layer.extras;

            self.backend.rmsnorm(
                &self.state.x,
                &layer.attn_norm,
                self.config.norm_eps,
                &mut self.state.xb,
            )?;

            if let Some(sc) = &ex.shortconv {
                let st = self.state.shortconv_state[layer_idx]
                    .as_mut()
                    .expect("shortconv state allocated for shortconv layer");
                run_shortconv_step(
                    &self.backend,
                    sc,
                    st,
                    &self.state.xb,
                    &mut self.state.sc_bcx,
                    &mut self.state.sc_y,
                    &mut self.state.xb2,
                )?;
            } else {
                // Quantize `xb` ONCE and balance q+k+v rows across ALL worker threads!
                let use_preq = dim % 32 == 0
                    && (layer.wq.is_quantized() || layer.wk.is_quantized() || layer.wv.is_quantized());
                if use_preq {
                    self.backend.quantize_q8(&self.state.xb, &mut self.state.xb_q8)?;
                    let q8 = Some(&self.state.xb_q8);
                    let q_len = self.state.q.len();
                    let k_len = self.state.k.len();
                    let v_len = self.state.v.len();
                    let total_rows = q_len + k_len + v_len;
                    let r_chunk = 16usize;
                    let n_tasks = (total_rows + r_chunk - 1) / r_chunk;
                    let q_ptr = self.state.q.as_mut_ptr() as usize;
                    let k_ptr = self.state.k.as_mut_ptr() as usize;
                    let v_ptr = self.state.v.as_mut_ptr() as usize;
                    let xb_ref = &self.state.xb;
                    self.backend.parallel_dispatch(n_tasks, &|task| {
                        let start = task * r_chunk;
                        let end = (start + r_chunk).min(total_rows);
                        // SAFETY: disjoint row chunks within q, k, v buffers.
                        unsafe {
                            let mut r = start;
                            while r < end {
                                if r < q_len {
                                    let ce = end.min(q_len);
                                    let out = std::slice::from_raw_parts_mut((q_ptr as *mut f32).add(r), ce - r);
                                    let _ = layer.wq.matvec_preq_rows(r, xb_ref, q8, out);
                                    r = ce;
                                } else if r < q_len + k_len {
                                    let lr = r - q_len;
                                    let ce = (end - q_len).min(k_len);
                                    let out = std::slice::from_raw_parts_mut((k_ptr as *mut f32).add(lr), ce - lr);
                                    let _ = layer.wk.matvec_preq_rows(lr, xb_ref, q8, out);
                                    r = q_len + ce;
                                } else {
                                    let lr = r - q_len - k_len;
                                    let ce = (end - q_len - k_len).min(v_len);
                                    let out = std::slice::from_raw_parts_mut((v_ptr as *mut f32).add(lr), ce - lr);
                                    let _ = layer.wv.matvec_preq_rows(lr, xb_ref, q8, out);
                                    r = q_len + k_len + ce;
                                }
                            }
                        }
                    });
                } else {
                    layer.wq.matvec(&self.backend, &self.state.xb, &mut self.state.q)?;
                    layer.wk.matvec(&self.backend, &self.state.xb, &mut self.state.k)?;
                    layer.wv.matvec(&self.backend, &self.state.xb, &mut self.state.v)?;
                }

                if let Some(b) = &ex.q_bias {
                    for (q, &bv) in self.state.q.iter_mut().zip(b.iter()) {
                        *q += bv;
                    }
                }
                if let Some(b) = &ex.k_bias {
                    for (k, &bv) in self.state.k.iter_mut().zip(b.iter()) {
                        *k += bv;
                    }
                }
                if let Some(b) = &ex.v_bias {
                    for (v, &bv) in self.state.v.iter_mut().zip(b.iter()) {
                        *v += bv;
                    }
                }

                // Optional per-head Q/K RMSNorm (Qwen3, Gemma3, LFM2/LFM2.5) — zero heap allocs!
                if let Some(qn) = &ex.q_norm {
                    let tmp = &mut self.state.norm_tmp[..head_dim];
                    for head in self.state.q.chunks_exact_mut(head_dim) {
                        self.backend.rmsnorm(head, qn, self.config.norm_eps, tmp)?;
                        head.copy_from_slice(tmp);
                    }
                }
                if let Some(kn) = &ex.k_norm {
                    let tmp = &mut self.state.norm_tmp[..head_dim];
                    for head in self.state.k.chunks_exact_mut(head_dim) {
                        self.backend.rmsnorm(head, kn, self.config.norm_eps, tmp)?;
                        head.copy_from_slice(tmp);
                    }
                }

                if let Some(local_theta) = ex.rope_theta {
                    apply_rope_with_dim(
                        &mut self.state.q,
                        pos,
                        head_dim,
                        rope_dim,
                        local_theta,
                        self.rope_mode,
                    )?;
                    apply_rope_with_dim(
                        &mut self.state.k,
                        pos,
                        head_dim,
                        rope_dim,
                        local_theta,
                        self.rope_mode,
                    )?;
                } else {
                    let half = rope_dim / 2;
                    let off = pos * half;
                    let cos_row = &self.state.rope_cos[off..off + half];
                    let sin_row = &self.state.rope_sin[off..off + half];
                    apply_rope_cached(&mut self.state.q, head_dim, rope_dim, cos_row, sin_row, self.rope_mode);
                    apply_rope_cached(&mut self.state.k, head_dim, rope_dim, cos_row, sin_row, self.rope_mode);
                }

                let kv = self.state.kv_cache[layer_idx]
                    .as_mut()
                    .expect("kv_cache allocated for attention layer");
                kv.store(pos, &self.state.k, &self.state.v)?;

                if self.options.attn_scale.is_none()
                    && self.options.attn_softcap.is_none()
                    && ex.sliding_window.is_none()
                {
                    if let Some((kc, vc)) = kv.as_f32_slices() {
                        self.backend.causal_attention_step(
                            &self.state.q,
                            kc,
                            vc,
                            seq_len,
                            self.config.num_heads,
                            self.config.num_kv_heads,
                            head_dim,
                            &mut self.state.scores,
                            &mut self.state.attn_out,
                        )?;
                    } else {
                        kv.causal_attention(
                            &self.state.q,
                            seq_len,
                            self.config.num_heads,
                            attn_scale,
                            None,
                            None,
                            &mut self.state.scores,
                            &mut self.state.attn_out,
                        );
                    }
                } else {
                    kv.causal_attention(
                        &self.state.q,
                        seq_len,
                        self.config.num_heads,
                        attn_scale,
                        self.options.attn_softcap,
                        ex.sliding_window,
                        &mut self.state.scores,
                        &mut self.state.attn_out,
                    );
                }

                layer.wo.matvec(&self.backend, &self.state.attn_out, &mut self.state.xb2)?;
                if let Some(b) = &ex.o_bias {
                    for (o, &bv) in self.state.xb2.iter_mut().zip(b.iter()) {
                        *o += bv;
                    }
                }
            }
            if let Some(pan) = &ex.post_attn_norm {
                let normed = &mut self.state.norm_tmp[..dim];
                self.backend.rmsnorm(&self.state.xb2, pan, self.config.norm_eps, normed)?;
                self.state.xb2.copy_from_slice(normed);
            }
            for i in 0..dim {
                self.state.x[i] += self.state.xb2[i];
            }

            self.backend.rmsnorm(
                &self.state.x,
                &layer.ffn_norm,
                self.config.norm_eps,
                &mut self.state.xb,
            )?;

            if let Some(moe) = &ex.moe {
                run_moe_ffn_cached(
                    &self.backend,
                    moe,
                    self.options.ffn_activation,
                    &self.state.xb,
                    &mut self.state.xb2,
                    &mut self.state.moe_gate,
                    &mut self.state.moe_up,
                    &mut self.state.moe_tmp,
                    &mut self.state.moe_logits,
                    &mut self.state.moe_scores,
                    &mut self.state.moe_order,
                    &mut self.state.xb_q8,
                )?;
            } else {
                // Quantize `xb` ONCE and balance w_gate + w_up rows across ALL worker threads!
                let use_preq = dim % 32 == 0
                    && (layer.w_gate.is_quantized() || layer.w_up.is_quantized());
                if use_preq {
                    self.backend.quantize_q8(&self.state.xb, &mut self.state.xb_q8)?;
                    let q8 = Some(&self.state.xb_q8);
                    let total_rows = 2 * ffn_dim;
                    let r_chunk = 16usize;
                    let n_tasks = (total_rows + r_chunk - 1) / r_chunk;
                    let hb_ptr = self.state.hb.as_mut_ptr() as usize;
                    let hb2_ptr = self.state.hb2.as_mut_ptr() as usize;
                    let xb_ref = &self.state.xb;
                    self.backend.parallel_dispatch(n_tasks, &|task| {
                        let start = task * r_chunk;
                        let end = (start + r_chunk).min(total_rows);
                        // SAFETY: disjoint row slices inside hb and hb2 buffers.
                        unsafe {
                            let mut r = start;
                            while r < end {
                                if r < ffn_dim {
                                    let ce = end.min(ffn_dim);
                                    let out = std::slice::from_raw_parts_mut((hb_ptr as *mut f32).add(r), ce - r);
                                    let _ = layer.w_gate.matvec_preq_rows(r, xb_ref, q8, out);
                                    r = ce;
                                } else {
                                    let lr = r - ffn_dim;
                                    let ce = (end - ffn_dim).min(ffn_dim);
                                    let out = std::slice::from_raw_parts_mut((hb2_ptr as *mut f32).add(lr), ce - lr);
                                    let _ = layer.w_up.matvec_preq_rows(lr, xb_ref, q8, out);
                                    r = ffn_dim + ce;
                                }
                            }
                        }
                    });
                } else {
                    layer.w_gate.matvec(&self.backend, &self.state.xb, &mut self.state.hb)?;
                    layer.w_up.matvec(&self.backend, &self.state.xb, &mut self.state.hb2)?;
                }
                apply_activation(&mut self.state.hb, self.options.ffn_activation, &self.backend);
                for i in 0..ffn_dim {
                    self.state.hb[i] *= self.state.hb2[i];
                }
                layer.w_down.matvec(&self.backend, &self.state.hb, &mut self.state.xb2)?;
            }

            if let Some(pfn) = &ex.post_ffw_norm {
                let normed = &mut self.state.norm_tmp[..dim];
                self.backend.rmsnorm(&self.state.xb2, pfn, self.config.norm_eps, normed)?;
                self.state.xb2.copy_from_slice(normed);
            }
            for i in 0..dim {
                self.state.x[i] += self.state.xb2[i];
            }
        }

        if !compute_logits {
            return Ok(());
        }

        self.backend.rmsnorm(
            &self.state.x,
            &self.weights.output_norm,
            self.config.norm_eps,
            &mut self.state.xb,
        )?;
        let out_weights = if self.config.tie_embeddings {
            &self.weights.token_emb
        } else {
            self.weights.output.as_ref().unwrap_or(&self.weights.token_emb)
        };
        out_weights.matvec(&self.backend, &self.state.xb, out_logits)?;
        if let Some(cap) = self.options.final_logit_softcap {
            softcap_in_place(out_logits, cap);
        }

        Ok(())
    }

    fn forward_prefill(&mut self, tokens: &[usize], out_logits: &mut [f32]) -> Result<()> {
        let _ = self.forward_prefill_with_cancel(tokens, out_logits, None)?;
        Ok(())
    }

    fn forward_prefill_with_cancel(
        &mut self,
        tokens: &[usize],
        out_logits: &mut [f32],
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<bool> {
        use std::sync::atomic::Ordering;
        let is_cancelled = || cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false);
        let n = tokens.len();
        if n == 0 {
            return Ok(false);
        }
        if is_cancelled() {
            return Ok(true);
        }
        if n == 1 {
            self.forward_token_with_logits(tokens[0], 0, true, out_logits)?;
            return Ok(false);
        }
        if n > self.config.context_len {
            return Err(NyrakError::OutOfBounds {
                context: "LlamaModel::forward_prefill",
                index: n,
                len: self.config.context_len,
            });
        }
        if out_logits.len() != self.config.vocab_size {
            return Err(NyrakError::ShapeMismatch {
                context: "LlamaModel::forward_prefill",
                expected: format!("out_logits len {}", self.config.vocab_size),
                got: format!("out_logits len {}", out_logits.len()),
            });
        }

        const PREFILL_CHUNK: usize = 16;
        let dim = self.config.hidden_dim;
        let ffn_dim = self.config.ffn_dim;
        let head_dim = self.options.head_dim.unwrap_or_else(|| self.config.head_dim());
        let rope_dim = self.options.rope_dim.unwrap_or(head_dim);
        let q_dim = self.config.num_heads * head_dim;
        let kv_dim = self.config.num_kv_heads * head_dim;
        let attn_scale = self.options.attn_scale.unwrap_or(1.0 / (head_dim as f32).sqrt());

        let max_b = n.min(PREFILL_CHUNK);
        let mut x_batch = vec![0.0f32; max_b * dim];
        let mut xb_batch = vec![0.0f32; max_b * dim];
        let mut xb2_batch = vec![0.0f32; max_b * dim];
        let mut q_batch = vec![0.0f32; max_b * q_dim];
        let mut k_batch = vec![0.0f32; max_b * kv_dim];
        let mut v_batch = vec![0.0f32; max_b * kv_dim];
        let mut attn_batch = vec![0.0f32; max_b * q_dim];
        let mut hb_batch = vec![0.0f32; max_b * ffn_dim];
        let mut hb2_batch = vec![0.0f32; max_b * ffn_dim];
        let mut x_q8_batch: Vec<PreQuantQ8> = (0..max_b).map(|_| PreQuantQ8::default()).collect();
        let mut norm_tmp = vec![0.0f32; head_dim.max(dim)];

        let mut base = 0usize;
        while base < n {
            if is_cancelled() {
                return Ok(true);
            }
            let b_len = (n - base).min(PREFILL_CHUNK);
            let x_b = &mut x_batch[..b_len * dim];
            let xb_b = &mut xb_batch[..b_len * dim];
            let xb2_b = &mut xb2_batch[..b_len * dim];
            let q_b = &mut q_batch[..b_len * q_dim];
            let k_b = &mut k_batch[..b_len * kv_dim];
            let v_b = &mut v_batch[..b_len * kv_dim];
            let attn_b = &mut attn_batch[..b_len * q_dim];
            let hb_b = &mut hb_batch[..b_len * ffn_dim];
            let hb2_b = &mut hb2_batch[..b_len * ffn_dim];
            let q8_b = &mut x_q8_batch[..b_len];

            for b in 0..b_len {
                let row = &mut x_b[b * dim..(b + 1) * dim];
                self.weights.token_emb.embedding_lookup(&self.backend, tokens[base + b], row)?;
                if self.options.emb_scale != 1.0 {
                    let s = self.options.emb_scale;
                    for v in row.iter_mut() {
                        *v *= s;
                    }
                }
            }

            for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
                let ex = &layer.extras;
                for b in 0..b_len {
                    self.backend.rmsnorm(
                        &x_b[b * dim..(b + 1) * dim],
                        &layer.attn_norm,
                        self.config.norm_eps,
                        &mut xb_b[b * dim..(b + 1) * dim],
                    )?;
                }

                if let Some(sc) = &ex.shortconv {
                    let st = self.state.shortconv_state[layer_idx]
                        .as_mut()
                        .expect("shortconv state allocated");
                    for b in 0..b_len {
                        run_shortconv_step(
                            &self.backend,
                            sc,
                            st,
                            &xb_b[b * dim..(b + 1) * dim],
                            &mut self.state.sc_bcx,
                            &mut self.state.sc_y,
                            &mut xb2_b[b * dim..(b + 1) * dim],
                        )?;
                    }
                } else {
                    if dim % 32 == 0
                        && (layer.wq.is_quantized() || layer.wk.is_quantized() || layer.wv.is_quantized())
                    {
                        for b in 0..b_len {
                            self.backend
                                .quantize_q8(&xb_b[b * dim..(b + 1) * dim], &mut q8_b[b])?;
                        }
                    }

                    layer.wq.matbatch_preq(&self.backend, xb_b, q8_b, b_len, q_b)?;
                    layer.wk.matbatch_preq(&self.backend, xb_b, q8_b, b_len, k_b)?;
                    layer.wv.matbatch_preq(&self.backend, xb_b, q8_b, b_len, v_b)?;

                    let kv = self.state.kv_cache[layer_idx]
                        .as_mut()
                        .expect("kv_cache allocated for attention layer");
                    for b in 0..b_len {
                        let pos = base + b;
                        let q_s = &mut q_b[b * q_dim..(b + 1) * q_dim];
                        let k_s = &mut k_b[b * kv_dim..(b + 1) * kv_dim];
                        let v_s = &mut v_b[b * kv_dim..(b + 1) * kv_dim];
                        let a_s = &mut attn_b[b * q_dim..(b + 1) * q_dim];

                        if let Some(bias) = &ex.q_bias {
                            for (q, &bv) in q_s.iter_mut().zip(bias.iter()) {
                                *q += bv;
                            }
                        }
                        if let Some(bias) = &ex.k_bias {
                            for (k, &bv) in k_s.iter_mut().zip(bias.iter()) {
                                *k += bv;
                            }
                        }
                        if let Some(bias) = &ex.v_bias {
                            for (v, &bv) in v_s.iter_mut().zip(bias.iter()) {
                                *v += bv;
                            }
                        }
                        if let Some(qn) = &ex.q_norm {
                            let tmp = &mut norm_tmp[..head_dim];
                            for head in q_s.chunks_exact_mut(head_dim) {
                                self.backend.rmsnorm(head, qn, self.config.norm_eps, tmp)?;
                                head.copy_from_slice(tmp);
                            }
                        }
                        if let Some(kn) = &ex.k_norm {
                            let tmp = &mut norm_tmp[..head_dim];
                            for head in k_s.chunks_exact_mut(head_dim) {
                                self.backend.rmsnorm(head, kn, self.config.norm_eps, tmp)?;
                                head.copy_from_slice(tmp);
                            }
                        }
                        if let Some(local_theta) = ex.rope_theta {
                            apply_rope_with_dim(q_s, pos, head_dim, rope_dim, local_theta, self.rope_mode)?;
                            apply_rope_with_dim(k_s, pos, head_dim, rope_dim, local_theta, self.rope_mode)?;
                        } else {
                            let half = rope_dim / 2;
                            let off = pos * half;
                            let cos_row = &self.state.rope_cos[off..off + half];
                            let sin_row = &self.state.rope_sin[off..off + half];
                            apply_rope_cached(q_s, head_dim, rope_dim, cos_row, sin_row, self.rope_mode);
                            apply_rope_cached(k_s, head_dim, rope_dim, cos_row, sin_row, self.rope_mode);
                        }

                        kv.store(pos, k_s, v_s)?;

                        let seq_len = pos + 1;
                        if self.options.attn_scale.is_none()
                            && self.options.attn_softcap.is_none()
                            && ex.sliding_window.is_none()
                        {
                            if let Some((kc, vc)) = kv.as_f32_slices() {
                                self.backend.causal_attention_step(
                                    q_s,
                                    kc,
                                    vc,
                                    seq_len,
                                    self.config.num_heads,
                                    self.config.num_kv_heads,
                                    head_dim,
                                    &mut self.state.scores,
                                    a_s,
                                )?;
                            } else {
                                kv.causal_attention(
                                    q_s,
                                    seq_len,
                                    self.config.num_heads,
                                    attn_scale,
                                    None,
                                    None,
                                    &mut self.state.scores,
                                    a_s,
                                );
                            }
                        } else {
                            kv.causal_attention(
                                q_s,
                                seq_len,
                                self.config.num_heads,
                                attn_scale,
                                self.options.attn_softcap,
                                ex.sliding_window,
                                &mut self.state.scores,
                                a_s,
                            );
                        }
                    }

                    if q_dim % 32 == 0 && layer.wo.is_quantized() {
                        for b in 0..b_len {
                            self.backend
                                .quantize_q8(&attn_b[b * q_dim..(b + 1) * q_dim], &mut q8_b[b])?;
                        }
                    }
                    layer.wo.matbatch_preq(&self.backend, attn_b, q8_b, b_len, xb2_b)?;
                }

                for b in 0..b_len {
                    let o_s = &mut xb2_b[b * dim..(b + 1) * dim];
                    if ex.shortconv.is_none() {
                        if let Some(bias) = &ex.o_bias {
                            for (o, &bv) in o_s.iter_mut().zip(bias.iter()) {
                                *o += bv;
                            }
                        }
                    }
                    if let Some(pan) = &ex.post_attn_norm {
                        let tmp = &mut norm_tmp[..dim];
                        self.backend.rmsnorm(o_s, pan, self.config.norm_eps, tmp)?;
                        o_s.copy_from_slice(tmp);
                    }
                    let x_s = &mut x_b[b * dim..(b + 1) * dim];
                    for i in 0..dim {
                        x_s[i] += o_s[i];
                    }
                    self.backend.rmsnorm(
                        x_s,
                        &layer.ffn_norm,
                        self.config.norm_eps,
                        &mut xb_b[b * dim..(b + 1) * dim],
                    )?;
                }

                if let Some(moe) = &ex.moe {
                    for b in 0..b_len {
                        run_moe_ffn_cached(
                            &self.backend,
                            moe,
                            self.options.ffn_activation,
                            &xb_b[b * dim..(b + 1) * dim],
                            &mut xb2_b[b * dim..(b + 1) * dim],
                            &mut self.state.moe_gate,
                            &mut self.state.moe_up,
                            &mut self.state.moe_tmp,
                            &mut self.state.moe_logits,
                            &mut self.state.moe_scores,
                            &mut self.state.moe_order,
                            &mut q8_b[b],
                        )?;
                    }
                } else {
                    if dim % 32 == 0
                        && (layer.w_gate.is_quantized() || layer.w_up.is_quantized())
                    {
                        for b in 0..b_len {
                            self.backend
                                .quantize_q8(&xb_b[b * dim..(b + 1) * dim], &mut q8_b[b])?;
                        }
                    }
                    layer.w_gate.matbatch_preq(&self.backend, xb_b, q8_b, b_len, hb_b)?;
                    layer.w_up.matbatch_preq(&self.backend, xb_b, q8_b, b_len, hb2_b)?;
                    for b in 0..b_len {
                        let g_s = &mut hb_b[b * ffn_dim..(b + 1) * ffn_dim];
                        let u_s = &hb2_b[b * ffn_dim..(b + 1) * ffn_dim];
                        apply_activation(g_s, self.options.ffn_activation, &self.backend);
                        for i in 0..ffn_dim {
                            g_s[i] *= u_s[i];
                        }
                    }
                    if ffn_dim % 32 == 0 && layer.w_down.is_quantized() {
                        for b in 0..b_len {
                            self.backend
                                .quantize_q8(&hb_b[b * ffn_dim..(b + 1) * ffn_dim], &mut q8_b[b])?;
                        }
                    }
                    layer.w_down.matbatch_preq(&self.backend, hb_b, q8_b, b_len, xb2_b)?;
                }

                for b in 0..b_len {
                    let o_s = &mut xb2_b[b * dim..(b + 1) * dim];
                    if let Some(pfn) = &ex.post_ffw_norm {
                        let tmp = &mut norm_tmp[..dim];
                        self.backend.rmsnorm(o_s, pfn, self.config.norm_eps, tmp)?;
                        o_s.copy_from_slice(tmp);
                    }
                    let x_s = &mut x_b[b * dim..(b + 1) * dim];
                    for i in 0..dim {
                        x_s[i] += o_s[i];
                    }
                }
            }

            // Compute final logits only for the very last token of the entire prompt.
            if base + b_len == n {
                let last = &x_b[(b_len - 1) * dim..b_len * dim];
                self.backend.rmsnorm(
                    last,
                    &self.weights.output_norm,
                    self.config.norm_eps,
                    &mut self.state.xb,
                )?;
                let out_weights = if self.config.tie_embeddings {
                    &self.weights.token_emb
                } else {
                    self.weights.output.as_ref().unwrap_or(&self.weights.token_emb)
                };
                out_weights.matvec(&self.backend, &self.state.xb, out_logits)?;
                if let Some(cap) = self.options.final_logit_softcap {
                    softcap_in_place(out_logits, cap);
                }
            }
            base += b_len;
        }
        Ok(false)
    }
}
