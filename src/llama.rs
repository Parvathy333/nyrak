use crate::backend::Backend;
use crate::error::{NyrakError, Result};
use crate::gguf::{GgmlType, GgufFile};
use crate::model::{Architecture, Model, ModelConfig};
use crate::quant::{Q4KMatrix, Q4_0Matrix, Q6KMatrix, Q8_0Matrix};

/// RoPE element pairing convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopeMode {
    /// GGML / Llama2 adjacent-pair rotation: `(x[2i], x[2i+1])`.
    #[default]
    Interleaved,
    /// Hugging Face / GPT-NeoX half-split rotation: `(x[i], x[i + head_dim/2])`.
    NeoX,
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
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } => *cols,
            Self::Q8_0(m) => m.cols(),
            Self::Q4_0(m) => m.cols(),
            Self::Q4K(m) => m.cols(),
            Self::Q6K(m) => m.cols(),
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
        }
    }

    #[inline]
    pub fn embedding_lookup<B: Backend>(&self, backend: &B, token_id: usize, out: &mut [f32]) -> Result<()> {
        match self {
            Self::F32 { data, rows, cols } => backend.embedding_lookup(data, *rows, *cols, token_id, out),
            Self::Q8_0(m) => m.dequantize_row(token_id, out),
            Self::Q4_0(m) => m.dequantize_row(token_id, out),
            Self::Q4K(m) => m.dequantize_row(token_id, out),
            Self::Q6K(m) => m.dequantize_row(token_id, out),
        }
    }
}

/// Per-layer weights for a Llama-style decoder block.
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
    }
}

/// Complete weights for a Llama-style decoder-only model.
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
    scores: Vec<f32>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
}

impl LlamaState {
    fn new(cfg: &ModelConfig) -> Self {
        let head_dim = cfg.head_dim();
        let q_dim = cfg.num_heads * head_dim;
        let kv_dim = cfg.num_kv_heads * head_dim;
        let kv_cap = cfg.context_len * kv_dim;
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
            scores: vec![0.0; cfg.context_len],
            k_cache: vec![vec![0.0; kv_cap]; cfg.num_layers],
            v_cache: vec![vec![0.0; kv_cap]; cfg.num_layers],
        }
    }

    fn reset(&mut self) {
        for layer_k in &mut self.k_cache {
            layer_k.fill(0.0);
        }
        for layer_v in &mut self.v_cache {
            layer_v.fill(0.0);
        }
    }
}

pub(crate) fn load_matrix_from_gguf(gguf: &GgufFile, name: &str, rows: usize, cols: usize) -> Result<WeightMatrix> {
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
    let data = gguf.read_tensor_as_f32(name)?;
    Ok(WeightMatrix::from_f32(data, rows, cols))
}

fn apply_rope_neox(vec: &mut [f32], pos: usize, head_dim: usize, theta: f32) -> Result<()> {
    if head_dim == 0 || head_dim % 2 != 0 || vec.len() % head_dim != 0 {
        return Err(NyrakError::InvalidData {
            context: "apply_rope_neox",
            message: format!("head_dim ({head_dim}) must be even and divide vec len ({})", vec.len()),
        });
    }
    let half = head_dim / 2;
    let pos_f = pos as f32;
    for head in vec.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let freq = pos_f / theta.powf((2 * i) as f32 / head_dim as f32);
            let (sin, cos) = freq.sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x0 * sin + x1 * cos;
        }
    }
    Ok(())
}

/// Complete Llama-family Transformer runtime parameterized by any `Backend`.
pub struct LlamaModel<B: Backend> {
    config: ModelConfig,
    weights: LlamaWeights,
    state: LlamaState,
    backend: B,
    rope_mode: RopeMode,
}

impl<B: Backend> LlamaModel<B> {
    pub fn from_weights(config: ModelConfig, weights: LlamaWeights, backend: B) -> Result<Self> {
        if config.hidden_dim == 0
            || config.num_heads == 0
            || config.num_kv_heads == 0
            || config.hidden_dim % config.num_heads != 0
            || config.num_heads % config.num_kv_heads != 0
        {
            return Err(NyrakError::InvalidData {
                context: "LlamaModel::from_weights",
                message: "invalid head/hidden dimensions".to_string(),
            });
        }
        if weights.layers.len() != config.num_layers {
            return Err(NyrakError::ShapeMismatch {
                context: "LlamaModel::from_weights",
                expected: format!("{} layers", config.num_layers),
                got: format!("{} layers", weights.layers.len()),
            });
        }
        let state = LlamaState::new(&config);
        Ok(Self {
            config,
            weights,
            state,
            backend,
            rope_mode: RopeMode::Interleaved,
        })
    }

    pub fn set_rope_mode(&mut self, mode: RopeMode) {
        self.rope_mode = mode;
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

    /// Loads any Llama-family GGUF model using its metadata key prefix (`llama`, `mistral`, `qwen2`, etc.).
    pub fn from_gguf_with_prefix(gguf: &GgufFile, prefix: &str, backend: B) -> Result<Self> {
        let get_usize = |suffix: &str| -> Result<usize> {
            let key = format!("{prefix}.{suffix}");
            gguf.metadata
                .get(&key)
                .or_else(|| gguf.metadata.get(&format!("llama.{suffix}")))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| NyrakError::InvalidData {
                    context: "LlamaModel::from_gguf_with_prefix",
                    message: format!("missing metadata '{key}'"),
                })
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
        let ffn_dim = get_usize("feed_forward_length")?;
        let num_heads = get_usize("attention.head_count")?;
        if hidden_dim == 0 || num_heads == 0 || hidden_dim % num_heads != 0 {
            return Err(NyrakError::InvalidData {
                context: "LlamaModel::from_gguf_with_prefix",
                message: format!(
                    "invalid hidden_dim ({hidden_dim}) / num_heads ({num_heads})"
                ),
            });
        }
        let num_kv_heads = gguf
            .metadata
            .get(&format!("{prefix}.attention.head_count_kv"))
            .or_else(|| gguf.metadata.get("llama.attention.head_count_kv"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(num_heads);
        if num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(NyrakError::InvalidData {
                context: "LlamaModel::from_gguf_with_prefix",
                message: format!(
                    "invalid num_kv_heads ({num_kv_heads}) for num_heads ({num_heads})"
                ),
            });
        }
        let context_len = gguf
            .metadata
            .get(&format!("{prefix}.context_length"))
            .or_else(|| gguf.metadata.get("llama.context_length"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(2048);
        let norm_eps = gguf
            .metadata
            .get(&format!("{prefix}.attention.layer_norm_rms_epsilon"))
            .or_else(|| gguf.metadata.get("llama.attention.layer_norm_rms_epsilon"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5);
        let rope_theta = gguf
            .metadata
            .get(&format!("{prefix}.rope.freq_base"))
            .or_else(|| gguf.metadata.get("llama.rope.freq_base"))
            .and_then(|v| v.as_f32())
            .unwrap_or(10_000.0);

        let head_dim = hidden_dim / num_heads;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let token_emb = load_matrix_from_gguf(gguf, "token_embd.weight", vocab_size, hidden_dim)?;
        let output_norm = gguf.read_tensor_as_f32("output_norm.weight")?;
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
            layers.push(LlamaLayerWeights {
                attn_norm: gguf.read_tensor_as_f32(&format!("blk.{i}.attn_norm.weight"))?,
                wq: load_matrix_from_gguf(gguf, &format!("blk.{i}.attn_q.weight"), q_dim, hidden_dim)?,
                wk: load_matrix_from_gguf(gguf, &format!("blk.{i}.attn_k.weight"), kv_dim, hidden_dim)?,
                wv: load_matrix_from_gguf(gguf, &format!("blk.{i}.attn_v.weight"), kv_dim, hidden_dim)?,
                wo: load_matrix_from_gguf(gguf, &format!("blk.{i}.attn_output.weight"), hidden_dim, q_dim)?,
                ffn_norm: gguf.read_tensor_as_f32(&format!("blk.{i}.ffn_norm.weight"))?,
                w_gate: load_matrix_from_gguf(gguf, &format!("blk.{i}.ffn_gate.weight"), ffn_dim, hidden_dim)?,
                w_up: load_matrix_from_gguf(gguf, &format!("blk.{i}.ffn_up.weight"), ffn_dim, hidden_dim)?,
                w_down: load_matrix_from_gguf(gguf, &format!("blk.{i}.ffn_down.weight"), hidden_dim, ffn_dim)?,
            });
        }

        let config = ModelConfig {
            architecture: Architecture::Llama,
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
        let weights = LlamaWeights {
            token_emb,
            layers,
            output_norm,
            output,
        };
        Self::from_weights(config, weights, backend)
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
        let head_dim = self.config.head_dim();
        let kv_dim = self.config.num_kv_heads * head_dim;
        let seq_len = pos + 1;

        self.weights
            .token_emb
            .embedding_lookup(&self.backend, token_id, &mut self.state.x)?;

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            self.backend.rmsnorm(
                &self.state.x,
                &layer.attn_norm,
                self.config.norm_eps,
                &mut self.state.xb,
            )?;

            layer.wq.matvec(&self.backend, &self.state.xb, &mut self.state.q)?;
            layer.wk.matvec(&self.backend, &self.state.xb, &mut self.state.k)?;
            layer.wv.matvec(&self.backend, &self.state.xb, &mut self.state.v)?;

            match self.rope_mode {
                RopeMode::Interleaved => {
                    self.backend.rope(&mut self.state.q, pos, head_dim, self.config.rope_theta)?;
                    self.backend.rope(&mut self.state.k, pos, head_dim, self.config.rope_theta)?;
                }
                RopeMode::NeoX => {
                    apply_rope_neox(&mut self.state.q, pos, head_dim, self.config.rope_theta)?;
                    apply_rope_neox(&mut self.state.k, pos, head_dim, self.config.rope_theta)?;
                }
            }

            let cache_offset = pos * kv_dim;
            self.state.k_cache[layer_idx][cache_offset..cache_offset + kv_dim]
                .copy_from_slice(&self.state.k);
            self.state.v_cache[layer_idx][cache_offset..cache_offset + kv_dim]
                .copy_from_slice(&self.state.v);

            self.backend.causal_attention_step(
                &self.state.q,
                &self.state.k_cache[layer_idx],
                &self.state.v_cache[layer_idx],
                seq_len,
                self.config.num_heads,
                self.config.num_kv_heads,
                head_dim,
                &mut self.state.scores,
                &mut self.state.attn_out,
            )?;

            layer.wo.matvec(&self.backend, &self.state.attn_out, &mut self.state.xb2)?;
            for i in 0..dim {
                self.state.x[i] += self.state.xb2[i];
            }

            self.backend.rmsnorm(
                &self.state.x,
                &layer.ffn_norm,
                self.config.norm_eps,
                &mut self.state.xb,
            )?;

            layer.w_gate.matvec(&self.backend, &self.state.xb, &mut self.state.hb)?;
            layer.w_up.matvec(&self.backend, &self.state.xb, &mut self.state.hb2)?;
            self.backend.silu(&mut self.state.hb);
            for i in 0..ffn_dim {
                self.state.hb[i] *= self.state.hb2[i];
            }

            layer.w_down.matvec(&self.backend, &self.state.hb, &mut self.state.xb2)?;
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

        Ok(())
    }
}
