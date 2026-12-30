use crate::backend::Backend;
use crate::error::{NyrakError, Result};
use crate::gguf::GgufFile;
use crate::llama::{load_matrix_from_gguf, WeightMatrix};
use crate::model::{Architecture, Model, ModelConfig};

/// Per-layer weights for a GPT-style decoder block (LayerNorm + learned pos + GELU MLP).
#[derive(Debug, Clone)]
pub struct GptLayerWeights {
    pub ln1_weight: Vec<f32>,
    pub ln1_bias: Vec<f32>,
    pub wqkv: WeightMatrix, // [3 * hidden_dim, hidden_dim] (Q, K, V concatenated)
    pub bqkv: Option<Vec<f32>>,
    pub wo: WeightMatrix, // [hidden_dim, hidden_dim]
    pub bo: Option<Vec<f32>>,
    pub ln2_weight: Vec<f32>,
    pub ln2_bias: Vec<f32>,
    pub w_fc1: WeightMatrix, // [ffn_dim, hidden_dim]
    pub b_fc1: Option<Vec<f32>>,
    pub w_fc2: WeightMatrix, // [hidden_dim, ffn_dim]
    pub b_fc2: Option<Vec<f32>>,
}

impl GptLayerWeights {
    pub fn byte_size(&self) -> usize {
        let vec_bytes = |v: &[f32]| v.len() * std::mem::size_of::<f32>();
        let opt_bytes = |o: &Option<Vec<f32>>| o.as_deref().map(vec_bytes).unwrap_or(0);
        vec_bytes(&self.ln1_weight)
            + vec_bytes(&self.ln1_bias)
            + vec_bytes(&self.ln2_weight)
            + vec_bytes(&self.ln2_bias)
            + self.wqkv.byte_size()
            + opt_bytes(&self.bqkv)
            + self.wo.byte_size()
            + opt_bytes(&self.bo)
            + self.w_fc1.byte_size()
            + opt_bytes(&self.b_fc1)
            + self.w_fc2.byte_size()
            + opt_bytes(&self.b_fc2)
    }
}

/// Complete weights for a GPT-style decoder-only Transformer.
#[derive(Debug, Clone)]
pub struct GptWeights {
    pub token_emb: WeightMatrix,
    pub pos_emb: Vec<f32>, // [context_len, hidden_dim]
    pub layers: Vec<GptLayerWeights>,
    pub ln_f_weight: Vec<f32>,
    pub ln_f_bias: Vec<f32>,
    pub output: Option<WeightMatrix>,
}

impl GptWeights {
    pub fn byte_size(&self) -> usize {
        self.token_emb.byte_size()
            + (self.pos_emb.len() + self.ln_f_weight.len() + self.ln_f_bias.len()) * 4
            + self.output.as_ref().map(|w| w.byte_size()).unwrap_or(0)
            + self.layers.iter().map(|l| l.byte_size()).sum::<usize>()
    }
}

#[derive(Debug, Clone)]
struct GptState {
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    qkv: Vec<f32>,
    attn_out: Vec<f32>,
    hb: Vec<f32>,
    scores: Vec<f32>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
}

impl GptState {
    fn new(cfg: &ModelConfig) -> Self {
        let kv_cap = cfg.context_len * cfg.hidden_dim;
        Self {
            x: vec![0.0; cfg.hidden_dim],
            xb: vec![0.0; cfg.hidden_dim],
            xb2: vec![0.0; cfg.hidden_dim],
            qkv: vec![0.0; cfg.hidden_dim * 3],
            attn_out: vec![0.0; cfg.hidden_dim],
            hb: vec![0.0; cfg.ffn_dim],
            scores: vec![0.0; cfg.context_len],
            k_cache: vec![vec![0.0; kv_cap]; cfg.num_layers],
            v_cache: vec![vec![0.0; kv_cap]; cfg.num_layers],
        }
    }

    fn reset(&mut self) {
        for k in &mut self.k_cache {
            k.fill(0.0);
        }
        for v in &mut self.v_cache {
            v.fill(0.0);
        }
    }
}

fn add_bias(dst: &mut [f32], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for (d, &bv) in dst.iter_mut().zip(b.iter()) {
            *d += bv;
        }
    }
}

/// Complete GPT-family Transformer runtime (LayerNorm + learned positions + exact GELU).
pub struct GptModel<B: Backend> {
    config: ModelConfig,
    weights: GptWeights,
    state: GptState,
    backend: B,
}

impl<B: Backend> GptModel<B> {
    pub fn from_weights(config: ModelConfig, weights: GptWeights, backend: B) -> Result<Self> {
        if config.hidden_dim == 0
            || config.num_heads == 0
            || config.hidden_dim % config.num_heads != 0
        {
            return Err(NyrakError::InvalidData {
                context: "GptModel::from_weights",
                message: "invalid head/hidden dimensions".to_string(),
            });
        }
        if weights.layers.len() != config.num_layers {
            return Err(NyrakError::ShapeMismatch {
                context: "GptModel::from_weights",
                expected: format!("{} layers", config.num_layers),
                got: format!("{} layers", weights.layers.len()),
            });
        }
        let min_pos = config
            .context_len
            .checked_mul(config.hidden_dim)
            .ok_or_else(|| NyrakError::InvalidData {
                context: "GptModel::from_weights",
                message: "position embedding dimensions overflow".to_string(),
            })?;
        if weights.pos_emb.len() < min_pos {
            return Err(NyrakError::ShapeMismatch {
                context: "GptModel::from_weights",
                expected: format!("pos_emb len >= {min_pos}"),
                got: format!("pos_emb len {}", weights.pos_emb.len()),
            });
        }
        let state = GptState::new(&config);
        Ok(Self {
            config,
            weights,
            state,
            backend,
        })
    }

    pub fn weights_byte_size(&self) -> usize {
        self.weights.byte_size()
    }

    /// Loads a GPT-2-style GGUF file (`general.architecture == "gpt2"` or `"gpt"`).
    pub fn from_gguf(gguf: &GgufFile, backend: B) -> Result<Self> {
        let arch = gguf.architecture().unwrap_or("gpt2");
        let prefix = if arch == "gpt" { "gpt" } else { "gpt2" };

        let get_usize = |key: &str| -> Result<usize> {
            gguf.metadata
                .get(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| NyrakError::InvalidData {
                    context: "GptModel::from_gguf",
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
                context: "GptModel::from_gguf",
                message: "unable to determine vocab_size".to_string(),
            })?;

        let num_layers = get_usize(&format!("{prefix}.block_count"))?;
        let hidden_dim = get_usize(&format!("{prefix}.embedding_length"))?;
        let ffn_dim = gguf
            .metadata
            .get(&format!("{prefix}.feed_forward_length"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(hidden_dim * 4);
        let num_heads = get_usize(&format!("{prefix}.attention.head_count"))?;
        let context_len = get_usize(&format!("{prefix}.context_length"))?;
        let norm_eps = gguf
            .metadata
            .get(&format!("{prefix}.attention.layer_norm_epsilon"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5);

        let token_emb = load_matrix_from_gguf(gguf, "token_embd.weight", vocab_size, hidden_dim)?;
        let pos_emb = gguf.read_tensor_as_f32("position_embd.weight")?;
        let ln_f_weight = gguf.read_tensor_as_f32("output_norm.weight")?;
        let ln_f_bias = gguf.read_tensor_as_f32("output_norm.bias")?;
        let (output, tie_embeddings) = if gguf.tensor_info("output.weight").is_some() {
            (
                Some(load_matrix_from_gguf(gguf, "output.weight", vocab_size, hidden_dim)?),
                false,
            )
        } else {
            (None, true)
        };

        let opt_f32 = |name: &str| -> Result<Option<Vec<f32>>> {
            if gguf.tensor_info(name).is_some() {
                Ok(Some(gguf.read_tensor_as_f32(name)?))
            } else {
                Ok(None)
            }
        };

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(GptLayerWeights {
                ln1_weight: gguf.read_tensor_as_f32(&format!("blk.{i}.attn_norm.weight"))?,
                ln1_bias: gguf.read_tensor_as_f32(&format!("blk.{i}.attn_norm.bias"))?,
                wqkv: load_matrix_from_gguf(
                    gguf,
                    &format!("blk.{i}.attn_qkv.weight"),
                    hidden_dim * 3,
                    hidden_dim,
                )?,
                bqkv: opt_f32(&format!("blk.{i}.attn_qkv.bias"))?,
                wo: load_matrix_from_gguf(
                    gguf,
                    &format!("blk.{i}.attn_output.weight"),
                    hidden_dim,
                    hidden_dim,
                )?,
                bo: opt_f32(&format!("blk.{i}.attn_output.bias"))?,
                ln2_weight: gguf.read_tensor_as_f32(&format!("blk.{i}.ffn_norm.weight"))?,
                ln2_bias: gguf.read_tensor_as_f32(&format!("blk.{i}.ffn_norm.bias"))?,
                w_fc1: load_matrix_from_gguf(
                    gguf,
                    &format!("blk.{i}.ffn_up.weight"),
                    ffn_dim,
                    hidden_dim,
                )?,
                b_fc1: opt_f32(&format!("blk.{i}.ffn_up.bias"))?,
                w_fc2: load_matrix_from_gguf(
                    gguf,
                    &format!("blk.{i}.ffn_down.weight"),
                    hidden_dim,
                    ffn_dim,
                )?,
                b_fc2: opt_f32(&format!("blk.{i}.ffn_down.bias"))?,
            });
        }

        let config = ModelConfig {
            architecture: Architecture::Gpt,
            vocab_size,
            context_len,
            num_layers,
            hidden_dim,
            ffn_dim,
            num_heads,
            num_kv_heads: num_heads,
            norm_eps,
            rope_theta: 0.0,
            tie_embeddings,
        };
        let weights = GptWeights {
            token_emb,
            pos_emb,
            layers,
            ln_f_weight,
            ln_f_bias,
            output,
        };
        Self::from_weights(config, weights, backend)
    }
}

impl<B: Backend> Model for GptModel<B> {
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
                context: "GptModel::forward_token",
                index: pos,
                len: self.config.context_len,
            });
        }
        if compute_logits && out_logits.len() != self.config.vocab_size {
            return Err(NyrakError::ShapeMismatch {
                context: "GptModel::forward_token",
                expected: format!("out_logits len {}", self.config.vocab_size),
                got: format!("out_logits len {}", out_logits.len()),
            });
        }

        let dim = self.config.hidden_dim;
        let head_dim = self.config.head_dim();
        let seq_len = pos + 1;

        self.weights
            .token_emb
            .embedding_lookup(&self.backend, token_id, &mut self.state.x)?;
        let pos_off = pos * dim;
        for i in 0..dim {
            self.state.x[i] += self.weights.pos_emb[pos_off + i];
        }

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            // 1. Pre-attention LayerNorm
            self.backend.layernorm(
                &self.state.x,
                &layer.ln1_weight,
                Some(&layer.ln1_bias),
                self.config.norm_eps,
                &mut self.state.xb,
            )?;

            // 2. Combined QKV projection + optional bias
            layer
                .wqkv
                .matvec(&self.backend, &self.state.xb, &mut self.state.qkv)?;
            add_bias(&mut self.state.qkv, layer.bqkv.as_deref());

            let q = &self.state.qkv[0..dim];
            let k = &self.state.qkv[dim..2 * dim];
            let v = &self.state.qkv[2 * dim..3 * dim];

            let cache_off = pos * dim;
            self.state.k_cache[layer_idx][cache_off..cache_off + dim].copy_from_slice(k);
            self.state.v_cache[layer_idx][cache_off..cache_off + dim].copy_from_slice(v);

            // 3. Multi-head causal attention
            self.backend.causal_attention_step(
                q,
                &self.state.k_cache[layer_idx],
                &self.state.v_cache[layer_idx],
                seq_len,
                self.config.num_heads,
                self.config.num_heads,
                head_dim,
                &mut self.state.scores,
                &mut self.state.attn_out,
            )?;

            // 4. Output projection + residual add
            layer
                .wo
                .matvec(&self.backend, &self.state.attn_out, &mut self.state.xb2)?;
            add_bias(&mut self.state.xb2, layer.bo.as_deref());
            for i in 0..dim {
                self.state.x[i] += self.state.xb2[i];
            }

            // 5. Pre-FFN LayerNorm + exact GELU MLP + residual add
            self.backend.layernorm(
                &self.state.x,
                &layer.ln2_weight,
                Some(&layer.ln2_bias),
                self.config.norm_eps,
                &mut self.state.xb,
            )?;
            layer
                .w_fc1
                .matvec(&self.backend, &self.state.xb, &mut self.state.hb)?;
            add_bias(&mut self.state.hb, layer.b_fc1.as_deref());
            self.backend.gelu_exact(&mut self.state.hb);
            layer
                .w_fc2
                .matvec(&self.backend, &self.state.hb, &mut self.state.xb2)?;
            add_bias(&mut self.state.xb2, layer.b_fc2.as_deref());
            for i in 0..dim {
                self.state.x[i] += self.state.xb2[i];
            }
        }

        if !compute_logits {
            return Ok(());
        }

        // 6. Final LayerNorm + output projection
        self.backend.layernorm(
            &self.state.x,
            &self.weights.ln_f_weight,
            Some(&self.weights.ln_f_bias),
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
