use crate::backend::Backend;
use crate::error::{NyrakError, Result};
use crate::gguf::GgufFile;
use crate::llama::{
    apply_rope_with_dim, load_matrix_from_gguf, load_moe_layer_from_gguf, run_moe_ffn,
    FfnActivation, MoeFfnWeights, MoeScoring, RopeMode, WeightMatrix,
};
use crate::model::{Architecture, Model, ModelConfig};

/// Query projection variant for DeepSeek-V2 / V3 / R1 Multi-head Latent Attention (MLA).
#[derive(Debug, Clone)]
pub enum DeepSeekQueryProj {
    /// Uncompressed query projection (`q_lora_rank == 0`).
    Direct(WeightMatrix),
    /// Low-rank compressed query projection (`attn_q_a` -> `attn_q_a_norm` -> `attn_q_b`).
    Compressed {
        w_a: WeightMatrix,
        a_norm: Vec<f32>,
        w_b: WeightMatrix,
    },
}

impl DeepSeekQueryProj {
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Direct(w) => w.byte_size(),
            Self::Compressed { w_a, a_norm, w_b } => {
                w_a.byte_size() + a_norm.len() * 4 + w_b.byte_size()
            }
        }
    }
}

/// FFN variant inside a DeepSeek2 layer (leading layers are dense; subsequent layers are MoE).
#[derive(Debug, Clone)]
pub enum DeepSeekFfn {
    Dense {
        w_gate: WeightMatrix,
        w_up: WeightMatrix,
        w_down: WeightMatrix,
    },
    Moe(MoeFfnWeights),
}

impl DeepSeekFfn {
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Dense { w_gate, w_up, w_down } => {
                w_gate.byte_size() + w_up.byte_size() + w_down.byte_size()
            }
            Self::Moe(m) => m.byte_size(),
        }
    }
}

/// Per-layer weights for DeepSeek-V2 / V3 / R1 (`deepseek2` GGUF architecture).
#[derive(Debug, Clone)]
pub struct DeepSeek2LayerWeights {
    pub attn_norm: Vec<f32>,
    pub q_proj: DeepSeekQueryProj,
    /// Compressed KV + shared rotary key projection: `[kv_lora_rank + qk_rope_dim, hidden_dim]`.
    pub w_kv_a_mqa: WeightMatrix,
    /// RMSNorm applied to compressed KV latent `[kv_lora_rank]`.
    pub kv_a_norm: Vec<f32>,
    /// Per-head KV expansion `[num_heads * (qk_nope_dim + v_head_dim), kv_lora_rank]`.
    pub w_kv_b: WeightMatrix,
    /// Output projection `[hidden_dim, num_heads * v_head_dim]`.
    pub w_o: WeightMatrix,
    pub ffn_norm: Vec<f32>,
    pub ffn: DeepSeekFfn,
}

impl DeepSeek2LayerWeights {
    pub fn byte_size(&self) -> usize {
        (self.attn_norm.len() + self.kv_a_norm.len() + self.ffn_norm.len()) * 4
            + self.q_proj.byte_size()
            + self.w_kv_a_mqa.byte_size()
            + self.w_kv_b.byte_size()
            + self.w_o.byte_size()
            + self.ffn.byte_size()
    }
}

/// Complete weights for a DeepSeek-V2 / V3 / R1 model.
#[derive(Debug, Clone)]
pub struct DeepSeek2Weights {
    pub token_emb: WeightMatrix,
    pub layers: Vec<DeepSeek2LayerWeights>,
    pub output_norm: Vec<f32>,
    pub output: Option<WeightMatrix>,
}

impl DeepSeek2Weights {
    pub fn byte_size(&self) -> usize {
        self.token_emb.byte_size()
            + self.output_norm.len() * 4
            + self.output.as_ref().map(|w| w.byte_size()).unwrap_or(0)
            + self.layers.iter().map(|l| l.byte_size()).sum::<usize>()
    }
}

/// MLA-specific dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepSeek2Dims {
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_dim: usize,
    pub qk_rope_dim: usize,
    pub v_head_dim: usize,
}

impl DeepSeek2Dims {
    #[inline]
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_dim + self.qk_rope_dim
    }
}

struct DeepSeek2State {
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q_latent: Vec<f32>,
    q_latent_norm: Vec<f32>,
    q_full: Vec<f32>,
    kv_a: Vec<f32>,
    kv_latent_norm: Vec<f32>,
    kv_expanded: Vec<f32>,
    attn_out: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    moe_gate: Vec<f32>,
    moe_up: Vec<f32>,
    moe_tmp: Vec<f32>,
    moe_logits: Vec<f32>,
    /// Compact MLA KV cache: stores `[kv_lora_rank + qk_rope_dim]` per token per layer.
    latent_cache: Vec<Vec<f32>>,
}

impl DeepSeek2State {
    fn new(cfg: &ModelConfig, dims: DeepSeek2Dims, max_moe_ffn: usize, max_experts: usize) -> Self {
        let h = cfg.num_heads;
        let q_head = dims.qk_head_dim();
        let kv_entry = dims.kv_lora_rank + dims.qk_rope_dim;
        let kv_exp_dim = h * (dims.qk_nope_dim + dims.v_head_dim);
        Self {
            x: vec![0.0; cfg.hidden_dim],
            xb: vec![0.0; cfg.hidden_dim],
            xb2: vec![0.0; cfg.hidden_dim],
            q_latent: vec![0.0; dims.q_lora_rank],
            q_latent_norm: vec![0.0; dims.q_lora_rank],
            q_full: vec![0.0; h * q_head],
            kv_a: vec![0.0; kv_entry],
            kv_latent_norm: vec![0.0; dims.kv_lora_rank],
            kv_expanded: vec![0.0; kv_exp_dim],
            attn_out: vec![0.0; h * dims.v_head_dim],
            hb: vec![0.0; cfg.ffn_dim],
            hb2: vec![0.0; cfg.ffn_dim],
            moe_gate: vec![0.0; max_moe_ffn],
            moe_up: vec![0.0; max_moe_ffn],
            moe_tmp: vec![0.0; cfg.hidden_dim],
            moe_logits: vec![0.0; max_experts],
            latent_cache: vec![vec![0.0; cfg.context_len * kv_entry]; cfg.num_layers],
        }
    }

    fn reset(&mut self) {
        for layer in &mut self.latent_cache {
            layer.fill(0.0);
        }
    }
}

/// DeepSeek-V2 / V3 / R1 runtime implementing Multi-head Latent Attention (MLA) and MoE.
pub struct DeepSeek2Model<B: Backend> {
    config: ModelConfig,
    dims: DeepSeek2Dims,
    weights: DeepSeek2Weights,
    state: DeepSeek2State,
    backend: B,
    rope_mode: RopeMode,
}

impl<B: Backend> DeepSeek2Model<B> {
    pub fn from_weights(
        config: ModelConfig,
        dims: DeepSeek2Dims,
        weights: DeepSeek2Weights,
        backend: B,
    ) -> Result<Self> {
        if config.hidden_dim == 0
            || config.num_heads == 0
            || dims.kv_lora_rank == 0
            || dims.qk_rope_dim == 0
            || dims.qk_rope_dim % 2 != 0
            || dims.v_head_dim == 0
        {
            return Err(NyrakError::InvalidData {
                context: "DeepSeek2Model::from_weights",
                message: "invalid MLA dimensions".to_string(),
            });
        }
        if weights.layers.len() != config.num_layers {
            return Err(NyrakError::ShapeMismatch {
                context: "DeepSeek2Model::from_weights",
                expected: format!("{} layers", config.num_layers),
                got: format!("{} layers", weights.layers.len()),
            });
        }
        let mut max_moe_ffn = 0usize;
        let mut max_experts = 0usize;
        for l in &weights.layers {
            if let DeepSeekFfn::Moe(m) = &l.ffn {
                max_moe_ffn = max_moe_ffn.max(m.moe_ffn_dim);
                if let Some(sh) = &m.shared {
                    max_moe_ffn = max_moe_ffn.max(sh.ffn_dim());
                }
                max_experts = max_experts.max(m.num_experts);
            }
        }
        let state = DeepSeek2State::new(&config, dims, max_moe_ffn, max_experts);
        Ok(Self {
            config,
            dims,
            weights,
            state,
            backend,
            rope_mode: RopeMode::NeoX,
        })
    }

    pub fn set_rope_mode(&mut self, mode: RopeMode) {
        self.rope_mode = mode;
    }

    pub fn weights_byte_size(&self) -> usize {
        self.weights.byte_size()
    }

    /// Loads a `deepseek2` GGUF file (DeepSeek-V2, V3, R1).
    pub fn from_gguf(gguf: &GgufFile, backend: B) -> Result<Self> {
        Self::from_gguf_with_ctx(gguf, None, backend)
    }

    /// Loads a `deepseek2` GGUF file with an optional `max_context_len` cap (`-c` / `--ctx`).
    pub fn from_gguf_with_ctx(
        gguf: &GgufFile,
        max_context_len: Option<usize>,
        backend: B,
    ) -> Result<Self> {
        let prefix = gguf.architecture().unwrap_or("deepseek2");
        let get_opt_u = |suffix: &str| -> Option<usize> {
            gguf.metadata
                .get(&format!("{prefix}.{suffix}"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        };
        let get_u = |suffix: &str| -> Result<usize> {
            get_opt_u(suffix).ok_or_else(|| NyrakError::InvalidData {
                context: "DeepSeek2Model::from_gguf",
                message: format!("missing metadata '{prefix}.{suffix}'"),
            })
        };
        let get_opt_f = |suffix: &str| -> Option<f32> {
            gguf.metadata
                .get(&format!("{prefix}.{suffix}"))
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
                context: "DeepSeek2Model::from_gguf",
                message: "unable to determine vocab_size".to_string(),
            })?;

        let num_layers = get_u("block_count")?;
        let hidden_dim = get_u("embedding_length")?;
        let ffn_dim = get_opt_u("feed_forward_length").unwrap_or(0);
        let num_heads = get_u("attention.head_count")?;
        let trained_ctx = get_opt_u("context_length").unwrap_or(4096);
        let context_len = match max_context_len {
            Some(cap) if cap > 0 => cap.min(trained_ctx),
            _ => trained_ctx,
        };
        let norm_eps = get_opt_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let rope_theta = get_opt_f("rope.freq_base").unwrap_or(10_000.0);

        let q_lora_rank = get_opt_u("attention.q_lora_rank").unwrap_or(0);
        let kv_lora_rank = get_u("attention.kv_lora_rank")?;
        let qk_rope_dim = get_u("rope.dimension_count")?;
        let qk_head_dim = get_opt_u("attention.key_length").unwrap_or(qk_rope_dim);
        if qk_head_dim < qk_rope_dim {
            return Err(NyrakError::InvalidData {
                context: "DeepSeek2Model::from_gguf",
                message: format!(
                    "attention.key_length ({qk_head_dim}) < rope.dimension_count ({qk_rope_dim})"
                ),
            });
        }
        let qk_nope_dim = qk_head_dim - qk_rope_dim;
        let v_head_dim = get_opt_u("attention.value_length").unwrap_or(qk_head_dim);
        let leading_dense = get_opt_u("leading_dense_block_count").unwrap_or(0);
        let num_experts = get_opt_u("expert_count").unwrap_or(0);
        let top_k = get_opt_u("expert_used_count").unwrap_or(6).max(1);

        let dims = DeepSeek2Dims {
            q_lora_rank,
            kv_lora_rank,
            qk_nope_dim,
            qk_rope_dim,
            v_head_dim,
        };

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

        let q_out_dim = num_heads * qk_head_dim;
        let kv_a_dim = kv_lora_rank + qk_rope_dim;
        let kv_b_dim = num_heads * (qk_nope_dim + v_head_dim);
        let o_in_dim = num_heads * v_head_dim;

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let attn_norm = gguf.read_tensor_as_f32(&format!("blk.{i}.attn_norm.weight"))?;
            let ffn_norm = gguf.read_tensor_as_f32(&format!("blk.{i}.ffn_norm.weight"))?;

            let q_proj = if q_lora_rank > 0 {
                DeepSeekQueryProj::Compressed {
                    w_a: load_matrix_from_gguf(
                        gguf,
                        &format!("blk.{i}.attn_q_a.weight"),
                        q_lora_rank,
                        hidden_dim,
                    )?,
                    a_norm: gguf.read_tensor_as_f32(&format!("blk.{i}.attn_q_a_norm.weight"))?,
                    w_b: load_matrix_from_gguf(
                        gguf,
                        &format!("blk.{i}.attn_q_b.weight"),
                        q_out_dim,
                        q_lora_rank,
                    )?,
                }
            } else {
                DeepSeekQueryProj::Direct(load_matrix_from_gguf(
                    gguf,
                    &format!("blk.{i}.attn_q.weight"),
                    q_out_dim,
                    hidden_dim,
                )?)
            };

            let w_kv_a_mqa = load_matrix_from_gguf(
                gguf,
                &format!("blk.{i}.attn_kv_a_mqa.weight"),
                kv_a_dim,
                hidden_dim,
            )?;
            let kv_a_norm = gguf.read_tensor_as_f32(&format!("blk.{i}.attn_kv_a_norm.weight"))?;
            let w_kv_b = load_matrix_from_gguf(
                gguf,
                &format!("blk.{i}.attn_kv_b.weight"),
                kv_b_dim,
                kv_lora_rank,
            )?;
            let w_o = load_matrix_from_gguf(
                gguf,
                &format!("blk.{i}.attn_output.weight"),
                hidden_dim,
                o_in_dim,
            )?;

            let ffn = if i >= leading_dense
                && num_experts > 0
                && gguf.tensor_info(&format!("blk.{i}.ffn_gate_exps.weight")).is_some()
            {
                DeepSeekFfn::Moe(load_moe_layer_from_gguf(
                    gguf,
                    prefix,
                    i,
                    hidden_dim,
                    num_experts,
                    top_k,
                    MoeScoring::Sigmoid,
                    true,
                )?)
            } else {
                DeepSeekFfn::Dense {
                    w_gate: load_matrix_from_gguf(
                        gguf,
                        &format!("blk.{i}.ffn_gate.weight"),
                        ffn_dim,
                        hidden_dim,
                    )?,
                    w_up: load_matrix_from_gguf(
                        gguf,
                        &format!("blk.{i}.ffn_up.weight"),
                        ffn_dim,
                        hidden_dim,
                    )?,
                    w_down: load_matrix_from_gguf(
                        gguf,
                        &format!("blk.{i}.ffn_down.weight"),
                        hidden_dim,
                        ffn_dim,
                    )?,
                }
            };

            layers.push(DeepSeek2LayerWeights {
                attn_norm,
                q_proj,
                w_kv_a_mqa,
                kv_a_norm,
                w_kv_b,
                w_o,
                ffn_norm,
                ffn,
            });
        }

        let config = ModelConfig {
            architecture: Architecture::DeepSeek2,
            vocab_size,
            context_len,
            num_layers,
            hidden_dim,
            ffn_dim,
            num_heads,
            num_kv_heads: 1, // MLA shares one compressed latent KV entry across all heads.
            norm_eps,
            rope_theta,
            tie_embeddings,
        };
        let weights = DeepSeek2Weights {
            token_emb,
            layers,
            output_norm,
            output,
        };
        Self::from_weights(config, dims, weights, backend)
    }
}

impl<B: Backend> Model for DeepSeek2Model<B> {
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
                context: "DeepSeek2Model::forward_token",
                index: pos,
                len: self.config.context_len,
            });
        }
        if compute_logits && out_logits.len() != self.config.vocab_size {
            return Err(NyrakError::ShapeMismatch {
                context: "DeepSeek2Model::forward_token",
                expected: format!("out_logits len {}", self.config.vocab_size),
                got: format!("out_logits len {}", out_logits.len()),
            });
        }

        let dim = self.config.hidden_dim;
        let h = self.config.num_heads;
        let kv_rank = self.dims.kv_lora_rank;
        let nope = self.dims.qk_nope_dim;
        let rope_d = self.dims.qk_rope_dim;
        let qk_hd = self.dims.qk_head_dim();
        let v_hd = self.dims.v_head_dim;
        let kv_entry = kv_rank + rope_d;
        let scale = 1.0 / (qk_hd as f32).sqrt();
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

            // 1. Query projection (direct or LoRA-compressed).
            match &layer.q_proj {
                DeepSeekQueryProj::Direct(w) => {
                    w.matvec(&self.backend, &self.state.xb, &mut self.state.q_full)?;
                }
                DeepSeekQueryProj::Compressed { w_a, a_norm, w_b } => {
                    w_a.matvec(&self.backend, &self.state.xb, &mut self.state.q_latent)?;
                    self.backend.rmsnorm(
                        &self.state.q_latent,
                        a_norm,
                        self.config.norm_eps,
                        &mut self.state.q_latent_norm,
                    )?;
                    w_b.matvec(&self.backend, &self.state.q_latent_norm, &mut self.state.q_full)?;
                }
            }

            // Apply RoPE only to the rotary slice `[nope..qk_hd]` of each query head.
            for q_head in self.state.q_full.chunks_exact_mut(qk_hd) {
                apply_rope_with_dim(
                    &mut q_head[nope..qk_hd],
                    pos,
                    rope_d,
                    rope_d,
                    self.config.rope_theta,
                    self.rope_mode,
                )?;
            }

            // 2. Compressed KV + shared rotary key projection.
            layer
                .w_kv_a_mqa
                .matvec(&self.backend, &self.state.xb, &mut self.state.kv_a)?;
            self.backend.rmsnorm(
                &self.state.kv_a[..kv_rank],
                &layer.kv_a_norm,
                self.config.norm_eps,
                &mut self.state.kv_latent_norm,
            )?;
            apply_rope_with_dim(
                &mut self.state.kv_a[kv_rank..kv_entry],
                pos,
                rope_d,
                rope_d,
                self.config.rope_theta,
                self.rope_mode,
            )?;

            // Store compact `[kv_latent_norm, k_pe]` in the latent cache.
            let cache_off = pos * kv_entry;
            self.state.latent_cache[layer_idx][cache_off..cache_off + kv_rank]
                .copy_from_slice(&self.state.kv_latent_norm);
            self.state.latent_cache[layer_idx][cache_off + kv_rank..cache_off + kv_entry]
                .copy_from_slice(&self.state.kv_a[kv_rank..kv_entry]);

            // 3. Causal MLA attention over compressed latent KV cache.
            // Precompute expanded k_nope/v for each timestep t via `w_kv_b`.
            let kv_b_stride = nope + v_hd;
            let mut per_t_v = vec![vec![0.0f32; h * v_hd]; seq_len];
            let mut head_scores = vec![vec![0.0f32; seq_len]; h];

            for t in 0..seq_len {
                let c_off = t * kv_entry;
                let c_kv = &self.state.latent_cache[layer_idx][c_off..c_off + kv_rank];
                let k_pe = &self.state.latent_cache[layer_idx][c_off + kv_rank..c_off + kv_entry];
                layer
                    .w_kv_b
                    .matvec(&self.backend, c_kv, &mut self.state.kv_expanded)?;

                for head in 0..h {
                    let q_h = &self.state.q_full[head * qk_hd..(head + 1) * qk_hd];
                    let q_nope = &q_h[..nope];
                    let q_pe = &q_h[nope..qk_hd];

                    let exp_h = &self.state.kv_expanded[head * kv_b_stride..(head + 1) * kv_b_stride];
                    let k_nope = &exp_h[..nope];
                    let v_h = &exp_h[nope..kv_b_stride];
                    per_t_v[t][head * v_hd..(head + 1) * v_hd].copy_from_slice(v_h);

                    let mut dot = 0.0f32;
                    for i in 0..nope {
                        dot += q_nope[i] * k_nope[i];
                    }
                    for i in 0..rope_d {
                        dot += q_pe[i] * k_pe[i];
                    }
                    head_scores[head][t] = dot * scale;
                }
            }

            self.state.attn_out.fill(0.0);
            for head in 0..h {
                self.backend.softmax(&mut head_scores[head])?;
                let out_h = &mut self.state.attn_out[head * v_hd..(head + 1) * v_hd];
                for t in 0..seq_len {
                    let p = head_scores[head][t];
                    let v_h = &per_t_v[t][head * v_hd..(head + 1) * v_hd];
                    for i in 0..v_hd {
                        out_h[i] += p * v_h[i];
                    }
                }
            }

            layer
                .w_o
                .matvec(&self.backend, &self.state.attn_out, &mut self.state.xb2)?;
            for i in 0..dim {
                self.state.x[i] += self.state.xb2[i];
            }

            // 4. Dense or MoE FFN.
            self.backend.rmsnorm(
                &self.state.x,
                &layer.ffn_norm,
                self.config.norm_eps,
                &mut self.state.xb,
            )?;

            match &layer.ffn {
                DeepSeekFfn::Dense { w_gate, w_up, w_down } => {
                    let fdim = self.config.ffn_dim;
                    w_gate.matvec(&self.backend, &self.state.xb, &mut self.state.hb)?;
                    w_up.matvec(&self.backend, &self.state.xb, &mut self.state.hb2)?;
                    self.backend.silu(&mut self.state.hb);
                    for i in 0..fdim {
                        self.state.hb[i] *= self.state.hb2[i];
                    }
                    w_down.matvec(&self.backend, &self.state.hb, &mut self.state.xb2)?;
                }
                DeepSeekFfn::Moe(moe) => {
                    run_moe_ffn(
                        &self.backend,
                        moe,
                        FfnActivation::SwiGlu,
                        &self.state.xb,
                        &mut self.state.xb2,
                        &mut self.state.moe_gate,
                        &mut self.state.moe_up,
                        &mut self.state.moe_tmp,
                        &mut self.state.moe_logits,
                    )?;
                }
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
        Ok(())
    }
}
