use crate::error::Result;

/// Supported transformer architecture families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    /// RMSNorm + RoPE + SwiGLU + optional GQA (Llama, Mistral, TinyLlama, SmolLM, Qwen2/3, etc.).
    Llama,
    /// LayerNorm + learned positional embeddings + GELU + standard MLP (GPT-style).
    Gpt,
    /// Gemma / Gemma2 / Gemma3 (RMSNorm, GeGLU, embedding scaling, post-norms, softcap, SWA).
    Gemma,
    /// Phi-3 / Phi-4 (fused QKV/gate-up support, RMSNorm, SwiGLU, partial RoPE).
    Phi,
    /// Sparse Mixture-of-Experts decoder (Mixtral, Qwen2-MoE, Qwen3-MoE, Llama-4 text).
    Moe,
    /// DeepSeek-V2 / V3 / R1 (Multi-head Latent Attention + dense/MoE blocks).
    DeepSeek2,
}

/// Core transformer dimensions shared across loaders and model implementations.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub architecture: Architecture,
    pub vocab_size: usize,
    pub context_len: usize,
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub tie_embeddings: bool,
}

impl ModelConfig {
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_dim / self.num_heads
    }

    #[inline]
    pub fn kv_group_size(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }
}

/// Contract implemented by every model family plugged into Nyrak.
pub trait Model {
    fn config(&self) -> &ModelConfig;

    /// Runs a single-token autoregressive step at position `pos` and writes logits into `out_logits`.
    fn forward_token(&mut self, token_id: usize, pos: usize, out_logits: &mut [f32]) -> Result<()>;

    /// Runs a single-token step, optionally skipping the final norm and vocabulary projection.
    ///
    /// During prompt prefill, only the final prompt position needs logits — skipping the LM head
    /// on earlier tokens avoids millions of wasted MACs (e.g. `[2048, 32000]` on TinyLlama).
    fn forward_token_with_logits(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _ = compute_logits;
        self.forward_token(token_id, pos, out_logits)
    }

    /// Resets any internal KV cache / transient state for a fresh generation.
    fn reset(&mut self);

    /// Runs chunked/batched prompt prefill over `tokens[0..n]` and writes logits for the final token.
    ///
    /// Default implementation calls `forward_token_with_logits` token-by-token so all architectures
    /// remain compatible; `LlamaModel` overrides this with weight-reusing chunked prefill.
    fn forward_prefill(&mut self, tokens: &[usize], out_logits: &mut [f32]) -> Result<()> {
        let n = tokens.len();
        for (pos, &tok) in tokens.iter().enumerate() {
            let need_logits = pos + 1 == n;
            self.forward_token_with_logits(tok, pos, need_logits, out_logits)?;
        }
        Ok(())
    }

    /// Runs chunked prompt prefill while checking `cancel` between chunks.
    /// Returns `Ok(true)` if cancelled early, or `Ok(false)` when completed.
    fn forward_prefill_with_cancel(
        &mut self,
        tokens: &[usize],
        out_logits: &mut [f32],
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<bool> {
        use std::sync::atomic::Ordering;
        let is_cancelled = || cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false);
        if is_cancelled() {
            return Ok(true);
        }
        if cancel.is_none() || tokens.len() <= 16 {
            self.forward_prefill(tokens, out_logits)?;
            return Ok(false);
        }
        let n = tokens.len();
        for (pos, &tok) in tokens.iter().enumerate() {
            if pos % 16 == 0 && is_cancelled() {
                return Ok(true);
            }
            let need_logits = pos + 1 == n;
            self.forward_token_with_logits(tok, pos, need_logits, out_logits)?;
        }
        Ok(false)
    }
}
