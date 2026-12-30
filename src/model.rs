use crate::error::Result;

/// Supported transformer architecture families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    /// RMSNorm + RoPE + SwiGLU + optional GQA (Llama, Qwen, SmolLM, Mistral, etc.).
    Llama,
    /// LayerNorm + learned positional embeddings + GELU + standard MLP (GPT-style).
    Gpt,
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
}
