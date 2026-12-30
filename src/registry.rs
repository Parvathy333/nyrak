use crate::backend::Backend;
use crate::error::{NyrakError, Result};
use crate::gguf::GgufFile;
use crate::gpt::GptModel;
use crate::llama::{LlamaModel, RopeMode};
use crate::model::{Model, ModelConfig};

/// Dynamically dispatched model loaded from any supported GGUF architecture.
pub enum LoadedModel<B: Backend> {
    Llama(LlamaModel<B>),
    Gpt(GptModel<B>),
}

impl<B: Backend> LoadedModel<B> {
    /// Returns the detected architecture label.
    pub fn arch_name(&self) -> &'static str {
        match self {
            Self::Llama(_) => "llama-family",
            Self::Gpt(_) => "gpt-family",
        }
    }

    /// Returns total RAM footprint of loaded weights in bytes.
    pub fn weights_byte_size(&self) -> usize {
        match self {
            Self::Llama(m) => m.weights_byte_size(),
            Self::Gpt(m) => m.weights_byte_size(),
        }
    }

    /// Optionally overrides RoPE mode for Llama-family models.
    pub fn set_rope_mode(&mut self, mode: RopeMode) {
        if let Self::Llama(m) = self {
            m.set_rope_mode(mode);
        }
    }
}

impl<B: Backend> Model for LoadedModel<B> {
    fn config(&self) -> &ModelConfig {
        match self {
            Self::Llama(m) => m.config(),
            Self::Gpt(m) => m.config(),
        }
    }

    fn forward_token(&mut self, token_id: usize, pos: usize, out_logits: &mut [f32]) -> Result<()> {
        match self {
            Self::Llama(m) => m.forward_token(token_id, pos, out_logits),
            Self::Gpt(m) => m.forward_token(token_id, pos, out_logits),
        }
    }

    fn forward_token_with_logits(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        out_logits: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Llama(m) => m.forward_token_with_logits(token_id, pos, compute_logits, out_logits),
            Self::Gpt(m) => m.forward_token_with_logits(token_id, pos, compute_logits, out_logits),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Llama(m) => m.reset(),
            Self::Gpt(m) => m.reset(),
        }
    }
}

/// Inspects a GGUF file's metadata and automatically selects the matching architecture and RoPE style.
pub fn load_model_auto<B: Backend>(
    gguf: &GgufFile,
    backend: B,
    rope_override: Option<RopeMode>,
) -> Result<LoadedModel<B>> {
    let arch = gguf
        .architecture()
        .ok_or_else(|| NyrakError::InvalidData {
            context: "load_model_auto",
            message: "missing required 'general.architecture' metadata in GGUF".to_string(),
        })?
        .to_ascii_lowercase();
    match arch.as_str() {
        "llama" | "mistral" | "tinyllama" | "smollm" | "qwen2" | "qwen3" => {
            let mut model = LlamaModel::from_gguf_with_prefix(gguf, &arch, backend)?;
            let detected_rope = match arch.as_str() {
                "qwen2" | "qwen3" | "smollm" => RopeMode::NeoX,
                _ => RopeMode::Interleaved,
            };
            model.set_rope_mode(rope_override.unwrap_or(detected_rope));
            Ok(LoadedModel::Llama(model))
        }
        "gpt2" | "gpt" => Ok(LoadedModel::Gpt(GptModel::from_gguf(gguf, backend)?)),
        _ => Err(NyrakError::Unsupported(
            "architecture not yet implemented in registry",
        )),
    }
}
