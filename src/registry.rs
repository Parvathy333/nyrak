use crate::backend::Backend;
use crate::deepseek::DeepSeek2Model;
use crate::error::{NyrakError, Result};
use crate::gguf::GgufFile;
use crate::gpt::GptModel;
use crate::kv_cache::KvCacheType;
use crate::llama::{LlamaModel, RopeMode};
use crate::model::{Model, ModelConfig};

/// Canonical list of all GGUF `general.architecture` names supported by Nyrak.
pub const SUPPORTED_ARCHITECTURES: &[&str] = &[
    "llama",
    "mistral",
    "tinyllama",
    "smollm",
    "llama4",
    "qwen2",
    "qwen2.5",
    "qwen3",
    "gemma",
    "gemma2",
    "gemma3",
    "phi3",
    "phi4",
    "mixtral",
    "qwen2moe",
    "qwen3moe",
    "lfm2moe",
    "lfm2",
    "deepseek2",
    "gpt2",
    "gpt",
];

/// Returns `true` if `arch` (case-insensitive) is supported by `load_model_auto`.
#[inline]
pub fn is_supported_architecture(arch: &str) -> bool {
    let lower = arch.to_ascii_lowercase();
    SUPPORTED_ARCHITECTURES.iter().any(|&a| a == lower)
}

/// Dynamically dispatched model loaded from any supported GGUF architecture.
pub enum LoadedModel<B: Backend> {
    Llama(LlamaModel<B>),
    Gpt(GptModel<B>),
    DeepSeek2(DeepSeek2Model<B>),
}

impl<B: Backend> LoadedModel<B> {
    /// Returns the detected architecture label.
    pub fn arch_name(&self) -> &'static str {
        match self {
            Self::Llama(m) => match m.config().architecture {
                crate::model::Architecture::Gemma => "gemma-family",
                crate::model::Architecture::Phi => "phi-family",
                crate::model::Architecture::Moe => "moe-family",
                _ => "llama-family",
            },
            Self::Gpt(_) => "gpt-family",
            Self::DeepSeek2(_) => "deepseek2-mla",
        }
    }

    /// Returns total RAM footprint of loaded weights in bytes.
    pub fn weights_byte_size(&self) -> usize {
        match self {
            Self::Llama(m) => m.weights_byte_size(),
            Self::Gpt(m) => m.weights_byte_size(),
            Self::DeepSeek2(m) => m.weights_byte_size(),
        }
    }

    /// Optionally overrides RoPE mode for rotary architectures.
    pub fn set_rope_mode(&mut self, mode: RopeMode) {
        match self {
            Self::Llama(m) => m.set_rope_mode(mode),
            Self::DeepSeek2(m) => m.set_rope_mode(mode),
            Self::Gpt(_) => {}
        }
    }

    /// Configures KV cache precision (`F32`, `F16`, or `Q8_0`) across supported model families.
    pub fn set_kv_type(&mut self, kv_type: KvCacheType) {
        match self {
            Self::Llama(m) => m.set_kv_type(kv_type),
            // DeepSeek2 uses a compact latent MLA cache (already ~8x smaller than full MHA K/V).
            Self::DeepSeek2(_) => {}
            Self::Gpt(_) => {}
        }
    }

    /// Exact allocated KV cache bytes (for Llama-family models; `None` otherwise).
    pub fn kv_cache_bytes(&self) -> Option<usize> {
        match self {
            Self::Llama(m) => Some(m.kv_cache_bytes()),
            _ => None,
        }
    }
}

impl<B: Backend> Model for LoadedModel<B> {
    fn config(&self) -> &ModelConfig {
        match self {
            Self::Llama(m) => m.config(),
            Self::Gpt(m) => m.config(),
            Self::DeepSeek2(m) => m.config(),
        }
    }

    fn forward_token(&mut self, token_id: usize, pos: usize, out_logits: &mut [f32]) -> Result<()> {
        match self {
            Self::Llama(m) => m.forward_token(token_id, pos, out_logits),
            Self::Gpt(m) => m.forward_token(token_id, pos, out_logits),
            Self::DeepSeek2(m) => m.forward_token(token_id, pos, out_logits),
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
            Self::DeepSeek2(m) => {
                m.forward_token_with_logits(token_id, pos, compute_logits, out_logits)
            }
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Llama(m) => m.reset(),
            Self::Gpt(m) => m.reset(),
            Self::DeepSeek2(m) => m.reset(),
        }
    }

    fn forward_prefill(&mut self, tokens: &[usize], out_logits: &mut [f32]) -> Result<()> {
        match self {
            Self::Llama(m) => m.forward_prefill(tokens, out_logits),
            Self::Gpt(m) => m.forward_prefill(tokens, out_logits),
            Self::DeepSeek2(m) => m.forward_prefill(tokens, out_logits),
        }
    }

    fn forward_prefill_with_cancel(
        &mut self,
        tokens: &[usize],
        out_logits: &mut [f32],
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<bool> {
        match self {
            Self::Llama(m) => m.forward_prefill_with_cancel(tokens, out_logits, cancel),
            Self::Gpt(m) => m.forward_prefill_with_cancel(tokens, out_logits, cancel),
            Self::DeepSeek2(m) => m.forward_prefill_with_cancel(tokens, out_logits, cancel),
        }
    }
}

/// Inspects a GGUF file's metadata and automatically selects the matching architecture and RoPE style.
pub fn load_model_auto<B: Backend>(
    gguf: &GgufFile,
    backend: B,
    rope_override: Option<RopeMode>,
) -> Result<LoadedModel<B>> {
    load_model_auto_with_ctx(gguf, backend, rope_override, None)
}

/// Same as `load_model_auto`, with an optional `max_context_len` cap (`-c` / `--ctx`).
pub fn load_model_auto_with_ctx<B: Backend>(
    gguf: &GgufFile,
    backend: B,
    rope_override: Option<RopeMode>,
    max_context_len: Option<usize>,
) -> Result<LoadedModel<B>> {
    let arch = gguf
        .architecture()
        .ok_or_else(|| NyrakError::InvalidData {
            context: "load_model_auto",
            message: "missing required 'general.architecture' metadata in GGUF".to_string(),
        })?
        .to_ascii_lowercase();
    match arch.as_str() {
        "llama" | "mistral" | "tinyllama" | "smollm" | "llama4" | "qwen2" | "qwen2.5"
        | "qwen3" | "gemma" | "gemma2" | "gemma3" | "phi3" | "phi4" | "mixtral" | "qwen2moe"
        | "qwen3moe" | "lfm2moe" | "lfm2" => {
            let mut model =
                LlamaModel::from_gguf_with_prefix_and_ctx(gguf, &arch, max_context_len, backend)?;
            let detected_rope = match arch.as_str() {
                "qwen2" | "qwen2.5" | "qwen3" | "qwen2moe" | "qwen3moe" | "lfm2moe" | "lfm2"
                | "smollm" | "gemma" | "gemma2" | "gemma3" | "phi3" | "phi4" => RopeMode::NeoX,
                _ => RopeMode::Interleaved,
            };
            model.set_rope_mode(rope_override.unwrap_or(detected_rope));
            Ok(LoadedModel::Llama(model))
        }
        "deepseek2" => {
            let mut model = DeepSeek2Model::from_gguf_with_ctx(gguf, max_context_len, backend)?;
            if let Some(mode) = rope_override {
                model.set_rope_mode(mode);
            }
            Ok(LoadedModel::DeepSeek2(model))
        }
        "gpt2" | "gpt" => Ok(LoadedModel::Gpt(GptModel::from_gguf(gguf, backend)?)),
        _ => Err(NyrakError::Unsupported(
            "architecture not yet implemented in registry",
        )),
    }
}
