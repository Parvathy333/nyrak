//! Nyrak — modular, zero-dependency pure-Rust CPU inference framework for LLMs and SLMs.

pub mod adapt;
pub mod backend;
pub mod chat;
pub mod deepseek;
pub mod doctor;
pub mod error;
pub mod generate;
pub mod gguf;
pub mod gpt;
pub mod kv_cache;
pub mod llama;
pub mod mmap;
pub mod model;
pub mod quant;
pub mod quantize;
pub mod quants_ext;
pub mod registry;
pub mod sampler;
pub mod server;
pub mod speculate;
pub mod tensor;
pub mod tokenizer;
pub mod tui;

pub use adapt::{AdaptationPlan, HostProfile};

pub use backend::{cpu::CpuBackend, pool::SpinPool, pool::ThreadPool, simd, Backend, PreQuantQ8};
pub use chat::{ChatMessage, ChatRole, ChatTemplate};
pub use deepseek::{
    DeepSeek2Dims, DeepSeek2LayerWeights, DeepSeek2Model, DeepSeek2Weights, DeepSeekFfn,
    DeepSeekQueryProj,
};
pub use doctor::{FitVerdict, HostInfo, PreflightReport};
pub use error::{NyrakError, Result};
pub use generate::{generate_tokens, generate_tokens_with_control, GenerationStats};
pub use gguf::{GgmlType, GgufFile, GgufTensorInfo, GgufValue};
pub use gpt::{GptLayerWeights, GptModel, GptWeights};
pub use kv_cache::{f16_to_f32, f32_to_f16, KvCacheType, LayerKvCache};
pub use llama::{
    FfnActivation, LlamaLayerExtras, LlamaLayerWeights, LlamaModel, LlamaModelOptions,
    LlamaWeights, MoeFfnWeights, MoeScoring, RopeMode, SharedExpertWeights, ShortConvWeights,
    WeightMatrix,
};
pub use mmap::MmapBytes;
pub use model::{Architecture, Model, ModelConfig};
pub use quant::{
    Q4KBlock, Q4KMatrix, Q4_0Block, Q4_0Matrix, Q6KBlock, Q6KMatrix, Q8_0Block, Q8_0Matrix,
    Q4_0_BLOCK_SIZE, Q8_0_BLOCK_SIZE, QK_K,
};
pub use quantize::{quantize_gguf, QuantTarget, QuantizeReport};
pub use quants_ext::ExtQuantMatrix;
pub use registry::{
    is_supported_architecture, load_model_auto, load_model_auto_with_ctx, LoadedModel,
    SUPPORTED_ARCHITECTURES,
};
pub use sampler::{Sampler, SamplerConfig};
pub use speculate::{generate_speculative, SpeculateStats};
pub use tensor::{Tensor, TensorView, TensorViewMut};
pub use tokenizer::{Tokenizer, TokenizerProfile, Utf8StreamDecoder};
pub use tui::{filter_think_blocks, parse_sgr_mouse, run_tui, TuiApp};
