//! Built-in chat prompt templates for popular open-weight instruct models (zero external crates).

/// Chat message role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

/// Single chat turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self { role: ChatRole::System, content: content.into() }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self { role: ChatRole::User, content: content.into() }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: ChatRole::Assistant, content: content.into() }
    }
}

/// Supported prompt framing templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplate {
    /// Raw text passthrough (no special framing).
    #[default]
    Raw,
    /// ChatML (`<|im_start|>role\n...<|im_end|>`) — Qwen2/2.5/3, SmolLM, OpenHermes.
    ChatMl,
    /// Llama 3 instruct (`<|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>`).
    Llama3,
    /// Zephyr / TinyLlama-Chat (`<|user|>\n...</s>\n<|assistant|>\n`).
    Zephyr,
    /// Gemma instruct (`<start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`).
    Gemma,
    /// Phi-3 / Phi-4 instruct (`<|user|>\n...<|end|>\n<|assistant|>\n`).
    Phi3,
    /// Grison SFT (`<|user|>question<|assistant|>answer<|eos|>`, no newlines, no `</s>`).
    Grison,
}

impl ChatTemplate {
    /// Parses a template name (`raw`, `chatml`, `llama3`, `zephyr`, `tinyllama`, `gemma`, `phi3`, `grison`).
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "raw" | "none" => Some(Self::Raw),
            "chatml" | "qwen" | "qwen2" | "qwen3" => Some(Self::ChatMl),
            "llama3" | "llama-3" => Some(Self::Llama3),
            "zephyr" | "tinyllama" => Some(Self::Zephyr),
            "gemma" | "gemma2" | "gemma3" => Some(Self::Gemma),
            "phi3" | "phi4" | "phi" => Some(Self::Phi3),
            "grison" => Some(Self::Grison),
            _ => None,
        }
    }

    /// Detects the best matching template from GGUF `tokenizer.chat_template` and architecture name.
    pub fn detect(chat_template_meta: Option<&str>, arch: &str) -> Self {
        if let Some(tpl) = chat_template_meta {
            if tpl.contains("<|im_start|>") {
                return Self::ChatMl;
            }
            if tpl.contains("<|start_header_id|>") {
                return Self::Llama3;
            }
            if tpl.contains("<start_of_turn>") {
                return Self::Gemma;
            }
            if tpl.contains("<|end|>") && tpl.contains("<|user|>") {
                return Self::Phi3;
            }
            if tpl.contains("<|user|>") && tpl.contains("<|assistant|>") && tpl.contains("<|eos|>") {
                return Self::Grison;
            }
            if tpl.contains("<|user|>") && tpl.contains("<|assistant|>") {
                return Self::Zephyr;
            }
        }
        match arch.to_ascii_lowercase().as_str() {
            "qwen2" | "qwen2.5" | "qwen3" | "qwen2moe" | "qwen3moe" | "smollm" => Self::ChatMl,
            "tinyllama" => Self::Zephyr,
            "gemma" | "gemma2" | "gemma3" => Self::Gemma,
            "phi3" | "phi4" => Self::Phi3,
            _ => Self::Raw,
        }
    }

    /// Formats a list of chat messages into a model prompt ending with the assistant turn cue.
    pub fn format_messages(self, messages: &[ChatMessage]) -> String {
        let mut out = String::new();
        match self {
            Self::Raw => {
                for m in messages {
                    out.push_str(&m.content);
                }
            }
            Self::ChatMl => {
                for m in messages {
                    let role = match m.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    out.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", m.content));
                }
                out.push_str("<|im_start|>assistant\n");
            }
            Self::Llama3 => {
                for m in messages {
                    let role = match m.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    out.push_str(&format!(
                        "<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>",
                        m.content
                    ));
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            Self::Zephyr => {
                for m in messages {
                    let tag = match m.role {
                        ChatRole::System => "<|system|>",
                        ChatRole::User => "<|user|>",
                        ChatRole::Assistant => "<|assistant|>",
                    };
                    out.push_str(&format!("{tag}\n{}</s>\n", m.content));
                }
                out.push_str("<|assistant|>\n");
            }
            Self::Gemma => {
                for m in messages {
                    let role = match m.role {
                        ChatRole::System | ChatRole::User => "user",
                        ChatRole::Assistant => "model",
                    };
                    out.push_str(&format!("<start_of_turn>{role}\n{}<end_of_turn>\n", m.content));
                }
                out.push_str("<start_of_turn>model\n");
            }
            Self::Phi3 => {
                for m in messages {
                    let tag = match m.role {
                        ChatRole::System => "<|system|>",
                        ChatRole::User => "<|user|>",
                        ChatRole::Assistant => "<|assistant|>",
                    };
                    out.push_str(&format!("{tag}\n{}<|end|>\n", m.content));
                }
                out.push_str("<|assistant|>\n");
            }
            Self::Grison => {
                for m in messages {
                    match m.role {
                        ChatRole::System | ChatRole::User => {
                            out.push_str(&format!("<|user|>{}", m.content));
                        }
                        ChatRole::Assistant => {
                            out.push_str(&format!("<|assistant|>{}<|eos|>", m.content));
                        }
                    }
                }
                out.push_str("<|assistant|>");
            }
        }
        out
    }
}
