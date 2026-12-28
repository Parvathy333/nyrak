use crate::error::{NyrakError, Result};
use crate::gguf::{GgufFile, GgufValue};
use std::collections::HashMap;

/// Pure-Rust score-based BPE tokenizer compatible with GGUF `tokenizer.ggml.*` metadata.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab: Vec<String>,
    scores: Vec<f32>,
    token_to_id: HashMap<String, usize>,
    pub bos_id: Option<usize>,
    pub eos_id: Option<usize>,
}

impl Tokenizer {
    /// Builds a tokenizer from explicit vocabulary pieces and merge priority scores.
    pub fn new(
        vocab: Vec<String>,
        scores: Vec<f32>,
        bos_id: Option<usize>,
        eos_id: Option<usize>,
    ) -> Result<Self> {
        if vocab.is_empty() {
            return Err(NyrakError::InvalidData {
                context: "Tokenizer::new",
                message: "vocabulary cannot be empty".to_string(),
            });
        }
        if !scores.is_empty() && scores.len() != vocab.len() {
            return Err(NyrakError::ShapeMismatch {
                context: "Tokenizer::new",
                expected: format!("scores len {} (or 0)", vocab.len()),
                got: format!("scores len {}", scores.len()),
            });
        }

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (id, tok) in vocab.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(id);
        }

        let scores = if scores.is_empty() {
            vec![0.0; vocab.len()]
        } else {
            scores
        };

        Ok(Self {
            vocab,
            scores,
            token_to_id,
            bos_id,
            eos_id,
        })
    }

    /// Loads tokenizer vocabulary and metadata directly from a parsed GGUF file.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens_val = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .ok_or_else(|| NyrakError::InvalidData {
                context: "Tokenizer::from_gguf",
                message: "missing 'tokenizer.ggml.tokens' metadata".to_string(),
            })?;

        let vocab = match tokens_val {
            GgufValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let s = item.as_str().ok_or_else(|| NyrakError::InvalidData {
                        context: "Tokenizer::from_gguf",
                        message: "token entry is not a string".to_string(),
                    })?;
                    out.push(s.to_owned());
                }
                out
            }
            _ => {
                return Err(NyrakError::InvalidData {
                    context: "Tokenizer::from_gguf",
                    message: "'tokenizer.ggml.tokens' is not an array".to_string(),
                });
            }
        };

        let scores = match gguf.metadata.get("tokenizer.ggml.scores") {
            Some(GgufValue::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let v = item.as_f32().ok_or_else(|| NyrakError::InvalidData {
                        context: "Tokenizer::from_gguf",
                        message: "score entry is not numeric".to_string(),
                    })?;
                    out.push(v);
                }
                out
            }
            _ => Vec::new(),
        };

        let bos_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        Self::new(vocab, scores, bos_id, eos_id)
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    #[inline]
    pub fn token_piece(&self, id: usize) -> Option<&str> {
        self.vocab.get(id).map(|s| s.as_str())
    }

    /// Encodes UTF-8 text into token IDs using greedy highest-score BPE merges.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<usize> {
        let mut tokens = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                tokens.push(bos);
            }
        }
        if text.is_empty() {
            return tokens;
        }

        // Convert spaces to SentencePiece '▁' marker when vocabulary uses it.
        let use_sp_space = self.token_to_id.keys().any(|k| k.contains('\u{2581}'));
        let normalized = if use_sp_space {
            text.replace(' ', "\u{2581}")
        } else {
            text.to_owned()
        };

        // Initial seed: characters or raw byte fallback `<0xXX>`.
        for ch in normalized.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.token_to_id.get(s) {
                tokens.push(id);
            } else {
                for &b in s.as_bytes() {
                    let byte_tok = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&byte_tok) {
                        tokens.push(id);
                    }
                }
            }
        }

        // Iteratively merge the adjacent pair with the highest vocabulary score.
        let start_idx = usize::from(add_bos && self.bos_id.is_some());
        let mut merged = String::new();
        loop {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_id = 0usize;
            let mut best_pos = None;

            if tokens.len() <= start_idx + 1 {
                break;
            }
            for i in start_idx..tokens.len() - 1 {
                merged.clear();
                merged.push_str(&self.vocab[tokens[i]]);
                merged.push_str(&self.vocab[tokens[i + 1]]);
                if let Some(&id) = self.token_to_id.get(&merged) {
                    let score = self.scores[id];
                    if score > best_score {
                        best_score = score;
                        best_id = id;
                        best_pos = Some(i);
                    }
                }
            }

            match best_pos {
                Some(pos) => {
                    tokens[pos] = best_id;
                    tokens.remove(pos + 1);
                }
                None => break,
            }
        }

        tokens
    }

    /// Decodes a single token ID into its displayable UTF-8 text piece.
    pub fn decode_token(&self, id: usize) -> String {
        let Some(piece) = self.vocab.get(id) else {
            return String::new();
        };

        // Decode byte-fallback tokens like `<0x0A>`.
        if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
            if let Ok(byte) = u8::from_str_radix(&piece[3..5], 16) {
                return (byte as char).to_string();
            }
        }

        piece.replace('\u{2581}', " ")
    }

    /// Decodes a sequence of token IDs into a string.
    pub fn decode(&self, tokens: &[usize]) -> String {
        let mut out = String::new();
        for &id in tokens {
            out.push_str(&self.decode_token(id));
        }
        out
    }
}
