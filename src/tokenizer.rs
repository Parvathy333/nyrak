use crate::error::{NyrakError, Result};
use crate::gguf::{GgufFile, GgufValue};
use std::collections::HashMap;

/// Tokenization algorithm profile detected from GGUF metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerProfile {
    /// Score-based SentencePiece BPE (`▁` space marker + optional `<0xXX>` byte fallback).
    SentencePiece,
    /// GPT-2 / Hugging Face Byte-Level BPE (`tokenizer.ggml.merges` ranks + 256-byte alphabet).
    Gpt2ByteLevel,
}

/// Pure-Rust tokenizer supporting both SentencePiece BPE and GPT-2 Byte-Level BPE.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    profile: TokenizerProfile,
    vocab: Vec<String>,
    scores: Vec<f32>,
    merges: HashMap<(String, String), usize>,
    token_to_id: HashMap<String, usize>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
    pub bos_id: Option<usize>,
    pub eos_id: Option<usize>,
}

/// Builds the exact GPT-2 / Hugging Face ByteLevel 256-byte ↔ Unicode bijection.
fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in 33u8..=126 {
        is_direct[b as usize] = true;
    }
    for b in 161u8..=172 {
        is_direct[b as usize] = true;
    }
    for b in 174u8..=255 {
        is_direct[b as usize] = true;
    }

    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    let mut n = 0u32;
    for b in 0u8..=255 {
        let ch = if is_direct[b as usize] {
            b as char
        } else {
            let c = char::from_u32(256 + n).expect("valid GPT-2 byte-level codepoint");
            n += 1;
            c
        };
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

/// Minimal GPT-2-style pre-tokenizer splitting UTF-8 text into pieces matching whitespace,
/// contractions, letter runs, digit runs, and punctuation — preserving leading spaces cleanly.
fn gpt2_pretokenize(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut i = 0;

    while i < n {
        let start = chars[i].0;
        let ch = chars[i].1;

        // Contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
        if ch == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1.to_ascii_lowercase();
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                let end = if i + 2 < n { chars[i + 2].0 } else { text.len() };
                pieces.push(&text[start..end]);
                i += 2;
                continue;
            }
            if i + 2 < n {
                let c2 = chars[i + 2].1.to_ascii_lowercase();
                if matches!((c1, c2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    let end = if i + 3 < n { chars[i + 3].0 } else { text.len() };
                    pieces.push(&text[start..end]);
                    i += 3;
                    continue;
                }
            }
        }

        // Optional single leading space attached to letters / numbers / non-space punctuation
        if ch == ' ' && i + 1 < n && !chars[i + 1].1.is_whitespace() {
            let next = chars[i + 1].1;
            let mut j = i + 2;
            if next.is_alphabetic() {
                while j < n && chars[j].1.is_alphabetic() {
                    j += 1;
                }
            } else if next.is_numeric() {
                while j < n && chars[j].1.is_numeric() {
                    j += 1;
                }
            } else {
                while j < n
                    && !chars[j].1.is_whitespace()
                    && !chars[j].1.is_alphabetic()
                    && !chars[j].1.is_numeric()
                {
                    j += 1;
                }
            }
            let end = if j < n { chars[j].0 } else { text.len() };
            pieces.push(&text[start..end]);
            i = j;
            continue;
        }

        // Pure whitespace run (newlines kept grouped with trailing/adjacent spaces)
        if ch.is_whitespace() {
            let mut j = i + 1;
            if ch == '\n' || ch == '\r' {
                while j < n && (chars[j].1 == '\n' || chars[j].1 == '\r') {
                    j += 1;
                }
            } else {
                while j < n
                    && chars[j].1.is_whitespace()
                    && chars[j].1 != '\n'
                    && chars[j].1 != '\r'
                {
                    // Leave a single space before a non-whitespace token when followed by text.
                    if j + 1 < n && !chars[j + 1].1.is_whitespace() && chars[j].1 == ' ' {
                        break;
                    }
                    j += 1;
                }
            }
            let end = if j < n { chars[j].0 } else { text.len() };
            pieces.push(&text[start..end]);
            i = j;
            continue;
        }

        // Letters
        if ch.is_alphabetic() {
            let mut j = i + 1;
            while j < n && chars[j].1.is_alphabetic() {
                j += 1;
            }
            let end = if j < n { chars[j].0 } else { text.len() };
            pieces.push(&text[start..end]);
            i = j;
            continue;
        }

        // Digits
        if ch.is_numeric() {
            let mut j = i + 1;
            while j < n && chars[j].1.is_numeric() {
                j += 1;
            }
            let end = if j < n { chars[j].0 } else { text.len() };
            pieces.push(&text[start..end]);
            i = j;
            continue;
        }

        // Punctuation / symbols (including emoji bytes)
        let mut j = i + 1;
        while j < n
            && !chars[j].1.is_whitespace()
            && !chars[j].1.is_alphabetic()
            && !chars[j].1.is_numeric()
            && chars[j].1 != '\''
        {
            j += 1;
        }
        let end = if j < n { chars[j].0 } else { text.len() };
        pieces.push(&text[start..end]);
        i = j;
    }

    pieces
}

impl Tokenizer {
    /// Builds a SentencePiece score-based BPE tokenizer.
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
        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_maps();

        Ok(Self {
            profile: TokenizerProfile::SentencePiece,
            vocab,
            scores,
            merges: HashMap::new(),
            token_to_id,
            byte_to_unicode,
            unicode_to_byte,
            bos_id,
            eos_id,
        })
    }

    /// Builds a GPT-2 / Hugging Face Byte-Level BPE tokenizer using explicit merge ranks.
    pub fn new_gpt2(
        vocab: Vec<String>,
        merges_list: Vec<String>,
        bos_id: Option<usize>,
        eos_id: Option<usize>,
    ) -> Result<Self> {
        if vocab.is_empty() {
            return Err(NyrakError::InvalidData {
                context: "Tokenizer::new_gpt2",
                message: "vocabulary cannot be empty".to_string(),
            });
        }
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (id, tok) in vocab.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(id);
        }
        let mut merges = HashMap::with_capacity(merges_list.len());
        for (rank, line) in merges_list.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges
                    .entry((a.to_owned(), b.to_owned()))
                    .or_insert(rank);
            }
        }
        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_maps();
        let scores = vec![0.0; vocab.len()];

        Ok(Self {
            profile: TokenizerProfile::Gpt2ByteLevel,
            vocab,
            scores,
            merges,
            token_to_id,
            byte_to_unicode,
            unicode_to_byte,
            bos_id,
            eos_id,
        })
    }

    /// Loads tokenizer vocabulary, profile, and merge ranks directly from a GGUF file.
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

        let model_type = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str());
        let has_scores = gguf.metadata.contains_key("tokenizer.ggml.scores");
        let has_merges = gguf.metadata.contains_key("tokenizer.ggml.merges");

        let use_gpt2 = match model_type {
            Some("gpt2") => true,
            Some("llama") | Some("gemma") => false,
            _ => !has_scores && has_merges,
        };

        if use_gpt2 {
            let merges_list = match gguf.metadata.get("tokenizer.ggml.merges") {
                Some(GgufValue::Array(items)) => {
                    let mut out = Vec::with_capacity(items.len());
                    for item in items {
                        if let Some(s) = item.as_str() {
                            out.push(s.to_owned());
                        }
                    }
                    out
                }
                _ => Vec::new(),
            };
            return Self::new_gpt2(vocab, merges_list, bos_id, eos_id);
        }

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

        Self::new(vocab, scores, bos_id, eos_id)
    }

    #[inline]
    pub fn profile(&self) -> TokenizerProfile {
        self.profile
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    #[inline]
    pub fn token_piece(&self, id: usize) -> Option<&str> {
        self.vocab.get(id).map(|s| s.as_str())
    }

    /// Known chat/control special tokens parsed literally before BPE splitting.
    const SPECIAL_TOKENS: &'static [&'static str] = &[
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|endoftext|>",
        "<|assistant|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|eot_id|>",
        "<|system|>",
        "<|user|>",
        "<|end|>",
        "<|eos|>",
        "<|pad|>",
        "<start_of_turn>",
        "<end_of_turn>",
        "<s>",
        "</s>",
    ];

    /// End-of-turn / EOS special tokens that terminate assistant generation cleanly.
    const STOP_SPECIAL_TOKENS: &'static [&'static str] = &[
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|end|>",
        "<|eos|>",
        "<end_of_turn>",
        "</s>",
    ];

    /// Collects `eos_id` plus every known end-of-turn special token ID present in the vocab.
    pub fn stop_token_ids(&self) -> Vec<usize> {
        let mut ids = Vec::new();
        if let Some(eos) = self.eos_id {
            ids.push(eos);
        }
        for &tok in Self::STOP_SPECIAL_TOKENS {
            if let Some(&id) = self.token_to_id.get(tok) {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Encodes UTF-8 text into token IDs, matching known literal special tokens before BPE.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<usize> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        // Fast check: collect special tokens actually present in this tokenizer's vocab.
        let mut rest = text;
        while !rest.is_empty() {
            let mut next_match: Option<(usize, &str, usize)> = None;
            for &spec in Self::SPECIAL_TOKENS {
                if let Some(&id) = self.token_to_id.get(spec) {
                    if let Some(idx) = rest.find(spec) {
                        if next_match.map(|(best, _, _)| idx < best).unwrap_or(true) {
                            next_match = Some((idx, spec, id));
                        }
                    }
                }
            }
            match next_match {
                Some((idx, spec, id)) => {
                    if idx > 0 {
                        self.encode_segment(&rest[..idx], &mut out);
                    }
                    out.push(id);
                    rest = &rest[idx + spec.len()..];
                }
                None => {
                    self.encode_segment(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_segment(&self, text: &str, out: &mut Vec<usize>) {
        if text.is_empty() {
            return;
        }
        match self.profile {
            TokenizerProfile::SentencePiece => out.extend(self.encode_sentencepiece(text, false)),
            TokenizerProfile::Gpt2ByteLevel => out.extend(self.encode_gpt2(text, false)),
        }
    }

    fn encode_sentencepiece(&self, text: &str, add_bos: bool) -> Vec<usize> {
        let mut tokens = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                tokens.push(bos);
            }
        }
        if text.is_empty() {
            return tokens;
        }

        let use_sp_space = self.token_to_id.keys().any(|k| k.contains('\u{2581}'));
        let normalized = if use_sp_space {
            text.replace(' ', "\u{2581}")
        } else {
            text.to_owned()
        };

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

    fn encode_gpt2(&self, text: &str, add_bos: bool) -> Vec<usize> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        for piece in gpt2_pretokenize(text) {
            let mut syms: Vec<String> = piece
                .bytes()
                .map(|b| self.byte_to_unicode[b as usize].to_string())
                .collect();

            // Iteratively merge the lowest-rank pair present in `self.merges`.
            while syms.len() > 1 {
                let mut best_rank = usize::MAX;
                let mut best_pos = None;
                for i in 0..syms.len() - 1 {
                    if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pos = Some(i);
                        }
                    }
                }
                let Some(pos) = best_pos else {
                    break;
                };
                let next = syms.remove(pos + 1);
                syms[pos].push_str(&next);
            }

            for sym in syms {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                }
            }
        }

        out
    }

    /// Decodes a single token ID into its displayable UTF-8 text piece.
    pub fn decode_token(&self, id: usize) -> String {
        let Some(piece) = self.vocab.get(id) else {
            return String::new();
        };

        if self.profile == TokenizerProfile::Gpt2ByteLevel {
            let mut bytes = Vec::with_capacity(piece.len());
            for ch in piece.chars() {
                if let Some(&b) = self.unicode_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    // Special/literal token fallback
                    return piece.clone();
                }
            }
            return String::from_utf8_lossy(&bytes).into_owned();
        }

        if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
            if let Ok(byte) = u8::from_str_radix(&piece[3..5], 16) {
                return (byte as char).to_string();
            }
        }

        piece.replace('\u{2581}', " ")
    }

    /// Decodes a full sequence of token IDs, properly reassembling multi-byte UTF-8 across tokens.
    pub fn decode(&self, tokens: &[usize]) -> String {
        if self.profile == TokenizerProfile::Gpt2ByteLevel {
            let mut bytes = Vec::new();
            let mut out = String::new();
            for &id in tokens {
                let Some(piece) = self.vocab.get(id) else {
                    continue;
                };
                let all_mapped = piece.chars().all(|c| self.unicode_to_byte.contains_key(&c));
                if all_mapped {
                    for ch in piece.chars() {
                        bytes.push(self.unicode_to_byte[&ch]);
                    }
                } else {
                    if !bytes.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&bytes));
                        bytes.clear();
                    }
                    out.push_str(piece);
                }
            }
            if !bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(&bytes));
            }
            return out;
        }

        let mut out = String::new();
        for &id in tokens {
            out.push_str(&self.decode_token(id));
        }
        out
    }
}
