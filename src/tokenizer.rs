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
    /// Integer token-pair merge ranks (`(left_id, right_id) -> rank`) — zero String clones in hot loop.
    merges: HashMap<(usize, usize), usize>,
    token_to_id: HashMap<String, usize>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
    /// Cached once in `Tokenizer::new()` to avoid scanning 128K vocab keys on every `encode()`.
    use_sp_space: bool,
    /// Optional `tokenizer.ggml.add_bos_token` GGUF metadata override.
    pub add_bos_token: Option<bool>,
    /// Optional `tokenizer.ggml.pre` pre-tokenizer identifier (`lfm2`, `qwen2`, `llama3`, `gpt2`, etc.).
    pub pre_tokenizer: Option<String>,
    pub bos_id: Option<usize>,
    pub eos_id: Option<usize>,
}

/// Streaming UTF-8 decoder that buffers incomplete multi-byte sequences across BPE token boundaries.
///
/// Prevents emitting replacement characters (``) when emojis, CJK characters, or em-dashes span
/// multiple GPT-2 Byte-Level tokens during live streaming output.
#[derive(Debug, Default, Clone)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self { pending: Vec::new() }
    }

    /// Feeds one token ID into the stream and returns any complete UTF-8 text ready to display.
    pub fn push_token(&mut self, tok: &Tokenizer, id: usize) -> String {
        let Some(piece) = tok.vocab.get(id) else {
            return String::new();
        };
        if tok.profile == TokenizerProfile::Gpt2ByteLevel {
            let mut token_bytes = Vec::with_capacity(piece.len());
            let mut all_mapped = true;
            for ch in piece.chars() {
                if let Some(&b) = tok.unicode_to_byte.get(&ch) {
                    token_bytes.push(b);
                } else {
                    all_mapped = false;
                    break;
                }
            }
            if !all_mapped {
                let mut out = self.flush();
                out.push_str(piece);
                return out;
            }
            self.pending.extend_from_slice(&token_bytes);
            return self.drain_valid_utf8();
        }
        if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
            if let Ok(byte) = u8::from_str_radix(&piece[3..5], 16) {
                self.pending.push(byte);
                return self.drain_valid_utf8();
            }
        }
        let mut out = self.flush();
        out.push_str(&piece.replace('\u{2581}', " "));
        out
    }

    /// Flushes any remaining trailing bytes as lossy UTF-8 at end of generation.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }

    fn drain_valid_utf8(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let up_to = err.valid_up_to();
                    if up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending[..up_to]).unwrap();
                        out.push_str(valid);
                        self.pending.drain(..up_to);
                    }
                    if let Some(bad_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..bad_len);
                    } else {
                        // Incomplete trailing multi-byte sequence — wait for next token!
                        break;
                    }
                }
            }
        }
        out
    }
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
/// Pre-tokenizes UTF-8 text respecting `tokenizer.ggml.pre` profiles (`lfm2`, `qwen2`, `llama3`, `gpt2`).
fn gpt2_pretokenize_with_mode<'a>(text: &'a str, pre: Option<&str>) -> Vec<&'a str> {
    let mode = pre.unwrap_or("gpt2").to_ascii_lowercase();
    let max_digit_run = match mode.as_str() {
        "qwen2" | "lfm2" | "lfm2moe" => 1usize,
        "llama3" | "llama-bpe" => 3usize,
        _ => usize::MAX,
    };
    gpt2_pretokenize_digits(text, max_digit_run)
}

fn gpt2_pretokenize_digits(text: &str, max_digit_run: usize) -> Vec<&str> {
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

        // Digits (split individually for Qwen2/LFM2, groups of <=3 for Llama3, full run for GPT-2)
        if ch.is_numeric() {
            let mut j = i + 1;
            let mut count = 1usize;
            while j < n && chars[j].1.is_numeric() && count < max_digit_run {
                j += 1;
                count += 1;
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

        let use_sp_space = token_to_id.keys().any(|k| k.contains('\u{2581}'));

        Ok(Self {
            profile: TokenizerProfile::SentencePiece,
            vocab,
            scores,
            merges: HashMap::new(),
            token_to_id,
            byte_to_unicode,
            unicode_to_byte,
            use_sp_space,
            add_bos_token: None,
            pre_tokenizer: None,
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
                if let (Some(&ia), Some(&ib)) = (token_to_id.get(a), token_to_id.get(b)) {
                    merges.entry((ia, ib)).or_insert(rank);
                }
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
            use_sp_space: false,
            add_bos_token: None,
            pre_tokenizer: None,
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

        let add_bos_token = gguf.metadata.get("tokenizer.ggml.add_bos_token").and_then(|v| match v {
            GgufValue::Bool(b) => Some(*b),
            _ => None,
        });
        let pre_tokenizer = gguf
            .metadata
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .map(|s| s.to_owned());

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

        let mut tok = if use_gpt2 {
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
            Self::new_gpt2(vocab, merges_list, bos_id, eos_id)?
        } else {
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
            Self::new(vocab, scores, bos_id, eos_id)?
        };
        tok.add_bos_token = add_bos_token;
        tok.pre_tokenizer = pre_tokenizer;
        Ok(tok)
    }

    /// Returns whether a BOS token should be prepended based on `tokenizer.ggml.add_bos_token`
    /// metadata (defaults to `bos_id.is_some()` when metadata is absent).
    #[inline]
    pub fn should_add_bos(&self) -> bool {
        match self.add_bos_token {
            Some(flag) => flag && self.bos_id.is_some(),
            None => self.bos_id.is_some(),
        }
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

        let normalized = if self.use_sp_space {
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

        let mut merged = String::new();
        for piece in gpt2_pretokenize_with_mode(text, self.pre_tokenizer.as_deref()) {
            let mut ids: Vec<usize> = Vec::with_capacity(piece.len());
            let mut buf = [0u8; 4];
            for b in piece.bytes() {
                let s = self.byte_to_unicode[b as usize].encode_utf8(&mut buf);
                if let Some(&id) = self.token_to_id.get(s) {
                    ids.push(id);
                }
            }

            // Iteratively merge the lowest-rank integer token pair — ZERO String clones!
            while ids.len() > 1 {
                let mut best_rank = usize::MAX;
                let mut best_pos = None;
                for i in 0..ids.len() - 1 {
                    if let Some(&rank) = self.merges.get(&(ids[i], ids[i + 1])) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pos = Some(i);
                        }
                    }
                }
                let Some(pos) = best_pos else {
                    break;
                };
                merged.clear();
                merged.push_str(&self.vocab[ids[pos]]);
                merged.push_str(&self.vocab[ids[pos + 1]]);
                if let Some(&new_id) = self.token_to_id.get(&merged) {
                    ids[pos] = new_id;
                    ids.remove(pos + 1);
                } else {
                    break;
                }
            }

            out.extend(ids);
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
