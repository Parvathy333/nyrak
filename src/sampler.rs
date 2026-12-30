use crate::error::{NyrakError, Result};

/// Sampling configuration for autoregressive token selection.
#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    /// `<= 0.0` selects greedy argmax decoding.
    pub temperature: f32,
    /// Keeps only the top `k` highest-scoring tokens when `k > 0`.
    pub top_k: usize,
    /// Nucleus sampling cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Minimum probability relative to the top token (0.0 disables min-p).
    pub min_p: f32,
    /// Multiplicative repetition penalty for recently seen tokens (`1.0` disables).
    pub repeat_penalty: f32,
    /// Number of recent tokens scanned for `repeat_penalty`.
    pub repeat_last_n: usize,
    /// Seed for deterministic pseudo-random sampling.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 42,
        }
    }
}

/// Stateful sampler using an embedded xorshift64 PRNG (zero external crates).
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplerConfig,
    rng_state: u64,
    candidates: Vec<(usize, f32)>,
    penalized: Vec<f32>,
}

impl Sampler {
    pub fn new(config: SamplerConfig) -> Self {
        let seed = if config.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            config.seed
        };
        Self {
            config,
            rng_state: seed,
            candidates: Vec::new(),
            penalized: Vec::new(),
        }
    }

    pub fn config(&self) -> &SamplerConfig {
        &self.config
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        // Convert top 24 bits into [0.0, 1.0)
        ((x >> 40) as u32) as f32 / (1u32 << 24) as f32
    }

    /// Selects the next token ID from a slice of raw logits.
    pub fn sample(&mut self, logits: &[f32]) -> Result<usize> {
        self.sample_with_history(logits, &[])
    }

    /// Selects the next token ID while applying optional `repeat_penalty` over `recent_tokens`.
    pub fn sample_with_history(&mut self, logits: &[f32], recent_tokens: &[usize]) -> Result<usize> {
        if logits.is_empty() {
            return Err(NyrakError::InvalidData {
                context: "Sampler::sample",
                message: "logits slice is empty".to_string(),
            });
        }

        // Apply repetition penalty in a reusable scratch buffer when enabled.
        let active_logits: &[f32] = if self.config.repeat_penalty > 1.0
            && self.config.repeat_last_n > 0
            && !recent_tokens.is_empty()
        {
            self.penalized.clear();
            self.penalized.extend_from_slice(logits);
            let start = recent_tokens.len().saturating_sub(self.config.repeat_last_n);
            let rp = self.config.repeat_penalty;
            for &tok in &recent_tokens[start..] {
                if let Some(v) = self.penalized.get_mut(tok) {
                    if *v > 0.0 {
                        *v /= rp;
                    } else {
                        *v *= rp;
                    }
                }
            }
            &self.penalized
        } else {
            logits
        };

        // Greedy path when temperature is effectively zero or top_k == 1.
        if self.config.temperature < 1e-6 || self.config.top_k == 1 {
            let mut best_idx = 0usize;
            let mut best_val = active_logits[0];
            for (i, &v) in active_logits.iter().enumerate().skip(1) {
                if v.is_nan() {
                    return Err(NyrakError::InvalidData {
                        context: "Sampler::sample",
                        message: "logit contains NaN".to_string(),
                    });
                }
                if v > best_val || best_val.is_nan() {
                    best_val = v;
                    best_idx = i;
                }
            }
            if best_val.is_nan() {
                return Err(NyrakError::InvalidData {
                    context: "Sampler::sample",
                    message: "logit contains NaN".to_string(),
                });
            }
            return Ok(best_idx);
        }

        if active_logits.iter().any(|v| v.is_nan()) {
            return Err(NyrakError::InvalidData {
                context: "Sampler::sample",
                message: "logits contain NaN".to_string(),
            });
        }

        let inv_temp = 1.0 / self.config.temperature;
        self.candidates.clear();
        self.candidates.reserve(active_logits.len());
        for (i, &v) in active_logits.iter().enumerate() {
            self.candidates.push((i, v * inv_temp));
        }

        // O(V) partial selection for top-k instead of full O(V log V) sort on 32K-128K vocabs.
        if self.config.top_k > 0 && self.config.top_k < self.candidates.len() {
            let k = self.config.top_k;
            self.candidates
                .select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            self.candidates.truncate(k);
        }
        self.candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        // Numerically stable softmax over remaining candidates.
        let max_logit = self.candidates[0].1;
        let mut sum = 0.0f32;
        for (_, v) in &mut self.candidates {
            *v = (*v - max_logit).exp();
            sum += *v;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(NyrakError::InvalidData {
                context: "Sampler::sample",
                message: "non-finite softmax normalization sum".to_string(),
            });
        }
        let inv_sum = 1.0 / sum;
        for (_, v) in &mut self.candidates {
            *v *= inv_sum;
        }

        // Min-P cutoff relative to the highest probability token.
        if self.config.min_p > 0.0 && self.config.min_p < 1.0 {
            let threshold = self.candidates[0].1 * self.config.min_p;
            let mut keep = 1usize;
            for &(_, p) in &self.candidates[1..] {
                if p >= threshold {
                    keep += 1;
                } else {
                    break;
                }
            }
            self.candidates.truncate(keep);
        }

        // Top-p (nucleus) cutoff.
        if self.config.top_p > 0.0 && self.config.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = self.candidates.len();
            for (i, &(_, p)) in self.candidates.iter().enumerate() {
                cum += p;
                if cum >= self.config.top_p {
                    keep = i + 1;
                    break;
                }
            }
            self.candidates.truncate(keep);
        }

        // Renormalize kept probabilities after min-p / top-p truncation.
        let kept_sum: f32 = self.candidates.iter().map(|&(_, p)| p).sum();
        if kept_sum > 0.0 && kept_sum.is_finite() {
            let inv_kept = 1.0 / kept_sum;
            for (_, p) in &mut self.candidates {
                *p *= inv_kept;
            }
        }

        let r = self.next_f32();
        let mut acc = 0.0f32;
        for &(tok_id, prob) in &self.candidates {
            acc += prob;
            if r <= acc {
                return Ok(tok_id);
            }
        }
        Ok(self.candidates[self.candidates.len() - 1].0)
    }
}
