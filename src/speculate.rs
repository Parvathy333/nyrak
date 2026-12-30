use crate::error::{NyrakError, Result};
use crate::model::Model;
use std::time::Instant;

/// Telemetry produced by a speculative decoding run.
#[derive(Debug, Clone, Copy)]
pub struct SpeculateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub draft_proposals: usize,
    pub draft_accepted: usize,
    pub target_forward_calls: usize,
    pub elapsed_secs: f64,
}

impl SpeculateStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.draft_proposals == 0 {
            0.0
        } else {
            self.draft_accepted as f64 / self.draft_proposals as f64
        }
    }

    pub fn tokens_per_sec(&self) -> f64 {
        if self.elapsed_secs <= 0.0 {
            0.0
        } else {
            self.generated_tokens as f64 / self.elapsed_secs
        }
    }
}

#[inline]
fn argmax(logits: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = logits[0];
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

/// Exact greedy speculative decoding using a fast `draft` model and authoritative `target` model.
///
/// Guarantees token-for-token identical output to running `target` alone with greedy decoding:
/// 1. `draft` speculatively proposes up to `gamma` tokens ahead.
/// 2. `target` verifies each proposed token against its own argmax logits.
/// 3. On the first mismatch, `target`'s token replaces the draft token, and both KV caches
///    automatically resume at the exact accepted position (zero stale tail leakage).
pub fn generate_speculative<D, T, F>(
    draft: &mut D,
    target: &mut T,
    prompt_tokens: &[usize],
    max_new_tokens: usize,
    gamma: usize,
    eos_id: Option<usize>,
    mut on_token: F,
) -> Result<(Vec<usize>, SpeculateStats)>
where
    D: Model,
    T: Model,
    F: FnMut(usize),
{
    if draft.config().vocab_size != target.config().vocab_size {
        return Err(NyrakError::ShapeMismatch {
            context: "generate_speculative",
            expected: format!("matching vocab_size ({})", target.config().vocab_size),
            got: format!("draft vocab_size ({})", draft.config().vocab_size),
        });
    }
    if prompt_tokens.is_empty() {
        return Err(NyrakError::InvalidData {
            context: "generate_speculative",
            message: "prompt_tokens cannot be empty".to_string(),
        });
    }

    let gamma = gamma.max(1);
    let vocab_size = target.config().vocab_size;
    let max_ctx = draft.config().context_len.min(target.config().context_len);
    if prompt_tokens.len() > max_ctx {
        return Err(NyrakError::OutOfBounds {
            context: "generate_speculative (prompt exceeds context_len)",
            index: prompt_tokens.len(),
            len: max_ctx,
        });
    }
    let prefill_len = prompt_tokens.len();

    let mut draft_logits = vec![0.0f32; vocab_size];
    let mut target_logits = vec![0.0f32; vocab_size];
    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut proposed = Vec::with_capacity(gamma);

    let mut draft_proposals = 0usize;
    let mut draft_accepted = 0usize;
    let mut target_forward_calls = 0usize;

    draft.reset();
    target.reset();
    let start = Instant::now();

    // Prefill both models on the shared prompt (skip LM-head logits except on the last token).
    for (pos, &tok) in prompt_tokens[..prefill_len].iter().enumerate() {
        let need_logits = pos + 1 == prefill_len;
        draft.forward_token_with_logits(tok, pos, need_logits, &mut draft_logits)?;
        target.forward_token_with_logits(tok, pos, need_logits, &mut target_logits)?;
        target_forward_calls += 1;
    }

    let mut pos = prefill_len; // next position to commit into KV caches

    'outer: while generated.len() < max_new_tokens && pos < max_ctx {
        let remaining = (max_new_tokens - generated.len()).min(max_ctx - pos);
        let k = gamma.min(remaining);

        // 1. Draft proposes k tokens ahead from current position `pos`.
        proposed.clear();
        let mut d_pos = pos;
        let mut d_next = argmax(&draft_logits);
        for _ in 0..k {
            proposed.push(d_next);
            if d_pos + 1 >= max_ctx {
                break;
            }
            draft.forward_token(d_next, d_pos, &mut draft_logits)?;
            d_pos += 1;
            d_next = argmax(&draft_logits);
        }
        draft_proposals += proposed.len();

        // 2. Target verifies proposed tokens sequentially against its own exact greedy choice.
        let mut all_accepted = true;
        for (idx, &d_tok) in proposed.iter().enumerate() {
            let t_tok = argmax(&target_logits);
            if t_tok == d_tok {
                draft_accepted += 1;
                if eos_id == Some(t_tok) {
                    break 'outer;
                }
                generated.push(t_tok);
                on_token(t_tok);

                if pos >= max_ctx || generated.len() >= max_new_tokens {
                    break 'outer;
                }
                // Advance target KV cache at `pos` using the verified token.
                target.forward_token(t_tok, pos, &mut target_logits)?;
                target_forward_calls += 1;
                pos += 1;
            } else {
                // Mismatch: commit target's authoritative token and resync draft at `pos`.
                if eos_id == Some(t_tok) {
                    break 'outer;
                }
                generated.push(t_tok);
                on_token(t_tok);
                all_accepted = false;

                if pos < max_ctx && generated.len() < max_new_tokens {
                    target.forward_token(t_tok, pos, &mut target_logits)?;
                    target_forward_calls += 1;
                    draft.forward_token(t_tok, pos, &mut draft_logits)?;
                    pos += 1;
                }
                let _ = idx;
                break;
            }
        }

        // If every draft token was accepted and we still have room, take the bonus target token.
        if all_accepted && generated.len() < max_new_tokens && pos < max_ctx {
            let bonus = argmax(&target_logits);
            if eos_id == Some(bonus) {
                break 'outer;
            }
            generated.push(bonus);
            on_token(bonus);
            if pos < max_ctx && generated.len() < max_new_tokens {
                target.forward_token(bonus, pos, &mut target_logits)?;
                target_forward_calls += 1;
                draft.forward_token(bonus, pos, &mut draft_logits)?;
                pos += 1;
            }
        }
    }

    let generated_tokens = generated.len();
    Ok((
        generated,
        SpeculateStats {
            prompt_tokens: prefill_len,
            generated_tokens,
            draft_proposals,
            draft_accepted,
            target_forward_calls,
            elapsed_secs: start.elapsed().as_secs_f64(),
        },
    ))
}
