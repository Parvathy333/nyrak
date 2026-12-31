use crate::error::Result;
use crate::model::Model;
use crate::sampler::Sampler;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Summary metrics produced by a generation run (including separate prefill vs decode timing).
#[derive(Debug, Clone, Copy)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub elapsed_secs: f64,
    pub stopped_by_cancel: bool,
}

impl GenerationStats {
    pub fn tokens_per_sec(&self) -> f64 {
        if self.elapsed_secs <= 0.0 {
            0.0
        } else {
            self.generated_tokens as f64 / self.elapsed_secs
        }
    }

    /// Prompt prefill throughput (`pp tok/s`).
    pub fn prefill_tokens_per_sec(&self) -> f64 {
        if self.prefill_secs <= 0.0 {
            0.0
        } else {
            self.prompt_tokens as f64 / self.prefill_secs
        }
    }

    /// Pure autoregressive token generation throughput (`tg tok/s`).
    pub fn decode_tokens_per_sec(&self) -> f64 {
        if self.decode_secs <= 0.0 {
            0.0
        } else {
            self.generated_tokens as f64 / self.decode_secs
        }
    }
}

/// Runs prefill + autoregressive decode using `model`, invoking `on_token` for each generated token.
pub fn generate_tokens<M, F>(
    model: &mut M,
    sampler: &mut Sampler,
    prompt_tokens: &[usize],
    max_new_tokens: usize,
    eos_id: Option<usize>,
    on_token: F,
) -> Result<(Vec<usize>, GenerationStats)>
where
    M: Model,
    F: FnMut(usize),
{
    let stop_buf;
    let stop_ids: &[usize] = match eos_id {
        Some(id) => {
            stop_buf = [id];
            &stop_buf
        }
        None => &[],
    };
    generate_tokens_with_control(
        model,
        sampler,
        prompt_tokens,
        max_new_tokens,
        stop_ids,
        None,
        on_token,
    )
}

/// Runs generation stopping on any token in `stop_ids` or when `cancel` becomes `true`.
pub fn generate_tokens_with_control<M, F>(
    model: &mut M,
    sampler: &mut Sampler,
    prompt_tokens: &[usize],
    max_new_tokens: usize,
    stop_ids: &[usize],
    cancel: Option<&AtomicBool>,
    mut on_token: F,
) -> Result<(Vec<usize>, GenerationStats)>
where
    M: Model,
    F: FnMut(usize),
{
    let vocab_size = model.config().vocab_size;
    let context_len = model.config().context_len;
    let mut logits = vec![0.0f32; vocab_size];
    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut history = Vec::with_capacity(prompt_tokens.len() + max_new_tokens);
    history.extend_from_slice(prompt_tokens);

    model.reset();
    let total_start = Instant::now();

    if prompt_tokens.is_empty() {
        return Ok((
            generated,
            GenerationStats {
                prompt_tokens: 0,
                generated_tokens: 0,
                prefill_secs: 0.0,
                decode_secs: 0.0,
                elapsed_secs: total_start.elapsed().as_secs_f64(),
                stopped_by_cancel: false,
            },
        ));
    }

    if prompt_tokens.len() > context_len {
        return Err(crate::error::NyrakError::OutOfBounds {
            context: "generate_tokens (prompt exceeds context_len)",
            index: prompt_tokens.len(),
            len: context_len,
        });
    }

    let is_cancelled = || cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false);
    let mut stopped_by_cancel = false;

    // Prefill prompt tokens — use chunked/batched weight-reusing prefill when not cancelling mid-prompt.
    let prefill_start = Instant::now();
    let prefill_count = prompt_tokens.len();
    if is_cancelled() {
        stopped_by_cancel = true;
    } else if cancel.is_none() || prefill_count <= 32 {
        model.forward_prefill(prompt_tokens, &mut logits)?;
    } else {
        // Respect cancellation promptly between chunks on very long prompts.
        let n = prefill_count;
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            if is_cancelled() {
                stopped_by_cancel = true;
                break;
            }
            let need_logits = pos + 1 == n;
            model.forward_token_with_logits(tok, pos, need_logits, &mut logits)?;
        }
    }
    let prefill_secs = prefill_start.elapsed().as_secs_f64();

    let decode_start = Instant::now();
    if !stopped_by_cancel {
        let mut pos = prefill_count;
        for step in 0..max_new_tokens {
            if is_cancelled() {
                stopped_by_cancel = true;
                break;
            }
            let next_tok = sampler.sample_with_history(&logits, &history)?;
            if stop_ids.contains(&next_tok) {
                break;
            }
            generated.push(next_tok);
            history.push(next_tok);
            on_token(next_tok);

            // Skip the unused trailing forward pass after the final requested token or context limit.
            if step + 1 >= max_new_tokens || pos >= context_len {
                break;
            }
            model.forward_token(next_tok, pos, &mut logits)?;
            pos += 1;
        }
    }
    let decode_secs = decode_start.elapsed().as_secs_f64();

    let generated_tokens = generated.len();
    Ok((
        generated,
        GenerationStats {
            prompt_tokens: prefill_count,
            generated_tokens,
            prefill_secs,
            decode_secs,
            elapsed_secs: total_start.elapsed().as_secs_f64(),
            stopped_by_cancel,
        },
    ))
}
