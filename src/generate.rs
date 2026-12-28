use crate::error::Result;
use crate::model::Model;
use crate::sampler::Sampler;
use std::time::Instant;

/// Summary metrics produced by a generation run.
#[derive(Debug, Clone, Copy)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub elapsed_secs: f64,
}

impl GenerationStats {
    pub fn tokens_per_sec(&self) -> f64 {
        if self.elapsed_secs <= 0.0 {
            0.0
        } else {
            self.generated_tokens as f64 / self.elapsed_secs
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

    model.reset();
    let start = Instant::now();

    if prompt_tokens.is_empty() {
        return Ok((
            generated,
            GenerationStats {
                prompt_tokens: 0,
                generated_tokens: 0,
                elapsed_secs: start.elapsed().as_secs_f64(),
            },
        ));
    }

    // Prefill prompt tokens (keeping within context_len).
    let prefill_count = prompt_tokens.len().min(context_len);
    for (pos, &tok) in prompt_tokens[..prefill_count].iter().enumerate() {
        model.forward_token(tok, pos, &mut logits)?;
    }

    let mut pos = prefill_count;
    for _ in 0..max_new_tokens {
        if pos >= context_len {
            break;
        }
        let next_tok = sampler.sample(&logits)?;
        if eos_id == Some(next_tok) {
            break;
        }
        generated.push(next_tok);
        on_token(next_tok);

        model.forward_token(next_tok, pos, &mut logits)?;
        pos += 1;
    }

    let generated_tokens = generated.len();
    Ok((
        generated,
        GenerationStats {
            prompt_tokens: prefill_count,
            generated_tokens,
            elapsed_secs: start.elapsed().as_secs_f64(),
        },
    ))
}
