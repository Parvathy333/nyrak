use nyrak::backend::simd::{dot_f32_fast, dot_f32_scalar};
use nyrak::{
    generate_speculative, generate_tokens, Architecture, CpuBackend, LlamaLayerWeights, LlamaModel,
    LlamaWeights, ModelConfig, Sampler, SamplerConfig, WeightMatrix,
};

#[test]
fn simd_dot_matches_scalar_accurately() {
    for &len in &[1usize, 3, 7, 8, 15, 16, 31, 64, 257] {
        let a: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.13).sin()).collect();
        let b: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.07).cos()).collect();
        let s = dot_f32_scalar(&a, &b);
        let f = dot_f32_fast(&a, &b);
        assert!(
            (s - f).abs() < 1e-4,
            "len={len}: scalar={s}, fast={f}, diff={}",
            (s - f).abs()
        );
    }
}

fn make_tiny_llama(seed_offset: f32) -> LlamaModel<CpuBackend> {
    let cfg = ModelConfig {
        architecture: Architecture::Llama,
        vocab_size: 12,
        context_len: 32,
        num_layers: 2,
        hidden_dim: 8,
        ffn_dim: 16,
        num_heads: 2,
        num_kv_heads: 2,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        tie_embeddings: true,
    };
    let det = |n: usize, s: f32| -> Vec<f32> {
        (0..n).map(|i| ((i as f32 + s) * 0.31).sin() * 0.25).collect()
    };
    let mut layers = Vec::new();
    for l in 0..cfg.num_layers {
        let s = (l + 1) as f32 + seed_offset;
        layers.push(LlamaLayerWeights {
            attn_norm: vec![1.0; cfg.hidden_dim],
            wq: WeightMatrix::from_f32(det(cfg.hidden_dim * cfg.hidden_dim, s), cfg.hidden_dim, cfg.hidden_dim),
            wk: WeightMatrix::from_f32(det(cfg.hidden_dim * cfg.hidden_dim, s + 0.1), cfg.hidden_dim, cfg.hidden_dim),
            wv: WeightMatrix::from_f32(det(cfg.hidden_dim * cfg.hidden_dim, s + 0.2), cfg.hidden_dim, cfg.hidden_dim),
            wo: WeightMatrix::from_f32(det(cfg.hidden_dim * cfg.hidden_dim, s + 0.3), cfg.hidden_dim, cfg.hidden_dim),
            ffn_norm: vec![1.0; cfg.hidden_dim],
            w_gate: WeightMatrix::from_f32(det(cfg.ffn_dim * cfg.hidden_dim, s + 0.4), cfg.ffn_dim, cfg.hidden_dim),
            w_up: WeightMatrix::from_f32(det(cfg.ffn_dim * cfg.hidden_dim, s + 0.5), cfg.ffn_dim, cfg.hidden_dim),
            w_down: WeightMatrix::from_f32(det(cfg.hidden_dim * cfg.ffn_dim, s + 0.6), cfg.hidden_dim, cfg.ffn_dim),
            extras: Default::default(),
        });
    }
    let weights = LlamaWeights {
        token_emb: WeightMatrix::from_f32(det(cfg.vocab_size * cfg.hidden_dim, 0.2 + seed_offset), cfg.vocab_size, cfg.hidden_dim),
        layers,
        output_norm: vec![1.0; cfg.hidden_dim],
        output: None,
    };
    LlamaModel::from_weights(cfg, weights, CpuBackend::single_threaded()).unwrap()
}

#[test]
fn speculative_decoding_matches_target_exactly() {
    let prompt = [1usize, 3, 5];
    let max_new = 10usize;

    // Reference: target alone with greedy decoding.
    let mut ref_target = make_tiny_llama(0.0);
    let mut sampler = Sampler::new(SamplerConfig::default());
    let (expected, _) =
        generate_tokens(&mut ref_target, &mut sampler, &prompt, max_new, None, |_| {}).unwrap();

    // Case 1: identical draft model => 100% acceptance rate.
    let mut draft_same = make_tiny_llama(0.0);
    let mut target_same = make_tiny_llama(0.0);
    let (got_same, stats_same) =
        generate_speculative(&mut draft_same, &mut target_same, &prompt, max_new, 4, None, |_| {})
            .unwrap();
    assert_eq!(got_same, expected);
    assert!(stats_same.acceptance_rate() > 0.99);

    // Case 2: completely different draft model => still produces EXACT target tokens!
    let mut draft_diff = make_tiny_llama(3.7);
    let mut target_diff = make_tiny_llama(0.0);
    let (got_diff, stats_diff) =
        generate_speculative(&mut draft_diff, &mut target_diff, &prompt, max_new, 3, None, |_| {})
            .unwrap();
    assert_eq!(got_diff, expected);
    assert!(stats_diff.draft_proposals > 0);
}
