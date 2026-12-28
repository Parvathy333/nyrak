use nyrak::{
    generate_tokens, load_model_auto, Architecture, Backend, CpuBackend, GgufFile, GptLayerWeights,
    GptModel, GptWeights, Model, ModelConfig, Q4_0Block, Q4_0Matrix, Sampler, SamplerConfig,
    WeightMatrix, Q4_0_BLOCK_SIZE,
};

fn approx_eq(a: f32, b: f32, tol: f32) {
    assert!(
        (a - b).abs() <= tol,
        "expected {a} ≈ {b} (diff {}, tol {tol})",
        (a - b).abs()
    );
}

#[test]
fn q4_0_roundtrip_and_matvec() {
    let mut src = [0.0f32; Q4_0_BLOCK_SIZE];
    for (i, slot) in src.iter_mut().enumerate() {
        *slot = (i as f32 - 16.0) * 0.25;
    }
    let block = Q4_0Block::from_f32(&src);
    let mut dst = [0.0f32; Q4_0_BLOCK_SIZE];
    block.to_f32(&mut dst);
    for (a, b) in src.iter().zip(dst.iter()) {
        approx_eq(*a, *b, 0.65);
    }

    let (rows, cols) = (8usize, 64usize);
    let w: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.13).sin()).collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.09).cos()).collect();
    let w_q4 = Q4_0Matrix::from_f32(&w, rows, cols).unwrap();

    // Q4_0 (20 bytes/block) must be >6x smaller than FP32 (128 bytes/block).
    assert!(w_q4.byte_size() * 6 < w.len() * 4);

    let cpu = CpuBackend::single_threaded();
    let mut y_fp32 = vec![0.0; rows];
    let mut y_q4 = vec![0.0; rows];
    cpu.matvec(&w, rows, cols, &x, &mut y_fp32).unwrap();
    cpu.matvec_q4_0(&w_q4, &x, &mut y_q4).unwrap();
    for (a, b) in y_fp32.iter().zip(y_q4.iter()) {
        approx_eq(*a, *b, 1.2);
    }
}

#[test]
fn gpt_model_forward_and_generate_tokens() {
    let cfg = ModelConfig {
        architecture: Architecture::Gpt,
        vocab_size: 8,
        context_len: 16,
        num_layers: 2,
        hidden_dim: 4,
        ffn_dim: 16,
        num_heads: 2,
        num_kv_heads: 2,
        norm_eps: 1e-5,
        rope_theta: 0.0,
        tie_embeddings: true,
    };

    let det = |n: usize, seed: f32| -> Vec<f32> {
        (0..n).map(|i| ((i as f32 + seed) * 0.29).sin() * 0.2).collect()
    };

    let mut layers = Vec::new();
    for l in 0..cfg.num_layers {
        let s = (l + 1) as f32;
        layers.push(GptLayerWeights {
            ln1_weight: vec![1.0; cfg.hidden_dim],
            ln1_bias: vec![0.0; cfg.hidden_dim],
            wqkv: WeightMatrix::from_f32(
                det(cfg.hidden_dim * 3 * cfg.hidden_dim, s),
                cfg.hidden_dim * 3,
                cfg.hidden_dim,
            ),
            bqkv: None,
            wo: WeightMatrix::from_f32(
                det(cfg.hidden_dim * cfg.hidden_dim, s + 0.3),
                cfg.hidden_dim,
                cfg.hidden_dim,
            ),
            bo: None,
            ln2_weight: vec![1.0; cfg.hidden_dim],
            ln2_bias: vec![0.0; cfg.hidden_dim],
            w_fc1: WeightMatrix::from_f32(
                det(cfg.ffn_dim * cfg.hidden_dim, s + 0.6),
                cfg.ffn_dim,
                cfg.hidden_dim,
            ),
            b_fc1: None,
            w_fc2: WeightMatrix::from_f32(
                det(cfg.hidden_dim * cfg.ffn_dim, s + 0.9),
                cfg.hidden_dim,
                cfg.ffn_dim,
            ),
            b_fc2: None,
        });
    }

    let weights = GptWeights {
        token_emb: WeightMatrix::from_f32(
            det(cfg.vocab_size * cfg.hidden_dim, 0.1),
            cfg.vocab_size,
            cfg.hidden_dim,
        ),
        pos_emb: det(cfg.context_len * cfg.hidden_dim, 0.4),
        layers,
        ln_f_weight: vec![1.0; cfg.hidden_dim],
        ln_f_bias: vec![0.0; cfg.hidden_dim],
        output: None,
    };

    let mut model = GptModel::from_weights(cfg.clone(), weights, CpuBackend::single_threaded())
        .expect("valid gpt model");

    let mut logits_a = vec![0.0; cfg.vocab_size];
    let mut logits_b = vec![0.0; cfg.vocab_size];
    model.forward_token(2, 0, &mut logits_a).unwrap();
    model.reset();
    model.forward_token(2, 0, &mut logits_b).unwrap();
    assert_eq!(logits_a, logits_b);
    assert!(logits_a.iter().all(|v| v.is_finite()));

    let mut sampler = Sampler::new(SamplerConfig::default());
    let (gen, stats) =
        generate_tokens(&mut model, &mut sampler, &[1, 3], 4, None, |_| {}).unwrap();
    assert_eq!(gen.len(), 4);
    assert_eq!(stats.generated_tokens, 4);
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_f32_tensor(buf: &mut Vec<u8>, name: &str, dims: &[u64], offset: &mut u64) {
    push_str(buf, name);
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&0u32.to_le_bytes()); // F32
    buf.extend_from_slice(&offset.to_le_bytes());
    let numel: u64 = dims.iter().product();
    *offset += numel * 4;
}

#[test]
fn registry_auto_dispatches_gpt2_gguf() {
    let vocab_size = 6u64;
    let dim = 4u64;
    let ffn = 8u64;
    let ctx = 8u64;

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&12u64.to_le_bytes()); // 12 tensors
    buf.extend_from_slice(&7u64.to_le_bytes()); // 7 metadata KVs

    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "gpt2");

    for (k, v) in [
        ("gpt2.block_count", 1u32),
        ("gpt2.embedding_length", dim as u32),
        ("gpt2.feed_forward_length", ffn as u32),
        ("gpt2.attention.head_count", 2u32),
        ("gpt2.context_length", ctx as u32),
    ] {
        push_str(&mut buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    push_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&vocab_size.to_le_bytes());
    for t in ["<s>", "</s>", "a", "b", "c", "d"] {
        push_str(&mut buf, t);
    }

    let mut off = 0u64;
    push_f32_tensor(&mut buf, "token_embd.weight", &[dim, vocab_size], &mut off);
    push_f32_tensor(&mut buf, "position_embd.weight", &[dim, ctx], &mut off);
    push_f32_tensor(&mut buf, "output_norm.weight", &[dim], &mut off);
    push_f32_tensor(&mut buf, "output_norm.bias", &[dim], &mut off);
    push_f32_tensor(&mut buf, "blk.0.attn_norm.weight", &[dim], &mut off);
    push_f32_tensor(&mut buf, "blk.0.attn_norm.bias", &[dim], &mut off);
    push_f32_tensor(&mut buf, "blk.0.attn_qkv.weight", &[dim, dim * 3], &mut off);
    push_f32_tensor(&mut buf, "blk.0.attn_output.weight", &[dim, dim], &mut off);
    push_f32_tensor(&mut buf, "blk.0.ffn_norm.weight", &[dim], &mut off);
    push_f32_tensor(&mut buf, "blk.0.ffn_norm.bias", &[dim], &mut off);
    push_f32_tensor(&mut buf, "blk.0.ffn_up.weight", &[dim, ffn], &mut off);
    push_f32_tensor(&mut buf, "blk.0.ffn_down.weight", &[ffn, dim], &mut off);

    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    for i in 0..(off / 4) {
        buf.extend_from_slice(&(((i as f32) * 0.17).sin() * 0.2).to_le_bytes());
    }

    let gguf = GgufFile::from_bytes(buf).expect("valid gpt2 gguf");
    let mut loaded = load_model_auto(&gguf, CpuBackend::single_threaded(), None).unwrap();
    assert_eq!(loaded.arch_name(), "gpt-family");

    let mut logits = vec![0.0; vocab_size as usize];
    loaded.forward_token(2, 0, &mut logits).unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
}
