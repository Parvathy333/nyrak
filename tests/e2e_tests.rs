use nyrak::{
    generate_tokens, Architecture, CpuBackend, GgufFile, LlamaLayerWeights, LlamaModel,
    LlamaWeights, Model, ModelConfig, Sampler, SamplerConfig, Tokenizer, WeightMatrix,
};

#[test]
fn tokenizer_bpe_encode_decode_roundtrip() {
    let vocab = vec![
        "<s>".to_string(),
        "</s>".to_string(),
        "\u{2581}".to_string(),
        "h".to_string(),
        "e".to_string(),
        "l".to_string(),
        "o".to_string(),
        "hi".to_string(),
        "he".to_string(),
        "ll".to_string(),
        "hello".to_string(),
        "i".to_string(),
        "<0x0A>".to_string(),
    ];
    let scores = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 10.0, 0.0, 0.0];
    let tok = Tokenizer::new(vocab, scores, Some(0), Some(1)).unwrap();

    let ids = tok.encode("he llo", true);
    assert_eq!(ids[0], 0); // BOS
    let decoded = tok.decode(&ids[1..]);
    assert_eq!(decoded, "he llo");
    assert_eq!(tok.decode_token(12), "\n");
}

#[test]
fn sampler_greedy_and_seeded_determinism() {
    let logits = [0.2, 1.5, 3.7, -0.4, 2.1];
    let mut greedy = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });
    assert_eq!(greedy.sample(&logits).unwrap(), 2);

    let cfg = SamplerConfig {
        temperature: 0.9,
        top_k: 3,
        top_p: 0.95,
        seed: 12345,
        ..Default::default()
    };
    let mut s1 = Sampler::new(cfg);
    let mut s2 = Sampler::new(cfg);
    for _ in 0..8 {
        assert_eq!(s1.sample(&logits).unwrap(), s2.sample(&logits).unwrap());
    }
}

#[test]
fn llama_model_forward_and_generate_tokens() {
    let cfg = ModelConfig {
        architecture: Architecture::Llama,
        vocab_size: 8,
        context_len: 16,
        num_layers: 2,
        hidden_dim: 4,
        ffn_dim: 8,
        num_heads: 2,
        num_kv_heads: 1, // GQA 2:1
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        tie_embeddings: true,
    };

    let det = |n: usize, seed: f32| -> Vec<f32> {
        (0..n).map(|i| ((i as f32 + seed) * 0.37).sin() * 0.25).collect()
    };

    let mut layers = Vec::new();
    for l in 0..cfg.num_layers {
        let s = (l + 1) as f32;
        layers.push(LlamaLayerWeights {
            attn_norm: vec![1.0; cfg.hidden_dim],
            wq: WeightMatrix::from_f32(det(cfg.hidden_dim * cfg.hidden_dim, s), cfg.hidden_dim, cfg.hidden_dim),
            wk: WeightMatrix::from_f32(det(2 * cfg.hidden_dim, s + 0.2), 2, cfg.hidden_dim),
            wv: WeightMatrix::from_f32(det(2 * cfg.hidden_dim, s + 0.4), 2, cfg.hidden_dim),
            wo: WeightMatrix::from_f32(det(cfg.hidden_dim * cfg.hidden_dim, s + 0.6), cfg.hidden_dim, cfg.hidden_dim),
            ffn_norm: vec![1.0; cfg.hidden_dim],
            w_gate: WeightMatrix::from_f32(det(cfg.ffn_dim * cfg.hidden_dim, s + 0.8), cfg.ffn_dim, cfg.hidden_dim),
            w_up: WeightMatrix::from_f32(det(cfg.ffn_dim * cfg.hidden_dim, s + 1.0), cfg.ffn_dim, cfg.hidden_dim),
            w_down: WeightMatrix::from_f32(det(cfg.hidden_dim * cfg.ffn_dim, s + 1.2), cfg.hidden_dim, cfg.ffn_dim),
            extras: Default::default(),
        });
    }

    let weights = LlamaWeights {
        token_emb: WeightMatrix::from_f32(det(cfg.vocab_size * cfg.hidden_dim, 0.1), cfg.vocab_size, cfg.hidden_dim),
        layers,
        output_norm: vec![1.0; cfg.hidden_dim],
        output: None,
    };

    let mut model = LlamaModel::from_weights(cfg.clone(), weights, CpuBackend::single_threaded())
        .expect("valid llama model");

    // Verify finite logits and deterministic output.
    let mut logits_a = vec![0.0; cfg.vocab_size];
    let mut logits_b = vec![0.0; cfg.vocab_size];
    model.forward_token(1, 0, &mut logits_a).unwrap();
    model.reset();
    model.forward_token(1, 0, &mut logits_b).unwrap();
    assert_eq!(logits_a, logits_b);
    assert!(logits_a.iter().all(|v| v.is_finite()));

    // Verify streaming generation runs cleanly across multiple steps with KV cache.
    let mut sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });
    let mut streamed = Vec::new();
    let (generated, stats) =
        generate_tokens(&mut model, &mut sampler, &[0, 2, 3], 5, None, |tok| {
            streamed.push(tok);
        })
        .unwrap();

    assert_eq!(generated.len(), 5);
    assert_eq!(streamed, generated);
    assert_eq!(stats.prompt_tokens, 3);
    assert_eq!(stats.generated_tokens, 5);
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_f32_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], offset: &mut u64) {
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
fn loads_synthetic_llama_gguf_and_generates_end_to_end() {
    let vocab = ["<s>", "</s>", "a", "b", "c", "d"];
    let vocab_size = vocab.len() as u64;
    let dim = 4u64;
    let ffn = 8u64;

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    buf.extend_from_slice(&11u64.to_le_bytes()); // 11 tensors (emb + norm + 1 layer of 9)
    buf.extend_from_slice(&8u64.to_le_bytes()); // 8 metadata KVs

    // general.architecture = "llama"
    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "llama");

    // llama.block_count = 1
    push_str(&mut buf, "llama.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&1u32.to_le_bytes());

    // llama.embedding_length = 4
    push_str(&mut buf, "llama.embedding_length");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(dim as u32).to_le_bytes());

    // llama.feed_forward_length = 8
    push_str(&mut buf, "llama.feed_forward_length");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(ffn as u32).to_le_bytes());

    // llama.attention.head_count = 2
    push_str(&mut buf, "llama.attention.head_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&2u32.to_le_bytes());

    // llama.context_length = 16
    push_str(&mut buf, "llama.context_length");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&16u32.to_le_bytes());

    // tokenizer.ggml.tokens
    push_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes()); // array
    buf.extend_from_slice(&8u32.to_le_bytes()); // string elements
    buf.extend_from_slice(&vocab_size.to_le_bytes());
    for t in vocab {
        push_str(&mut buf, t);
    }

    // tokenizer.ggml.bos_token_id = 0
    push_str(&mut buf, "tokenizer.ggml.bos_token_id");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());

    let mut off = 0u64;
    push_f32_tensor_info(&mut buf, "token_embd.weight", &[dim, vocab_size], &mut off);
    push_f32_tensor_info(&mut buf, "output_norm.weight", &[dim], &mut off);
    push_f32_tensor_info(&mut buf, "blk.0.attn_norm.weight", &[dim], &mut off);
    push_f32_tensor_info(&mut buf, "blk.0.attn_q.weight", &[dim, dim], &mut off);
    push_f32_tensor_info(&mut buf, "blk.0.attn_k.weight", &[dim, dim], &mut off);
    push_f32_tensor_info(&mut buf, "blk.0.attn_v.weight", &[dim, dim], &mut off);
    push_f32_tensor_info(&mut buf, "blk.0.attn_output.weight", &[dim, dim], &mut off);
    push_f32_tensor_info(&mut buf, "blk.0.ffn_norm.weight", &[dim], &mut off);
    push_f32_tensor_info(&mut buf, "blk.0.ffn_gate.weight", &[dim, ffn], &mut off);
    push_f32_tensor_info(&mut buf, "blk.0.ffn_up.weight", &[dim, ffn], &mut off);
    push_f32_tensor_info(&mut buf, "blk.0.ffn_down.weight", &[ffn, dim], &mut off);

    while buf.len() % 32 != 0 {
        buf.push(0);
    }

    let total_floats = (off / 4) as usize;
    for i in 0..total_floats {
        let v = ((i as f32) * 0.19).cos() * 0.2;
        buf.extend_from_slice(&v.to_le_bytes());
    }

    let gguf = GgufFile::from_bytes(buf).expect("valid synthetic llama gguf");
    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer loaded");
    let mut model =
        LlamaModel::from_gguf(&gguf, CpuBackend::single_threaded()).expect("model loaded");

    let prompt = tok.encode("ab", true);
    let mut sampler = Sampler::new(SamplerConfig::default());
    let (gen, stats) = generate_tokens(&mut model, &mut sampler, &prompt, 3, None, |_| {}).unwrap();
    assert_eq!(gen.len(), 3);
    assert_eq!(stats.generated_tokens, 3);
    let text = tok.decode(&gen);
    assert!(!text.is_empty());
}

#[test]
fn gpt2_byte_level_bpe_respects_merge_ranks_and_utf8() {
    let vocab = vec![
        "h".to_string(),
        "e".to_string(),
        "l".to_string(),
        "o".to_string(),
        "\u{0120}".to_string(), // GPT-2 space marker (byte 0x20)
        "he".to_string(),
        "ll".to_string(),
        "llo".to_string(),
        "hello".to_string(),
        "\u{0120}h".to_string(),
        "\u{0120}he".to_string(),
    ];
    let merges = vec![
        "h e".to_string(),
        "l l".to_string(),
        "ll o".to_string(),
        "he llo".to_string(),
        "\u{0120} h".to_string(),
        "\u{0120}h e".to_string(),
    ];
    let tok = Tokenizer::new_gpt2(vocab, merges, None, None).unwrap();
    assert_eq!(tok.profile(), nyrak::TokenizerProfile::Gpt2ByteLevel);

    let ids = tok.encode("hello", false);
    assert_eq!(ids, vec![8]); // "hello" merged via rank order
    assert_eq!(tok.decode(&ids), "hello");

    let ids_sp = tok.encode(" he", false);
    // "h e" (rank 0) has higher priority than "Ġ h" (rank 4), so " he" -> ["Ġ", "he"].
    assert_eq!(ids_sp, vec![4, 5]);
    assert_eq!(tok.decode(&ids_sp), " he");
}

#[test]
fn registry_rejects_missing_architecture_metadata() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    let gguf = GgufFile::from_bytes(buf).unwrap();
    assert!(nyrak::load_model_auto(&gguf, CpuBackend::single_threaded(), None).is_err());
}

#[test]
fn llama_tokenizer_uses_sentencepiece_even_when_merges_present() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version
    buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    buf.extend_from_slice(&4u64.to_le_bytes()); // kv_count

    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    // 1. tokenizer.ggml.model = "llama"
    push_str(&mut buf, "tokenizer.ggml.model");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "llama");

    // 2. tokenizer.ggml.tokens = ["<0x0A>", "\u{2581}hello", "\u{2581}world"]
    let tokens = ["<0x0A>", "\u{2581}hello", "\u{2581}world"];
    push_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in tokens {
        push_str(&mut buf, t);
    }

    // 3. tokenizer.ggml.scores
    push_str(&mut buf, "tokenizer.ggml.scores");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for s in [0.0f32, 1.0, 1.0] {
        buf.extend_from_slice(&s.to_le_bytes());
    }

    // 4. tokenizer.ggml.merges (present on some SentencePiece GGUFs like TinyLlama)
    push_str(&mut buf, "tokenizer.ggml.merges");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    push_str(&mut buf, "a b");

    while buf.len() % 32 != 0 {
        buf.push(0);
    }

    let gguf = GgufFile::from_bytes(buf).expect("valid gguf");
    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer loaded");
    assert_eq!(tok.profile(), nyrak::TokenizerProfile::SentencePiece);
    assert_eq!(tok.decode_token(0), "\n");
    assert_eq!(tok.decode(&[1, 2]), " hello world");
}
