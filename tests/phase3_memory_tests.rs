use nyrak::{
    f16_to_f32, f32_to_f16, Architecture, CpuBackend, GgufFile, KvCacheType, LayerKvCache,
    LlamaLayerWeights, LlamaModel, LlamaWeights, Model, ModelConfig, WeightMatrix,
};

fn build_test_llama() -> LlamaModel<CpuBackend> {
    let cfg = ModelConfig {
        architecture: Architecture::Llama,
        vocab_size: 64,
        context_len: 64,
        num_layers: 2,
        hidden_dim: 32,
        ffn_dim: 64,
        num_heads: 4,
        num_kv_heads: 2,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        tie_embeddings: true,
    };
    let det = |n: usize, s: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * 0.17 + s).sin()) * 0.18)
            .collect()
    };
    let mk_layer = |s: f32| LlamaLayerWeights {
        attn_norm: vec![1.0; 32],
        wq: WeightMatrix::from_f32(det(32 * 32, s + 0.1), 32, 32),
        wk: WeightMatrix::from_f32(det(16 * 32, s + 0.2), 16, 32),
        wv: WeightMatrix::from_f32(det(16 * 32, s + 0.3), 16, 32),
        wo: WeightMatrix::from_f32(det(32 * 32, s + 0.4), 32, 32),
        ffn_norm: vec![1.0; 32],
        w_gate: WeightMatrix::from_f32(det(64 * 32, s + 0.5), 64, 32),
        w_up: WeightMatrix::from_f32(det(64 * 32, s + 0.6), 64, 32),
        w_down: WeightMatrix::from_f32(det(32 * 64, s + 0.7), 32, 64),
        extras: Default::default(),
    };
    let weights = LlamaWeights {
        token_emb: WeightMatrix::from_f32(det(64 * 32, 2.0), 64, 32),
        layers: vec![mk_layer(0.0), mk_layer(3.0)],
        output_norm: vec![1.0; 32],
        output: None,
    };
    LlamaModel::from_weights(cfg, weights, CpuBackend::new(2)).unwrap()
}

#[test]
fn f16_roundtrip_handles_normals_zero_and_specials() {
    for &v in &[0.0f32, 1.0, -1.0, 0.5, -3.25, 42.5, 1024.0, -65504.0, 1e-4] {
        let h = f32_to_f16(v);
        let back = f16_to_f32(h);
        let tol = (v.abs() * 1e-3).max(1e-6);
        assert!((back - v).abs() <= tol, "v={v} back={back}");
    }
    assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    assert_eq!(f32_to_f16(-0.0), 0x8000);
}

#[test]
fn kv_cache_f16_and_q8_shrink_memory_and_stay_accurate() {
    let f32_cache = LayerKvCache::new(KvCacheType::F32, 512, 4, 64);
    let f16_cache = LayerKvCache::new(KvCacheType::F16, 512, 4, 64);
    let q8_cache = LayerKvCache::new(KvCacheType::Q8_0, 512, 4, 64);

    assert_eq!(f16_cache.byte_size() * 2, f32_cache.byte_size());
    assert!(
        q8_cache.byte_size() * 3 < f32_cache.byte_size(),
        "Q8_0 ({}) should be >3x smaller than F32 ({})",
        q8_cache.byte_size(),
        f32_cache.byte_size()
    );

    let mut m_f32 = build_test_llama();
    let mut m_f16 = build_test_llama();
    m_f16.set_kv_type(KvCacheType::F16);
    let mut m_q8 = build_test_llama();
    m_q8.set_kv_type(KvCacheType::Q8_0);

    let tokens = [1usize, 5, 12, 3, 27, 41, 8, 19];
    let mut l32 = vec![0.0f32; 64];
    let mut l16 = vec![0.0f32; 64];
    let mut l8 = vec![0.0f32; 64];
    m_f32.forward_prefill(&tokens, &mut l32).unwrap();
    m_f16.forward_prefill(&tokens, &mut l16).unwrap();
    m_q8.forward_prefill(&tokens, &mut l8).unwrap();

    let max_diff_16 = l32
        .iter()
        .zip(l16.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_diff_8 = l32
        .iter()
        .zip(l8.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff_16 < 1e-2, "F16 KV max diff too high: {max_diff_16}");
    assert!(max_diff_8 < 5e-2, "Q8_0 KV max diff too high: {max_diff_8}");
}

#[test]
fn chunked_prefill_matches_token_by_token_across_chunk_boundary() {
    let mut m_seq = build_test_llama();
    let mut m_bat = build_test_llama();
    let tokens: Vec<usize> = (0..37).map(|i| (i * 7 + 3) % 64).collect();

    let mut logits_seq = vec![0.0f32; 64];
    for (pos, &tok) in tokens.iter().enumerate() {
        m_seq
            .forward_token_with_logits(tok, pos, pos + 1 == tokens.len(), &mut logits_seq)
            .unwrap();
    }

    let mut logits_bat = vec![0.0f32; 64];
    m_bat.forward_prefill(&tokens, &mut logits_bat).unwrap();

    let max_diff = logits_seq
        .iter()
        .zip(logits_bat.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "chunked prefill diverged from sequential: max_diff={max_diff}"
    );
}

#[test]
fn mmap_gguf_loader_matches_owned_bytes_on_real_model() {
    let path = "models/stories15M-q4_0.gguf";
    if !std::path::Path::new(path).exists() {
        return;
    }
    let mapped = GgufFile::load(path).unwrap();
    #[cfg(any(target_os = "windows", unix))]
    assert!(mapped.is_mapped(), "expected OS zero-copy mmap for GgufFile::load");

    let owned = GgufFile::from_bytes(std::fs::read(path).unwrap()).unwrap();
    assert_eq!(mapped.version, owned.version);
    assert_eq!(mapped.tensors.len(), owned.tensors.len());
    assert_eq!(mapped.backing_len(), owned.backing_len());
    assert_eq!(
        mapped.tensor_bytes("token_embd.weight").unwrap(),
        owned.tensor_bytes("token_embd.weight").unwrap()
    );
}
