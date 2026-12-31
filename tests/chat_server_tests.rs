use nyrak::server::{parse_chat_messages_json, parse_flat_json, resolve_model_path};
use nyrak::{
    generate_tokens_with_control, Architecture, ChatRole, CpuBackend, LlamaLayerWeights,
    LlamaModel, LlamaWeights, ModelConfig, Sampler, SamplerConfig, Tokenizer, WeightMatrix,
};
use std::fs;
use std::sync::atomic::AtomicBool;

#[test]
fn tokenizer_parses_literal_special_tokens_and_collects_stop_ids() {
    let vocab = vec![
        "h".to_string(),
        "i".to_string(),
        "\n".to_string(),
        "user".to_string(),
        "assistant".to_string(),
        "<|im_start|>".to_string(),
        "<|im_end|>".to_string(),
        "<|endoftext|>".to_string(),
    ];
    let scores = vec![0.0; vocab.len()];
    let tok = Tokenizer::new(vocab, scores, None, Some(7)).unwrap();

    let encoded = tok.encode("<|im_start|>user\nhi<|im_end|>", false);
    assert!(encoded.contains(&5), "expected <|im_start|> token id 5 in {encoded:?}");
    assert!(encoded.contains(&6), "expected <|im_end|> token id 6 in {encoded:?}");

    let stops = tok.stop_token_ids();
    assert!(stops.contains(&6), "expected <|im_end|> in stop_ids: {stops:?}");
    assert!(stops.contains(&7), "expected <|endoftext|> in stop_ids: {stops:?}");
}

#[test]
fn generate_stops_on_multiple_stop_tokens_and_cancel_flag() {
    let cfg = ModelConfig {
        architecture: Architecture::Llama,
        vocab_size: 8,
        context_len: 16,
        num_layers: 1,
        hidden_dim: 4,
        ffn_dim: 8,
        num_heads: 2,
        num_kv_heads: 2,
        norm_eps: 1e-5,
        rope_theta: 10_000.0,
        tie_embeddings: true,
    };
    let det = |n: usize, s: f32| -> Vec<f32> {
        (0..n).map(|i| ((i as f32 + s) * 0.31).sin() * 0.25).collect()
    };
    let layer = LlamaLayerWeights {
        attn_norm: vec![1.0; 4],
        wq: WeightMatrix::from_f32(det(16, 0.1), 4, 4),
        wk: WeightMatrix::from_f32(det(16, 0.2), 4, 4),
        wv: WeightMatrix::from_f32(det(16, 0.3), 4, 4),
        wo: WeightMatrix::from_f32(det(16, 0.4), 4, 4),
        ffn_norm: vec![1.0; 4],
        w_gate: WeightMatrix::from_f32(det(32, 0.5), 8, 4),
        w_up: WeightMatrix::from_f32(det(32, 0.6), 8, 4),
        w_down: WeightMatrix::from_f32(det(32, 0.7), 4, 8),
        extras: Default::default(),
    };
    let weights = LlamaWeights {
        token_emb: WeightMatrix::from_f32(det(32, 0.8), 8, 4),
        layers: vec![layer],
        output_norm: vec![1.0; 4],
        output: None,
    };
    let mut model = LlamaModel::from_weights(cfg, weights, CpuBackend::single_threaded()).unwrap();
    let mut sampler = Sampler::new(SamplerConfig::default());

    let (full, _) = generate_tokens_with_control(&mut model, &mut sampler, &[1], 5, &[], None, |_| {}).unwrap();
    assert_eq!(full.len(), 5);

    // Passing the very first generated token as a secondary stop ID stops immediately (0 emitted).
    let (stopped, _) = generate_tokens_with_control(&mut model, &mut sampler, &[1], 5, &[7, full[0]], None, |_| {}).unwrap();
    assert!(stopped.is_empty(), "expected immediate stop on secondary stop token");

    // Pre-set cancel flag stops before prefill finishes.
    let cancel = AtomicBool::new(true);
    let (cancelled, stats) = generate_tokens_with_control(&mut model, &mut sampler, &[1], 5, &[], Some(&cancel), |_| {}).unwrap();
    assert!(cancelled.is_empty());
    assert!(stats.stopped_by_cancel);
}

#[test]
fn server_nested_model_path_allows_subfolders_and_blocks_escapes() {
    let tmp = std::env::temp_dir().join(format!("nyrak-nest-{}", std::process::id()));
    let sub = tmp.join("Qwen2.5").join("instruct");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&sub).unwrap();
    let file = sub.join("model.gguf");
    fs::write(&file, b"GGUF").unwrap();

    let ok = resolve_model_path(&tmp, "Qwen2.5/instruct/model.gguf");
    assert!(ok.is_ok(), "nested subfolder path should resolve: {ok:?}");
    assert!(resolve_model_path(&tmp, "../Cargo.toml").is_err());
    assert!(resolve_model_path(&tmp, "/etc/passwd.gguf").is_err());
    assert!(resolve_model_path(&tmp, "Qwen2.5\\instruct\\model.gguf").is_err());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn parse_chat_messages_json_handles_multiturn_openai_payload() {
    let raw = r#"{"model":"qwen.gguf","stream":true,"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hello \"Nyrak\"\nHow are you?"},{"role":"assistant","content":"Great!"}]}"#;
    let msgs = parse_chat_messages_json(raw);
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[0].role, ChatRole::System);
    assert_eq!(msgs[0].content, "Be brief.");
    assert_eq!(msgs[1].role, ChatRole::User);
    assert_eq!(msgs[1].content, "Hello \"Nyrak\"\nHow are you?");
    assert_eq!(msgs[2].role, ChatRole::Assistant);
    assert_eq!(msgs[2].content, "Great!");
}

#[test]
fn parse_flat_json_skips_nested_messages_and_reads_trailing_params() {
    let raw = r#"{"model":"qwen.gguf","messages":[{"role":"user","content":"a, {b}, [c]"}],"template":"grison","ctx":1024,"max_tokens":128,"temperature":0.3,"top_p":0.85,"top_k":20,"repeat_penalty":1.15,"stream":true}"#;
    let map = parse_flat_json(raw);
    assert_eq!(map.get("model").map(|s| s.as_str()), Some("qwen.gguf"));
    assert_eq!(map.get("template").map(|s| s.as_str()), Some("grison"));
    assert_eq!(map.get("ctx").map(|s| s.as_str()), Some("1024"));
    assert_eq!(map.get("max_tokens").map(|s| s.as_str()), Some("128"));
    assert_eq!(map.get("temperature").map(|s| s.as_str()), Some("0.3"));
    assert_eq!(map.get("top_p").map(|s| s.as_str()), Some("0.85"));
    assert_eq!(map.get("top_k").map(|s| s.as_str()), Some("20"));
    assert_eq!(map.get("repeat_penalty").map(|s| s.as_str()), Some("1.15"));
    assert_eq!(map.get("stream").map(|s| s.as_str()), Some("true"));
}
