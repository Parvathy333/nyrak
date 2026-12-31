use nyrak::doctor::{HostInfo, PreflightReport, DEFAULT_EVAL_CTX};
use nyrak::gguf::{GgmlType, GgufFile};
use nyrak::{ChatMessage, ChatTemplate, Tokenizer};

fn make_gguf(arch: &str, trained_ctx: u32, dtype_id: u32, dims: &[u64], payload_bytes: usize) -> GgufFile {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
    buf.extend_from_slice(&5u64.to_le_bytes()); // kv_count

    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    let push_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
        push_str(b, k);
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&v.to_le_bytes());
    };

    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, arch);
    push_u32(&mut buf, &format!("{arch}.block_count"), 16);
    push_u32(&mut buf, &format!("{arch}.embedding_length"), 2048);
    push_u32(&mut buf, &format!("{arch}.attention.head_count"), 16);
    push_u32(&mut buf, &format!("{arch}.context_length"), trained_ctx);

    push_str(&mut buf, "big.weight");
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&dtype_id.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());

    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    buf.resize(buf.len() + payload_bytes, 0);
    GgufFile::from_bytes(buf).expect("valid gguf")
}

#[test]
fn doctor_caps_huge_trained_ctx_and_reports_both() {
    // 262,144 trained context (like LFM3-1.7B / Dory2-4B).
    let gguf = make_gguf("lfm3", 262_144, 0, &[256], 256 * 4);
    let host = HostInfo {
        logical_threads: 8,
        total_ram_bytes: Some(16 * 1024 * 1024 * 1024),
        avail_ram_bytes: Some(12 * 1024 * 1024 * 1024),
    };
    let rep_default = PreflightReport::analyze(&gguf, host);
    assert_eq!(rep_default.trained_ctx, 262_144);
    assert_eq!(rep_default.eval_ctx, DEFAULT_EVAL_CTX);
    assert_eq!(rep_default.context_len, DEFAULT_EVAL_CTX);
    assert!(rep_default.to_json().contains("\"trained_ctx\":262144"));
    assert!(rep_default.to_json().contains("\"eval_ctx\":4096"));

    // Explicit -c 1024 shrinks KV estimate by 4x.
    let rep_1k = PreflightReport::analyze_with_ctx(&gguf, host, Some(1024));
    assert_eq!(rep_1k.eval_ctx, 1024);
    assert_eq!(rep_default.kv_cache_bytes, rep_1k.kv_cache_bytes * 4);
}

#[test]
fn doctor_counts_iq2_s_and_unknown_tensor_bytes_accurately() {
    // IQ2_S (type 21): 256 elems -> 82 bytes per block. 4 blocks (1024 elems) = 328 bytes.
    assert_eq!(GgmlType::from_u32(21).block_layout(), Some((256, 82)));
    assert_eq!(GgmlType::from_u32(23).block_layout(), Some((256, 136))); // IQ4_XS
    let gguf_iq = make_gguf("qwen35moe", 32_768, 21, &[1024], 328);
    let host = HostInfo {
        logical_threads: 8,
        total_ram_bytes: Some(16 * 1024 * 1024 * 1024),
        avail_ram_bytes: Some(12 * 1024 * 1024 * 1024),
    };
    let rep_iq = PreflightReport::analyze(&gguf_iq, host);
    assert_eq!(rep_iq.file_weight_bytes, 328);
    assert_eq!(rep_iq.weight_bytes, 328);

    // Completely unknown dtype (999) still reports exact payload span via offset/file_size fallback.
    let gguf_unk = make_gguf("future_arch", 4096, 999, &[1024], 512);
    let rep_unk = PreflightReport::analyze(&gguf_unk, host);
    assert_eq!(rep_unk.file_weight_bytes, 512);
    assert_eq!(rep_unk.weight_bytes, 512);
}

#[test]
fn tokenizer_handles_eos_and_pad_special_tokens() {
    let vocab = vec![
        "<|pad|>".to_string(),
        "<|eos|>".to_string(),
        "<|user|>".to_string(),
        "<|assistant|>".to_string(),
        "hi".to_string(),
    ];
    let tok = Tokenizer::new(vocab, vec![0.0; 5], None, None).unwrap();
    let ids = tok.encode("<|pad|><|user|>hi<|assistant|>hi<|eos|>", false);
    assert_eq!(ids.first().copied(), Some(0));
    assert_eq!(ids[1], 2);
    assert!(ids.contains(&3));
    assert_eq!(ids.last().copied(), Some(1));
    assert!(tok.stop_token_ids().contains(&1));
}

#[test]
fn grison_chat_template_formats_and_detects_exact_no_newline() {
    assert_eq!(ChatTemplate::parse("grison"), Some(ChatTemplate::Grison));
    assert_eq!(
        ChatTemplate::detect(Some("<|user|>{{q}}<|assistant|>{{a}}<|eos|>"), "smollm"),
        ChatTemplate::Grison
    );
    let msgs = vec![
        ChatMessage::user("What is 2+2?"),
        ChatMessage::assistant("4"),
        ChatMessage::user("And 3+3?"),
    ];
    let formatted = ChatTemplate::Grison.format_messages(&msgs);
    assert_eq!(
        formatted,
        "<|user|>What is 2+2?<|assistant|>4<|eos|><|user|>And 3+3?<|assistant|>"
    );
}
