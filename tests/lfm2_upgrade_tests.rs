use nyrak::{
    filter_think_blocks, generate_tokens_with_control, load_model_auto_with_ctx, parse_sgr_mouse,
    ChatTemplate, CpuBackend, FitVerdict, GgufFile, HostInfo, KvCacheType, Model, PreflightReport,
    Sampler, SamplerConfig, Tokenizer, Utf8StreamDecoder,
};
use std::sync::atomic::AtomicBool;

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_f32_tensor(
    hdr: &mut Vec<u8>,
    data: &mut Vec<u8>,
    name: &str,
    dims: &[u64],
    vals: &[f32],
) {
    push_str(hdr, name);
    hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        hdr.extend_from_slice(&d.to_le_bytes());
    }
    hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
    hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
    for &v in vals {
        data.extend_from_slice(&v.to_le_bytes());
    }
    while data.len() % 32 != 0 {
        data.push(0);
    }
}

fn build_synthetic_lfm2moe_gguf() -> Vec<u8> {
    let dim = 8usize;
    let vocab = 16usize;
    let heads = 4usize;
    let kv_h = 2usize;
    let head_dim = 2usize;
    let q_dim = heads * head_dim; // 8
    let kv_dim = kv_h * head_dim; // 4
    let l_cache = 3usize;
    let n_exp = 4usize;
    let moe_dim = 8usize;

    let det = |n: usize, s: f32| -> Vec<f32> {
        (0..n).map(|i| ((i as f32 * 0.19 + s).sin()) * 0.2).collect()
    };

    let mut hdr = Vec::new();
    let mut kvs: Vec<(&'static str, Vec<u8>)> = Vec::new();

    let add_str = |kvs: &mut Vec<(&'static str, Vec<u8>)>, k: &'static str, v: &str| {
        let mut b = Vec::new();
        b.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut b, v);
        kvs.push((k, b));
    };
    let add_u32 = |kvs: &mut Vec<(&'static str, Vec<u8>)>, k: &'static str, v: u32| {
        let mut b = Vec::new();
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&v.to_le_bytes());
        kvs.push((k, b));
    };
    let add_bool = |kvs: &mut Vec<(&'static str, Vec<u8>)>, k: &'static str, v: bool| {
        let mut b = Vec::new();
        b.extend_from_slice(&7u32.to_le_bytes());
        b.push(if v { 1 } else { 0 });
        kvs.push((k, b));
    };

    add_str(&mut kvs, "general.architecture", "lfm2moe");
    add_u32(&mut kvs, "lfm2moe.block_count", 2);
    add_u32(&mut kvs, "lfm2moe.embedding_length", dim as u32);
    add_u32(&mut kvs, "lfm2moe.feed_forward_length", moe_dim as u32);
    add_u32(&mut kvs, "lfm2moe.expert_feed_forward_length", moe_dim as u32);
    add_u32(&mut kvs, "lfm2moe.attention.head_count", heads as u32);
    add_u32(&mut kvs, "lfm2moe.context_length", 64);
    add_u32(&mut kvs, "lfm2moe.shortconv.l_cache", l_cache as u32);
    add_u32(&mut kvs, "lfm2moe.expert_count", n_exp as u32);
    add_u32(&mut kvs, "lfm2moe.expert_used_count", 2);
    add_u32(&mut kvs, "lfm2moe.expert_gating_func", 2); // sigmoid
    add_bool(&mut kvs, "lfm2moe.expert_weights_norm", true);
    add_bool(&mut kvs, "tokenizer.ggml.add_bos_token", false);
    add_str(&mut kvs, "tokenizer.ggml.pre", "lfm2");
    add_str(&mut kvs, "tokenizer.chat_template", "<|im_start|>user\n{{m}}<|im_end|>");

    // Per-layer head_count_kv array: layer 0 = shortconv (0), layer 1 = GQA attn (2)
    {
        let mut b = Vec::new();
        b.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        b.extend_from_slice(&4u32.to_le_bytes()); // U32
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&(kv_h as u32).to_le_bytes());
        kvs.push(("lfm2moe.attention.head_count_kv", b));
    }

    // Minimal tokens array
    {
        let mut b = Vec::new();
        b.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        b.extend_from_slice(&8u32.to_le_bytes()); // STRING
        b.extend_from_slice(&(vocab as u64).to_le_bytes());
        for i in 0..vocab {
            let s = match i {
                0 => "<|im_start|>".to_string(),
                1 => "<|im_end|>".to_string(),
                _ => format!("t{i}"),
            };
            push_str(&mut b, &s);
        }
        kvs.push(("tokenizer.ggml.tokens", b));
    }

    let mut data = Vec::new();
    let mut tensors = Vec::new();
    // Tied token_embd.weight + token_embd_norm.weight (NO output_norm.weight!)
    push_f32_tensor(&mut tensors, &mut data, "token_embd.weight", &[dim as u64, vocab as u64], &det(vocab * dim, 0.1));
    push_f32_tensor(&mut tensors, &mut data, "token_embd_norm.weight", &[dim as u64], &vec![1.0; dim]);

    // Layer 0: shortconv + MoE
    push_f32_tensor(&mut tensors, &mut data, "blk.0.attn_norm.weight", &[dim as u64], &vec![1.0; dim]);
    push_f32_tensor(&mut tensors, &mut data, "blk.0.shortconv.in_proj.weight", &[dim as u64, (3 * dim) as u64], &det(3 * dim * dim, 0.2));
    push_f32_tensor(&mut tensors, &mut data, "blk.0.shortconv.conv.weight", &[l_cache as u64, dim as u64], &det(l_cache * dim, 0.3));
    push_f32_tensor(&mut tensors, &mut data, "blk.0.shortconv.out_proj.weight", &[dim as u64, dim as u64], &det(dim * dim, 0.4));
    push_f32_tensor(&mut tensors, &mut data, "blk.0.ffn_norm.weight", &[dim as u64], &vec![1.0; dim]);
    push_f32_tensor(&mut tensors, &mut data, "blk.0.ffn_gate_inp.weight", &[dim as u64, n_exp as u64], &det(n_exp * dim, 0.5));
    push_f32_tensor(&mut tensors, &mut data, "blk.0.exp_probs_b.bias", &[n_exp as u64], &vec![0.01; n_exp]);
    push_f32_tensor(&mut tensors, &mut data, "blk.0.ffn_gate_exps.weight", &[dim as u64, moe_dim as u64, n_exp as u64], &det(n_exp * moe_dim * dim, 0.6));
    push_f32_tensor(&mut tensors, &mut data, "blk.0.ffn_up_exps.weight", &[dim as u64, moe_dim as u64, n_exp as u64], &det(n_exp * moe_dim * dim, 0.7));
    push_f32_tensor(&mut tensors, &mut data, "blk.0.ffn_down_exps.weight", &[moe_dim as u64, dim as u64, n_exp as u64], &det(n_exp * dim * moe_dim, 0.8));

    // Layer 1: GQA attention + MoE
    push_f32_tensor(&mut tensors, &mut data, "blk.1.attn_norm.weight", &[dim as u64], &vec![1.0; dim]);
    push_f32_tensor(&mut tensors, &mut data, "blk.1.attn_q.weight", &[dim as u64, q_dim as u64], &det(q_dim * dim, 1.1));
    push_f32_tensor(&mut tensors, &mut data, "blk.1.attn_k.weight", &[dim as u64, kv_dim as u64], &det(kv_dim * dim, 1.2));
    push_f32_tensor(&mut tensors, &mut data, "blk.1.attn_v.weight", &[dim as u64, kv_dim as u64], &det(kv_dim * dim, 1.3));
    push_f32_tensor(&mut tensors, &mut data, "blk.1.attn_output.weight", &[q_dim as u64, dim as u64], &det(dim * q_dim, 1.4));
    push_f32_tensor(&mut tensors, &mut data, "blk.1.attn_q_norm.weight", &[head_dim as u64], &vec![1.0; head_dim]);
    push_f32_tensor(&mut tensors, &mut data, "blk.1.attn_k_norm.weight", &[head_dim as u64], &vec![1.0; head_dim]);
    push_f32_tensor(&mut tensors, &mut data, "blk.1.ffn_norm.weight", &[dim as u64], &vec![1.0; dim]);
    push_f32_tensor(&mut tensors, &mut data, "blk.1.ffn_gate_inp.weight", &[dim as u64, n_exp as u64], &det(n_exp * dim, 1.5));
    push_f32_tensor(&mut tensors, &mut data, "blk.1.exp_probs_b.bias", &[n_exp as u64], &vec![-0.01; n_exp]);
    push_f32_tensor(&mut tensors, &mut data, "blk.1.ffn_gate_exps.weight", &[dim as u64, moe_dim as u64, n_exp as u64], &det(n_exp * moe_dim * dim, 1.6));
    push_f32_tensor(&mut tensors, &mut data, "blk.1.ffn_up_exps.weight", &[dim as u64, moe_dim as u64, n_exp as u64], &det(n_exp * moe_dim * dim, 1.7));
    push_f32_tensor(&mut tensors, &mut data, "blk.1.ffn_down_exps.weight", &[moe_dim as u64, dim as u64, n_exp as u64], &det(n_exp * dim * moe_dim, 1.8));

    let n_tensors = 2u64 + 10 + 13;
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&n_tensors.to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut hdr, k);
        hdr.extend_from_slice(&v);
    }
    hdr.extend_from_slice(&tensors);
    while hdr.len() % 32 != 0 {
        hdr.push(0);
    }
    hdr.extend_from_slice(&data);
    hdr
}

#[test]
fn lfm2moe_shortconv_loads_matches_prefill_and_doctor_counts_only_attn_layers() {
    let bytes = build_synthetic_lfm2moe_gguf();
    let gguf = GgufFile::from_bytes(bytes).unwrap();

    // Doctor must recognize lfm2moe and count KV ONLY for layer 1 (4 K + 4 V floats * 64 ctx * 4 B = 2048 B)
    // plus layer 0 shortconv state (2 * 8 * 4 B = 64 B) = 2112 B!
    let host = HostInfo {
        logical_threads: 4,
        total_ram_bytes: Some(8 * 1024 * 1024 * 1024),
        avail_ram_bytes: Some(4 * 1024 * 1024 * 1024),
    };
    let rep = PreflightReport::analyze_with_ctx(&gguf, host, Some(64));
    assert!(rep.arch_supported);
    assert_eq!(rep.verdict, FitVerdict::FitsComfortably);
    assert_eq!(rep.kv_cache_bytes, 2048 + 64, "got kv_cache_bytes={}", rep.kv_cache_bytes);

    // Chat template detects ChatML & stop tokens include <|im_end|>
    let tpl = ChatTemplate::detect(
        gguf.metadata.get("tokenizer.chat_template").and_then(|v| v.as_str()),
        "lfm2moe",
    );
    assert_eq!(tpl, ChatTemplate::ChatMl);
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    assert!(!tok.should_add_bos(), "add_bos_token=false must be respected");
    assert_eq!(tok.pre_tokenizer.as_deref(), Some("lfm2"));
    assert!(tok.stop_token_ids().contains(&1));

    // Model loads, shortconv reset works, and chunked prefill matches sequential step-by-step!
    let mut m_seq = load_model_auto_with_ctx(&gguf, CpuBackend::new(2), None, Some(64)).unwrap();
    let mut m_bat = load_model_auto_with_ctx(&gguf, CpuBackend::new(2), None, Some(64)).unwrap();
    m_seq.set_kv_type(KvCacheType::F32);
    m_bat.set_kv_type(KvCacheType::F32);
    let seq_kv = m_seq.kv_cache_bytes().unwrap();
    assert_eq!(seq_kv, 2048 + 64, "runtime must allocate KV only on attn layer + shortconv state");

    let prompt = [2usize, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let mut l_seq = vec![0.0f32; 16];
    for (pos, &id) in prompt.iter().enumerate() {
        m_seq.forward_token_with_logits(id, pos, pos + 1 == prompt.len(), &mut l_seq).unwrap();
    }
    let mut l_bat = vec![0.0f32; 16];
    m_bat.forward_prefill(&prompt, &mut l_bat).unwrap();
    let max_diff = l_seq
        .iter()
        .zip(l_bat.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "lfm2moe shortconv prefill diverged: {max_diff}");
}

#[test]
fn utf8_stream_decoder_reassembles_split_multibyte_gpt2_tokens() {
    // Build byte-level GPT-2 vocab containing raw bytes of "🚀" (F0 9F 9A 80) split across 4 tokens.
    let mut vocab = Vec::new();
    let mut is_direct = [false; 256];
    for b in 33u8..=126 { is_direct[b as usize] = true; }
    for b in 161u8..=172 { is_direct[b as usize] = true; }
    for b in 174u8..=255 { is_direct[b as usize] = true; }
    let mut n = 0u32;
    let mut byte_chars = ['\0'; 256];
    for b in 0u8..=255 {
        let ch = if is_direct[b as usize] {
            b as char
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
        byte_chars[b as usize] = ch;
    }
    for &b in &[0xF0u8, 0x9F, 0x9A, 0x80] {
        vocab.push(byte_chars[b as usize].to_string());
    }
    let tok = Tokenizer::new_gpt2(vocab, Vec::new(), None, None).unwrap();
    let mut dec = Utf8StreamDecoder::new();
    assert_eq!(dec.push_token(&tok, 0), "");
    assert_eq!(dec.push_token(&tok, 1), "");
    assert_eq!(dec.push_token(&tok, 2), "");
    assert_eq!(dec.push_token(&tok, 3), "🚀");
    assert_eq!(dec.flush(), "");
}

#[test]
fn chunked_prefill_with_cancel_stops_promptly_and_tui_helpers_work() {
    let bytes = build_synthetic_lfm2moe_gguf();
    let gguf = GgufFile::from_bytes(bytes).unwrap();
    let mut model = load_model_auto_with_ctx(&gguf, CpuBackend::new(1), None, Some(64)).unwrap();
    let mut sampler = Sampler::new(SamplerConfig::default());
    let prompt: Vec<usize> = (0..40).map(|i| (i % 12) + 2).collect();
    let cancel = AtomicBool::new(true);
    let (out, stats) =
        generate_tokens_with_control(&mut model, &mut sampler, &prompt, 8, &[], Some(&cancel), |_| {})
            .unwrap();
    assert!(out.is_empty());
    assert!(stats.stopped_by_cancel);

    assert_eq!(parse_sgr_mouse("0;12;5M"), Some((0, 12, 5, true)));
    assert_eq!(parse_sgr_mouse("64;10;4M"), Some((64, 10, 4, true)));
    assert_eq!(
        filter_think_blocks("<think>secret</think>Hello", false),
        "[thinking hidden — click [think:hide] to expand]Hello"
    );
    assert_eq!(
        filter_think_blocks("<think>secret</think>Hello", true),
        "<think>secret</think>Hello"
    );
}

#[test]
fn gpt2_integer_merges_and_pretokenizer_digit_modes() {
    let vocab: Vec<String> = vec![
        "a", "b", "c", "ab", "abc", "1", "2", "3", "4", "12", "34", "123",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let merges = vec![
        "a b".to_string(),
        "ab c".to_string(),
        "1 2".to_string(),
        "12 3".to_string(),
        "3 4".to_string(),
    ];
    let mut tok = Tokenizer::new_gpt2(vocab, merges, None, None).unwrap();
    tok.pre_tokenizer = Some("lfm2".to_string());
    assert_eq!(tok.encode("abc", false), vec![4]);
    // In lfm2/qwen2 mode digits are split individually: "1234" -> "1","2","3","4"
    assert_eq!(tok.encode("1234", false), vec![5, 6, 7, 8]);
    // In llama3 mode digits group in chunks of up to 3: "1234" -> "123","4"
    tok.pre_tokenizer = Some("llama3".to_string());
    assert_eq!(tok.encode("1234", false), vec![11, 8]);
}
