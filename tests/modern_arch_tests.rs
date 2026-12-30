use nyrak::{
    generate_tokens, is_supported_architecture, load_model_auto, Architecture, CpuBackend,
    GgufFile, HostInfo, Model, PreflightReport, Sampler, SamplerConfig, SUPPORTED_ARCHITECTURES,
};

struct GgufBuilder {
    kvs: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<(String, Vec<u64>, Vec<f32>)>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn kv_str(&mut self, key: &str, val: &str) {
        let mut data = Vec::new();
        data.extend_from_slice(&(val.len() as u64).to_le_bytes());
        data.extend_from_slice(val.as_bytes());
        self.kvs.push((key.to_string(), 8, data));
    }

    fn kv_u32(&mut self, key: &str, val: u32) {
        self.kvs.push((key.to_string(), 4, val.to_le_bytes().to_vec()));
    }

    fn kv_f32(&mut self, key: &str, val: f32) {
        self.kvs.push((key.to_string(), 6, val.to_le_bytes().to_vec()));
    }

    fn tensor_f32(&mut self, name: &str, dims: &[u64], values: Vec<f32>) {
        let expected: usize = dims.iter().map(|&d| d as usize).product();
        assert_eq!(values.len(), expected, "tensor '{name}' element count mismatch");
        self.tensors.push((name.to_string(), dims.to_vec(), values));
    }

    fn build(self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        for (k, vtype, data) in &self.kvs {
            push_str(&mut buf, k);
            buf.extend_from_slice(&vtype.to_le_bytes());
            buf.extend_from_slice(data);
        }

        let mut offset = 0u64;
        for (name, dims, values) in &self.tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&offset.to_le_bytes());
            let byte_len = (values.len() * 4) as u64;
            offset += byte_len;
            while offset % 32 != 0 {
                offset += 1;
            }
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for (_, _, values) in self.tensors {
            for v in values {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
        }
        buf
    }
}

fn det(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 + seed) * 0.27).sin() * 0.3).collect()
}

#[test]
fn qwen2_applies_qkv_biases_and_neox_rope() {
    let vocab = 6usize;
    let dim = 8usize;
    let ffn = 12usize;
    let heads = 2usize;
    let kv_heads = 1usize;
    let head_dim = 4usize;

    let make = |bias_val: f32| {
        let mut g = GgufBuilder::new();
        g.kv_str("general.architecture", "qwen2");
        g.kv_u32("qwen2.block_count", 1);
        g.kv_u32("qwen2.embedding_length", dim as u32);
        g.kv_u32("qwen2.feed_forward_length", ffn as u32);
        g.kv_u32("qwen2.attention.head_count", heads as u32);
        g.kv_u32("qwen2.attention.head_count_kv", kv_heads as u32);
        g.kv_u32("qwen2.context_length", 16);
        g.kv_f32("qwen2.rope.freq_base", 1_000_000.0);

        g.tensor_f32("token_embd.weight", &[dim as u64, vocab as u64], det(vocab * dim, 0.1));
        g.tensor_f32("output_norm.weight", &[dim as u64], vec![1.0; dim]);
        g.tensor_f32("blk.0.attn_norm.weight", &[dim as u64], vec![1.0; dim]);
        g.tensor_f32("blk.0.attn_q.weight", &[dim as u64, (heads * head_dim) as u64], det(dim * dim, 1.0));
        g.tensor_f32("blk.0.attn_k.weight", &[dim as u64, (kv_heads * head_dim) as u64], det(kv_heads * head_dim * dim, 1.1));
        g.tensor_f32("blk.0.attn_v.weight", &[dim as u64, (kv_heads * head_dim) as u64], det(kv_heads * head_dim * dim, 1.2));
        g.tensor_f32("blk.0.attn_q.bias", &[(heads * head_dim) as u64], vec![bias_val; heads * head_dim]);
        g.tensor_f32("blk.0.attn_k.bias", &[(kv_heads * head_dim) as u64], vec![bias_val * 0.5; kv_heads * head_dim]);
        g.tensor_f32("blk.0.attn_v.bias", &[(kv_heads * head_dim) as u64], vec![bias_val * -0.5; kv_heads * head_dim]);
        g.tensor_f32("blk.0.attn_output.weight", &[dim as u64, dim as u64], det(dim * dim, 1.3));
        g.tensor_f32("blk.0.ffn_norm.weight", &[dim as u64], vec![1.0; dim]);
        g.tensor_f32("blk.0.ffn_gate.weight", &[dim as u64, ffn as u64], det(ffn * dim, 1.4));
        g.tensor_f32("blk.0.ffn_up.weight", &[dim as u64, ffn as u64], det(ffn * dim, 1.5));
        g.tensor_f32("blk.0.ffn_down.weight", &[ffn as u64, dim as u64], det(dim * ffn, 1.6));
        GgufFile::from_bytes(g.build()).unwrap()
    };

    let mut m_zero = load_model_auto(&make(0.0), CpuBackend::single_threaded(), None).unwrap();
    let mut m_bias = load_model_auto(&make(0.75), CpuBackend::single_threaded(), None).unwrap();
    let mut out_z = vec![0.0f32; vocab];
    let mut out_b = vec![0.0f32; vocab];
    m_zero.forward_token(1, 0, &mut out_z).unwrap();
    m_bias.forward_token(1, 0, &mut out_b).unwrap();
    let diff: f32 = out_z.iter().zip(&out_b).map(|(a, b)| (a - b).abs()).sum();
    assert!(diff > 1e-4, "expected Qwen2 QKV bias to alter logits, diff={diff}");
}

#[test]
fn qwen3_with_qk_rmsnorm_and_custom_head_dim() {
    let vocab = 6usize;
    let dim = 8usize;
    let ffn = 12usize;
    let heads = 2usize;
    let kv_heads = 1usize;
    // Deliberately make head_dim (6) != dim / heads (4).
    let head_dim = 6usize;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    let mut g = GgufBuilder::new();
    g.kv_str("general.architecture", "qwen3");
    g.kv_u32("qwen3.block_count", 1);
    g.kv_u32("qwen3.embedding_length", dim as u32);
    g.kv_u32("qwen3.feed_forward_length", ffn as u32);
    g.kv_u32("qwen3.attention.head_count", heads as u32);
    g.kv_u32("qwen3.attention.head_count_kv", kv_heads as u32);
    g.kv_u32("qwen3.attention.key_length", head_dim as u32);
    g.kv_u32("qwen3.context_length", 16);

    g.tensor_f32("token_embd.weight", &[dim as u64, vocab as u64], det(vocab * dim, 0.2));
    g.tensor_f32("output_norm.weight", &[dim as u64], vec![1.0; dim]);
    g.tensor_f32("blk.0.attn_norm.weight", &[dim as u64], vec![1.0; dim]);
    g.tensor_f32("blk.0.attn_q.weight", &[dim as u64, q_dim as u64], det(q_dim * dim, 2.0));
    g.tensor_f32("blk.0.attn_k.weight", &[dim as u64, kv_dim as u64], det(kv_dim * dim, 2.1));
    g.tensor_f32("blk.0.attn_v.weight", &[dim as u64, kv_dim as u64], det(kv_dim * dim, 2.2));
    g.tensor_f32("blk.0.attn_q_norm.weight", &[head_dim as u64], vec![1.2; head_dim]);
    g.tensor_f32("blk.0.attn_k_norm.weight", &[head_dim as u64], vec![0.8; head_dim]);
    g.tensor_f32("blk.0.attn_output.weight", &[q_dim as u64, dim as u64], det(dim * q_dim, 2.3));
    g.tensor_f32("blk.0.ffn_norm.weight", &[dim as u64], vec![1.0; dim]);
    g.tensor_f32("blk.0.ffn_gate.weight", &[dim as u64, ffn as u64], det(ffn * dim, 2.4));
    g.tensor_f32("blk.0.ffn_up.weight", &[dim as u64, ffn as u64], det(ffn * dim, 2.5));
    g.tensor_f32("blk.0.ffn_down.weight", &[ffn as u64, dim as u64], det(dim * ffn, 2.6));

    let gguf = GgufFile::from_bytes(g.build()).unwrap();
    let mut model = load_model_auto(&gguf, CpuBackend::single_threaded(), None).unwrap();
    let mut logits = vec![0.0f32; vocab];
    model.forward_token(0, 0, &mut logits).unwrap();
    model.forward_token(2, 1, &mut logits).unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn gemma2_emb_scale_geglu_post_norms_softcap_and_swa() {
    let vocab = 8usize;
    let dim = 8usize;
    let ffn = 12usize;
    let heads = 2usize;
    let head_dim = 4usize;
    let final_cap = 1.5f32;

    let mut g = GgufBuilder::new();
    g.kv_str("general.architecture", "gemma2");
    g.kv_u32("gemma2.block_count", 2);
    g.kv_u32("gemma2.embedding_length", dim as u32);
    g.kv_u32("gemma2.feed_forward_length", ffn as u32);
    g.kv_u32("gemma2.attention.head_count", heads as u32);
    g.kv_u32("gemma2.attention.head_count_kv", heads as u32);
    g.kv_u32("gemma2.attention.key_length", head_dim as u32);
    g.kv_u32("gemma2.attention.sliding_window", 2);
    g.kv_f32("gemma2.attention.query_pre_attn_scalar", 16.0);
    g.kv_f32("gemma2.attn_logit_softcapping", 5.0);
    g.kv_f32("gemma2.final_logit_softcapping", final_cap);
    g.kv_u32("gemma2.context_length", 16);

    // Large embeddings ensure final logit softcapping visibly clamps outputs inside (-cap, cap).
    g.tensor_f32(
        "token_embd.weight",
        &[dim as u64, vocab as u64],
        det(vocab * dim, 0.3).into_iter().map(|v| v * 8.0).collect(),
    );
    g.tensor_f32("output_norm.weight", &[dim as u64], vec![1.0; dim]);
    for i in 0..2 {
        let s = (i + 1) as f32;
        g.tensor_f32(&format!("blk.{i}.attn_norm.weight"), &[dim as u64], vec![1.0; dim]);
        g.tensor_f32(&format!("blk.{i}.attn_q.weight"), &[dim as u64, dim as u64], det(dim * dim, s));
        g.tensor_f32(&format!("blk.{i}.attn_k.weight"), &[dim as u64, dim as u64], det(dim * dim, s + 0.1));
        g.tensor_f32(&format!("blk.{i}.attn_v.weight"), &[dim as u64, dim as u64], det(dim * dim, s + 0.2));
        g.tensor_f32(&format!("blk.{i}.attn_output.weight"), &[dim as u64, dim as u64], det(dim * dim, s + 0.3));
        g.tensor_f32(&format!("blk.{i}.post_attention_norm.weight"), &[dim as u64], vec![1.0; dim]);
        g.tensor_f32(&format!("blk.{i}.ffn_norm.weight"), &[dim as u64], vec![1.0; dim]);
        g.tensor_f32(&format!("blk.{i}.ffn_gate.weight"), &[dim as u64, ffn as u64], det(ffn * dim, s + 0.4));
        g.tensor_f32(&format!("blk.{i}.ffn_up.weight"), &[dim as u64, ffn as u64], det(ffn * dim, s + 0.5));
        g.tensor_f32(&format!("blk.{i}.ffn_down.weight"), &[ffn as u64, dim as u64], det(dim * ffn, s + 0.6));
        g.tensor_f32(&format!("blk.{i}.post_ffw_norm.weight"), &[dim as u64], vec![1.0; dim]);
    }

    let gguf = GgufFile::from_bytes(g.build()).unwrap();
    let mut model = load_model_auto(&gguf, CpuBackend::single_threaded(), None).unwrap();
    assert_eq!(model.config().architecture, Architecture::Gemma);
    assert_eq!(model.arch_name(), "gemma-family");

    let mut logits = vec![0.0f32; vocab];
    for pos in 0..4 {
        model.forward_token(pos % vocab, pos, &mut logits).unwrap();
        assert!(logits.iter().all(|v| v.is_finite() && v.abs() <= final_cap + 1e-5));
    }
}

#[test]
fn phi3_fused_qkv_and_fused_gate_up_and_partial_rope() {
    let vocab = 6usize;
    let dim = 8usize;
    let ffn = 8usize;
    let heads = 2usize;
    let kv_heads = 1usize;
    let head_dim = 4usize;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    let mut g = GgufBuilder::new();
    g.kv_str("general.architecture", "phi3");
    g.kv_u32("phi3.block_count", 1);
    g.kv_u32("phi3.embedding_length", dim as u32);
    g.kv_u32("phi3.feed_forward_length", ffn as u32);
    g.kv_u32("phi3.attention.head_count", heads as u32);
    g.kv_u32("phi3.attention.head_count_kv", kv_heads as u32);
    g.kv_u32("phi3.rope.dimension_count", 2); // partial RoPE (2 of 4 dims)
    g.kv_u32("phi3.context_length", 16);

    g.tensor_f32("token_embd.weight", &[dim as u64, vocab as u64], det(vocab * dim, 0.4));
    g.tensor_f32("output_norm.weight", &[dim as u64], vec![1.0; dim]);
    g.tensor_f32("blk.0.attn_norm.weight", &[dim as u64], vec![1.0; dim]);
    // Fused QKV: [q_dim + 2*kv_dim, dim]
    g.tensor_f32(
        "blk.0.attn_qkv.weight",
        &[dim as u64, (q_dim + 2 * kv_dim) as u64],
        det((q_dim + 2 * kv_dim) * dim, 3.0),
    );
    g.tensor_f32("blk.0.attn_output.weight", &[q_dim as u64, dim as u64], det(dim * q_dim, 3.1));
    g.tensor_f32("blk.0.ffn_norm.weight", &[dim as u64], vec![1.0; dim]);
    // Fused [gate, up]: [2*ffn, dim]
    g.tensor_f32("blk.0.ffn_up.weight", &[dim as u64, (2 * ffn) as u64], det(2 * ffn * dim, 3.2));
    g.tensor_f32("blk.0.ffn_down.weight", &[ffn as u64, dim as u64], det(dim * ffn, 3.3));

    let gguf = GgufFile::from_bytes(g.build()).unwrap();
    let mut model = load_model_auto(&gguf, CpuBackend::single_threaded(), None).unwrap();
    assert_eq!(model.config().architecture, Architecture::Phi);
    assert_eq!(model.arch_name(), "phi-family");

    let mut sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..SamplerConfig::default()
    });
    let (toks, _) = generate_tokens(&mut model, &mut sampler, &[1, 2], 4, None, |_| {}).unwrap();
    assert_eq!(toks.len(), 4);
}

#[test]
fn moe_qwen2moe_top_k_routing_and_shared_expert() {
    let vocab = 6usize;
    let dim = 8usize;
    let moe_ffn = 6usize;
    let sh_ffn = 4usize;
    let heads = 2usize;
    let n_exp = 3usize;

    let mut g = GgufBuilder::new();
    g.kv_str("general.architecture", "qwen2moe");
    g.kv_u32("qwen2moe.block_count", 1);
    g.kv_u32("qwen2moe.embedding_length", dim as u32);
    g.kv_u32("qwen2moe.expert_feed_forward_length", moe_ffn as u32);
    g.kv_u32("qwen2moe.expert_count", n_exp as u32);
    g.kv_u32("qwen2moe.expert_used_count", 2);
    g.kv_u32("qwen2moe.attention.head_count", heads as u32);
    g.kv_u32("qwen2moe.attention.head_count_kv", heads as u32);
    g.kv_u32("qwen2moe.context_length", 16);

    g.tensor_f32("token_embd.weight", &[dim as u64, vocab as u64], det(vocab * dim, 0.5));
    g.tensor_f32("output_norm.weight", &[dim as u64], vec![1.0; dim]);
    g.tensor_f32("blk.0.attn_norm.weight", &[dim as u64], vec![1.0; dim]);
    g.tensor_f32("blk.0.attn_q.weight", &[dim as u64, dim as u64], det(dim * dim, 4.0));
    g.tensor_f32("blk.0.attn_k.weight", &[dim as u64, dim as u64], det(dim * dim, 4.1));
    g.tensor_f32("blk.0.attn_v.weight", &[dim as u64, dim as u64], det(dim * dim, 4.2));
    g.tensor_f32("blk.0.attn_output.weight", &[dim as u64, dim as u64], det(dim * dim, 4.3));
    g.tensor_f32("blk.0.ffn_norm.weight", &[dim as u64], vec![1.0; dim]);

    // MoE router + 3D stacked experts [cols, rows, num_experts]
    g.tensor_f32("blk.0.ffn_gate_inp.weight", &[dim as u64, n_exp as u64], det(n_exp * dim, 4.4));
    g.tensor_f32("blk.0.ffn_gate_exps.weight", &[dim as u64, moe_ffn as u64, n_exp as u64], det(n_exp * moe_ffn * dim, 4.5));
    g.tensor_f32("blk.0.ffn_up_exps.weight", &[dim as u64, moe_ffn as u64, n_exp as u64], det(n_exp * moe_ffn * dim, 4.6));
    g.tensor_f32("blk.0.ffn_down_exps.weight", &[moe_ffn as u64, dim as u64, n_exp as u64], det(n_exp * dim * moe_ffn, 4.7));
    // Shared expert + sigmoid scalar gate
    g.tensor_f32("blk.0.ffn_gate_shexp.weight", &[dim as u64, sh_ffn as u64], det(sh_ffn * dim, 4.8));
    g.tensor_f32("blk.0.ffn_up_shexp.weight", &[dim as u64, sh_ffn as u64], det(sh_ffn * dim, 4.9));
    g.tensor_f32("blk.0.ffn_down_shexp.weight", &[sh_ffn as u64, dim as u64], det(dim * sh_ffn, 5.0));
    g.tensor_f32("blk.0.ffn_gate_inp_shexp.weight", &[dim as u64], det(dim, 5.1));

    let gguf = GgufFile::from_bytes(g.build()).unwrap();
    let mut model = load_model_auto(&gguf, CpuBackend::single_threaded(), None).unwrap();
    assert_eq!(model.config().architecture, Architecture::Moe);
    assert_eq!(model.arch_name(), "moe-family");

    let mut logits = vec![0.0f32; vocab];
    model.forward_token(0, 0, &mut logits).unwrap();
    model.forward_token(3, 1, &mut logits).unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn deepseek2_mla_latent_cache_and_moe_forward() {
    let vocab = 6usize;
    let dim = 8usize;
    let ffn_dense = 8usize;
    let heads = 2usize;
    let q_rank = 4usize;
    let kv_rank = 4usize;
    let nope = 2usize;
    let rope_d = 2usize;
    let qk_hd = nope + rope_d;
    let v_hd = 3usize;
    let n_exp = 3usize;
    let moe_ffn = 4usize;

    let mut g = GgufBuilder::new();
    g.kv_str("general.architecture", "deepseek2");
    g.kv_u32("deepseek2.block_count", 2);
    g.kv_u32("deepseek2.leading_dense_block_count", 1);
    g.kv_u32("deepseek2.embedding_length", dim as u32);
    g.kv_u32("deepseek2.feed_forward_length", ffn_dense as u32);
    g.kv_u32("deepseek2.attention.head_count", heads as u32);
    g.kv_u32("deepseek2.attention.q_lora_rank", q_rank as u32);
    g.kv_u32("deepseek2.attention.kv_lora_rank", kv_rank as u32);
    g.kv_u32("deepseek2.attention.key_length", qk_hd as u32);
    g.kv_u32("deepseek2.attention.value_length", v_hd as u32);
    g.kv_u32("deepseek2.rope.dimension_count", rope_d as u32);
    g.kv_u32("deepseek2.expert_count", n_exp as u32);
    g.kv_u32("deepseek2.expert_used_count", 2);
    g.kv_u32("deepseek2.context_length", 16);

    g.tensor_f32("token_embd.weight", &[dim as u64, vocab as u64], det(vocab * dim, 0.6));
    g.tensor_f32("output_norm.weight", &[dim as u64], vec![1.0; dim]);
    for i in 0..2 {
        let s = (i + 1) as f32 + 5.0;
        g.tensor_f32(&format!("blk.{i}.attn_norm.weight"), &[dim as u64], vec![1.0; dim]);
        g.tensor_f32(&format!("blk.{i}.attn_q_a.weight"), &[dim as u64, q_rank as u64], det(q_rank * dim, s));
        g.tensor_f32(&format!("blk.{i}.attn_q_a_norm.weight"), &[q_rank as u64], vec![1.0; q_rank]);
        g.tensor_f32(&format!("blk.{i}.attn_q_b.weight"), &[q_rank as u64, (heads * qk_hd) as u64], det(heads * qk_hd * q_rank, s + 0.1));
        g.tensor_f32(&format!("blk.{i}.attn_kv_a_mqa.weight"), &[dim as u64, (kv_rank + rope_d) as u64], det((kv_rank + rope_d) * dim, s + 0.2));
        g.tensor_f32(&format!("blk.{i}.attn_kv_a_norm.weight"), &[kv_rank as u64], vec![1.0; kv_rank]);
        g.tensor_f32(&format!("blk.{i}.attn_kv_b.weight"), &[kv_rank as u64, (heads * (nope + v_hd)) as u64], det(heads * (nope + v_hd) * kv_rank, s + 0.3));
        g.tensor_f32(&format!("blk.{i}.attn_output.weight"), &[(heads * v_hd) as u64, dim as u64], det(dim * heads * v_hd, s + 0.4));
        g.tensor_f32(&format!("blk.{i}.ffn_norm.weight"), &[dim as u64], vec![1.0; dim]);
        if i == 0 {
            // Leading dense block
            g.tensor_f32(&format!("blk.{i}.ffn_gate.weight"), &[dim as u64, ffn_dense as u64], det(ffn_dense * dim, s + 0.5));
            g.tensor_f32(&format!("blk.{i}.ffn_up.weight"), &[dim as u64, ffn_dense as u64], det(ffn_dense * dim, s + 0.6));
            g.tensor_f32(&format!("blk.{i}.ffn_down.weight"), &[ffn_dense as u64, dim as u64], det(dim * ffn_dense, s + 0.7));
        } else {
            // MoE block with auxiliary-loss-free routing bias `exp_probs_b.bias`
            g.tensor_f32(&format!("blk.{i}.ffn_gate_inp.weight"), &[dim as u64, n_exp as u64], det(n_exp * dim, s + 0.5));
            g.tensor_f32(&format!("blk.{i}.exp_probs_b.bias"), &[n_exp as u64], vec![0.1, -0.2, 0.3]);
            g.tensor_f32(&format!("blk.{i}.ffn_gate_exps.weight"), &[dim as u64, moe_ffn as u64, n_exp as u64], det(n_exp * moe_ffn * dim, s + 0.6));
            g.tensor_f32(&format!("blk.{i}.ffn_up_exps.weight"), &[dim as u64, moe_ffn as u64, n_exp as u64], det(n_exp * moe_ffn * dim, s + 0.7));
            g.tensor_f32(&format!("blk.{i}.ffn_down_exps.weight"), &[moe_ffn as u64, dim as u64, n_exp as u64], det(n_exp * dim * moe_ffn, s + 0.8));
        }
    }

    let gguf = GgufFile::from_bytes(g.build()).unwrap();
    let report = PreflightReport::analyze(
        &gguf,
        HostInfo {
            logical_threads: 4,
            total_ram_bytes: Some(8 * 1024 * 1024 * 1024),
            avail_ram_bytes: Some(4 * 1024 * 1024 * 1024),
        },
    );
    assert!(report.arch_supported);
    // Compact MLA KV cache: 2 layers * 16 ctx * (4 + 2) * 4 bytes = 768 bytes.
    assert_eq!(report.kv_cache_bytes, 2 * 16 * (kv_rank as u64 + rope_d as u64) * 4);

    let mut model = load_model_auto(&gguf, CpuBackend::single_threaded(), None).unwrap();
    assert_eq!(model.config().architecture, Architecture::DeepSeek2);
    assert_eq!(model.arch_name(), "deepseek2-mla");

    let mut logits = vec![0.0f32; vocab];
    model.forward_token(1, 0, &mut logits).unwrap();
    model.forward_token(4, 1, &mut logits).unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn doctor_recognizes_all_registered_architectures() {
    for &arch in SUPPORTED_ARCHITECTURES {
        assert!(is_supported_architecture(arch), "{arch} should be supported");
        let mut g = GgufBuilder::new();
        g.kv_str("general.architecture", arch);
        g.kv_u32(&format!("{arch}.block_count"), 1);
        g.kv_u32(&format!("{arch}.embedding_length"), 8);
        g.kv_u32(&format!("{arch}.attention.head_count"), 2);
        g.kv_u32(&format!("{arch}.context_length"), 64);
        let gguf = GgufFile::from_bytes(g.build()).unwrap();
        let rep = PreflightReport::analyze(
            &gguf,
            HostInfo {
                logical_threads: 4,
                total_ram_bytes: Some(8 * 1024 * 1024 * 1024),
                avail_ram_bytes: Some(4 * 1024 * 1024 * 1024),
            },
        );
        assert!(rep.arch_supported, "doctor rejected supported arch '{arch}'");
    }
    assert!(!is_supported_architecture("totally_unknown_arch"));
}
