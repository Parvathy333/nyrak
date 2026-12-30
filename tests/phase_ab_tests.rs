use nyrak::backend::simd::{
    dot_2rows_q4_0_q8_0_unsigned, dot_2rows_q4_k_q8_0, dot_2rows_q6_k_q8_0,
    dot_4rows_q4_0_q8_0_unsigned, dot_4rows_q8_0_q8_0, dot_row_q4_0_q8_0_scalar,
    dot_row_q4_0_q8_0_unsigned, dot_row_q4_k_q8_0_scalar, dot_row_q6_k_q8_0_scalar,
    dot_row_q8_0_q8_0_scalar, quantize_q8_0_with_sums_fast,
};
use nyrak::{
    ChatMessage, ChatTemplate, Q4KBlock, Q4_0Block, Q6KBlock, Q8_0Block, Sampler, SamplerConfig,
};

#[test]
fn unsigned_q4_0_and_4row_kernels_match_scalar_exactly() {
    let make_x = |seed: f32| -> Vec<f32> {
        (0..256).map(|i| ((i as f32 + seed) * 0.13).sin() * 2.5).collect()
    };
    let x = make_x(0.3);
    let mut xb = Vec::new();
    let mut xs = Vec::new();
    quantize_q8_0_with_sums_fast(&x, &mut xb, &mut xs);
    assert_eq!(xb.len(), 8);
    assert_eq!(xs.len(), 8);
    for (b, &s) in xb.iter().zip(&xs) {
        let ref_s: i32 = b.q.iter().map(|&v| v as i32).sum();
        assert_eq!(s, ref_s, "AVX2 sum_x mismatch");
    }

    let make_q4 = |seed: f32| -> Vec<Q4_0Block> {
        (0..8)
            .map(|bi| {
                let mut arr = [0.0f32; 32];
                for i in 0..32 {
                    arr[i] = (((bi * 32 + i) as f32 + seed) * 0.21).cos() * 1.8;
                }
                Q4_0Block::from_f32(&arr)
            })
            .collect()
    };
    let r0 = make_q4(1.0);
    let r1 = make_q4(2.0);
    let r2 = make_q4(3.0);
    let r3 = make_q4(4.0);

    let e0 = dot_row_q4_0_q8_0_scalar(&r0, &xb);
    let e1 = dot_row_q4_0_q8_0_scalar(&r1, &xb);
    let e2 = dot_row_q4_0_q8_0_scalar(&r2, &xb);
    let e3 = dot_row_q4_0_q8_0_scalar(&r3, &xb);

    assert!((dot_row_q4_0_q8_0_unsigned(&r0, &xb, &xs) - e0).abs() < 1e-3);
    let (u0, u1) = dot_2rows_q4_0_q8_0_unsigned(&r0, &r1, &xb, &xs);
    assert!((u0 - e0).abs() < 1e-3 && (u1 - e1).abs() < 1e-3);
    let (q0, q1, q2, q3) = dot_4rows_q4_0_q8_0_unsigned(&r0, &r1, &r2, &r3, &xb, &xs);
    assert!(
        (q0 - e0).abs() < 1e-3
            && (q1 - e1).abs() < 1e-3
            && (q2 - e2).abs() < 1e-3
            && (q3 - e3).abs() < 1e-3
    );

    let make_q8 = |seed: f32| -> Vec<Q8_0Block> {
        (0..8)
            .map(|bi| {
                let mut arr = [0.0f32; 32];
                for i in 0..32 {
                    arr[i] = (((bi * 32 + i) as f32 + seed) * 0.17).sin() * 1.4;
                }
                Q8_0Block::from_f32(&arr)
            })
            .collect()
    };
    let w0 = make_q8(0.5);
    let w1 = make_q8(1.5);
    let w2 = make_q8(2.5);
    let w3 = make_q8(3.5);
    let (g0, g1, g2, g3) = dot_4rows_q8_0_q8_0(&w0, &w1, &w2, &w3, &xb);
    assert!((g0 - dot_row_q8_0_q8_0_scalar(&w0, &xb)).abs() < 1e-3);
    assert!((g1 - dot_row_q8_0_q8_0_scalar(&w1, &xb)).abs() < 1e-3);
    assert!((g2 - dot_row_q8_0_q8_0_scalar(&w2, &xb)).abs() < 1e-3);
    assert!((g3 - dot_row_q8_0_q8_0_scalar(&w3, &xb)).abs() < 1e-3);
}

#[test]
fn tiled_k_quant_2row_kernels_match_scalar() {
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.11).sin() * 2.0).collect();
    let mut xb = Vec::new();
    let mut xs = Vec::new();
    quantize_q8_0_with_sums_fast(&x, &mut xb, &mut xs);

    let k4_0 = vec![Q4KBlock {
        d: 0.12,
        dmin: 0.05,
        scales: [10, 12, 8, 15, 3, 5, 2, 4, 0x21, 0x34, 0x15, 0x42],
        qs: core::array::from_fn(|i| ((i * 37) & 0xFF) as u8),
    }];
    let k4_1 = vec![Q4KBlock {
        d: 0.09,
        dmin: 0.03,
        scales: [7, 9, 11, 13, 2, 3, 4, 1, 0x12, 0x43, 0x51, 0x24],
        qs: core::array::from_fn(|i| ((i * 53 + 17) & 0xFF) as u8),
    }];
    let (v0, v1) = dot_2rows_q4_k_q8_0(&k4_0, &k4_1, &xb, &xs);
    assert!((v0 - dot_row_q4_k_q8_0_scalar(&k4_0, &xb)).abs() < 1e-2);
    assert!((v1 - dot_row_q4_k_q8_0_scalar(&k4_1, &xb)).abs() < 1e-2);

    let k6_0 = vec![Q6KBlock {
        ql: core::array::from_fn(|i| ((i * 29 + 5) & 0xFF) as u8),
        qh: core::array::from_fn(|i| ((i * 19 + 3) & 0xFF) as u8),
        scales: core::array::from_fn(|i| (i as i8) - 8),
        d: 0.08,
    }];
    let k6_1 = vec![Q6KBlock {
        ql: core::array::from_fn(|i| ((i * 41 + 11) & 0xFF) as u8),
        qh: core::array::from_fn(|i| ((i * 23 + 7) & 0xFF) as u8),
        scales: core::array::from_fn(|i| 7 - (i as i8)),
        d: 0.06,
    }];
    let (q0, q1) = dot_2rows_q6_k_q8_0(&k6_0, &k6_1, &xb);
    assert!((q0 - dot_row_q6_k_q8_0_scalar(&k6_0, &xb)).abs() < 1e-2);
    assert!((q1 - dot_row_q6_k_q8_0_scalar(&k6_1, &xb)).abs() < 1e-2);
}

#[test]
fn sampler_repeat_penalty_min_p_and_top_k_select() {
    let logits = [1.0f32, 5.0, 4.5, 0.2, -2.0];
    let mut s = Sampler::new(SamplerConfig {
        temperature: 0.0,
        repeat_penalty: 2.0,
        repeat_last_n: 4,
        ..SamplerConfig::default()
    });
    // Without history, token 1 (5.0) wins. With token 1 penalized (/2 -> 2.5), token 2 (4.5) wins!
    assert_eq!(s.sample_with_history(&logits, &[]).unwrap(), 1);
    assert_eq!(s.sample_with_history(&logits, &[1]).unwrap(), 2);

    // Min-P filters low-probability tail tokens cleanly.
    let mut s_mp = Sampler::new(SamplerConfig {
        temperature: 1.0,
        top_k: 4,
        top_p: 1.0,
        min_p: 0.5,
        seed: 7,
        ..SamplerConfig::default()
    });
    for _ in 0..20 {
        let tok = s_mp.sample(&[10.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(tok, 0);
    }
}

#[test]
fn chat_templates_detect_and_format() {
    assert_eq!(ChatTemplate::detect(Some("<|im_start|>user"), "llama"), ChatTemplate::ChatMl);
    assert_eq!(ChatTemplate::detect(Some("<|start_header_id|>"), "llama"), ChatTemplate::Llama3);
    assert_eq!(ChatTemplate::detect(None, "tinyllama"), ChatTemplate::Zephyr);
    assert_eq!(ChatTemplate::detect(None, "gemma2"), ChatTemplate::Gemma);
    assert_eq!(ChatTemplate::detect(None, "phi3"), ChatTemplate::Phi3);

    let msgs = vec![ChatMessage::user("Hi!")];
    assert!(ChatTemplate::ChatMl.format_messages(&msgs).ends_with("<|im_start|>assistant\n"));
    assert!(ChatTemplate::Zephyr.format_messages(&msgs).ends_with("<|assistant|>\n"));
    assert!(ChatTemplate::Gemma.format_messages(&msgs).ends_with("<start_of_turn>model\n"));
}
