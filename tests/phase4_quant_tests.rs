use nyrak::quants_ext::{
    dequant_block_iq4_xs, dequant_block_q2_k, dequant_block_q3_k, dequant_block_q4_1,
    dequant_block_q5_k, KVALUES_IQ4NL,
};
use nyrak::{
    f32_to_f16, generate_tokens, load_model_auto_with_ctx, quantize_gguf, CpuBackend,
    ExtQuantMatrix, GgmlType, GgufFile, Model, QuantTarget, Sampler, SamplerConfig, Tokenizer,
};

#[test]
fn q4_1_decoder_and_direct_matrix_match_exact_formula() {
    let mut block = [0u8; 20];
    block[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes()); // d = 0.5
    block[2..4].copy_from_slice(&f32_to_f16(-1.0).to_le_bytes()); // m = -1.0
    for i in 0..16 {
        let lo = (i as u8) & 0x0F;
        let hi = ((i + 3) as u8) & 0x0F;
        block[4 + i] = lo | (hi << 4);
    }
    let mut out = [0.0f32; 32];
    dequant_block_q4_1(&block, &mut out);
    assert!((out[0] - (-1.0)).abs() < 1e-4);
    assert!((out[2] - 0.0).abs() < 1e-4);
    assert!((out[16] - 0.5).abs() < 1e-4);

    let m = ExtQuantMatrix::from_raw_bytes(GgmlType::Q4_1, &block, 1, 32).unwrap();
    assert_eq!(m.byte_size(), 20);
    let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1).collect();
    let expected: f32 = out.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    let tol = 1e-4 * expected.abs().max(1.0);
    let actual = m.dot_row_f32(0, &x);
    assert!(
        (actual - expected).abs() < tol,
        "actual={actual} expected={expected} tol={tol}"
    );
}

#[test]
fn q2_k_q3_k_q5_k_and_iq4_xs_decoders_match_reference_formulas() {
    // Q2_K: 16 scales, 64 qs, f16 d, f16 dmin
    let mut q2 = [0u8; 84];
    q2[0] = 0x23; // sc=3, m=2 for first 16 values
    q2[16] = 0b00_00_00_10; // q=2 for elem 0
    q2[80..82].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    q2[82..84].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    let mut o2 = [0.0f32; 256];
    dequant_block_q2_k(&q2, &mut o2);
    assert!((o2[0] - (1.0 * 3.0 * 2.0 - 0.5 * 2.0)).abs() < 1e-4);

    // Q3_K: 32 hmask, 64 qs, 12 scales, f16 d
    let mut q3 = [0u8; 110];
    q3[0] = 0x01; // hmask bit 0 set -> no -4 subtraction on elem 0
    q3[32] = 0x03; // low 2 bits = 3 on elem 0
    q3[96] = 0x22; // scale byte 0 = 34 -> 34 - 32 = +2 (tmp=0 keeps low 4 bits=2, wait 0x22 -> 0x02)
    q3[104] = 0x02; // high 2 bits of scale 0 = 2 -> scale 0 = 2 | (2<<4) = 34 -> +2!
    q3[108..110].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    let mut o3 = [0.0f32; 256];
    dequant_block_q3_k(&q3, &mut o3);
    assert!((o3[0] - (0.5 * 2.0 * 3.0)).abs() < 1e-4, "o3[0]={}", o3[0]);
    assert!((o3[1] - (0.5 * 2.0 * (-4.0))).abs() < 1e-4, "o3[1]={}", o3[1]);

    // Q5_K: f16 d, f16 dmin, 12 scales, 32 qh, 128 qs
    let mut q5 = [0u8; 176];
    q5[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes()); // d
    q5[2..4].copy_from_slice(&f32_to_f16(0.5).to_le_bytes()); // dmin
    q5[4] = 4; // sc1 = 4
    q5[8] = 1; // m1 = 1
    q5[16] = 0x01; // qh[0] bit 0 set -> +16 on elem 0
    q5[48] = 0x05; // low nibble = 5 on elem 0 -> 5 + 16 = 21
    let mut o5 = [0.0f32; 256];
    dequant_block_q5_k(&q5, &mut o5);
    assert!((o5[0] - (0.25 * 4.0 * 21.0 - 0.5 * 1.0)).abs() < 1e-4, "o5[0]={}", o5[0]);

    // IQ4_XS: f16 d, u16 scales_h, 4 scales_l, 128 qs
    let mut iq = [0u8; 136];
    iq[0..2].copy_from_slice(&f32_to_f16(0.125).to_le_bytes()); // d = 0.125
    iq[2..4].copy_from_slice(&0x0002u16.to_le_bytes()); // top 2 bits of ib=0 scale = 2 (32)
    iq[4] = 0x01; // low 4 bits of ib=0 scale = 1 -> ls=33 -> (33-32)=+1
    iq[8] = 0xF0; // elem 0 idx=0 (-127), elem 16 idx=15 (113)
    let mut oq = [0.0f32; 256];
    dequant_block_iq4_xs(&iq, &mut oq);
    assert!((oq[0] - 0.125 * KVALUES_IQ4NL[0] as f32).abs() < 1e-4);
    assert!((oq[16] - 0.125 * KVALUES_IQ4NL[15] as f32).abs() < 1e-4);

    // Verify ExtQuantMatrix direct dot matches decoded row for IQ4_XS.
    let m = ExtQuantMatrix::from_raw_bytes(GgmlType::Iq4Xs, &iq, 1, 256).unwrap();
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.05).sin()).collect();
    let expected: f32 = oq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    let tol = 1e-4 * expected.abs().max(1.0);
    let actual = m.dot_row_f32(0, &x);
    assert!(
        (actual - expected).abs() < tol,
        "actual={actual} expected={expected} tol={tol}"
    );
}

#[test]
fn quantize_gguf_roundtrip_on_real_stories15m() {
    let src = "models/stories15M-q8_0.gguf";
    if !std::path::Path::new(src).exists() {
        return;
    }
    let out = std::env::temp_dir().join(format!("nyrak-quant-test-{}.gguf", std::process::id()));
    let _ = std::fs::remove_file(&out);

    let rep = quantize_gguf(src, &out, QuantTarget::Q4_0).unwrap();
    assert!(rep.quantized_tensors > 0);
    assert!(rep.kept_f32_tensors > 0);
    assert!(
        rep.output_bytes < rep.input_bytes,
        "Q4_0 ({}) should be smaller than Q8_0 ({})",
        rep.output_bytes,
        rep.input_bytes
    );

    let gguf = GgufFile::load(&out).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    let mut model = load_model_auto_with_ctx(&gguf, CpuBackend::new(2), None, Some(128)).unwrap();
    assert_eq!(model.config().vocab_size, tok.vocab_size());

    let prompt_ids = tok.encode("Once upon a time", tok.bos_id.is_some());
    let mut sampler = Sampler::new(SamplerConfig::default());
    let (gen, _) = generate_tokens(&mut model, &mut sampler, &prompt_ids, 16, tok.eos_id, |_| {})
        .unwrap();
    assert_eq!(gen.len(), 16);
    let text = tok.decode(&gen);
    assert!(!text.trim().is_empty(), "quantized model emitted blank text");

    drop(model);
    drop(gguf);
    let _ = std::fs::remove_file(&out);
}

#[test]
fn quantize_refuses_in_place_overwrite_and_ext_rejects_overflow() {
    let src = "models/stories15M-q8_0.gguf";
    if std::path::Path::new(src).exists() {
        assert!(
            quantize_gguf(src, src, QuantTarget::Q4_0).is_err(),
            "quantize_gguf must refuse overwriting input file in place"
        );
    }
    assert!(
        ExtQuantMatrix::from_raw_bytes(GgmlType::Q4_1, &[], usize::MAX, 32).is_err(),
        "ExtQuantMatrix must reject overflowing dimensions"
    );
}
