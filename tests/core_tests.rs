use nyrak::backend::cpu::erf_f32;
use nyrak::{Backend, CpuBackend, Q8_0Block, Q8_0Matrix, Tensor, Q8_0_BLOCK_SIZE};

fn approx_eq(a: f32, b: f32, tol: f32) {
    assert!(
        (a - b).abs() <= tol,
        "expected {a} ≈ {b} (diff {}, tol {tol})",
        (a - b).abs()
    );
}

#[test]
fn tensor_shape_validation() {
    let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    assert_eq!(t.shape(), &[2, 2]);
    assert_eq!(t.view().row(1).unwrap(), &[3.0, 4.0]);
    assert!(t.view().row(2).is_err());
    assert!(Tensor::from_vec(vec![1.0, 2.0], vec![2, 2]).is_err());
}

#[test]
fn erf_and_gelu_exact_accuracy() {
    approx_eq(erf_f32(0.0), 0.0, 1e-6);
    approx_eq(erf_f32(1.0), 0.8427008, 1e-6);
    approx_eq(erf_f32(-1.0), -0.8427008, 1e-6);

    let cpu = CpuBackend::single_threaded();
    let mut vals = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
    cpu.gelu_exact(&mut vals);
    let expected = [-0.04550026, -0.15865525, 0.0, 0.8413447, 1.9544997];
    for (got, exp) in vals.iter().zip(expected.iter()) {
        approx_eq(*got, *exp, 1e-5);
    }
}

#[test]
fn silu_values() {
    let cpu = CpuBackend::single_threaded();
    let mut vals = vec![-1.0, 0.0, 1.0];
    cpu.silu(&mut vals);
    approx_eq(vals[0], -0.26894143, 1e-5);
    approx_eq(vals[1], 0.0, 1e-6);
    approx_eq(vals[2], 0.7310586, 1e-5);
}

#[test]
fn rmsnorm_and_layernorm() {
    let cpu = CpuBackend::single_threaded();
    let x = [1.0, 2.0, 3.0, 4.0];
    let w = [1.0, 1.0, 1.0, 1.0];
    let b = [0.5, -0.5, 0.5, -0.5];

    let mut rms_out = [0.0; 4];
    cpu.rmsnorm(&x, &w, 1e-5, &mut rms_out).unwrap();
    let rms = ((1.0 + 4.0 + 9.0 + 16.0) / 4.0f32 + 1e-5).sqrt();
    for i in 0..4 {
        approx_eq(rms_out[i], x[i] / rms, 1e-5);
    }

    let mut ln_out = [0.0; 4];
    cpu.layernorm(&x, &w, Some(&b), 1e-5, &mut ln_out).unwrap();
    let mean = 2.5f32;
    let var = 1.25f32;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    for i in 0..4 {
        approx_eq(ln_out[i], (x[i] - mean) * inv_std + b[i], 1e-5);
    }
}

#[test]
fn softmax_shift_invariance() {
    let cpu = CpuBackend::single_threaded();
    let mut a = vec![1.0, 2.0, 3.0, 4.0];
    let mut b = vec![1001.0, 1002.0, 1003.0, 1004.0];
    cpu.softmax(&mut a).unwrap();
    cpu.softmax(&mut b).unwrap();

    let sum: f32 = a.iter().sum();
    approx_eq(sum, 1.0, 1e-6);
    for (va, vb) in a.iter().zip(b.iter()) {
        approx_eq(*va, *vb, 1e-6);
    }
}

#[test]
fn rope_preserves_vector_norm() {
    let cpu = CpuBackend::single_threaded();
    let orig = vec![0.3, -1.2, 0.7, 2.1, -0.5, 0.9, 1.4, -0.8];
    let mut rotated = orig.clone();
    cpu.rope(&mut rotated, 17, 4, 10_000.0).unwrap();

    let norm_before: f32 = orig.iter().map(|v| v * v).sum::<f32>().sqrt();
    let norm_after: f32 = rotated.iter().map(|v| v * v).sum::<f32>().sqrt();
    approx_eq(norm_before, norm_after, 1e-5);
}

#[test]
fn matmul_and_matvec_match() {
    let cpu_1t = CpuBackend::single_threaded();
    let cpu_mt = CpuBackend::new(4);

    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2, 3]
    let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]; // [3, 2]
    let mut c = [0.0; 4];
    cpu_1t.matmul(&a, &b, &mut c, 2, 3, 2).unwrap();
    assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);

    // Large matrix verifies single-thread vs multi-thread equivalence.
    let (rows, cols) = (256usize, 320usize);
    let w: Vec<f32> = (0..rows * cols).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.05).cos()).collect();
    let mut y1 = vec![0.0; rows];
    let mut y2 = vec![0.0; rows];
    cpu_1t.matvec(&w, rows, cols, &x, &mut y1).unwrap();
    cpu_mt.matvec(&w, rows, cols, &x, &mut y2).unwrap();
    for (a, b) in y1.iter().zip(y2.iter()) {
        approx_eq(*a, *b, 1e-4);
    }
}

#[test]
fn q8_0_roundtrip_and_matvec() {
    let mut src = [0.0f32; Q8_0_BLOCK_SIZE];
    for (i, slot) in src.iter_mut().enumerate() {
        *slot = (i as f32 - 16.0) * 0.125;
    }
    let block = Q8_0Block::from_f32(&src);
    let mut dst = [0.0f32; Q8_0_BLOCK_SIZE];
    block.to_f32(&mut dst);
    for (a, b) in src.iter().zip(dst.iter()) {
        approx_eq(*a, *b, 0.02);
    }

    let (rows, cols) = (8usize, 64usize);
    let w: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.11).sin()).collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).cos()).collect();

    let cpu = CpuBackend::single_threaded();
    let mut y_fp32 = vec![0.0; rows];
    let mut y_q8 = vec![0.0; rows];
    let w_q8 = Q8_0Matrix::from_f32(&w, rows, cols).unwrap();

    cpu.matvec(&w, rows, cols, &x, &mut y_fp32).unwrap();
    cpu.matvec_q8_0(&w_q8, &x, &mut y_q8).unwrap();

    for (a, b) in y_fp32.iter().zip(y_q8.iter()) {
        approx_eq(*a, *b, 0.15);
    }
}

#[test]
fn embedding_lookup_and_bounds() {
    let cpu = CpuBackend::single_threaded();
    let table = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]; // vocab=3, dim=2
    let mut out = [0.0; 2];
    cpu.embedding_lookup(&table, 3, 2, 2, &mut out).unwrap();
    assert_eq!(out, [0.5, 0.6]);
    assert!(cpu.embedding_lookup(&table, 3, 2, 3, &mut out).is_err());
}

#[test]
fn causal_attention_gqa_step() {
    let cpu = CpuBackend::single_threaded();
    // seq_len=2, num_heads=2, num_kv_heads=1 (GQA 2:1), head_dim=2
    let q = [1.0, 0.0, 0.0, 1.0];
    let k_cache = [1.0, 0.0, 0.0, 1.0];
    let v_cache = [10.0, 20.0, 30.0, 40.0];
    let mut scratch = [0.0; 4];
    let mut out = [0.0; 4];

    cpu.causal_attention_step(&q, &k_cache, &v_cache, 2, 2, 1, 2, &mut scratch, &mut out)
        .unwrap();

    // Head 0 prefers token 0 ([1, 0] matches [1, 0]).
    assert!(out[0] < 20.0);
    // Head 1 prefers token 1 ([0, 1] matches [0, 1]).
    assert!(out[2] > 20.0);
}
