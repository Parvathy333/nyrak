use nyrak::backend::pool::SpinPool;
use nyrak::backend::simd::{
    dot_row_q4_0_q8_0, dot_row_q4_0_q8_0_scalar, dot_row_q4_k_q8_0, dot_row_q4_k_q8_0_scalar,
    dot_row_q6_k_q8_0, dot_row_q6_k_q8_0_scalar, dot_row_q8_0_q8_0, dot_row_q8_0_q8_0_scalar,
};
use nyrak::quant::{quantize_f32_to_q8_0, Q4KBlock, Q4_0Block, Q6KBlock, Q8_0Block};
use nyrak::{
    Backend, CpuBackend, FitVerdict, GgufFile, HostInfo, PreflightReport, Q4_0Matrix, Q8_0Matrix,
};
use std::sync::atomic::{AtomicUsize, Ordering};

fn approx_eq(a: f32, b: f32, tol: f32) {
    assert!(
        (a - b).abs() <= tol,
        "expected {a} ≈ {b} (diff {}, tol {tol})",
        (a - b).abs()
    );
}

#[test]
fn integer_avx2_q8_and_q4_match_scalar() {
    let mut x_vals = vec![0.0f32; 256];
    for (i, v) in x_vals.iter_mut().enumerate() {
        *v = (i as f32 * 0.17).sin() * 2.0;
    }
    let mut x_q8 = Vec::new();
    quantize_f32_to_q8_0(&x_vals, &mut x_q8).unwrap();

    let w_q8: Vec<Q8_0Block> = (0..8)
        .map(|b| {
            let mut arr = [0.0f32; 32];
            for i in 0..32 {
                arr[i] = ((b * 32 + i) as f32 * 0.13).cos();
            }
            Q8_0Block::from_f32(&arr)
        })
        .collect();
    let w_q4: Vec<Q4_0Block> = (0..8)
        .map(|b| {
            let mut arr = [0.0f32; 32];
            for i in 0..32 {
                arr[i] = ((b * 32 + i) as f32 * 0.19).sin();
            }
            Q4_0Block::from_f32(&arr)
        })
        .collect();

    approx_eq(
        dot_row_q8_0_q8_0(&w_q8, &x_q8),
        dot_row_q8_0_q8_0_scalar(&w_q8, &x_q8),
        1e-3,
    );
    approx_eq(
        dot_row_q4_0_q8_0(&w_q4, &x_q8),
        dot_row_q4_0_q8_0_scalar(&w_q4, &x_q8),
        1e-3,
    );
}

#[test]
fn q4_k_and_q6_k_avx2_match_scalar() {
    let mut x_vals = vec![0.0f32; 512];
    for (i, v) in x_vals.iter_mut().enumerate() {
        *v = (i as f32 * 0.11).sin();
    }
    let mut x_q8 = Vec::new();
    quantize_f32_to_q8_0(&x_vals, &mut x_q8).unwrap();

    let q4k: Vec<Q4KBlock> = (0..2)
        .map(|s| Q4KBlock {
            d: 0.05 + s as f32 * 0.01,
            dmin: 0.02,
            scales: [3, 5, 7, 9, 1, 2, 4, 6, 11, 13, 2, 8],
            qs: core::array::from_fn(|i| ((i * 37 + s * 13) & 0xFF) as u8),
        })
        .collect();
    approx_eq(
        dot_row_q4_k_q8_0(&q4k, &x_q8),
        dot_row_q4_k_q8_0_scalar(&q4k, &x_q8),
        1e-3,
    );

    let q6k: Vec<Q6KBlock> = (0..2)
        .map(|s| Q6KBlock {
            ql: core::array::from_fn(|i| ((i * 29 + s * 7) & 0xFF) as u8),
            qh: core::array::from_fn(|i| ((i * 53 + s * 17) & 0xFF) as u8),
            scales: core::array::from_fn(|i| (i as i8 * 3) - 20),
            d: 0.03 + s as f32 * 0.01,
        })
        .collect();
    approx_eq(
        dot_row_q6_k_q8_0(&q6k, &x_q8),
        dot_row_q6_k_q8_0_scalar(&q6k, &x_q8),
        1e-3,
    );
}

#[test]
fn spin_pool_and_parallel_quant_matvec_match_single_thread() {
    let pool = SpinPool::new(4);
    let sum = AtomicUsize::new(0);
    pool.parallel_for(32, |i| {
        sum.fetch_add(i + 1, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 32 * 33 / 2);

    let (rows, cols) = (512usize, 512usize);
    let w: Vec<f32> = (0..rows * cols).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.05).cos()).collect();
    let w_q8 = Q8_0Matrix::from_f32(&w, rows, cols).unwrap();
    let w_q4 = Q4_0Matrix::from_f32(&w, rows, cols).unwrap();

    let cpu_1t = CpuBackend::single_threaded();
    let cpu_4t = CpuBackend::new(4);
    let mut y1 = vec![0.0; rows];
    let mut y4 = vec![0.0; rows];

    cpu_1t.matvec_q8_0(&w_q8, &x, &mut y1).unwrap();
    cpu_4t.matvec_q8_0(&w_q8, &x, &mut y4).unwrap();
    for (a, b) in y1.iter().zip(y4.iter()) {
        approx_eq(*a, *b, 1e-4);
    }

    cpu_1t.matvec_q4_0(&w_q4, &x, &mut y1).unwrap();
    cpu_4t.matvec_q4_0(&w_q4, &x, &mut y4).unwrap();
    for (a, b) in y1.iter().zip(y4.iter()) {
        approx_eq(*a, *b, 1e-4);
    }
}

#[test]
fn doctor_reports_unsupported_arch_and_reads_own_context() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());

    let push_s = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    push_s(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_s(&mut buf, "lfm3");

    push_s(&mut buf, "lfm3.context_length");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&262_144u32.to_le_bytes());

    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    let gguf = GgufFile::from_bytes(buf).unwrap();
    let host = HostInfo {
        logical_threads: 4,
        total_ram_bytes: Some(16 * 1024 * 1024 * 1024),
        avail_ram_bytes: Some(12 * 1024 * 1024 * 1024),
    };
    let report = PreflightReport::analyze(&gguf, host);
    assert!(!report.arch_supported);
    assert_eq!(report.verdict, FitVerdict::UnsupportedArch);
    assert_eq!(report.trained_ctx, 262_144);
    assert_eq!(report.eval_ctx, 4096);
    assert_eq!(report.context_len, 4096);
    assert!(report.to_json().contains("\"verdict\":\"UNSUPPORTED_ARCH\""));
}

#[test]
fn deep_scan_regression_guards() {
    // 1. Sampler must reject NaN logits instead of returning arbitrary token.
    let mut sampler = nyrak::Sampler::new(nyrak::SamplerConfig::default());
    assert!(sampler.sample(&[0.1, f32::NAN, 0.5]).is_err());

    // 2. Tiny positive temperature must safely fall back to greedy instead of inf-inf=NaN.
    let mut tiny_t = nyrak::Sampler::new(nyrak::SamplerConfig {
        temperature: 1e-12,
        ..Default::default()
    });
    assert_eq!(tiny_t.sample(&[0.1, 3.0, 1.2]).unwrap(), 1);

    // 3. load_header must not panic if tensor_bytes() is called on a header-only GgufFile.
    let header = GgufFile::load_header("models/stories15M-q8_0.gguf");
    if let Ok(h) = header {
        assert!(h.tensor_bytes("token_embd.weight").is_err());
    }

    // 4. SpinPool survives worker panic without deadlocking and stays usable afterward.
    let pool = SpinPool::new(2);
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.parallel_for(4, |i| {
            if i == 1 {
                panic!("worker test panic");
            }
        });
    }));
    assert!(panic_res.is_err());

    let ok = AtomicUsize::new(0);
    pool.parallel_for(4, |_| {
        ok.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(ok.load(Ordering::Relaxed), 4);
}

#[test]
fn dot_f32_fast_rejects_mismatched_lengths() {
    let res = std::panic::catch_unwind(|| {
        let _ = nyrak::backend::simd::dot_f32_fast(&[1.0, 2.0], &[1.0]);
    });
    assert!(res.is_err());
}
