use nyrak::backend::pool::ThreadPool;
use nyrak::doctor::{classify_fit, escape_json, FitVerdict, HostInfo, PreflightReport};
use nyrak::GgufFile;
use std::sync::{Arc, Mutex};

#[test]
fn persistent_thread_pool_executes_all_tasks() {
    let pool = ThreadPool::new(4);
    assert_eq!(pool.num_threads(), 4);

    let results = Arc::new(Mutex::new(Vec::new()));
    let tasks = (0..16usize).map(|i| {
        let out = Arc::clone(&results);
        Box::new(move || {
            out.lock().unwrap().push(i * 2);
        }) as Box<dyn FnOnce() + Send + 'static>
    });

    pool.execute_batch(tasks).unwrap();
    let mut got = results.lock().unwrap().clone();
    got.sort_unstable();
    let expected: Vec<usize> = (0..16).map(|i| i * 2).collect();
    assert_eq!(got, expected);

    // Verify panic safety: a panicking task must return Err instead of deadlocking.
    let panic_res = pool.execute_batch(vec![Box::new(|| {
        if true {
            panic!("intentional worker test panic");
        }
    }) as Box<dyn FnOnce() + Send + 'static>]);
    assert!(panic_res.is_err());

    // Pool must remain usable after a task panic.
    let ok_flag = Arc::new(Mutex::new(false));
    let flag_clone = Arc::clone(&ok_flag);
    pool.execute_batch(vec![Box::new(move || {
        *flag_clone.lock().unwrap() = true;
    }) as Box<dyn FnOnce() + Send + 'static>])
    .unwrap();
    assert!(*ok_flag.lock().unwrap());
}

#[test]
fn preflight_fit_classification_works() {
    let gib = 1024u64 * 1024 * 1024;
    assert_eq!(
        classify_fit(2 * gib, Some(6 * gib), Some(8 * gib)),
        FitVerdict::FitsComfortably
    );
    assert_eq!(
        classify_fit(5 * gib, Some(6 * gib), Some(8 * gib)),
        FitVerdict::TightFit
    );
    assert_eq!(
        classify_fit(9 * gib, Some(6 * gib), Some(8 * gib)),
        FitVerdict::TooLargeForRam
    );
}

#[test]
fn preflight_report_emits_valid_json() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 KV
    let key = b"general.architecture";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    let val = b"llama";
    buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
    buf.extend_from_slice(val);
    while buf.len() % 32 != 0 {
        buf.push(0);
    }

    let gguf = GgufFile::from_bytes(buf).unwrap();
    let host = HostInfo {
        logical_threads: 8,
        total_ram_bytes: Some(8 * 1024 * 1024 * 1024),
        avail_ram_bytes: Some(4 * 1024 * 1024 * 1024),
    };
    let report = PreflightReport::analyze(&gguf, host);
    assert!(report.arch_supported);
    assert_eq!(report.verdict, FitVerdict::FitsComfortably);

    let json = report.to_json();
    assert!(json.starts_with('{') && json.ends_with('}'));
    assert!(json.contains("\"verdict\":\"FITS_COMFORTABLY\""));
    assert_eq!(escape_json("a\"b\\c"), "a\\\"b\\\\c");
}
