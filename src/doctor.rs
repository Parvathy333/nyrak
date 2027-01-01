use crate::gguf::{GgmlType, GgufFile};

/// Host hardware snapshot used for preflight checks and auto-tuning.
#[derive(Debug, Clone, Copy)]
pub struct HostInfo {
    pub logical_threads: usize,
    pub total_ram_bytes: Option<u64>,
    pub avail_ram_bytes: Option<u64>,
}

impl HostInfo {
    pub fn detect() -> Self {
        let logical_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let (total_ram_bytes, avail_ram_bytes) = detect_os_memory();
        Self {
            logical_threads,
            total_ram_bytes,
            avail_ram_bytes,
        }
    }
}

/// Preflight fit classification for running a model on the current machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitVerdict {
    /// Model + KV cache + runtime overhead fit comfortably in available RAM.
    FitsComfortably,
    /// Fits within available/total RAM, but headroom is tight.
    TightFit,
    /// Estimated memory exceeds available RAM on this machine.
    TooLargeForRam,
    /// Model architecture is not yet supported by Nyrak's runtime registry.
    UnsupportedArch,
}

impl FitVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FitsComfortably => "FITS_COMFORTABLY",
            Self::TightFit => "TIGHT_FIT",
            Self::TooLargeForRam => "TOO_LARGE_FOR_RAM",
            Self::UnsupportedArch => "UNSUPPORTED_ARCH",
        }
    }
}

/// Default runtime context cap used by `nyrak doctor` when a model's trained context exceeds 4096.
pub const DEFAULT_EVAL_CTX: usize = 4096;

/// Complete compatibility and memory-budget report for a GGUF model on the current host.
#[derive(Debug, Clone)]
pub struct PreflightReport {
    pub architecture: String,
    pub arch_supported: bool,
    pub tensor_count: usize,
    pub file_weight_bytes: u64,
    pub weight_bytes: u64,
    pub kv_cache_bytes: u64,
    pub overhead_bytes: u64,
    pub total_estimated_bytes: u64,
    /// Active evaluation context used for KV-cache sizing (matches `eval_ctx`).
    pub context_len: usize,
    /// Full trained context length reported in GGUF metadata (e.g. 262144 for LFM3/Dory2).
    pub trained_ctx: usize,
    /// Effective runtime evaluation context used for KV-cache estimation.
    pub eval_ctx: usize,
    pub host: HostInfo,
    pub verdict: FitVerdict,
    pub recommendations: Vec<String>,
}

impl PreflightReport {
    /// Analyzes a parsed GGUF header against host hardware using the default 4096 eval ctx cap.
    pub fn analyze(gguf: &GgufFile, host: HostInfo) -> Self {
        Self::analyze_with_ctx(gguf, host, None)
    }

    /// Analyzes a parsed GGUF header with an optional explicit runtime `--ctx` cap.
    pub fn analyze_with_ctx(gguf: &GgufFile, host: HostInfo, ctx_cap: Option<usize>) -> Self {
        let architecture = gguf
            .architecture()
            .unwrap_or("unknown")
            .to_ascii_lowercase();
        let arch_supported = crate::registry::is_supported_architecture(&architecture);

        // Build offset-based fallback sizes so even unknown future quants never under-report disk size.
        let mut sorted_offsets: Vec<(u64, usize)> = gguf
            .tensors
            .iter()
            .enumerate()
            .map(|(idx, t)| (t.offset, idx))
            .collect();
        sorted_offsets.sort_unstable_by_key(|&(off, _)| off);
        let payload_len = gguf
            .file_size
            .map(|fs| fs.saturating_sub(gguf.data_offset as u64));
        let mut fallback_sizes = vec![0u64; gguf.tensors.len()];
        for pos in 0..sorted_offsets.len() {
            let (off, idx) = sorted_offsets[pos];
            let span = if pos + 1 < sorted_offsets.len() {
                sorted_offsets[pos + 1].0.saturating_sub(off)
            } else {
                payload_len.map(|p| p.saturating_sub(off)).unwrap_or(0)
            };
            fallback_sizes[idx] = span;
        }

        // Track both on-disk tensor bytes and estimated in-RAM loaded bytes.
        let mut file_weight_bytes = 0u64;
        let mut weight_bytes = 0u64;
        let mut unsupported_tensors = 0usize;
        let mut expanded_tensors = 0usize;

        for (idx, t) in gguf.tensors.iter().enumerate() {
            let disk_sz = match t.byte_size() {
                Ok(Some(sz)) => sz as u64,
                _ => fallback_sizes[idx],
            };
            file_weight_bytes = file_weight_bytes.saturating_add(disk_sz);
            let numel = t.numel().unwrap_or(0) as u64;
            match t.dtype {
                GgmlType::F32 => weight_bytes = weight_bytes.saturating_add(numel.saturating_mul(4)),
                // Kept directly quantized in RAM (scale stored as f32).
                GgmlType::Q8_0 => {
                    let blocks = numel / 32;
                    weight_bytes = weight_bytes.saturating_add(blocks.saturating_mul(36));
                }
                GgmlType::Q4_0 => {
                    let blocks = numel / 32;
                    weight_bytes = weight_bytes.saturating_add(blocks.saturating_mul(20));
                }
                GgmlType::Q4K => {
                    let blocks = numel / 256;
                    weight_bytes = weight_bytes
                        .saturating_add(blocks.saturating_mul(std::mem::size_of::<crate::quant::Q4KBlock>() as u64));
                }
                GgmlType::Q6K => {
                    let blocks = numel / 256;
                    weight_bytes = weight_bytes
                        .saturating_add(blocks.saturating_mul(std::mem::size_of::<crate::quant::Q6KBlock>() as u64));
                }
                // Currently expanded to FP32 on load.
                GgmlType::F16 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
                    expanded_tensors += 1;
                    weight_bytes = weight_bytes.saturating_add(numel.saturating_mul(4));
                }
                _ => {
                    unsupported_tensors += 1;
                    weight_bytes = weight_bytes.saturating_add(disk_sz);
                }
            }
        }

        // Always read metadata from the model's OWN architecture prefix first — never lie with "llama" fallback on unsupported archs.
        let get_u = |suffix: &str| -> Option<usize> {
            gguf.metadata
                .get(&format!("{architecture}.{suffix}"))
                .or_else(|| {
                    if arch_supported {
                        gguf.metadata.get(&format!("llama.{suffix}"))
                    } else {
                        None
                    }
                })
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        };

        let layers = get_u("block_count").unwrap_or(0);
        let hidden = get_u("embedding_length").unwrap_or(0);
        let heads = get_u("attention.head_count").unwrap_or(1).max(1);
        let trained_ctx = get_u("context_length").unwrap_or(0);
        let eval_ctx = match ctx_cap {
            Some(cap) if cap > 0 => {
                if trained_ctx > 0 { cap.min(trained_ctx) } else { cap }
            }
            _ => trained_ctx.min(DEFAULT_EVAL_CTX),
        };
        let context_len = eval_ctx;
        let head_dim = get_u("attention.key_length").unwrap_or(hidden / heads);
        let v_head_dim = get_u("attention.value_length").unwrap_or(head_dim);

        // Support per-layer `attention.head_count_kv` arrays (e.g. LFM2 / LFM2.5 where 0 = shortconv).
        let kv_heads_per_layer: Option<Vec<usize>> = gguf
            .metadata
            .get(&format!("{architecture}.attention.head_count_kv"))
            .and_then(|v| match v {
                crate::gguf::GgufValue::Array(items) => Some(
                    items
                        .iter()
                        .map(|x| x.as_u64().unwrap_or(0) as usize)
                        .collect(),
                ),
                _ => None,
            });
        let kv_heads = get_u("attention.head_count_kv").unwrap_or(heads);
        let l_cache = get_u("shortconv.l_cache").unwrap_or(3);

        // Accurate KV cache estimate: compact latent cache for DeepSeek2 MLA, per-layer attention
        // only + tiny shortconv rolling buffer for hybrid models (LFM2/LFM2.5), else K+V FP32.
        let kv_cache_bytes = if architecture == "deepseek2" {
            let kv_rank = get_u("attention.kv_lora_rank").unwrap_or(0);
            let rope_dim = get_u("rope.dimension_count").unwrap_or(0);
            (layers as u64)
                .saturating_mul(eval_ctx as u64)
                .saturating_mul((kv_rank + rope_dim) as u64)
                .saturating_mul(4)
        } else if let Some(per_layer) = &kv_heads_per_layer {
            let mut total = 0u64;
            for &kh in per_layer.iter().take(layers.max(per_layer.len())) {
                if kh == 0 {
                    // Shortconv ring buffer: [l_cache - 1, hidden_dim] FP32.
                    let conv_state = (l_cache.saturating_sub(1) as u64)
                        .saturating_mul(hidden as u64)
                        .saturating_mul(4);
                    total = total.saturating_add(conv_state);
                } else {
                    let k_dim = kh.saturating_mul(head_dim);
                    let v_dim = kh.saturating_mul(v_head_dim);
                    total = total.saturating_add(
                        (eval_ctx as u64)
                            .saturating_mul(k_dim.saturating_add(v_dim) as u64)
                            .saturating_mul(4),
                    );
                }
            }
            total
        } else {
            let k_dim = kv_heads.saturating_mul(head_dim);
            let v_dim = kv_heads.saturating_mul(v_head_dim);
            (layers as u64)
                .saturating_mul(eval_ctx as u64)
                .saturating_mul(k_dim.saturating_add(v_dim) as u64)
                .saturating_mul(4)
        };

        let overhead_bytes = 64 * 1024 * 1024u64;
        let total_estimated_bytes = weight_bytes
            .saturating_add(kv_cache_bytes)
            .saturating_add(overhead_bytes);

        let mem_verdict =
            classify_fit(total_estimated_bytes, host.avail_ram_bytes, host.total_ram_bytes);
        let verdict = if !arch_supported {
            FitVerdict::UnsupportedArch
        } else {
            mem_verdict
        };

        let mut recommendations = Vec::new();
        if !arch_supported {
            recommendations.push(format!(
                "Architecture '{architecture}' is not yet implemented in load_model_auto."
            ));
            recommendations.push(format!(
                "Memory fit estimate (if supported later): {}.",
                mem_verdict.as_str()
            ));
        }
        if expanded_tensors > 0 {
            recommendations.push(format!(
                "{expanded_tensors} tensor(s) (F16/Q5_0/Q5_1) expand to FP32 on load; estimated RAM reflects decoded size."
            ));
        }
        if unsupported_tensors > 0 {
            recommendations.push(format!(
                "{unsupported_tensors} tensor(s) use a quantization layout not yet decoded natively (currently F32/F16/Q8_0/Q4_0/Q5_0/Q5_1/Q4_K/Q6_K)."
            ));
        }
        if arch_supported {
            match verdict {
                FitVerdict::FitsComfortably => {
                    recommendations.push(
                        "Safe to run on this machine with native quantized storage.".to_string(),
                    );
                }
                FitVerdict::TightFit => {
                    recommendations.push(
                        "Close heavy background apps or prefer a Q4_0 / Q4_K variant for extra RAM headroom."
                            .to_string(),
                    );
                }
                FitVerdict::TooLargeForRam => {
                    recommendations.push(
                        "Use a smaller parameter count, stronger quantization, or a machine with more RAM."
                            .to_string(),
                    );
                }
                FitVerdict::UnsupportedArch => {}
            }
        }

        Self {
            architecture,
            arch_supported,
            tensor_count: gguf.tensors.len(),
            file_weight_bytes,
            weight_bytes,
            kv_cache_bytes,
            overhead_bytes,
            total_estimated_bytes,
            context_len,
            trained_ctx,
            eval_ctx,
            host,
            verdict,
            recommendations,
        }
    }

    /// Formats the report as clean standalone JSON (zero external crates).
    pub fn to_json(&self) -> String {
        let recs: Vec<String> = self
            .recommendations
            .iter()
            .map(|r| format!("\"{}\"", escape_json(r)))
            .collect();
        let total_ram = self
            .host
            .total_ram_bytes
            .map(|v| v.to_string())
            .unwrap_or_else(|| "null".to_string());
        let avail_ram = self
            .host
            .avail_ram_bytes
            .map(|v| v.to_string())
            .unwrap_or_else(|| "null".to_string());
        format!(
            "{{\"architecture\":\"{}\",\"arch_supported\":{},\"tensor_count\":{},\"file_weight_bytes\":{},\"weight_bytes\":{},\"kv_cache_bytes\":{},\"overhead_bytes\":{},\"total_estimated_bytes\":{},\"context_len\":{},\"trained_ctx\":{},\"eval_ctx\":{},\"logical_threads\":{},\"total_ram_bytes\":{total_ram},\"avail_ram_bytes\":{avail_ram},\"verdict\":\"{}\",\"recommendations\":[{}]}}",
            escape_json(&self.architecture),
            self.arch_supported,
            self.tensor_count,
            self.file_weight_bytes,
            self.weight_bytes,
            self.kv_cache_bytes,
            self.overhead_bytes,
            self.total_estimated_bytes,
            self.context_len,
            self.trained_ctx,
            self.eval_ctx,
            self.host.logical_threads,
            self.verdict.as_str(),
            recs.join(",")
        )
    }
}

pub fn classify_fit(
    required_bytes: u64,
    avail_ram_bytes: Option<u64>,
    total_ram_bytes: Option<u64>,
) -> FitVerdict {
    if let Some(avail) = avail_ram_bytes {
        if required_bytes * 10 <= avail * 7 {
            FitVerdict::FitsComfortably
        } else if required_bytes <= avail {
            FitVerdict::TightFit
        } else {
            FitVerdict::TooLargeForRam
        }
    } else if let Some(total) = total_ram_bytes {
        if required_bytes * 2 <= total {
            FitVerdict::FitsComfortably
        } else if required_bytes * 10 <= total * 8 {
            FitVerdict::TightFit
        } else {
            FitVerdict::TooLargeForRam
        }
    } else {
        FitVerdict::TightFit
    }
}

pub fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(windows)]
fn detect_os_memory() -> (Option<u64>, Option<u64>) {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };

    // SAFETY: `status` is properly initialized with its exact `dw_length`.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 {
        (Some(status.ull_total_phys), Some(status.ull_avail_phys))
    } else {
        (None, None)
    }
}

#[cfg(target_os = "macos")]
fn detect_os_memory() -> (Option<u64>, Option<u64>) {
    extern "C" {
        fn sysctlbyname(
            name: *const i8,
            oldp: *mut core::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut core::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let name = b"hw.memsize\0";
    let mut total: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `name` is NUL-terminated and `total`/`len` match a `u64` output buffer.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr() as *const i8,
            (&mut total as *mut u64).cast(),
            &mut len,
            core::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && total > 0 {
        (Some(total), None)
    } else {
        (None, None)
    }
}

#[cfg(all(not(windows), not(target_os = "macos")))]
fn detect_os_memory() -> (Option<u64>, Option<u64>) {
    let Ok(content) = std::fs::read_to_string("/proc/meminfo") else {
        return (None, None);
    };
    let mut total = None;
    let mut avail = None;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .map(|kb| kb * 1024);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .map(|kb| kb * 1024);
        }
    }
    (total, avail)
}
