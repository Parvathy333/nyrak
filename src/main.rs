use nyrak::doctor::escape_json;
use nyrak::{
    generate_speculative, generate_tokens_with_control, load_model_auto_with_ctx, quantize_gguf,
    run_tui, Backend, ChatMessage, ChatTemplate, CpuBackend, GgufFile, HostInfo, KvCacheType,
    LoadedModel, Model, PreflightReport, Q4_0Matrix, Q8_0Matrix, QuantTarget, RopeMode, Sampler,
    SamplerConfig, Tokenizer, Utf8StreamDecoder,
};
use std::env;
use std::io::{self, BufRead, Write};
use std::time::Instant;

fn print_usage() {
    println!(
        "nyrak {} — Modular pure-Rust CPU inference framework\n\
         \n\
         Usage:\n\
         \tnyrak info                                     Print runtime & host hardware info\n\
         \tnyrak inspect <model.gguf>                     Inspect a GGUF model file\n\
         \tnyrak doctor <model.gguf> [-c N] [--json]      Preflight RAM/architecture fit check\n\
         \tnyrak run <model.gguf> -p \"prompt\" [options]   Run streaming CPU inference\n\
         \tnyrak speculate <draft> <target> -p \"prompt\"   Exact greedy speculative decoding\n\
         \tnyrak chat <model.gguf> [options]              Interactive prompt loop (loads once)\n\
         \tnyrak [tui] [--models ./models]               Launch clickable terminal UI (default)\n\
         \tnyrak serve [--port 8787] [--host 127.0.0.1] [--api-key K] [-c N] [--kv-type T] [--models ./models]\n\
         \tnyrak ui [--port 8787] [--models ./models] [--open]  Launch optional browser Web UI\n\
         \tnyrak quantize <in.gguf> <out.gguf> [--type q8_0|q4_0]\n\
         \tnyrak autotune [--model <model.gguf>]          Find optimal thread count for this CPU\n\
         \tnyrak bench                                    Run local CPU micro-benchmarks\n\
         \tnyrak help                                     Show this message\n\
         \n\
         Run/Chat options:\n\
         \t-p, --prompt <text>    Input prompt (required for `run`)\n\
         \t-n, --max-tokens <N>   Max tokens to generate (default: 64)\n\
         \t-c, --ctx <N>          Runtime context length cap\n\
         \t--kv-type <T>          KV cache precision: f32 | f16 | q8_0 (default: f32)\n\
         \t--chat                 Wrap prompt in detected chat template\n\
         \t--template <name>      auto|raw|chatml|llama3|zephyr|gemma|phi3|grison\n\
         \t--temp <F>             Temperature; 0 = greedy (default: 0.0)\n\
         \t--top-k <K>            Top-k cutoff (default: 40)\n\
         \t--top-p <P>            Nucleus sampling cutoff (default: 0.9)\n\
         \t--min-p <P>            Min-p sampling cutoff (default: 0.0)\n\
         \t--repeat-penalty <F>   Repetition penalty (default: 1.0)\n\
         \t--seed <U64>           RNG seed (default: 42)\n\
         \t--threads <N>          Worker thread count (default: 1)\n\
         \t--rope <mode>          interleaved | neox (auto-detected if omitted)\n\
         \t--json                 Emit structured JSON output (doctor / run)",
        env!("CARGO_PKG_VERSION")
    );
}

fn run_info() {
    let cpu = CpuBackend::auto();
    let host = HostInfo::detect();
    println!("Nyrak v{}", env!("CARGO_PKG_VERSION"));
    println!("Backend:            {}", cpu.name());
    println!("External crates:    0 (pure Rust std)");
    println!("Logical threads:    {}", host.logical_threads);
    if let (Some(total), Some(avail)) = (host.total_ram_bytes, host.avail_ram_bytes) {
        println!(
            "Host RAM:           {:.2} GiB total | {:.2} GiB available",
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            avail as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    println!("Quantization:       Direct Q8_0/Q4_0/Q4_K/Q6_K (AVX2/AVX-VNNI) + packed Q4_1/Q2_K/Q3_K/Q5_K/IQ4_XS");
    println!("Formats:            GGUF v2/v3 parser (zero-copy mmap · header-only doctor · auto arch/RoPE)");
    println!("Tokenizer:          SentencePiece + GPT-2 ByteLevel BPE (UTF-8 stream · add_bos_token · pre)");
    println!("Architectures:      Llama/Qwen/Gemma/Phi/MoE/LFM2-shortconv/DeepSeek2-MLA/GPT");
    println!("Differentiators:    vpdpbusd/maddubs · F16C online-softmax KV · SpinPool (spin-then-park) · clickable TUI · --json");
}

fn run_doctor(args: &[String]) {
    let Some(path) = args.first() else {
        eprintln!("usage: nyrak doctor <model.gguf> [-c <ctx>] [--json]");
        std::process::exit(1);
    };
    let mut as_json = false;
    let mut ctx_cap: Option<usize> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                as_json = true;
                i += 1;
            }
            "-c" | "--ctx" => {
                let v = args.get(i + 1).unwrap_or_else(|| {
                    eprintln!("missing value for {}", args[i]);
                    std::process::exit(1);
                });
                ctx_cap = Some(
                    v.parse::<usize>()
                        .unwrap_or_else(|_| {
                            eprintln!("invalid --ctx: {v}");
                            std::process::exit(1);
                        })
                        .max(1),
                );
                i += 2;
            }
            other => {
                eprintln!("unknown option: {other}");
                std::process::exit(1);
            }
        }
    }
    let gguf = GgufFile::load_header(path).unwrap_or_else(|err| {
        eprintln!("failed to load GGUF header '{path}': {err}");
        std::process::exit(1);
    });
    let host = HostInfo::detect();
    let report = PreflightReport::analyze_with_ctx(&gguf, host, ctx_cap);

    if as_json {
        println!("{}", report.to_json());
        return;
    }

    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
    println!("Nyrak Doctor — Preflight Report for '{path}'");
    println!(
        "  Architecture:     {} ({})",
        report.architecture,
        if report.arch_supported { "supported" } else { "unsupported" }
    );
    println!("  Tensors:          {}", report.tensor_count);
    println!(
        "  Context length:   {} eval_ctx (trained_ctx: {})",
        report.eval_ctx, report.trained_ctx
    );
    println!("  File weights:     {:.2} MiB", mib(report.file_weight_bytes));
    println!("  Loaded weights:   {:.2} MiB", mib(report.weight_bytes));
    println!(
        "  KV cache est.:    {:.2} MiB (FP32 @ {} ctx)",
        mib(report.kv_cache_bytes),
        report.eval_ctx
    );
    println!("  Runtime margin:   {:.2} MiB", mib(report.overhead_bytes));
    println!("  Total est. RAM:   {:.2} MiB", mib(report.total_estimated_bytes));
    if let (Some(total), Some(avail)) = (host.total_ram_bytes, host.avail_ram_bytes) {
        println!(
            "  Host RAM:         {:.2} GiB total | {:.2} GiB available",
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            avail as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    println!("  Host threads:     {}", host.logical_threads);
    println!("  Verdict:          {}", report.verdict.as_str());
    for rec in &report.recommendations {
        println!("  - {rec}");
    }
}

fn run_autotune(args: &[String]) {
    let host = HostInfo::detect();
    let mut model_path: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                model_path = args.get(i + 1).cloned();
                i += 2;
            }
            other if model_path.is_none() && !other.starts_with('-') => {
                model_path = Some(other.to_string());
                i += 1;
            }
            other => {
                eprintln!("unknown autotune option: {other}");
                std::process::exit(1);
            }
        }
    }

    let mut candidates = vec![1usize, 2, 4, 6, 8];
    if host.logical_threads > 8 {
        candidates.push(host.logical_threads);
    }
    candidates.retain(|&t| t <= host.logical_threads.max(1));
    candidates.dedup();

    // Model-aware autotune: benchmark actual end-to-end generation on the target model.
    if let Some(path) = model_path {
        let gguf = GgufFile::load(&path).unwrap_or_else(|err| {
            eprintln!("failed to load '{path}': {err}");
            std::process::exit(1);
        });
        let tok = Tokenizer::from_gguf(&gguf).unwrap_or_else(|err| {
            eprintln!("failed to load tokenizer: {err}");
            std::process::exit(1);
        });
        let prompt_ids = tok.encode("Once upon a time", tok.should_add_bos());
        println!("Nyrak Autotune (model-aware) — '{path}'");
        let mut best_t = 1usize;
        let mut best_tg = 0.0f64;
        for t in candidates {
            let Ok(mut model) = load_model_auto_with_ctx(&gguf, CpuBackend::new(t), None, Some(256)) else {
                continue;
            };
            let mut sampler = Sampler::new(SamplerConfig::default());
            let _ = generate_tokens_with_control(&mut model, &mut sampler, &prompt_ids, 4, &[], None, |_| {});
            let Ok((_, stats)) = generate_tokens_with_control(&mut model, &mut sampler, &prompt_ids, 32, &[], None, |_| {}) else {
                continue;
            };
            let tg = stats.decode_tokens_per_sec();
            let pp = stats.prefill_tokens_per_sec();
            println!("  {t} thread(s):  {tg:.1} tg tok/s  |  {pp:.1} pp tok/s");
            if tg > best_tg {
                best_tg = tg;
                best_t = t;
            }
        }
        println!("Recommended threads for '{path}': {best_t} thread(s) ({best_tg:.1} tg tok/s)");
        return;
    }

    // Default shape autotune: Q4_0 matvec at realistic small-LLM dimensions (576x1536 FFN & 1024x1024).
    let rows = 1024usize;
    let cols = 1024usize;
    let iters = 30usize;
    let mut w = Vec::with_capacity(rows * cols);
    for idx in 0..(rows * cols) {
        let v = ((idx.wrapping_mul(1_103_515_245).wrapping_add(12_345)) >> 16) as f32;
        w.push((v / 32768.0) - 1.0);
    }
    let w_q4 = Q4_0Matrix::from_f32(&w, rows, cols).expect("valid dims");
    let x: Vec<f32> = (0..cols).map(|idx| ((idx as f32) * 0.013).sin()).collect();
    let mut y = vec![0.0f32; rows];

    println!(
        "Nyrak Autotune — probing {} threads on {rows}x{cols} Q4_0 int8 matvec ({iters} iters; pass --model for exact model tuning)",
        host.logical_threads
    );
    let flops = 2.0 * (rows as f64) * (cols as f64) * (iters as f64);
    let mut best_t = 1usize;
    let mut best_ms = f64::INFINITY;

    for t in candidates {
        let cpu = CpuBackend::new(t);
        cpu.matvec_q4_0(&w_q4, &x, &mut y).unwrap();
        let start = Instant::now();
        for _ in 0..iters {
            cpu.matvec_q4_0(&w_q4, &x, &mut y).unwrap();
        }
        let secs = start.elapsed().as_secs_f64();
        let ms = secs * 1000.0 / iters as f64;
        let gflops = flops / secs / 1e9;
        println!("  {t} thread(s):  {ms:.3} ms/iter  |  {gflops:.2} GFLOP/s");
        if ms < best_ms {
            best_ms = ms;
            best_t = t;
        }
    }
    println!("Recommended default for this CPU: {best_t} thread(s) ({best_ms:.3} ms/iter)");
}

fn run_inspect(path: &str) {
    match GgufFile::load_header(path) {
        Ok(file) => {
            println!("File:         {path}");
            println!("GGUF version: {}", file.version);
            println!("Architecture: {}", file.architecture().unwrap_or("unknown"));
            println!("Alignment:    {} bytes", file.alignment);
            println!("Metadata KVs: {}", file.metadata.len());
            println!("Tensors:      {}", file.tensors.len());
            for t in file.tensors.iter().take(12) {
                println!("  - {:<36} {:?}  {:?}", t.name, t.dims, t.dtype);
            }
            if file.tensors.len() > 12 {
                println!("  ... and {} more", file.tensors.len() - 12);
            }
        }
        Err(err) => {
            eprintln!("error inspecting '{path}': {err}");
            std::process::exit(1);
        }
    }
}

struct RunArgs {
    path: String,
    prompt: String,
    max_tokens: usize,
    sampler_cfg: SamplerConfig,
    rope_mode: Option<RopeMode>,
    threads: usize,
    ctx_cap: Option<usize>,
    kv_type: KvCacheType,
    chat_mode: bool,
    template: Option<String>,
    as_json: bool,
}

fn parse_run_args(args: &[String], require_prompt: bool) -> RunArgs {
    let Some(path) = args.first() else {
        eprintln!("error: missing <model.gguf> path");
        std::process::exit(1);
    };

    let mut prompt = String::new();
    let mut max_tokens = 64usize;
    let mut sampler_cfg = SamplerConfig::default();
    let mut rope_mode = None;
    let mut threads = 1usize;
    let mut ctx_cap = None;
    let mut kv_type = KvCacheType::F32;
    let mut chat_mode = false;
    let mut template = None;
    let mut as_json = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-p" | "--prompt" => {
                if let Some(v) = args.get(i + 1) {
                    prompt = v.clone();
                    i += 2;
                } else {
                    eprintln!("missing value for {}", args[i]);
                    std::process::exit(1);
                }
            }
            "-n" | "--max-tokens" => {
                if let Some(v) = args.get(i + 1) {
                    max_tokens = v.parse().unwrap_or_else(|_| {
                        eprintln!("invalid --max-tokens: {v}");
                        std::process::exit(1);
                    });
                    i += 2;
                } else {
                    eprintln!("missing value for {}", args[i]);
                    std::process::exit(1);
                }
            }
            "--temp" => {
                if let Some(v) = args.get(i + 1) {
                    sampler_cfg.temperature = v.parse().unwrap_or_else(|_| {
                        eprintln!("invalid --temp: {v}");
                        std::process::exit(1);
                    });
                    i += 2;
                } else {
                    eprintln!("missing value for --temp");
                    std::process::exit(1);
                }
            }
            "--top-k" => {
                if let Some(v) = args.get(i + 1) {
                    sampler_cfg.top_k = v.parse().unwrap_or_else(|_| {
                        eprintln!("invalid --top-k: {v}");
                        std::process::exit(1);
                    });
                    i += 2;
                } else {
                    eprintln!("missing value for --top-k");
                    std::process::exit(1);
                }
            }
            "--top-p" => {
                if let Some(v) = args.get(i + 1) {
                    sampler_cfg.top_p = v.parse().unwrap_or_else(|_| {
                        eprintln!("invalid --top-p: {v}");
                        std::process::exit(1);
                    });
                    i += 2;
                } else {
                    eprintln!("missing value for --top-p");
                    std::process::exit(1);
                }
            }
            "--min-p" => {
                if let Some(v) = args.get(i + 1) {
                    sampler_cfg.min_p = v.parse().unwrap_or_else(|_| {
                        eprintln!("invalid --min-p: {v}");
                        std::process::exit(1);
                    });
                    i += 2;
                } else {
                    eprintln!("missing value for --min-p");
                    std::process::exit(1);
                }
            }
            "--repeat-penalty" => {
                if let Some(v) = args.get(i + 1) {
                    sampler_cfg.repeat_penalty = v.parse().unwrap_or_else(|_| {
                        eprintln!("invalid --repeat-penalty: {v}");
                        std::process::exit(1);
                    });
                    i += 2;
                } else {
                    eprintln!("missing value for --repeat-penalty");
                    std::process::exit(1);
                }
            }
            "--seed" => {
                if let Some(v) = args.get(i + 1) {
                    sampler_cfg.seed = v.parse().unwrap_or_else(|_| {
                        eprintln!("invalid --seed: {v}");
                        std::process::exit(1);
                    });
                    i += 2;
                } else {
                    eprintln!("missing value for --seed");
                    std::process::exit(1);
                }
            }
            "--rope" => {
                if let Some(v) = args.get(i + 1) {
                    rope_mode = match v.as_str() {
                        "interleaved" | "llama" => Some(RopeMode::Interleaved),
                        "neox" | "hf" => Some(RopeMode::NeoX),
                        _ => {
                            eprintln!("invalid --rope '{v}' (use 'interleaved' or 'neox')");
                            std::process::exit(1);
                        }
                    };
                    i += 2;
                } else {
                    eprintln!("missing value for --rope");
                    std::process::exit(1);
                }
            }
            "--threads" => {
                if let Some(v) = args.get(i + 1) {
                    threads = v.parse::<usize>().unwrap_or_else(|_| {
                        eprintln!("invalid --threads: {v}");
                        std::process::exit(1);
                    }).max(1);
                    i += 2;
                } else {
                    eprintln!("missing value for --threads");
                    std::process::exit(1);
                }
            }
            "-c" | "--ctx" => {
                if let Some(v) = args.get(i + 1) {
                    ctx_cap = Some(v.parse::<usize>().unwrap_or_else(|_| {
                        eprintln!("invalid --ctx: {v}");
                        std::process::exit(1);
                    }).max(1));
                    i += 2;
                } else {
                    eprintln!("missing value for --ctx");
                    std::process::exit(1);
                }
            }
            "--kv-type" => {
                if let Some(v) = args.get(i + 1) {
                    kv_type = KvCacheType::parse(v).unwrap_or_else(|| {
                        eprintln!("invalid --kv-type '{v}' (use f32 | f16 | q8_0)");
                        std::process::exit(1);
                    });
                    i += 2;
                } else {
                    eprintln!("missing value for --kv-type");
                    std::process::exit(1);
                }
            }
            "--chat" => {
                chat_mode = true;
                i += 1;
            }
            "--template" => {
                if let Some(v) = args.get(i + 1) {
                    template = Some(v.clone());
                    chat_mode = true;
                    i += 2;
                } else {
                    eprintln!("missing value for --template");
                    std::process::exit(1);
                }
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other => {
                eprintln!("unknown option: {other}");
                std::process::exit(1);
            }
        }
    }

    if require_prompt && prompt.is_empty() {
        eprintln!("error: please provide a prompt with -p \"...\"");
        std::process::exit(1);
    }

    RunArgs {
        path: path.clone(),
        prompt,
        max_tokens,
        sampler_cfg,
        rope_mode,
        threads,
        ctx_cap,
        kv_type,
        chat_mode,
        template,
        as_json,
    }
}

fn load_model_and_tokenizer(opts: &RunArgs) -> (LoadedModel<CpuBackend>, Tokenizer, ChatTemplate) {
    let gguf = GgufFile::load(&opts.path).unwrap_or_else(|err| {
        eprintln!("failed to load GGUF '{}': {err}", opts.path);
        std::process::exit(1);
    });
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap_or_else(|err| {
        eprintln!("failed to load tokenizer: {err}");
        std::process::exit(1);
    });
    let arch = gguf.architecture().unwrap_or("");
    let tpl_meta = gguf
        .metadata
        .get("tokenizer.chat_template")
        .and_then(|v| v.as_str());
    let chat_template = match opts.template.as_deref() {
        Some("auto") | None => ChatTemplate::detect(tpl_meta, arch),
        Some(name) => ChatTemplate::parse(name).unwrap_or_else(|| {
            eprintln!("invalid --template '{name}' (use auto|raw|chatml|llama3|zephyr|gemma|phi3|grison)");
            std::process::exit(1);
        }),
    };
    let mut model = load_model_auto_with_ctx(
        &gguf,
        CpuBackend::new(opts.threads),
        opts.rope_mode,
        opts.ctx_cap,
    )
    .unwrap_or_else(|err| {
        eprintln!("failed to load model: {err}");
        std::process::exit(1);
    });
    model.set_kv_type(opts.kv_type);
    (model, tokenizer, chat_template)
}

fn run_speculate(args: &[String]) {
    if args.len() < 2 {
        eprintln!("usage: nyrak speculate <draft.gguf> <target.gguf> -p \"prompt\" [-n 64] [--gamma 4] [--threads N] [--json]");
        std::process::exit(1);
    }
    let draft_path = &args[0];
    let target_path = &args[1];
    let mut prompt = String::new();
    let mut max_tokens = 64usize;
    let mut gamma = 4usize;
    let mut threads = 1usize;
    let mut as_json = false;

    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "-p" | "--prompt" => {
                prompt = args.get(i + 1).cloned().unwrap_or_else(|| {
                    eprintln!("missing value for {}", args[i]);
                    std::process::exit(1);
                });
                i += 2;
            }
            "-n" | "--max-tokens" => {
                let v = args.get(i + 1).unwrap_or_else(|| {
                    eprintln!("missing value for {}", args[i]);
                    std::process::exit(1);
                });
                max_tokens = v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --max-tokens: {v}");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--gamma" => {
                let v = args.get(i + 1).unwrap_or_else(|| {
                    eprintln!("missing value for --gamma");
                    std::process::exit(1);
                });
                gamma = v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --gamma: {v}");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--threads" => {
                let v = args.get(i + 1).unwrap_or_else(|| {
                    eprintln!("missing value for --threads");
                    std::process::exit(1);
                });
                threads = v.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("invalid --threads: {v}");
                    std::process::exit(1);
                }).max(1);
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other => {
                eprintln!("unknown option: {other}");
                std::process::exit(1);
            }
        }
    }
    if prompt.is_empty() {
        eprintln!("error: please provide a prompt with -p \"...\"");
        std::process::exit(1);
    }

    let draft_gguf = GgufFile::load(draft_path).unwrap_or_else(|e| {
        eprintln!("failed to load draft '{draft_path}': {e}");
        std::process::exit(1);
    });
    let target_gguf = GgufFile::load(target_path).unwrap_or_else(|e| {
        eprintln!("failed to load target '{target_path}': {e}");
        std::process::exit(1);
    });
    let tokenizer = Tokenizer::from_gguf(&target_gguf).unwrap_or_else(|e| {
        eprintln!("failed to load target tokenizer: {e}");
        std::process::exit(1);
    });
    let mut draft = load_model_auto_with_ctx(&draft_gguf, CpuBackend::new(threads), None, None)
        .unwrap_or_else(|e| {
            eprintln!("failed to load draft model: {e}");
            std::process::exit(1);
        });
    let mut target = load_model_auto_with_ctx(&target_gguf, CpuBackend::new(threads), None, None)
        .unwrap_or_else(|e| {
            eprintln!("failed to load target model: {e}");
            std::process::exit(1);
        });

    let prompt_tokens = tokenizer.encode(&prompt, tokenizer.should_add_bos());
    let mut collected = String::new();
    let mut utf8 = Utf8StreamDecoder::new();
    if !as_json {
        print!("{prompt}");
        let _ = io::stdout().flush();
    }

    match generate_speculative(
        &mut draft,
        &mut target,
        &prompt_tokens,
        max_tokens,
        gamma,
        tokenizer.eos_id,
        |tok| {
            let piece = utf8.push_token(&tokenizer, tok);
            if piece.is_empty() {
                return;
            }
            if as_json {
                collected.push_str(&piece);
            } else {
                print!("{piece}");
                let _ = io::stdout().flush();
            }
        },
    ) {
        Ok((_, stats)) => {
            let tail = utf8.flush();
            if !tail.is_empty() {
                if as_json {
                    collected.push_str(&tail);
                } else {
                    print!("{tail}");
                    let _ = io::stdout().flush();
                }
            }
            if as_json {
                println!(
                    "{{\"mode\":\"speculative\",\"prompt\":\"{}\",\"output\":\"{}\",\"generated_tokens\":{},\"draft_proposals\":{},\"draft_accepted\":{},\"acceptance_rate\":{:.4},\"target_forward_calls\":{},\"elapsed_secs\":{:.6},\"tokens_per_sec\":{:.4}}}",
                    escape_json(&prompt),
                    escape_json(&collected),
                    stats.generated_tokens,
                    stats.draft_proposals,
                    stats.draft_accepted,
                    stats.acceptance_rate(),
                    stats.target_forward_calls,
                    stats.elapsed_secs,
                    stats.tokens_per_sec()
                );
            } else {
                println!(
                    "\n\n[speculative | gamma: {gamma} | accepted: {}/{} ({:.1}%) | {} tok | {:.2}s | {:.2} tok/s]",
                    stats.draft_accepted,
                    stats.draft_proposals,
                    stats.acceptance_rate() * 100.0,
                    stats.generated_tokens,
                    stats.elapsed_secs,
                    stats.tokens_per_sec()
                );
            }
        }
        Err(err) => {
            eprintln!("\nspeculative decoding error: {err}");
            std::process::exit(1);
        }
    }
}

fn run_generate(args: &[String]) {
    let opts = parse_run_args(args, true);
    let (mut model, tokenizer, chat_template) = load_model_and_tokenizer(&opts);
    let stop_ids = tokenizer.stop_token_ids();
    let effective_prompt = if opts.chat_mode {
        chat_template.format_messages(&[ChatMessage::user(opts.prompt.clone())])
    } else {
        opts.prompt.clone()
    };
    let prompt_tokens = tokenizer.encode(&effective_prompt, tokenizer.should_add_bos());
    let mut sampler = Sampler::new(opts.sampler_cfg);

    let weights_bytes = model.weights_byte_size();
    let weights_mb = weights_bytes as f64 / (1024.0 * 1024.0);
    let mut collected = String::new();
    let mut utf8 = Utf8StreamDecoder::new();
    if !opts.as_json && !opts.chat_mode {
        print!("{}", opts.prompt);
        let _ = io::stdout().flush();
    }

    match generate_tokens_with_control(
        &mut model,
        &mut sampler,
        &prompt_tokens,
        opts.max_tokens,
        &stop_ids,
        None,
        |tok| {
            let piece = utf8.push_token(&tokenizer, tok);
            if piece.is_empty() {
                return;
            }
            if opts.as_json {
                collected.push_str(&piece);
            } else {
                print!("{piece}");
                let _ = io::stdout().flush();
            }
        },
    ) {
        Ok((_, stats)) => {
            let tail = utf8.flush();
            if !tail.is_empty() {
                if opts.as_json {
                    collected.push_str(&tail);
                } else {
                    print!("{tail}");
                    let _ = io::stdout().flush();
                }
            }
            if opts.as_json {
                println!(
                    "{{\"architecture\":\"{}\",\"prompt\":\"{}\",\"output\":\"{}\",\"weight_bytes\":{weights_bytes},\"prompt_tokens\":{},\"generated_tokens\":{},\"prefill_secs\":{:.6},\"decode_secs\":{:.6},\"elapsed_secs\":{:.6},\"pp_tokens_per_sec\":{:.4},\"tg_tokens_per_sec\":{:.4},\"tokens_per_sec\":{:.4}}}",
                    escape_json(model.arch_name()),
                    escape_json(&opts.prompt),
                    escape_json(&collected),
                    stats.prompt_tokens,
                    stats.generated_tokens,
                    stats.prefill_secs,
                    stats.decode_secs,
                    stats.elapsed_secs,
                    stats.prefill_tokens_per_sec(),
                    stats.decode_tokens_per_sec(),
                    stats.tokens_per_sec()
                );
            } else {
                println!(
                    "\n\n[arch: {} | weights: {weights_mb:.2} MiB | prompt: {} tok ({:.1} pp t/s) | gen: {} tok ({:.2} tg t/s) | total: {:.2}s]",
                    model.arch_name(),
                    stats.prompt_tokens,
                    stats.prefill_tokens_per_sec(),
                    stats.generated_tokens,
                    stats.decode_tokens_per_sec(),
                    stats.elapsed_secs
                );
            }
        }
        Err(err) => {
            eprintln!("\ngeneration error: {err}");
            std::process::exit(1);
        }
    }
}

fn run_chat(args: &[String]) {
    let opts = parse_run_args(args, false);
    let (mut model, tokenizer, chat_template) = load_model_and_tokenizer(&opts);
    let stop_ids = tokenizer.stop_token_ids();
    let mut sampler = Sampler::new(opts.sampler_cfg);
    let weights_mb = model.weights_byte_size() as f64 / (1024.0 * 1024.0);

    println!(
        "Loaded '{}' [{} | ctx {} | template {:?} | {weights_mb:.2} MiB weights in RAM]. Type a prompt or 'exit' to quit.",
        opts.path,
        model.arch_name(),
        model.config().context_len,
        chat_template
    );

    let stdin = io::stdin();
    let mut line = String::new();
    let mut history: Vec<ChatMessage> = Vec::new();
    loop {
        print!("\n> ");
        let _ = io::stdout().flush();
        line.clear();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let prompt = line.trim();
        if prompt.is_empty() {
            continue;
        }
        if prompt.eq_ignore_ascii_case("exit") || prompt.eq_ignore_ascii_case("quit") {
            break;
        }

        let formatted = if opts.chat_mode || chat_template != ChatTemplate::Raw {
            history.push(ChatMessage::user(prompt.to_string()));
            chat_template.format_messages(&history)
        } else {
            prompt.to_string()
        };
        let prompt_tokens = tokenizer.encode(&formatted, tokenizer.should_add_bos());
        if !opts.chat_mode && chat_template == ChatTemplate::Raw {
            print!("{prompt}");
        }
        let _ = io::stdout().flush();

        let mut reply = String::new();
        let mut utf8 = Utf8StreamDecoder::new();
        match generate_tokens_with_control(
            &mut model,
            &mut sampler,
            &prompt_tokens,
            opts.max_tokens,
            &stop_ids,
            None,
            |tok| {
                let piece = utf8.push_token(&tokenizer, tok);
                if piece.is_empty() {
                    return;
                }
                reply.push_str(&piece);
                print!("{piece}");
                let _ = io::stdout().flush();
            },
        ) {
            Ok((_, stats)) => {
                let tail = utf8.flush();
                if !tail.is_empty() {
                    reply.push_str(&tail);
                    print!("{tail}");
                }
                if opts.chat_mode || chat_template != ChatTemplate::Raw {
                    history.push(ChatMessage::assistant(reply));
                }
                println!(
                    "\n[{} tok | {:.2} tg t/s | {:.1} pp t/s]",
                    stats.generated_tokens,
                    stats.decode_tokens_per_sec(),
                    stats.prefill_tokens_per_sec()
                );
            }
            Err(err) => {
                eprintln!("\ngeneration error: {err}");
            }
        }
    }
}

fn bench_shape(rows: usize, cols: usize, iters: usize, threads: usize) {
    let mut w = Vec::with_capacity(rows * cols);
    for i in 0..(rows * cols) {
        let v = ((i.wrapping_mul(1_103_515_245).wrapping_add(12_345)) >> 16) as f32;
        w.push((v / 32768.0) - 1.0);
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).sin()).collect();
    let mut y = vec![0.0f32; rows];

    let cpu_1t = CpuBackend::single_threaded();
    let cpu_mt = CpuBackend::new(threads);
    let w_q8 = Q8_0Matrix::from_f32(&w, rows, cols).expect("valid Q8_0 dimensions");
    let w_q4 = Q4_0Matrix::from_f32(&w, rows, cols).expect("valid Q4_0 dimensions");

    // Warm up
    cpu_1t.matvec(&w, rows, cols, &x, &mut y).unwrap();
    cpu_1t.matvec_q8_0(&w_q8, &x, &mut y).unwrap();
    cpu_1t.matvec_q4_0(&w_q4, &x, &mut y).unwrap();
    if threads > 1 {
        cpu_mt.matvec_q8_0(&w_q8, &x, &mut y).unwrap();
        cpu_mt.matvec_q4_0(&w_q4, &x, &mut y).unwrap();
    }

    let flops = 2.0 * (rows as f64) * (cols as f64) * (iters as f64);
    let fp32_mb = (w.len() * std::mem::size_of::<f32>()) as f64 / (1024.0 * 1024.0);
    let q8_mb = w_q8.byte_size() as f64 / (1024.0 * 1024.0);
    let q4_mb = w_q4.byte_size() as f64 / (1024.0 * 1024.0);

    let t0 = Instant::now();
    for _ in 0..iters {
        cpu_1t.matvec(&w, rows, cols, &x, &mut y).unwrap();
    }
    let dt_fp32_1t = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    for _ in 0..iters {
        cpu_1t.matvec_q8_0(&w_q8, &x, &mut y).unwrap();
    }
    let dt_q8_1t = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    for _ in 0..iters {
        cpu_1t.matvec_q4_0(&w_q4, &x, &mut y).unwrap();
    }
    let dt_q4_1t = t2.elapsed().as_secs_f64();

    println!("\nShape {rows}x{cols} ({iters} iters) — FP32 {fp32_mb:.2} MiB | Q8_0 {q8_mb:.2} MiB | Q4_0 {q4_mb:.2} MiB");
    println!(
        "  FP32 (1T):  {:7.3} ms/iter | {:6.2} GFLOP/s",
        dt_fp32_1t * 1000.0 / iters as f64,
        flops / dt_fp32_1t / 1e9
    );
    println!(
        "  Q8_0 (1T):  {:7.3} ms/iter | {:6.2} GFLOP/s",
        dt_q8_1t * 1000.0 / iters as f64,
        flops / dt_q8_1t / 1e9
    );
    println!(
        "  Q4_0 (1T):  {:7.3} ms/iter | {:6.2} GFLOP/s",
        dt_q4_1t * 1000.0 / iters as f64,
        flops / dt_q4_1t / 1e9
    );

    if threads > 1 {
        let t3 = Instant::now();
        for _ in 0..iters {
            cpu_mt.matvec_q8_0(&w_q8, &x, &mut y).unwrap();
        }
        let dt_q8_mt = t3.elapsed().as_secs_f64();

        let t4 = Instant::now();
        for _ in 0..iters {
            cpu_mt.matvec_q4_0(&w_q4, &x, &mut y).unwrap();
        }
        let dt_q4_mt = t4.elapsed().as_secs_f64();

        println!(
            "  Q8_0 ({threads}T):  {:7.3} ms/iter | {:6.2} GFLOP/s",
            dt_q8_mt * 1000.0 / iters as f64,
            flops / dt_q8_mt / 1e9
        );
        println!(
            "  Q4_0 ({threads}T):  {:7.3} ms/iter | {:6.2} GFLOP/s",
            dt_q4_mt * 1000.0 / iters as f64,
            flops / dt_q4_mt / 1e9
        );
    }
}

fn run_bench() {
    let host = HostInfo::detect();
    let mt = host.logical_threads.clamp(1, 4);
    println!("Nyrak CPU matvec benchmark — kernel: {}", CpuBackend::single_threaded().name());
    bench_shape(1024, 1024, 40, mt);
    bench_shape(4096, 4096, 10, mt);
    // TinyLlama LM-head shape ([vocab=32000, hidden=2048])
    bench_shape(32000, 2048, 3, mt);
}

fn default_models_dir_next_to_exe() -> std::path::PathBuf {
    env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("models")))
        .unwrap_or_else(|| std::path::PathBuf::from("models"))
}

fn pause_before_exit() {
    print!("\nPress Enter to close...");
    let _ = io::stdout().flush();
    let mut buf = String::new();
    let _ = io::stdin().read_line(&mut buf);
}

fn run_default_launch() {
    let models_dir = default_models_dir_next_to_exe();
    if let Err(err) = run_tui(models_dir) {
        eprintln!("failed to start Nyrak TUI: {err}");
        pause_before_exit();
        std::process::exit(1);
    }
}

fn run_tui_cmd(args: &[String]) {
    let mut models_dir = default_models_dir_next_to_exe();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--models" => {
                let v = args.get(i + 1).unwrap_or_else(|| {
                    eprintln!("missing value for --models");
                    std::process::exit(1);
                });
                models_dir = std::path::PathBuf::from(v);
                i += 2;
            }
            other => {
                eprintln!("unknown tui option: {other}");
                std::process::exit(1);
            }
        }
    }
    if let Err(err) = run_tui(models_dir) {
        eprintln!("failed to start Nyrak TUI: {err}");
        std::process::exit(1);
    }
}

fn run_ui(args: &[String]) {
    let mut opts = nyrak::server::ServerOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                opts.host = args
                    .get(i + 1)
                    .unwrap_or_else(|| {
                        eprintln!("missing value for --host");
                        std::process::exit(1);
                    })
                    .clone();
                i += 2;
            }
            "--port" => {
                let v = args.get(i + 1).unwrap_or_else(|| {
                    eprintln!("missing value for --port");
                    std::process::exit(1);
                });
                opts.port = v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --port: {v}");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--models" => {
                let v = args.get(i + 1).unwrap_or_else(|| {
                    eprintln!("missing value for --models");
                    std::process::exit(1);
                });
                opts.models_dir = std::path::PathBuf::from(v);
                i += 2;
            }
            "--api-key" => {
                opts.api_key = Some(
                    args.get(i + 1)
                        .unwrap_or_else(|| {
                            eprintln!("missing value for --api-key");
                            std::process::exit(1);
                        })
                        .clone(),
                );
                i += 2;
            }
            "-c" | "--ctx" => {
                let v = args.get(i + 1).unwrap_or_else(|| {
                    eprintln!("missing value for --ctx");
                    std::process::exit(1);
                });
                opts.max_context_len = Some(
                    v.parse::<usize>()
                        .unwrap_or_else(|_| {
                            eprintln!("invalid --ctx: {v}");
                            std::process::exit(1);
                        })
                        .max(1),
                );
                i += 2;
            }
            "--kv-type" => {
                let v = args.get(i + 1).unwrap_or_else(|| {
                    eprintln!("missing value for --kv-type");
                    std::process::exit(1);
                });
                opts.kv_type = KvCacheType::parse(v).unwrap_or_else(|| {
                    eprintln!("invalid --kv-type '{v}' (use f32 | f16 | q8_0)");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--open" => {
                opts.open_browser = true;
                i += 1;
            }
            other => {
                eprintln!("unknown option: {other}");
                std::process::exit(1);
            }
        }
    }
    if let Err(err) = nyrak::server::serve_studio_configured(opts) {
        eprintln!("failed to start Nyrak Studio: {err}");
        std::process::exit(1);
    }
}

fn run_quantize(args: &[String]) {
    if args.len() < 2 {
        eprintln!("usage: nyrak quantize <in.gguf> <out.gguf> [--type q8_0|q4_0]");
        std::process::exit(1);
    }
    let input = &args[0];
    let output = &args[1];
    let mut target = QuantTarget::Q8_0;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "-t" | "--type" => {
                let v = args.get(i + 1).unwrap_or_else(|| {
                    eprintln!("missing value for --type");
                    std::process::exit(1);
                });
                target = QuantTarget::parse(v).unwrap_or_else(|| {
                    eprintln!("invalid --type '{v}' (use q8_0 | q4_0)");
                    std::process::exit(1);
                });
                i += 2;
            }
            other => {
                eprintln!("unknown option: {other}");
                std::process::exit(1);
            }
        }
    }
    match quantize_gguf(input, output, target) {
        Ok(rep) => {
            let ratio = if rep.output_bytes > 0 {
                rep.input_bytes as f64 / rep.output_bytes as f64
            } else {
                0.0
            };
            println!(
                "Quantized '{}' -> '{}' ({})",
                input,
                output,
                rep.target.as_str()
            );
            println!(
                "  Input size:       {:.2} MiB",
                rep.input_bytes as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  Output size:      {:.2} MiB ({ratio:.2}x smaller)",
                rep.output_bytes as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  Tensors:          {} quantized, {} kept F32",
                rep.quantized_tensors, rep.kept_f32_tensors
            );
        }
        Err(err) => {
            eprintln!("quantize failed: {err}");
            std::process::exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        None => run_default_launch(),
        Some("help") | Some("-h") | Some("--help") => print_usage(),
        Some("info") => run_info(),
        Some("inspect") => match args.get(2) {
            Some(path) => run_inspect(path),
            None => {
                eprintln!("usage: nyrak inspect <model.gguf>");
                std::process::exit(1);
            }
        },
        Some("doctor") => run_doctor(&args[2..]),
        Some("quantize") => run_quantize(&args[2..]),
        Some("autotune") => run_autotune(&args[2..]),
        Some("tui") => run_tui_cmd(&args[2..]),
        Some("ui") | Some("serve") => run_ui(&args[2..]),
        Some("run") => run_generate(&args[2..]),
        Some("speculate") => run_speculate(&args[2..]),
        Some("chat") => run_chat(&args[2..]),
        Some("bench") => run_bench(),
        Some(other) => {
            eprintln!("unknown command: {other}\n");
            print_usage();
            std::process::exit(1);
        }
    }
}
