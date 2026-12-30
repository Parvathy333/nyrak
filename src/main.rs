use nyrak::doctor::escape_json;
use nyrak::{
    generate_speculative, generate_tokens, load_model_auto, Backend, CpuBackend, GgufFile,
    HostInfo, LoadedModel, Model, PreflightReport, Q4_0Matrix, Q8_0Matrix, RopeMode, Sampler,
    SamplerConfig, Tokenizer,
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
         \tnyrak doctor <model.gguf> [--json]             Preflight RAM/architecture fit check\n\
         \tnyrak run <model.gguf> -p \"prompt\" [options]   Run streaming CPU inference\n\
         \tnyrak speculate <draft> <target> -p \"prompt\"   Exact greedy speculative decoding\n\
         \tnyrak chat <model.gguf> [options]              Interactive prompt loop (loads once)\n\
         \tnyrak ui [--port 8787] [--models ./models] [--open]  Launch offline web UI\n\
         \tnyrak autotune                                 Find optimal thread count for this CPU\n\
         \tnyrak bench                                    Run local CPU micro-benchmarks\n\
         \tnyrak help                                     Show this message\n\
         \n\
         Run/Chat options:\n\
         \t-p, --prompt <text>    Input prompt (required for `run`)\n\
         \t-n, --max-tokens <N>   Max tokens to generate (default: 64)\n\
         \t--temp <F>             Temperature; 0 = greedy (default: 0.0)\n\
         \t--top-k <K>            Top-k cutoff (default: 40)\n\
         \t--top-p <P>            Nucleus sampling cutoff (default: 0.9)\n\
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
    println!("Quantization:       Direct Q8_0/Q4_0/Q4_K/Q6_K (integer AVX2 maddubs) + F16/Q5_0/Q5_1 import");
    println!("Formats:            GGUF v2/v3 parser (header-only doctor · auto-detect arch & RoPE)");
    println!("Tokenizer:          SentencePiece + GPT-2 ByteLevel BPE (GGUF metadata)");
    println!("Architectures:      Llama-family & GPT-family (auto-dispatched via registry)");
    println!("Differentiators:    int8 AVX2+FMA · lock-free SpinPool · direct K-quants · speculative · doctor · --json");
}

fn run_doctor(args: &[String]) {
    let Some(path) = args.first() else {
        eprintln!("usage: nyrak doctor <model.gguf> [--json]");
        std::process::exit(1);
    };
    let as_json = args.iter().any(|a| a == "--json");
    let gguf = GgufFile::load_header(path).unwrap_or_else(|err| {
        eprintln!("failed to load GGUF header '{path}': {err}");
        std::process::exit(1);
    });
    let host = HostInfo::detect();
    let report = PreflightReport::analyze(&gguf, host);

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
    println!("  Context length:   {}", report.context_len);
    println!("  File weights:     {:.2} MiB", mib(report.file_weight_bytes));
    println!("  Loaded weights:   {:.2} MiB", mib(report.weight_bytes));
    println!("  KV cache est.:    {:.2} MiB (FP32 full context)", mib(report.kv_cache_bytes));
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

fn run_autotune() {
    let host = HostInfo::detect();
    let rows = 1024usize;
    let cols = 1024usize;
    let iters = 30usize;

    let mut w = Vec::with_capacity(rows * cols);
    for i in 0..(rows * cols) {
        let v = ((i.wrapping_mul(1_103_515_245).wrapping_add(12_345)) >> 16) as f32;
        w.push((v / 32768.0) - 1.0);
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).sin()).collect();
    let mut y = vec![0.0f32; rows];

    let mut candidates = vec![1usize, 2, 4];
    if host.logical_threads > 4 {
        candidates.push(host.logical_threads);
    }
    candidates.retain(|&t| t <= host.logical_threads.max(1));
    candidates.dedup();

    println!(
        "Nyrak Autotune — probing {} threads on {rows}x{cols} FP32 matvec ({iters} iters)",
        host.logical_threads
    );
    let flops = 2.0 * (rows as f64) * (cols as f64) * (iters as f64);
    let mut best_t = 1usize;
    let mut best_ms = f64::INFINITY;

    for t in candidates {
        let cpu = CpuBackend::new(t);
        cpu.matvec(&w, rows, cols, &x, &mut y).unwrap();
        let start = Instant::now();
        for _ in 0..iters {
            cpu.matvec(&w, rows, cols, &x, &mut y).unwrap();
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
        as_json,
    }
}

fn load_model_and_tokenizer(opts: &RunArgs) -> (LoadedModel<CpuBackend>, Tokenizer) {
    let gguf = GgufFile::load(&opts.path).unwrap_or_else(|err| {
        eprintln!("failed to load GGUF '{}': {err}", opts.path);
        std::process::exit(1);
    });
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap_or_else(|err| {
        eprintln!("failed to load tokenizer: {err}");
        std::process::exit(1);
    });
    let model = load_model_auto(&gguf, CpuBackend::new(opts.threads), opts.rope_mode)
        .unwrap_or_else(|err| {
            eprintln!("failed to load model: {err}");
            std::process::exit(1);
        });
    (model, tokenizer)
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
    let mut draft = load_model_auto(&draft_gguf, CpuBackend::new(threads), None)
        .unwrap_or_else(|e| {
            eprintln!("failed to load draft model: {e}");
            std::process::exit(1);
        });
    let mut target = load_model_auto(&target_gguf, CpuBackend::new(threads), None)
        .unwrap_or_else(|e| {
            eprintln!("failed to load target model: {e}");
            std::process::exit(1);
        });

    let prompt_tokens = tokenizer.encode(&prompt, tokenizer.bos_id.is_some());
    let mut collected = String::new();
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
            let piece = tokenizer.decode_token(tok);
            if as_json {
                collected.push_str(&piece);
            } else {
                print!("{piece}");
                let _ = io::stdout().flush();
            }
        },
    ) {
        Ok((_, stats)) => {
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
    let (mut model, tokenizer) = load_model_and_tokenizer(&opts);
    let prompt_tokens = tokenizer.encode(&opts.prompt, tokenizer.bos_id.is_some());
    let mut sampler = Sampler::new(opts.sampler_cfg);

    let weights_bytes = model.weights_byte_size();
    let weights_mb = weights_bytes as f64 / (1024.0 * 1024.0);
    let mut collected = String::new();
    if !opts.as_json {
        print!("{}", opts.prompt);
        let _ = io::stdout().flush();
    }

    match generate_tokens(
        &mut model,
        &mut sampler,
        &prompt_tokens,
        opts.max_tokens,
        tokenizer.eos_id,
        |tok| {
            let piece = tokenizer.decode_token(tok);
            if opts.as_json {
                collected.push_str(&piece);
            } else {
                print!("{piece}");
                let _ = io::stdout().flush();
            }
        },
    ) {
        Ok((_, stats)) => {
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
    let (mut model, tokenizer) = load_model_and_tokenizer(&opts);
    let mut sampler = Sampler::new(opts.sampler_cfg);
    let weights_mb = model.weights_byte_size() as f64 / (1024.0 * 1024.0);

    println!(
        "Loaded '{}' [{} | ctx {} | {weights_mb:.2} MiB weights in RAM]. Type a prompt or 'exit' to quit.",
        opts.path,
        model.arch_name(),
        model.config().context_len
    );

    let stdin = io::stdin();
    let mut line = String::new();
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

        let prompt_tokens = tokenizer.encode(prompt, tokenizer.bos_id.is_some());
        print!("{prompt}");
        let _ = io::stdout().flush();

        match generate_tokens(
            &mut model,
            &mut sampler,
            &prompt_tokens,
            opts.max_tokens,
            tokenizer.eos_id,
            |tok| {
                print!("{}", tokenizer.decode_token(tok));
                let _ = io::stdout().flush();
            },
        ) {
            Ok((_, stats)) => {
                println!(
                    "\n[{} tok | {:.2} tok/s]",
                    stats.generated_tokens,
                    stats.tokens_per_sec()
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
    let mt = host.logical_threads.min(4).max(1);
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
    if let Err(err) = nyrak::server::serve_studio_with_options(8787, models_dir, true, true) {
        eprintln!("failed to start Nyrak Studio: {err}");
        pause_before_exit();
        std::process::exit(1);
    }
}

fn run_ui(args: &[String]) {
    let mut port = 8787u16;
    let mut models_dir = std::path::PathBuf::from("models");
    let mut open_browser = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--port" => {
                let v = args.get(i + 1).unwrap_or_else(|| {
                    eprintln!("missing value for --port");
                    std::process::exit(1);
                });
                port = v.parse().unwrap_or_else(|_| {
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
                models_dir = std::path::PathBuf::from(v);
                i += 2;
            }
            "--open" => {
                open_browser = true;
                i += 1;
            }
            other => {
                eprintln!("unknown option: {other}");
                std::process::exit(1);
            }
        }
    }
    if let Err(err) = nyrak::server::serve_studio_with_options(port, models_dir, false, open_browser)
    {
        eprintln!("failed to start Nyrak Studio: {err}");
        std::process::exit(1);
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
        Some("autotune") => run_autotune(),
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
