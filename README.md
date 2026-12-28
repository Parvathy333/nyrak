# Nyrak

A **portable, zero-dependency, hardware-aware pure-Rust CPU inference framework** for LLMs and SLMs.

Built to run anywhere Rust compiles — from an 8 GB laptop to a high-core workstation — with zero Python, zero PyTorch, zero external crates, and zero API keys.

## What Makes Nyrak Different

- **0 external crates, single ~450 KiB binary** — every tensor op, quantizer, parser, tokenizer, thread pool, and sampler is clean pure Rust `std`.
- **Auto-adapting model registry** (`src/registry.rs`) — reads `general.architecture` from GGUF metadata and automatically selects the right architecture runner (`llama`, `mistral`, `tinyllama`, `smollm`, `qwen2`, `qwen3`, `gpt2`, `gpt`), metadata prefix, RoPE convention (`interleaved` / `neox`), and native weight precision (`F32` / `Q8_0` / `Q4_0`).
- **Preflight `nyrak doctor`** (`src/doctor.rs`) — checks host RAM (Windows `GlobalMemoryStatusEx` / Linux `/proc/meminfo`) and CPU threads against the model's exact weight + KV-cache footprint and prints a `FITS_COMFORTABLY` / `TIGHT_FIT` / `TOO_LARGE_FOR_RAM` verdict **before** you allocate gigabytes of memory.
- **Built-in `nyrak autotune`** — probes thread counts on the actual host CPU (important on modern hybrid P/E-core processors) and recommends the fastest thread setting.
- **First-class `--json` telemetry** — `nyrak doctor --json` and `nyrak run --json` emit machine-readable JSON for eval harnesses, CI pipelines, dashboards, and embedding into other tools.
- **Direct quantized RAM storage** — keeps `Q8_0` (~3.56× smaller) and `Q4_0` (~6.40× smaller) blocks compressed directly in memory with zero full-matrix FP32 expansion.

## Architecture

```text
src/
├── error.rs          # Unified NyrakError type
├── tensor.rs         # Checked contiguous Tensor / TensorView / TensorViewMut
├── quant.rs          # Q8_0 and Q4_0 block quantization + direct matvec kernels
├── model.rs          # Architecture, ModelConfig, and Model trait
├── backend/
│   ├── mod.rs        # Backend trait
│   ├── cpu.rs        # Safe pure-Rust CPU math kernels (FP32, Q8_0, Q4_0, RoPE, GQA)
│   └── pool.rs       # Persistent zero-dependency worker thread pool
├── gguf.rs           # Safe GGUF v2/v3 parser (F32 / F16 / Q8_0 / Q4_0 import)
├── tokenizer.rs      # Score-based BPE tokenizer (GGUF metadata + byte fallback)
├── sampler.rs        # Greedy, temperature, top-k, top-p with deterministic PRNG
├── llama.rs          # Llama-family decoder runtime + KV cache + interleaved/NeoX RoPE
├── gpt.rs            # GPT-family decoder runtime + LayerNorm + learned pos + exact GELU
├── registry.rs       # Auto-adapting GGUF architecture dispatcher
├── generate.rs       # Reusable streaming token generation loop + metrics
├── doctor.rs         # Host hardware detection + preflight RAM/fit analyzer + JSON
└── main.rs           # CLI: info · inspect · doctor · run · chat · autotune · bench
```

## CLI Usage

```powershell
cargo test --offline
cargo build --release --offline

# Capabilities & host hardware
.\target\release\nyrak.exe info

# Inspect & preflight any GGUF model before loading
.\target\release\nyrak.exe inspect .\models\stories15M-q8_0.gguf
.\target\release\nyrak.exe doctor  .\models\stories15M-q8_0.gguf
.\target\release\nyrak.exe doctor  .\models\stories15M-q8_0.gguf --json

# Run one-shot or JSON-telemetry inference
.\target\release\nyrak.exe run .\models\stories15M-q8_0.gguf -p "Once upon a time" -n 60 --temp 0.0
.\target\release\nyrak.exe run .\models\stories15M-q4_0.gguf -p "Once upon a time" -n 60 --json

# Interactive REPL (loads model once)
.\target\release\nyrak.exe chat .\models\stories15M-q8_0.gguf -n 80 --temp 0.7

# Host CPU tuning & micro-benchmarks
.\target\release\nyrak.exe autotune
.\target\release\nyrak.exe bench
```

## Embedding as a Rust Library

```rust
use nyrak::{load_model_auto, generate_tokens, CpuBackend, GgufFile, Sampler, SamplerConfig, Tokenizer};

let gguf = GgufFile::load("model.gguf")?;
let tokenizer = Tokenizer::from_gguf(&gguf)?;
let mut model = load_model_auto(&gguf, CpuBackend::single_threaded(), None)?;
let mut sampler = Sampler::new(SamplerConfig::default());
let prompt = tokenizer.encode("Once upon a time", tokenizer.bos_id.is_some());
let (tokens, stats) = generate_tokens(&mut model, &mut sampler, &prompt, 64, tokenizer.eos_id, |t| {
    print!("{}", tokenizer.decode_token(t));
})?;
```
