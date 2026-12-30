<p align="center">
  <img src="assets/nyrak-banner.svg" alt="Nyrak — Pure-Rust CPU Inference Framework" width="100%" />
</p>

<p align="center">
  <strong>A portable, zero-dependency, hardware-aware CPU inference framework for LLMs and SLMs.</strong><br/>
  Pure Rust <code>std</code> · Runtime <code>AVX2+FMA</code> SIMD · Speculative Decoding · Zero Python, zero PyTorch, zero external crates.
</p>

<p align="center">
  <img alt="Rust 2021" src="https://img.shields.io/badge/Rust-2021-orange?logo=rust&logoColor=white" />
  <img alt="External Crates" src="https://img.shields.io/badge/external%20crates-0-22c55e" />
  <img alt="Version" src="https://img.shields.io/badge/release-v0.2.1-c9623b" />
  <img alt="Binary Size" src="https://img.shields.io/badge/binary-811.5%20KiB%20(with%20UI)-38bdf8" />
  <img alt="Tests" src="https://img.shields.io/badge/tests-36%20passed-22c55e" />
  <img alt="SIMD" src="https://img.shields.io/badge/SIMD-AVX2%2BFMA%20int8-a855f7" />
  <img alt="License" src="https://img.shields.io/badge/license-MIT-64748b" />
</p>

---

## Why Nyrak?

Most inference engines either pull in giant dependency trees or crash with out-of-memory errors when you point them at a model that doesn't fit your machine. **Nyrak** is designed as a tiny, self-contained **library + CLI framework** that adapts automatically to both the **model** and the **host hardware** — from an 8 GB laptop to a high-core workstation.

> **0 external crates · 811.5 KiB release binary (with embedded offline UI) · GGUF v2/v3 · Direct `Q8_0`, `Q4_0`, `Q4_K` & `Q6_K` execution · Exact greedy speculative decoding**

---

## Key Features

- **Runtime-Detected `AVX2 + FMA` SIMD Kernels** — 8-wide vectorized dot products for `FP32`, `Q8_0`, and `Q4_0` (unpacking INT8 and 4-bit nibbles directly inside 256-bit registers) with automatic safe scalar fallback on ARM / older x86 / WASM CPUs.
- **Direct Quantized RAM Storage & Wide GGUF Support** — safe streaming GGUF v2/v3 parser with strict magic, alignment, overflow, and bounds validation. Keeps **`Q8_0`**, **`Q4_0`**, **`Q4_K`**, and **`Q6_K`** compressed in RAM with dedicated AVX2+FMA integer kernels, and decodes **`F32`**, IEEE **`F16`**, **`Q5_0`**, and **`Q5_1`** tensors.
- **Auto-Adapting Multi-Architecture Registry** — `load_model_auto()` reads `general.architecture` from GGUF metadata and dispatches cleanly with zero manual flags:
  - **`LlamaModel`**: `llama`, `mistral`, `tinyllama`, `smollm`, `qwen2`, `qwen3` (RMSNorm, SwiGLU, GQA, KV cache, auto-selected `interleaved` or `neox` RoPE).
  - **`GptModel`**: `gpt2`, `gpt` (LayerNorm with weight + bias, learned positional embeddings, combined QKV, exact `erf`-based GELU, KV cache).
- **Exact Greedy Speculative Decoding** — draft model proposes `gamma` tokens ahead; target model verifies each prefix, resyncs KV caches on mismatch, guarantees **token-for-token identical** output to target-only decoding, and reports acceptance rate + timing.
- **Offline Web UI (`nyrak ui`)** — calm warm-charcoal interface with a smooth slide-up welcome screen, larger readable typography, live streaming tokens, hardware profile simulator (`Edge` / `Laptop` / `Desktop` / `Workstation`), two-model speculative runner, CPU speed check, and `Memory report` with copyable JSON — served strictly on `127.0.0.1` with zero external CDN dependencies.
- **Preflight `nyrak doctor`** — checks host RAM (Windows `GlobalMemoryStatusEx` / Linux `/proc/meminfo`) and logical threads against the model's exact weight + KV-cache footprint and prints `FITS_COMFORTABLY` / `TIGHT_FIT` / `TOO_LARGE_FOR_RAM` / `UNSUPPORTED_ARCH` **before** allocation.
- **Built-in `nyrak autotune` & Persistent Thread Pool** — probes thread counts directly on the host CPU (catching hybrid P/E-core slowdowns) and ships a zero-dependency reusable `ThreadPool`.
- **First-Class `--json` Telemetry** — structured machine-readable JSON on `doctor`, `run`, and `speculate` for eval harnesses, CI pipelines, dashboards, and tool embedding.
- **Pure-Rust BPE Tokenizer & Sampler** — score-based BPE from `tokenizer.ggml.*` metadata (`▁` spacing + `<0xXX>` byte fallback) + greedy, `temperature`, `top-k`, and `top-p` with deterministic xorshift64 PRNG.

---

## Benchmarks

Measured on a baseline laptop (**12th Gen Intel Core i3-1215U, 8 GB RAM, CPU-only**, release build, **0 external crates**):

### `AVX2 + FMA` Integer `maddubs` + Lock-Free `SpinPool` (`nyrak bench`)

| Shape | FP32 (1T) | Q8_0 (1T) | Q4_0 (1T) | Q8_0 (4T SpinPool) | Q4_0 (4T SpinPool) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`1024 × 1024`** | `0.174 ms` (`12.06 GFLOP/s`) | `0.157 ms` (`13.40 GFLOP/s`) | `0.116 ms` (`18.08 GFLOP/s`) | **`0.027 ms` (`77.44 GFLOP/s`)** | **`0.033 ms` (`64.15 GFLOP/s`)** |
| **`4096 × 4096`** | `4.019 ms` (`8.35 GFLOP/s`) | `2.014 ms` (`16.66 GFLOP/s`) | `1.957 ms` (`17.14 GFLOP/s`) | **`1.050 ms` (`31.96 GFLOP/s`)** | **`0.568 ms` (`59.05 GFLOP/s`)** |
| **`32000 × 2048`** *(LM head)* | `17.096 ms` (`7.67 GFLOP/s`) | `6.697 ms` (`19.57 GFLOP/s`) | `4.321 ms` (`30.34 GFLOP/s`) | **`3.999 ms` (`32.78 GFLOP/s`)** | **`2.780 ms` (`47.14 GFLOP/s`)** |

### End-to-End Real Model Inference (`stories15M`, 60 tokens, greedy)

| Model | Weights in RAM | v0.1.0 (FP32 SIMD) | Current (`int8 AVX2 + SpinPool`) | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| **`stories15M-q8_0.gguf` (1T)** | `26.20 MiB` | `203.86 tok/s` (`0.29 s`) | **`408.22 tok/s` (`0.15 s`)** | **2.00× faster** |
| **`stories15M-q4_0.gguf` (1T)** | `18.95 MiB` | `228.14 tok/s` (`0.26 s`) | **`381.64 tok/s` (`0.16 s`)** | **1.67× faster** |
| **`stories15M-q4_0.gguf` (4T)** | `18.95 MiB` | `228.14 tok/s` (`0.26 s`) | **`649.50 tok/s` (`0.09 s`)** | **2.85× faster** |

### Speculative Decoding Verification (`stories15M-q4_0` → `stories15M-q8_0`, `gamma = 4`)
- **Accepted drafts:** `45 / 62` (**`72.6%`**)
- **Output:** Token-for-token identical to running the target model alone with greedy decoding.

---

## Architecture

```mermaid
flowchart LR
    F["GGUF v2/v3 File<br/>(F32 · F16 · Q8_0 · Q4_0 · Q4_K · Q6_K)"] --> G["Safe GGUF Loader<br/>src/gguf.rs"]
    G --> D["Preflight Doctor<br/>RAM + KV Cache Check"]
    G --> R["Auto-Adapting Registry<br/>src/registry.rs"]
    G --> T["BPE Tokenizer<br/>src/tokenizer.rs"]
    R --> L["LlamaModel<br/>RMSNorm · SwiGLU · RoPE · GQA"]
    R --> P["GptModel<br/>LayerNorm · Learned Pos · Exact GELU"]
    L --> B["Backend Trait<br/>AVX2+FMA SIMD / Scalar Fallback"]
    P --> B
    B --> S["Sampler / Speculative Engine<br/>src/sampler.rs · src/speculate.rs"]
    S --> O["Streaming CLI · REPL · --json Telemetry"]
```

---

## Quick Start

### Option 1 — Download Prebuilt Binary (No Rust Required)
Download `nyrak-windows-x86_64.exe` from the [Releases](https://github.com/Parvathy333/nyrak/releases) page, drop any compatible `.gguf` model into a `models` folder next to it, and run:
```powershell
.\nyrak-windows-x86_64.exe ui --port 8787 --models .\models
```
Then open **http://127.0.0.1:8787/** in your browser.

### Option 2 — Build & Test from Source
```powershell
git clone https://github.com/Parvathy333/nyrak.git
cd nyrak
cargo test --locked --offline
cargo build --release --locked --offline
```

### CLI Commands
```powershell
# Launch the offline Nyrak Studio Web UI (loopback-only at http://127.0.0.1:8787/)
.\target\release\nyrak.exe ui --port 8787 --models .\models

# Runtime capabilities & host hardware snapshot
.\target\release\nyrak.exe info

# Inspect & preflight any GGUF model before loading
.\target\release\nyrak.exe inspect path\to\model.gguf
.\target\release\nyrak.exe doctor  path\to\model.gguf
.\target\release\nyrak.exe doctor  path\to\model.gguf --json

# One-shot streaming generation (auto-detects architecture, RoPE & quant)
.\target\release\nyrak.exe run path\to\model.gguf -p "Once upon a time" -n 60 --temp 0.0
.\target\release\nyrak.exe run path\to\model.gguf -p "Once upon a time" -n 60 --json

# Interactive REPL (loads the model once)
.\target\release\nyrak.exe chat path\to\model.gguf -n 80 --temp 0.7

# Exact greedy speculative decoding (draft + target sharing the same tokenizer)
.\target\release\nyrak.exe speculate path\to\draft.gguf path\to\target.gguf -p "Once upon a time" -n 60 --gamma 4 --json

# Host CPU thread autotuning & micro-benchmarks
.\target\release\nyrak.exe autotune
.\target\release\nyrak.exe bench
```

### Embed as a Rust Library
```rust
use nyrak::{
    generate_tokens, load_model_auto, CpuBackend, GgufFile, Sampler, SamplerConfig, Tokenizer,
};

let gguf = GgufFile::load("model.gguf")?;
let tokenizer = Tokenizer::from_gguf(&gguf)?;
let mut model = load_model_auto(&gguf, CpuBackend::single_threaded(), None)?;
let mut sampler = Sampler::new(SamplerConfig::default());

let prompt = tokenizer.encode("Once upon a time", tokenizer.bos_id.is_some());
let (_tokens, stats) =
    generate_tokens(&mut model, &mut sampler, &prompt, 64, tokenizer.eos_id, |t| {
        print!("{}", tokenizer.decode_token(t));
    })?;
println!("\n{:.2} tok/s", stats.tokens_per_sec());
```

---

## Project Structure

```text
assets/
└── nyrak-banner.svg          # Hero banner
src/
├── adapt.rs                  # Hardware profile detection, simulation & adaptation planner
├── error.rs                  # Unified NyrakError type
├── tensor.rs                 # Checked contiguous Tensor / TensorView / TensorViewMut
├── quant.rs                  # Q8_0, Q4_0, Q4_K & Q6_K quantized matrices + tiled matvec
├── model.rs                  # Architecture, ModelConfig & Model trait
├── backend/
│   ├── mod.rs                # Backend trait
│   ├── cpu.rs                # Safe CPU math kernels (norm, activations, RoPE, GQA, SpinPool)
│   ├── simd.rs               # Runtime AVX2+FMA int8 maddubs & FP32 kernels + scalar fallback
│   └── pool.rs               # Lock-free SpinPool + panic-safe ThreadPool
├── gguf.rs                   # Streaming GGUF v2/v3 parser (F32/F16/Q8_0/Q4_0/Q5_0/Q5_1/Q4_K/Q6_K)
├── tokenizer.rs              # SentencePiece + GPT-2 ByteLevel BPE tokenizer
├── sampler.rs                # Greedy, temperature, top-k, top-p + NaN guards + xorshift64 PRNG
├── llama.rs                  # Llama-family runtime + KV cache + interleaved/NeoX RoPE
├── gpt.rs                    # GPT-family runtime + LayerNorm + learned pos + exact GELU
├── registry.rs               # Auto-adapting GGUF architecture dispatcher
├── generate.rs               # Streaming generation loop (skips prefill LM head & trailing step)
├── speculate.rs              # Exact greedy speculative decoding + KV resync
├── doctor.rs                 # Host RAM/CPU detection + preflight fit report + JSON
├── server.rs                 # Loopback-only HTTP/SSE server with model caching & path guards
├── ui.html                   # Embedded offline web UI (warm-charcoal theme + intro screen)
├── lib.rs                    # Public library API
└── main.rs                   # CLI: ui · info · inspect · doctor · run · speculate · chat · autotune · bench
tests/
├── core_tests.rs             # Math kernels & shape validation (10 tests)
├── gguf_tests.rs             # GGUF v2/v3 parsing & safety checks (3 tests)
├── e2e_tests.rs              # Tokenizer, GPT-2 BPE, sampler, Llama & registry (6 tests)
├── framework_tests.rs        # Q4_0, GptModel & auto-dispatch registry (3 tests)
├── doctor_pool_tests.rs      # Preflight doctor, JSON & thread pool (3 tests)
├── speculate_tests.rs        # SIMD equivalence & exact speculative decoding (2 tests)
├── phase1_perf_tests.rs      # int8 AVX2, Q4_K/Q6_K, SpinPool & safety regressions (6 tests)
└── studio_tests.rs           # Adaptation scaling, path guard & JSON parser (3 tests)
```

---

## Current Scope & Future Directions

- **CPU-only today** (no CUDA / Vulkan / GPU backend yet).
- **Direct quantized runtime storage** covers `Q8_0`, `Q4_0`, `Q4_K`, and `Q6_K` (note: `Q4_K` and `Q6_K` kernels are verified by unit tests against scalar reference math and have not yet been tested against an on-disk `Q4_K_M` GGUF locally). `Q5_0` and `Q5_1` decode cleanly to FP32 on load.
- Planned next explorations: verifying `Q4_K`/`Q6_K` on real large GGUF checkpoints, additional GGUF architectures, and optional GPU backends.

---

<p align="center">
  Built with pure Rust <code>std</code> · <strong>0 external crates</strong> · <strong>811.5 KiB</strong> · <strong>36/36 tests passing</strong>
</p>
