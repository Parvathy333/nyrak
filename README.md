<p align="center">
  <img src="assets/nyrak-banner.svg" alt="Nyrak — Pure-Rust CPU Inference Framework" width="100%" />
</p>

<p align="center">
  <strong>A tiny, zero-dependency, hardware-aware CPU inference framework for open LLMs and SLMs.</strong><br/>
  Single ~1.15 MiB binary · Offline Web UI + OpenAI API + CLI + Rust library · Pure Rust <code>std</code> · Runtime <code>AVX2+FMA</code> SIMD.
</p>

<p align="center">
  <a href="https://github.com/Parvathy333/nyrak/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Parvathy333/nyrak/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://github.com/Parvathy333/nyrak/releases/latest"><img alt="Latest Release" src="https://img.shields.io/github/v/release/Parvathy333/nyrak?color=c9623b" /></a>
  <img alt="External Crates" src="https://img.shields.io/badge/external%20crates-0-22c55e" />
  <img alt="Tests" src="https://img.shields.io/badge/tests-66%20passed-22c55e" />
  <img alt="Platforms" src="https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20%7C%20macOS-38bdf8" />
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-64748b" /></a>
</p>

<p align="center">
  <a href="https://github.com/Parvathy333/nyrak/releases/latest"><strong>Download Latest Release</strong></a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#cli-reference">CLI Reference</a>
</p>

---

## Download & Run in 60 Seconds

No Python, no PyTorch, no Rust toolchain, and no external API keys required.

| Platform | Binary | Quick Start |
| :--- | :--- | :--- |
| **Windows (x86_64)** | [`nyrak-windows-x86_64.exe`](https://github.com/Parvathy333/nyrak/releases/latest) | **Double-click it** (auto-creates `models\` and opens your browser) |
| **Linux (x86_64)** | [`nyrak-linux-x86_64`](https://github.com/Parvathy333/nyrak/releases/latest) | `chmod +x nyrak-linux-x86_64 && ./nyrak-linux-x86_64` |
| **macOS (Apple Silicon)** | [`nyrak-macos-arm64`](https://github.com/Parvathy333/nyrak/releases/latest) | `chmod +x nyrak-macos-arm64 && ./nyrak-macos-arm64` |

1. Download the binary for your OS from **[Releases](https://github.com/Parvathy333/nyrak/releases/latest)**.
2. **Windows:** Double-click `nyrak-windows-x86_64.exe`. It automatically creates a `models` folder next to it, starts offline on an open `127.0.0.1` port (`8787`+), and **opens your browser** *(keep the small terminal window open while using Nyrak)*.
3. Drop any compatible open-weight **`.gguf`** model into that `models` folder and click **Refresh** in the UI.

> **First run on Windows:** Because open-source release builds are not code-signed yet, Windows SmartScreen may show *"Windows protected your PC"*. Click **More info → Run anyway** (you can verify the binary's integrity against **`SHA256SUMS.txt`** below).

> **Verify downloads (optional):** Every automated release includes **`SHA256SUMS.txt`**.
> - **Windows PowerShell:** `Get-FileHash .\nyrak-windows-x86_64.exe -Algorithm SHA256`
> - **Linux / macOS:** `sha256sum -c SHA256SUMS.txt` (or `shasum -a 256 <file>`)

---

## Screenshots

<p align="center">
  <img src="assets/nyrak-ui-preview.png" alt="Nyrak Offline Web UI — warm-charcoal workspace showing Models folder, System fit, Speed check, aligned stats strip, and prompt runner" width="100%" />
</p>

The built-in web UI runs **100% offline** (strictly bound to `127.0.0.1`, zero CDNs or tracking) and starts with a smooth slide-up welcome screen displaying your detected CPU/RAM snapshot. It provides four tabs — **Chat** (default, multi-turn SSE streaming, `localStorage` persistence, Regenerate, Clear, Export JSON/MD, system prompt, template selector including `grison`), **Raw Completion** (for base models like pre-SFT Grison), **Two-model test** (speculative decoding), and **Memory report** (showing both `Eval context (-c)` and `Trained context`) — plus a **Copy API snippet** modal for `/v1/chat/completions`, instant **Stop**, and simulated **Edge / Laptop / Desktop / Workstation** profiles.

---

## Why Nyrak?

Most inference engines either pull in large dependency trees or crash with out-of-memory errors when a model exceeds your machine's RAM. **Nyrak** is built as a single, self-contained **library + CLI + offline UI** that adapts automatically to both the **model** and the **host computer**:

- **Zero external crates** — pure Rust `std` only (`Cargo.toml` has no `[dependencies]` section).
- **Hardware-aware preflight (`nyrak doctor`)** — estimates exact weight + KV-cache + overhead footprint *before* allocating memory and reports `FITS_COMFORTABLY`, `TIGHT_FIT`, `TOO_LARGE_FOR_RAM`, or `UNSUPPORTED_ARCH`.
- **Runtime `AVX2 + FMA` SIMD** — integer `maddubs` kernels for `Q8_0`, `Q4_0`, `Q4_K`, and `Q6_K`, 8-wide FP32 dot products, and automatic portable scalar fallback on ARM / older x86 CPUs.
- **Exact greedy speculative decoding** — a small draft model proposes `gamma` tokens ahead while the target model verifies prefixes and resyncs KV caches on mismatch, guaranteeing **token-for-token identical** greedy output.
- **Built-in `autotune` & lock-free `SpinPool`** — probes thread counts on the host CPU to catch hybrid P/E-core slowdowns.
- **First-class `--json` telemetry** — machine-readable JSON output for `doctor`, `run`, and `speculate`.

---

## Supported Models & Quantization Formats

Nyrak reads `general.architecture` from GGUF metadata and dispatches automatically with zero manual flags.

| Category | Supported GGUF Identifiers | Key Architecture Features |
| :--- | :--- | :--- |
| **Llama / Mistral / SmolLM** | `llama`, `mistral`, `tinyllama`, `smollm`, `llama4` *(text)* | RMSNorm, SwiGLU, GQA, KV cache, optional SWA & MoE |
| **Qwen 2 / 2.5 / 3** | `qwen2`, `qwen2.5`, `qwen3` | NeoX RoPE, Q/K/V/O **biases** (`Qwen2`), per-head **Q/K RMSNorm** & custom `head_dim` (`Qwen3`) |
| **Google Gemma 1 / 2 / 3** | `gemma`, `gemma2`, `gemma3` *(text)* | `sqrt(dim)` emb scale, **GeGLU**, post-attn/post-FFN norms, **softcapping** (`Gemma2`), alternating **SWA**, Q/K norm & dual RoPE theta (`Gemma3`) |
| **Microsoft Phi-3 / Phi-4** | `phi3`, `phi4` | Fused `attn_qkv` + fused `[gate, up]` `ffn_up` slicing, **partial RoPE** (`rope.dimension_count`) |
| **Sparse MoE** | `mixtral`, `qwen2moe`, `qwen3moe` *(+ MoE layers in Llama-4/DeepSeek)* | Top-k softmax/sigmoid routing, 3D quantized `ffn_*_exps` slices, optional **shared experts** + `exp_probs_b` bias |
| **DeepSeek-V2 / V3 / R1** | `deepseek2` | **Multi-head Latent Attention (MLA)** with compact latent KV cache, leading dense blocks, MoE + auxiliary-loss-free routing |
| **GPT-family** | `gpt2`, `gpt` | LayerNorm (weight + bias), learned positional embeddings, combined QKV, exact `erf` GELU |
| **Direct quantized RAM** | `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K` *(AVX2 int8)* · `Q4_1`, `Q2_K`, `Q3_K`, `Q5_K`, `IQ4_XS` *(packed bytes)* | Kept compressed in RAM with zero FP32 bloat |
| **Decoded on load** | `F32`, `F16`, `BF16`, `Q5_0`, `Q5_1` | Validated and expanded cleanly |
| **Memory & KV cache** | Zero-copy `mmap` loader · `--kv-type f32 \| f16 \| q8_0` | `F16` = 2× less KV RAM, `Q8_0` = ~3.76× less KV RAM |
| **Quantizer CLI** | `nyrak quantize <in.gguf> <out.gguf> --type q8_0\|q4_0` | Shrinks `F32`/`F16` models (e.g., `Grison-50M`) while keeping norms in `F32` |
| **Tokenizers** | `SentencePiece`, `GPT-2 ByteLevel BPE` | Literal special tokens (`<\|im_end\|>`, `<\|eot_id\|>`, `<\|eos\|>`, `<\|pad\|>`, etc.) + multi-stop IDs |

> **Honest verification matrix:**
> - **Tested on real GGUF weights:** `stories15M-q4_0` / `q8_0` (CLI, `mmap`, `quantize`, `autotune --model`, Chat UI, OpenAI API, `F32`/`F16`/`Q8_0` KV), `tinyllama-1.1b-chat-v1.0.Q4_0` (`14.65 tok/s` on Ryzen 3 3250U), `qwen2.5-1.5b-instruct-q4_0` (`9.24 tok/s` on Ryzen 3 3250U), and `Grison-50M` (F32, 96–119 tok/s on Core 5 210H per user report).
> - **Verified via synthetic unit & end-to-end tests (`66` total):** `Qwen3`, `Gemma 1/2/3`, `Phi-3/4`, `Mixtral`/`Qwen-MoE`, `DeepSeek2 MLA`, `Q4_K`/`Q6_K`/`Q4_1`/`Q2_K`/`Q3_K`/`Q5_K`/`IQ4_XS` decoders, `Grison` chat template, `doctor` ctx capping & unknown-dtype byte sizing, and `--features vulkan` offload auto-fallback.
> - **Not yet implemented (deferred honestly until sample GGUFs are available):** `qwen35moe`, `lfm3`, and `dory2` (non-standard delta-net / short-conv / Gated DeltaProduct + AdaLN mixers), vision/audio `mmproj` encoders, and compiled GPU compute shaders.
> - **Optional GPU feature flag (`--features vulkan`):** `Cargo.toml` defines an opt-in zero-dep `vulkan` feature with loader discovery and hybrid offload planning (`src/backend/gpu.rs`) that automatically falls back to `CpuBackend` when no compiled SPIR-V shaders are bundled. CUDA/Vulkan validation on NVIDIA GPUs can be automated via free Google Colab / Kaggle T4 notebooks.

---

## Benchmarks

Measured on a baseline laptop (**12th Gen Intel Core i3-1215U, 8 GB RAM, CPU-only**, release build, **0 external crates**):

### Real-World Community Benchmarks (`HP 15s · AMD Ryzen 3 3250U · DDR4-2400 · CPU-only`)

| Model | Workload | Result | Notes |
| :--- | :--- | :--- | :--- |
| **`tinyllama-1.1b-chat-v1.0.Q4_0.gguf`** | 64–200 tok | **`14.65 tok/s`** burst / **`14.36 tok/s`** sustained (`4T = 43.1 GF/s`) | Matches `llama.cpp b13810` CPU (`14.64 / 14.84 tok/s`), up from `2.57 tok/s` |
| **`qwen2.5-1.5b-instruct-q4_0.gguf`** | CPU-only | **`9.24 tok/s`** | Works out of the box with auto `ChatML` framing & multi-stop tokens |

### Matrix-Vector Kernels (`nyrak bench`, Intel Core i3-1215U)

| Shape | FP32 (1T) | Q8_0 (1T) | Q4_0 (1T) | Q8_0 (4T SpinPool) | Q4_0 (4T SpinPool) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`1024 × 1024`** | `0.174 ms` (`12.06 GFLOP/s`) | `0.157 ms` (`13.40 GFLOP/s`) | `0.116 ms` (`18.08 GFLOP/s`) | **`0.027 ms` (`77.44 GFLOP/s`)** | **`0.033 ms` (`64.15 GFLOP/s`)** |
| **`4096 × 4096`** | `4.019 ms` (`8.35 GFLOP/s`) | `2.014 ms` (`16.66 GFLOP/s`) | `1.957 ms` (`17.14 GFLOP/s`) | **`1.050 ms` (`31.96 GFLOP/s`)** | **`0.568 ms` (`59.05 GFLOP/s`)** |
| **`32000 × 2048`** *(LM head)* | `17.096 ms` (`7.67 GFLOP/s`) | `6.697 ms` (`19.57 GFLOP/s`) | `4.321 ms` (`30.34 GFLOP/s`) | **`3.999 ms` (`32.78 GFLOP/s`)** | **`2.780 ms` (`47.14 GFLOP/s`)** |

### End-to-End Inference (`stories15M`, 60 tokens, greedy)

| Model | Weights in RAM | FP32 SIMD Baseline | Current (`int8 AVX2 + SpinPool`) | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| **`stories15M-q8_0.gguf` (1T)** | `26.20 MiB` | `203.86 tok/s` (`0.29 s`) | **`408.22 tok/s` (`0.15 s`)** | **2.00× faster** |
| **`stories15M-q4_0.gguf` (1T)** | `18.95 MiB` | `228.14 tok/s` (`0.26 s`) | **`381.64 tok/s` (`0.16 s`)** | **1.67× faster** |
| **`stories15M-q4_0.gguf` (4T)** | `18.95 MiB` | `228.14 tok/s` (`0.26 s`) | **`649.50 tok/s` (`0.09 s`)** | **2.85× faster** |

### Speculative Decoding (`stories15M-q4_0` → `stories15M-q8_0`, `gamma = 4`)
- **Accepted drafts:** `45 / 62` (**`72.6%`**)
- **Correctness:** Token-for-token identical to running the target model alone with greedy decoding.

---

## Architecture

```mermaid
flowchart LR
    F["GGUF v2/v3 File<br/>(F32 · F16 · Q8_0 · Q4_0 · Q4_K · Q6_K)"] --> G["Streaming GGUF Loader<br/>src/gguf.rs"]
    G --> D["Preflight Doctor<br/>RAM + KV Cache Check"]
    G --> R["Auto-Adapting Registry<br/>src/registry.rs"]
    G --> T["BPE Tokenizer<br/>src/tokenizer.rs"]
    R --> L["LlamaModel<br/>RMSNorm · SwiGLU · RoPE · GQA"]
    R --> P["GptModel<br/>LayerNorm · Learned Pos · Exact GELU"]
    L --> B["Backend Trait<br/>AVX2+FMA SIMD / Scalar Fallback"]
    P --> B
    B --> S["Sampler / Speculative Engine<br/>src/sampler.rs · src/speculate.rs"]
    S --> O["Offline Web UI · CLI · --json Telemetry"]
```

---

## Quick Start

### Build from Source
```bash
git clone https://github.com/Parvathy333/nyrak.git
cd nyrak
cargo test --locked
cargo build --release --locked
```

### CLI Reference
```bash
# Launch the offline Web UI (loopback-only at http://127.0.0.1:8787/)
nyrak ui --port 8787 --models ./models -c 4096

# Enable phone-over-Wi-Fi + OpenAI-compatible API (/v1/chat/completions, /v1/models)
nyrak ui --host 0.0.0.0 --port 8787 --models ./models --api-key mysecret -c 4096

# Show host CPU, SIMD kernel, and memory capabilities
nyrak info

# Inspect & preflight any GGUF model before loading
nyrak inspect path/to/model.gguf
nyrak doctor  path/to/model.gguf
nyrak doctor  path/to/model.gguf --json

# Streaming generation (auto-detects architecture, RoPE, quant & chat template)
nyrak run path/to/model.gguf -p "Hello!" --chat -c 4096 --kv-type q8_0 -n 128 --temp 0.7 --repeat-penalty 1.1 --threads 4
nyrak run path/to/model.gguf -p "Once upon a time" -n 60 --temp 0.0 --threads 4 --json

# Shrink an F32 / F16 GGUF model to Q8_0 or Q4_0 (keeps norms/biases in F32)
nyrak quantize models/grison-50m.gguf models/grison-50m-q8_0.gguf --type q8_0

# Interactive multi-turn chat REPL (auto chat template + multi-stop tokens)
nyrak chat path/to/model.gguf -c 4096 --kv-type f16 -n 128 --temp 0.7 --threads 4

# Exact greedy speculative decoding (draft + target sharing the same tokenizer)
nyrak speculate draft.gguf target.gguf -p "Once upon a time" -n 60 --gamma 4 --threads 4 --json

# Model-aware thread autotuning (recommended on hybrid P/E-core CPUs) & micro-benchmarks
nyrak autotune --model path/to/model.gguf
nyrak bench
```

### Packaging Companion Bundle (`Grison-50M` Example)
```text
grison-bundle/
├── nyrak.exe                 # Double-click to launch offline Chat UI
└── models/
    └── grison-50m.gguf       # Or quantized via `nyrak quantize --type q8_0`
```
- **Base completion (pre-SFT):** Use the **Raw Completion** tab (or `nyrak run --template raw`).
- **SFT chat:** Select **`grison`** in the Chat template dropdown (`<|user|>question<|assistant|>answer<|eos|>`, no newlines, no `</s>`).
- **Tune threads once:** Run `nyrak autotune --model models/grison-50m.gguf` to pick the fastest core count on hybrid P/E-core laptops.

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
.github/
├── workflows/
│   ├── ci.yml                # Cross-platform CI (Linux, Windows, macOS)
│   └── release.yml           # Automated multi-OS release builds + SHA256SUMS.txt
└── ISSUE_TEMPLATE/           # Bug report & feature request forms
assets/
├── nyrak-banner.svg          # Hero banner
└── nyrak-ui-preview.png      # Real offline Web UI screenshot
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
├── chat.rs                   # Built-in chat templates (ChatML, Llama3, Zephyr, Gemma, Phi3)
├── deepseek.rs               # DeepSeek-V2/V3/R1 MLA + dense/MoE runtime
├── llama.rs                  # Unified modern decoder (Llama/Qwen2-3/Gemma1-3/Phi3-4/MoE)
├── gpt.rs                    # GPT-family runtime + LayerNorm + learned pos + exact GELU
├── registry.rs               # Auto-adapting GGUF architecture dispatcher
├── generate.rs               # Streaming generation loop (skips prefill LM head & trailing step)
├── speculate.rs              # Exact greedy speculative decoding + KV resync
├── doctor.rs                 # Host RAM/CPU detection + preflight fit report + JSON
├── server.rs                 # Loopback-only HTTP/SSE server with model caching & path guards
├── ui.html                   # Embedded offline web UI (warm-charcoal theme + intro screen)
├── lib.rs                    # Public library API
└── main.rs                   # CLI entry point
tests/                        # 66 unit & integration tests across 15 test files
CONTRIBUTING.md               # Contribution guidelines
SECURITY.md                   # Local trust boundary & security reporting
LICENSE                       # MIT License
```

---

## Current Limitations & Roadmap

- **CPU-only today** — no CUDA, Metal, or Vulkan GPU backend yet.
- **macOS RAM detection** — Windows (`GlobalMemoryStatusEx`) and Linux (`/proc/meminfo`) are supported; macOS currently reports memory as unknown in `doctor` (still runs models normally).
- **Next explorations** — verifying `Q4_K` / `Q6_K` on real large checkpoints, ARM64 NEON SIMD kernels, macOS `sysctl` RAM detection, and additional GGUF architectures.

---

## Contributing, Security & License

- Found a bug or benchmark result to share? Open an [Issue](https://github.com/Parvathy333/nyrak/issues/new/choose).
- Want to contribute? Read [CONTRIBUTING.md](CONTRIBUTING.md) first (please keep **zero external crates**).
- Security model & reporting: see [SECURITY.md](SECURITY.md).
- Released under the [MIT License](LICENSE).

<p align="center">
  Built with pure Rust <code>std</code> · <strong>0 external crates</strong> · <strong>52/52 tests passing</strong> · Windows · Linux · macOS
</p>
