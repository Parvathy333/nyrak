<p align="center">
  <img src="assets/nyrak-banner.svg" alt="Nyrak — Pure-Rust CPU Inference Framework" width="100%" />
</p>

<p align="center">
  <strong>A tiny, zero-dependency, hardware-aware CPU inference framework for open LLMs and SLMs.</strong><br/>
  Single ~1.59 MiB binary · Clickable TUI + OpenAI API + optional Web UI + CLI + Rust library · Pure Rust <code>std</code> · Runtime <code>AVX2+FMA+F16C</code> SIMD.
</p>

<p align="center">
  <a href="https://github.com/Parvathy333/nyrak/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Parvathy333/nyrak/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://github.com/Parvathy333/nyrak/releases/latest"><img alt="Latest Release" src="https://img.shields.io/github/v/release/Parvathy333/nyrak?color=c9623b" /></a>
  <img alt="External Crates" src="https://img.shields.io/badge/external%20crates-0-22c55e" />
  <img alt="Tests" src="https://img.shields.io/badge/tests-70%20passed-22c55e" />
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
| **Windows (x86_64)** | [`nyrak-windows-x86_64.exe`](https://github.com/Parvathy333/nyrak/releases/latest) | **Double-click it** (opens clickable TUI; use `nyrak ui` for browser UI) |
| **Linux (x86_64)** | [`nyrak-linux-x86_64`](https://github.com/Parvathy333/nyrak/releases/latest) | `chmod +x nyrak-linux-x86_64 && ./nyrak-linux-x86_64` |
| **macOS (Apple Silicon)** | [`nyrak-macos-arm64`](https://github.com/Parvathy333/nyrak/releases/latest) | `chmod +x nyrak-macos-arm64 && ./nyrak-macos-arm64` |

1. Download the binary for your OS from **[Releases](https://github.com/Parvathy333/nyrak/releases/latest)**.
2. **Default launch (`nyrak` / `nyrak tui`):** Opens the lightweight clickable pure-Rust terminal UI (live token streaming, working `[Stop]` / `Esc` / `Ctrl+C` cancel, mouse + keyboard, model sidebar, collapsible `<think>...</think>` toggle, live `tok/s` & `pp tok/s`, and clickable chips for `-c`, `kv_type`, `threads`, `temp`, `top_p`, `top_k`, `repeat_penalty`, and chat template).
3. **Optional browser UI / API server:** Run `nyrak serve --port 8787 --models ./models --kv-type q8_0` (or `nyrak ui` to auto-open your browser on `127.0.0.1:8787`).
4. Drop any compatible open-weight **`.gguf`** model into your `models` folder.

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
| **Liquid AI LFM 2 / 2.5** | `lfm2`, `lfm2moe` | Hybrid per-layer `attention.head_count_kv` (`0` = `shortconv` ring buffer, `>0` = GQA attn), `token_embd_norm.weight` fallback, sigmoid MoE gating + `exp_probs_b` bias |
| **DeepSeek-V2 / V3 / R1** | `deepseek2` | **Multi-head Latent Attention (MLA)** with compact latent KV cache, leading dense blocks, MoE + auxiliary-loss-free routing |
| **GPT-family** | `gpt2`, `gpt` | LayerNorm (weight + bias), learned positional embeddings, combined QKV, exact `erf` GELU |
| **Direct quantized RAM** | `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K` *(AVX2 int8)* · `Q4_1`, `Q2_K`, `Q3_K`, `Q5_K`, `IQ4_XS` *(zero-copy `mmap` packed bytes)* | Kept compressed in RAM with zero FP32 bloat |
| **Decoded on load** | `F32`, `F16`, `BF16`, `Q5_0`, `Q5_1` | Validated and expanded cleanly |
| **Memory & KV cache** | Zero-copy `mmap` loader · `--kv-type f32 \| f16 \| q8_0` | Online-softmax (Flash-style) attention with runtime `F16C` (`_mm256_cvtph_ps`) & AVX2 `Q8_0` KV dots (`F16` = 2× less, `Q8_0` = ~3.76× less KV RAM) |
| **Quantizer CLI** | `nyrak quantize <in.gguf> <out.gguf> --type q8_0\|q4_0` | Shrinks `F32`/`F16` models (e.g., `Grison-50M`) while keeping norms in `F32` |
| **Tokenizers** | `SentencePiece`, `GPT-2 ByteLevel BPE` | Streaming `Utf8StreamDecoder`, literal special tokens (`<\|im_end\|>`, `<\|eot_id\|>`, `<\|eos\|>`, `<\|pad\|>`, etc.), `add_bos_token`, and `tokenizer.ggml.pre` (`lfm2`/`qwen2`/`llama3`/`gpt2`) |

> **Honest verification matrix:**
> - **Tested on real GGUF weights:** `stories15M-q4_0` / `q8_0` (CLI, `mmap`, `quantize`, `autotune --model`, `serve`/OpenAI API, `F32`/`F16`/`Q8_0` KV), `tinyllama-1.1b-chat-v1.0.Q4_0` (`14.65 tok/s` on Ryzen 3 3250U), `qwen2.5-1.5b-instruct-q4_0` (`9.24 tok/s` on Ryzen 3 3250U), and `Grison-50M` (F32, 96–119 tok/s on Core 5 210H per user report).
> - **Verified via synthetic unit & end-to-end tests (`70` total, plus `--features vulkan` check):** `lfm2moe` / `shortconv` + per-layer `head_count_kv` doctor/runtime sizing, `Utf8StreamDecoder` split multi-byte GPT-2 BPE reassembly, integer-pair `encode_gpt2` merges + `lfm2`/`llama3` digit pre-tokenization, `add_bos_token=false`, chunked prefill cancellation, TUI helpers (`parse_sgr_mouse`, `filter_think_blocks`), `Qwen3`, `Gemma 1/2/3`, `Phi-3/4`, `Mixtral`/`Qwen-MoE`, `DeepSeek2 MLA`, `Q4_K`/`Q6_K`/`Q4_1`/`Q2_K`/`Q3_K`/`Q5_K`/`IQ4_XS` decoders, `Grison` chat template, `doctor` ctx capping & unknown-dtype byte sizing, and `--features vulkan` offload auto-fallback.
> - **Not yet verified / deferred honestly:** real `LFM2.5-8B-A1B-Q4_K_M.gguf` parity testing vs `llama.cpp` (model file not present on this 8 GB dev laptop), `qwen35moe` / `lfm3` / `dory2`, raw on-disk 18B/34B/144B/210B zero-copy `Q4_0`/`Q8_0`/`Q4_K`/`Q6_K` views (`ExtQuantMatrix` already uses zero-copy `mmap`), integer `maddubs` kernels inside `quants_ext.rs`, 4-row `Q4_K`/`Q6_K` tiling, group-by-expert MoE prefill batching, `4xB` prefill register blocking, vision/audio `mmproj` encoders, and compiled GPU compute shaders.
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

| Shape | FP32 (1T) | Q8_0 (1T) | Q4_0 (1T, `vpdpbusd`) | Q8_0 (4T SpinPool) | Q4_0 (4T, `vpdpbusd`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`1024 × 1024`** | `0.095 ms` (`22.00 GFLOP/s`) | `0.104 ms` (`20.10 GFLOP/s`) | **`0.087 ms` (`24.21 GFLOP/s`)** | **`0.027 ms` (`76.31 GFLOP/s`)** | `0.045 ms` (`46.96 GFLOP/s`) |
| **`4096 × 4096`** | `5.538 ms` (`6.06 GFLOP/s`) | `1.875 ms` (`17.89 GFLOP/s`) | **`1.563 ms` (`21.47 GFLOP/s`)** | `0.737 ms` (`45.55 GFLOP/s`) | **`0.447 ms` (`75.03 GFLOP/s`)** |
| **`32000 × 2048`** *(LM head)* | `24.152 ms` (`5.43 GFLOP/s`) | `9.902 ms` (`13.24 GFLOP/s`) | **`6.840 ms` (`19.16 GFLOP/s`)** | `4.284 ms` (`30.59 GFLOP/s`) | **`2.812 ms` (`46.61 GFLOP/s`)** |

### End-to-End Inference (`stories15M`, 4T, latest release build)

| Model | Workload | Weights in RAM | Prefill (`pp tok/s`) | Decode (`tg tok/s`) |
| :--- | :--- | :--- | :--- | :--- |
| **`stories15M-q4_0.gguf` (`kv=f32`)** | 71-tok prompt, 16 tok | `18.95 MiB` | **`4,447.8 tok/s`** | **`1,250.9 tok/s`** |
| **`stories15M-q4_0.gguf` (`kv=f16`)** | 71-tok prompt, 16 tok | `18.95 MiB` | **`4,348.7 tok/s`** | **`1,374.4 tok/s`** *(F16C)* |
| **`stories15M-q4_0.gguf` (`kv=q8_0`)** | 71-tok prompt, 16 tok | `18.95 MiB` | **`3,594.4 tok/s`** | **`1,355.2 tok/s`** |
| **`stories15M-q4_0.gguf` (`kv=f32`)** | 5-tok prompt, 64 tok | `18.95 MiB` | **`2,593.4 tok/s`** | **`1,200.8 tok/s`** |
| **`stories15M-q8_0.gguf` (`kv=f32`)** | 5-tok prompt, 64 tok | `26.20 MiB` | **`2,839.1 tok/s`** | **`985.2 tok/s`** |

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
# Launch the default clickable pure-Rust TUI (mouse + keyboard)
nyrak
nyrak tui --models ./models

# Start the HTTP / OpenAI-compatible API server (loopback-only at http://127.0.0.1:8787/)
nyrak serve --port 8787 --models ./models -c 4096 --kv-type q8_0

# Optional browser Web UI (auto-opens browser) or phone-over-Wi-Fi LAN server
nyrak ui --port 8787 --models ./models -c 4096 --kv-type q8_0
nyrak serve --host 0.0.0.0 --port 8787 --models ./models --api-key mysecret -c 4096 --kv-type q8_0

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
├── tui.rs                    # Clickable pure-Rust terminal UI (SGR mouse + <think> toggle)
├── ui.html                   # Embedded offline web UI (optional via `nyrak ui`)
├── lib.rs                    # Public library API
└── main.rs                   # CLI entry point
tests/                        # 70 unit & integration tests across 16 test files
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
  Built with pure Rust <code>std</code> · <strong>0 external crates</strong> · <strong>70/70 tests passing</strong> · Windows · Linux · macOS
</p>
