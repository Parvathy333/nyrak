# Contributing to Nyrak

Thanks for wanting to help improve **Nyrak**!

## Core Principle
Nyrak keeps **zero external crates** — pure Rust `std` only. Please do not add dependencies to `Cargo.toml`.

## Local Setup
```powershell
git clone https://github.com/Parvathy333/nyrak.git
cd nyrak
cargo test --locked
cargo test --release --locked
cargo build --release --locked
```

## Helpful Areas to Contribute
- Testing **`Q4_K` / `Q6_K`** inference against real on-disk checkpoints (e.g., `TinyLlama-1.1B-Q4_K_M.gguf`, `Qwen2-0.5B-Q4_K_M.gguf`).
- Adding macOS RAM detection in `src/doctor.rs` (currently Windows `GlobalMemoryStatusEx` and Linux `/proc/meminfo` are implemented).
- Adding NEON / ARM64 SIMD kernels in `src/backend/simd.rs`.
- Reporting benchmark numbers and `nyrak info` output across different CPUs.

## Pull Request Checklist
1. Keep changes focused and small.
2. Add unit or regression tests for bug fixes and new kernels.
3. Confirm `cargo test --locked` and `cargo test --release --locked` pass with zero warnings.
4. Do **not** commit model files (`.gguf`, `.pt`), build outputs (`target/`), or temporary logs.
5. Open a PR describing **what changed**, **how you tested it**, and (for perf PRs) before/after `nyrak bench` numbers.
