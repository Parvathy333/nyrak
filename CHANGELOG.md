# Changelog

All notable changes to **Nyrak** are documented in this file.

## [0.2.3] — 2026-12-30
### Fixed
- **Double-clicking the downloaded executable now launches Nyrak immediately.** Running `nyrak` with no arguments previously printed CLI help text and closed instantly. It now creates a `models/` folder next to the executable, picks the first open localhost port (`8787..=8819`), opens your default browser automatically to the offline web UI, and stays running with clear status output (pausing on errors instead of flashing closed).
- Added optional `--open` flag to `nyrak ui`.

## [0.2.2] — 2026-12-30
### Added
- Cross-platform GitHub Actions CI (`ubuntu-latest`, `windows-latest`, `macos-latest`) testing debug and release builds on every push and pull request.
- Automated tagged release workflow publishing `nyrak-windows-x86_64.exe`, `nyrak-linux-x86_64`, `nyrak-macos-arm64`, and `SHA256SUMS.txt`.
- Real UI preview screenshot (`assets/nyrak-ui-preview.png`) in `README.md`.
- Standard open-source documentation: `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, and GitHub issue templates.
- Download-first quick start guide, supported model/format matrix, and checksum verification instructions.

## [0.2.1] — 2026-12-30
### Changed
- Redesigned embedded offline UI (`src/ui.html`) with a calm warm-charcoal palette, larger readable typography, and a smooth slide-up welcome screen.
- Fixed placeholder indentation caused by `white-space: pre-wrap` on empty output boxes; empty placeholders now sit cleanly centered.
- Realigned the two-column workspace so both columns end flush at the same height, made the top header sticky and flush with the grid, and locked background scroll while the welcome screen is open.
- Reordered the sidebar by workflow (**Models folder** → **System fit** → **Speed check**) and clarified the RAM bar (`used` / `free` matching the fill bar).
- Added a 4-cell aligned stat strip (`MODEL | SPEED | MEMORY | OUTPUT`) and fixed tab-bar scrollbar and `480px` narrow-viewport overflow issues.

## [0.2.0] — 2026-12-30
### Added
- Embedded offline web UI (`nyrak ui` / `nyrak serve`) bound strictly to `127.0.0.1` with SSE token streaming, adaptive hardware profile simulator (`Edge` / `Laptop` / `Desktop` / `Workstation`), two-model speculative runner, CPU autotuner, and `Memory report` with `Copy JSON`.
- Direct quantized RAM storage and integer `AVX2+FMA` (`_mm256_maddubs_epi16`) kernels for `Q8_0`, `Q4_0`, `Q4_K`, and `Q6_K`, plus lock-free persistent `SpinPool`.
- Streaming `BufReader` GGUF header parsing with safety caps and checked tensor size calculations.
- `--threads <N>` flag on `run`, `chat`, and `speculate`, plus MIT `LICENSE`.

### Fixed
- `SpinPool` panic/concurrency safety, `LlamaModel` dimension/element validation, `GptModel` positional embedding bounds, `Sampler` NaN/near-zero temperature guards, and `generate_speculative` prompt overflow handling.
- Prefill optimization skipping unused LM-head projections.

## [0.1.0] — 2026-12-28
### Added
- Initial zero-dependency pure-Rust (`std` only) CPU inference framework with `GGUF v2/v3` parsing, `LlamaModel` and `GptModel` runtimes, `SentencePiece` and `GPT-2` ByteLevel BPE tokenizers, `AVX2+FMA` FP32 SIMD with scalar fallback, `doctor`, `autotune`, `bench`, exact greedy speculative decoding, and `--json` telemetry.
