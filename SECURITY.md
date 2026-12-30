# Security Policy

## Local & Offline Design
Nyrak is designed to run completely offline on your own machine:
- The embedded web UI (`nyrak ui` / `nyrak serve`) binds strictly to **`127.0.0.1` (loopback only)** — it is never exposed to your local network or the internet.
- Model file loading restricts paths to the configured models directory with traversal checks (`resolve_model_path`) and `.gguf` extension checks.
- The GGUF header parser enforces bounds, alignment, overflow, and allocation caps before reading tensor payloads.
- Zero external runtime dependencies and zero network telemetry / analytics.

## Reporting a Vulnerability
If you find a security issue (for example, a malformed GGUF panic/crash, path traversal bypass, or memory-safety bug in `unsafe` SIMD/pool code):
- Please open an issue describing the impact and minimal reproduction steps — **do not** share private files or sensitive data.
- For sensitive disclosures, note in the issue title that you need a private contact and a maintainer will respond.
