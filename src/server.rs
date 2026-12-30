use crate::adapt::{AdaptationPlan, HostProfile};
use crate::backend::simd::active_simd_name;
use crate::backend::Backend;
use crate::backend::cpu::CpuBackend;
use crate::doctor::{escape_json, HostInfo, PreflightReport};
use crate::error::{NyrakError, Result};
use crate::generate::generate_tokens;
use crate::gguf::GgufFile;
use crate::model::Model;
use crate::registry::{load_model_auto, LoadedModel};
use crate::sampler::{Sampler, SamplerConfig};
use crate::speculate::generate_speculative;
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Instant;

const STUDIO_HTML: &str = include_str!("ui.html");
const MAX_BODY_BYTES: usize = 1024 * 1024;
const MAX_TOKENS_CAP: usize = 2048;

struct CachedModel {
    filename: String,
    threads: usize,
    model: LoadedModel<CpuBackend>,
    tokenizer: Tokenizer,
}

struct ServerState {
    models_dir: PathBuf,
    cached: Option<CachedModel>,
}

/// Validates that `filename` resolves strictly to a `.gguf` file directly inside `models_dir`.
///
/// Rejects path traversal (`..`), slashes, drive prefixes, and non-GGUF extensions.
pub fn resolve_model_path(models_dir: &Path, filename: &str) -> Result<PathBuf> {
    if filename.is_empty()
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains("..")
        || filename.contains('\0')
        || filename.contains(':')
    {
        return Err(NyrakError::InvalidData {
            context: "resolve_model_path",
            message: "invalid model filename".to_string(),
        });
    }
    if !filename.to_ascii_lowercase().ends_with(".gguf") {
        return Err(NyrakError::InvalidData {
            context: "resolve_model_path",
            message: "only .gguf files are allowed".to_string(),
        });
    }
    let dir_canon = fs::canonicalize(models_dir).map_err(NyrakError::Io)?;
    let candidate = dir_canon.join(filename);
    let file_canon = fs::canonicalize(&candidate).map_err(|_| NyrakError::InvalidData {
        context: "resolve_model_path",
        message: format!("model '{filename}' not found in models directory"),
    })?;
    if !file_canon.starts_with(&dir_canon) || !file_canon.is_file() {
        return Err(NyrakError::InvalidData {
            context: "resolve_model_path",
            message: "model path escapes models directory".to_string(),
        });
    }
    Ok(file_canon)
}

/// Starts the loopback-only (`127.0.0.1`) Nyrak Studio HTTP/SSE server.
pub fn serve_studio(port: u16, models_dir: PathBuf) -> Result<()> {
    serve_studio_with_options(port, models_dir, false, false)
}

/// Starts the loopback-only (`127.0.0.1`) Nyrak Studio server with optional port fallback
/// and automatic default-browser launch (used when double-clicking the executable).
pub fn serve_studio_with_options(
    port: u16,
    models_dir: PathBuf,
    auto_port: bool,
    open_browser: bool,
) -> Result<()> {
    if !models_dir.exists() {
        fs::create_dir_all(&models_dir)?;
    }
    let models_display = fs::canonicalize(&models_dir)
        .unwrap_or_else(|_| models_dir.clone())
        .display()
        .to_string();
    let models_display = models_display
        .strip_prefix(r"\\?\")
        .unwrap_or(&models_display);
    let (listener, bound_port) = bind_studio_listener(port, auto_port)?;
    let url = format!("http://127.0.0.1:{bound_port}/");
    let host = HostInfo::detect();
    let plan = AdaptationPlan::compute(HostProfile::Live, active_simd_name());

    println!("Nyrak v{} is running at {url}", env!("CARGO_PKG_VERSION"));
    println!("  Bound to:     127.0.0.1 only (local & offline)");
    println!("  Models dir:   {models_display}");
    println!(
        "  Host profile: {} ({} threads, {} recommended, {})",
        plan.tier, host.logical_threads, plan.recommended_threads, plan.simd
    );
    if open_browser {
        println!("  Opening your browser automatically...");
        println!("  Tip: drop any .gguf model into the Models dir above, then click Refresh.");
        open_in_browser(&url);
    }
    println!("  Keep this window open while using Nyrak. Press Ctrl+C to stop.\n");

    let mut state = ServerState {
        models_dir,
        cached: None,
    };

    for stream in listener.incoming() {
        match stream {
            Ok(conn) => {
                if let Err(err) = handle_connection(conn, &mut state) {
                    eprintln!("[nyrak ui] connection error: {err}");
                }
            }
            Err(err) => eprintln!("[nyrak ui] accept error: {err}"),
        }
    }
    Ok(())
}

fn bind_studio_listener(preferred_port: u16, auto_port: bool) -> Result<(TcpListener, u16)> {
    if !auto_port {
        let listener = TcpListener::bind(format!("127.0.0.1:{preferred_port}"))?;
        return Ok((listener, preferred_port));
    }
    let max_port = preferred_port.saturating_add(32);
    let mut last_err = None;
    for port in preferred_port..=max_port {
        match TcpListener::bind(format!("127.0.0.1:{port}")) {
            Ok(listener) => return Ok((listener, port)),
            Err(err) => last_err = Some(err),
        }
    }
    Err(NyrakError::Io(last_err.unwrap_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::AddrInUse, "no free localhost port found")
    })))
}

fn open_in_browser(url: &str) {
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("rundll32")
        .args(["url.dll,FileProtocolHandler", url])
        .spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(url).spawn();
}

fn handle_connection(stream: TcpStream, state: &mut ServerState) -> Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut writer = stream;

    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_json(&mut writer, 400, "Bad Request", r#"{"error":"bad request line"}"#);
    }
    let method = parts[0];
    let target = parts[1];

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = val.trim().parse().unwrap_or(0);
            }
        }
    }

    if content_length > MAX_BODY_BYTES {
        return write_json(
            &mut writer,
            413,
            "Payload Too Large",
            r#"{"error":"request body exceeds 1 MiB limit"}"#,
        );
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target, ""),
    };
    let qparams = parse_query(query);

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => write_response(
            &mut writer,
            200,
            "OK",
            "text/html; charset=utf-8",
            STUDIO_HTML.as_bytes(),
        ),
        ("GET", "/api/health") => {
            let payload = format!(
                "{{\"status\":\"ok\",\"version\":\"{}\",\"simd\":\"{}\"}}",
                env!("CARGO_PKG_VERSION"),
                escape_json(active_simd_name())
            );
            write_json(&mut writer, 200, "OK", &payload)
        }
        ("GET", "/api/hardware") => {
            let profile = qparams
                .get("profile")
                .map(|s| HostProfile::from_key(s))
                .unwrap_or(HostProfile::Live);
            let plan = AdaptationPlan::compute(profile, active_simd_name());
            write_json(&mut writer, 200, "OK", &plan.to_json())
        }
        ("GET", "/api/models") => {
            let profile = qparams
                .get("profile")
                .map(|s| HostProfile::from_key(s))
                .unwrap_or(HostProfile::Live);
            let host = profile.host_info();
            let payload = list_models_json(&state.models_dir, host)?;
            write_json(&mut writer, 200, "OK", &payload)
        }
        ("POST", "/api/autotune") => {
            let payload = run_autotune_json();
            write_json(&mut writer, 200, "OK", &payload)
        }
        ("POST", "/api/generate") => handle_generate(&mut writer, state, &body),
        ("POST", "/api/speculate") => handle_speculate(&mut writer, state, &body),
        ("GET", "/favicon.ico") => write_response(&mut writer, 204, "No Content", "text/plain", &[]),
        _ => write_json(&mut writer, 404, "Not Found", r#"{"error":"route not found"}"#),
    }
}

fn list_models_json(models_dir: &Path, host: HostInfo) -> Result<String> {
    let mut entries = Vec::new();
    if let Ok(read_dir) = fs::read_dir(models_dir) {
        let mut paths: Vec<(String, PathBuf)> = read_dir
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.is_file() {
                    let name = p.file_name()?.to_str()?.to_owned();
                    if name.to_ascii_lowercase().ends_with(".gguf") {
                        return Some((name, p));
                    }
                }
                None
            })
            .collect();
        paths.sort_by(|a, b| a.0.cmp(&b.0));

        for (name, path) in paths {
            let file_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            match GgufFile::load_header(&path) {
                Ok(header) => {
                    let report = PreflightReport::analyze(&header, host);
                    entries.push(format!(
                        "{{\"name\":\"{}\",\"file_bytes\":{file_bytes},\"error\":null,\"report\":{}}}",
                        escape_json(&name),
                        report.to_json()
                    ));
                }
                Err(err) => {
                    entries.push(format!(
                        "{{\"name\":\"{}\",\"file_bytes\":{file_bytes},\"error\":\"{}\",\"report\":null}}",
                        escape_json(&name),
                        escape_json(&err.to_string())
                    ));
                }
            }
        }
    }
    Ok(format!("{{\"models\":[{}]}}", entries.join(",")))
}

fn ensure_loaded<'a>(
    state: &'a mut ServerState,
    filename: &str,
    threads: usize,
) -> Result<&'a mut CachedModel> {
    let needs_reload = match &state.cached {
        Some(c) => c.filename != filename || c.threads != threads,
        None => true,
    };
    if needs_reload {
        let path = resolve_model_path(&state.models_dir, filename)?;
        let gguf = GgufFile::load(&path)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let model = load_model_auto(&gguf, CpuBackend::new(threads), None)?;
        state.cached = Some(CachedModel {
            filename: filename.to_owned(),
            threads,
            model,
            tokenizer,
        });
    }
    Ok(state.cached.as_mut().expect("cached model just loaded"))
}

fn handle_generate(writer: &mut TcpStream, state: &mut ServerState, body: &[u8]) -> Result<()> {
    let body_str = std::str::from_utf8(body).map_err(|_| NyrakError::InvalidData {
        context: "handle_generate",
        message: "request body is not valid UTF-8".to_string(),
    })?;
    let fields = parse_flat_json(body_str);

    let Some(filename) = fields.get("model").filter(|s| !s.is_empty()) else {
        return write_json(writer, 400, "Bad Request", r#"{"error":"missing model field"}"#);
    };
    let prompt = fields.get("prompt").cloned().unwrap_or_default();
    if prompt.is_empty() {
        return write_json(writer, 400, "Bad Request", r#"{"error":"prompt cannot be empty"}"#);
    }

    let max_tokens = fields
        .get("max_tokens")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(64)
        .clamp(1, MAX_TOKENS_CAP);
    let temperature = fields
        .get("temperature")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.7)
        .clamp(0.0, 2.0);
    let top_k = fields
        .get("top_k")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(40);
    let top_p = fields
        .get("top_p")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.9)
        .clamp(0.0, 1.0);
    let seed = fields
        .get("seed")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(42);
    let host_threads = HostInfo::detect().logical_threads.max(1);
    let threads = fields
        .get("threads")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, host_threads);

    let cached = match ensure_loaded(state, filename, threads) {
        Ok(c) => c,
        Err(err) => {
            let msg = format!("{{\"error\":\"{}\"}}", escape_json(&err.to_string()));
            return write_json(writer, 400, "Bad Request", &msg);
        }
    };

    let prompt_tokens = cached
        .tokenizer
        .encode(&prompt, cached.tokenizer.bos_id.is_some());
    let min_p = fields
        .get("min_p")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    let repeat_penalty = fields
        .get("repeat_penalty")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(1.0)
        .clamp(1.0, 2.5);
    let mut sampler = Sampler::new(SamplerConfig {
        temperature,
        top_k,
        top_p,
        min_p,
        repeat_penalty,
        seed,
        ..SamplerConfig::default()
    });
    let weights_bytes = cached.model.weights_byte_size();
    let arch = cached.model.arch_name();
    let ctx_len = cached.model.config().context_len;
    if prompt_tokens.len() > ctx_len {
        let msg = format!(
            "{{\"error\":\"prompt ({} tokens) exceeds model context_len ({ctx_len})\"}}",
            prompt_tokens.len()
        );
        return write_json(writer, 400, "Bad Request", &msg);
    }

    write_sse_headers(writer)?;
    let _ = write_sse_event(
        writer,
        "meta",
        &format!(
            "{{\"arch\":\"{}\",\"weight_bytes\":{weights_bytes},\"threads\":{threads},\"prompt_tokens\":{}}}",
            escape_json(arch),
            prompt_tokens.len()
        ),
    );

    let mut client_gone = false;
    let res = generate_tokens(
        &mut cached.model,
        &mut sampler,
        &prompt_tokens,
        max_tokens,
        cached.tokenizer.eos_id,
        |tok| {
            if client_gone {
                return;
            }
            let piece = cached.tokenizer.decode_token(tok);
            let data = format!("{{\"text\":\"{}\"}}", escape_json(&piece));
            if write_sse_event(writer, "token", &data).is_err() {
                client_gone = true;
            }
        },
    );

    match res {
        Ok((_, stats)) => {
            let done = format!(
                "{{\"prompt_tokens\":{},\"generated_tokens\":{},\"prefill_secs\":{:.6},\"decode_secs\":{:.6},\"elapsed_secs\":{:.6},\"pp_tokens_per_sec\":{:.2},\"tg_tokens_per_sec\":{:.2},\"tokens_per_sec\":{:.2},\"weight_bytes\":{weights_bytes},\"arch\":\"{}\"}}",
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.prefill_secs,
                stats.decode_secs,
                stats.elapsed_secs,
                stats.prefill_tokens_per_sec(),
                stats.decode_tokens_per_sec(),
                stats.decode_tokens_per_sec(),
                escape_json(arch)
            );
            let _ = write_sse_event(writer, "done", &done);
        }
        Err(err) => {
            let e = format!("{{\"error\":\"{}\"}}", escape_json(&err.to_string()));
            let _ = write_sse_event(writer, "error", &e);
        }
    }
    Ok(())
}

fn handle_speculate(writer: &mut TcpStream, state: &mut ServerState, body: &[u8]) -> Result<()> {
    let body_str = std::str::from_utf8(body).map_err(|_| NyrakError::InvalidData {
        context: "handle_speculate",
        message: "request body is not valid UTF-8".to_string(),
    })?;
    let fields = parse_flat_json(body_str);

    let Some(draft_name) = fields.get("draft").filter(|s| !s.is_empty()) else {
        return write_json(writer, 400, "Bad Request", r#"{"error":"missing draft model"}"#);
    };
    let Some(target_name) = fields.get("target").filter(|s| !s.is_empty()) else {
        return write_json(writer, 400, "Bad Request", r#"{"error":"missing target model"}"#);
    };
    let prompt = fields.get("prompt").cloned().unwrap_or_default();
    if prompt.is_empty() {
        return write_json(writer, 400, "Bad Request", r#"{"error":"prompt cannot be empty"}"#);
    }

    let max_tokens = fields
        .get("max_tokens")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(60)
        .clamp(1, MAX_TOKENS_CAP);
    let gamma = fields
        .get("gamma")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4)
        .clamp(1, 16);
    let host_threads = HostInfo::detect().logical_threads.max(1);
    let threads = fields
        .get("threads")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, host_threads);

    let draft_path = match resolve_model_path(&state.models_dir, draft_name) {
        Ok(p) => p,
        Err(e) => {
            return write_json(
                writer,
                400,
                "Bad Request",
                &format!("{{\"error\":\"{}\"}}", escape_json(&e.to_string())),
            )
        }
    };
    let target_path = match resolve_model_path(&state.models_dir, target_name) {
        Ok(p) => p,
        Err(e) => {
            return write_json(
                writer,
                400,
                "Bad Request",
                &format!("{{\"error\":\"{}\"}}", escape_json(&e.to_string())),
            )
        }
    };

    let draft_gguf = GgufFile::load(&draft_path)?;
    let target_gguf = GgufFile::load(&target_path)?;
    let tokenizer = Tokenizer::from_gguf(&target_gguf)?;
    let mut draft = load_model_auto(&draft_gguf, CpuBackend::new(threads), None)?;
    let mut target = load_model_auto(&target_gguf, CpuBackend::new(threads), None)?;

    let prompt_tokens = tokenizer.encode(&prompt, tokenizer.bos_id.is_some());
    write_sse_headers(writer)?;

    let mut client_gone = false;
    let res = generate_speculative(
        &mut draft,
        &mut target,
        &prompt_tokens,
        max_tokens,
        gamma,
        tokenizer.eos_id,
        |tok| {
            if client_gone {
                return;
            }
            let piece = tokenizer.decode_token(tok);
            let data = format!("{{\"text\":\"{}\"}}", escape_json(&piece));
            if write_sse_event(writer, "token", &data).is_err() {
                client_gone = true;
            }
        },
    );

    match res {
        Ok((_, stats)) => {
            let done = format!(
                "{{\"generated_tokens\":{},\"draft_proposals\":{},\"draft_accepted\":{},\"acceptance_rate\":{:.4},\"target_forward_calls\":{},\"elapsed_secs\":{:.6},\"tokens_per_sec\":{:.2}}}",
                stats.generated_tokens,
                stats.draft_proposals,
                stats.draft_accepted,
                stats.acceptance_rate(),
                stats.target_forward_calls,
                stats.elapsed_secs,
                stats.tokens_per_sec()
            );
            let _ = write_sse_event(writer, "done", &done);
        }
        Err(err) => {
            let e = format!("{{\"error\":\"{}\"}}", escape_json(&err.to_string()));
            let _ = write_sse_event(writer, "error", &e);
        }
    }
    Ok(())
}

fn run_autotune_json() -> String {
    let host = HostInfo::detect();
    let rows = 1024usize;
    let cols = 1024usize;
    let iters = 20usize;

    let mut w = Vec::with_capacity(rows * cols);
    for i in 0..(rows * cols) {
        let v = ((i.wrapping_mul(1_103_515_245).wrapping_add(12_345)) >> 16) as f32;
        w.push((v / 32768.0) - 1.0);
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).sin()).collect();
    let mut y = vec![0.0f32; rows];
    let w_q4 = crate::quant::Q4_0Matrix::from_f32(&w, rows, cols).expect("valid dims");

    let mut candidates = vec![1usize, 2, 4];
    if host.logical_threads > 4 {
        candidates.push(host.logical_threads);
    }
    candidates.retain(|&t| t <= host.logical_threads.max(1));
    candidates.dedup();

    let flops = 2.0 * (rows as f64) * (cols as f64) * (iters as f64);
    let mut results = Vec::new();
    let mut best_t = 1usize;
    let mut best_ms = f64::INFINITY;

    for t in candidates {
        let cpu = CpuBackend::new(t);
        let _ = cpu.matvec_q4_0(&w_q4, &x, &mut y);
        let start = Instant::now();
        for _ in 0..iters {
            let _ = cpu.matvec_q4_0(&w_q4, &x, &mut y);
        }
        let secs = start.elapsed().as_secs_f64();
        let ms = secs * 1000.0 / iters as f64;
        let gflops = flops / secs / 1e9;
        if ms < best_ms {
            best_ms = ms;
            best_t = t;
        }
        results.push(format!(
            "{{\"threads\":{t},\"ms_per_iter\":{ms:.3},\"gflops\":{gflops:.2}}}"
        ));
    }

    format!(
        "{{\"recommended_threads\":{best_t},\"kernel\":\"Q4_0 int8 AVX2\",\"results\":[{}]}}",
        results.join(",")
    )
}

fn write_response(
    writer: &mut TcpStream,
    code: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    );
    writer.write_all(header.as_bytes())?;
    writer.write_all(body)?;
    writer.flush()?;
    Ok(())
}

fn write_json(writer: &mut TcpStream, code: u16, reason: &str, json: &str) -> Result<()> {
    write_response(
        writer,
        code,
        reason,
        "application/json; charset=utf-8",
        json.as_bytes(),
    )
}

fn write_sse_headers(writer: &mut TcpStream) -> Result<()> {
    writer.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
    )?;
    writer.flush()?;
    Ok(())
}

fn write_sse_event(writer: &mut TcpStream, event: &str, data: &str) -> Result<()> {
    let frame = format!("event: {event}\ndata: {data}\n\n");
    writer.write_all(frame.as_bytes())?;
    writer.flush()?;
    Ok(())
}

fn parse_query(q: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k.to_owned(), v.to_owned());
        }
    }
    map
}

/// Minimal zero-dependency parser for flat JSON objects (`{"k":"v","n":42}`).
pub fn parse_flat_json(input: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let chars: Vec<char> = input.trim().chars().collect();
    let mut i = 0usize;
    let n = chars.len();
    if i < n && chars[i] == '{' {
        i += 1;
    }

    while i < n {
        while i < n && (chars[i].is_whitespace() || chars[i] == ',') {
            i += 1;
        }
        if i >= n || chars[i] == '}' {
            break;
        }
        if chars[i] != '"' {
            break;
        }
        let Some((key, next_i)) = read_json_string(&chars, i) else {
            break;
        };
        i = next_i;
        while i < n && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= n || chars[i] != ':' {
            break;
        }
        i += 1;
        while i < n && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        if chars[i] == '"' {
            if let Some((val, next_v)) = read_json_string(&chars, i) {
                map.insert(key, val);
                i = next_v;
            } else {
                break;
            }
        } else {
            let start = i;
            while i < n && chars[i] != ',' && chars[i] != '}' && !chars[i].is_whitespace() {
                i += 1;
            }
            let val: String = chars[start..i].iter().collect();
            map.insert(key, val);
        }
    }
    map
}

fn read_json_string(chars: &[char], start: usize) -> Option<(String, usize)> {
    if chars.get(start) != Some(&'"') {
        return None;
    }
    let mut i = start + 1;
    let mut out = String::new();
    while i < chars.len() {
        let ch = chars[i];
        if ch == '"' {
            return Some((out, i + 1));
        }
        if ch == '\\' {
            i += 1;
            let esc = *chars.get(i)?;
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    if i + 4 >= chars.len() {
                        return None;
                    }
                    let hex: String = chars[i + 1..i + 5].iter().collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(c) = char::from_u32(code) {
                            out.push(c);
                        }
                    }
                    i += 4;
                }
                other => out.push(other),
            }
        } else {
            out.push(ch);
        }
        i += 1;
    }
    None
}
