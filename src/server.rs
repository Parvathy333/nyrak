use crate::adapt::{AdaptationPlan, HostProfile};
use crate::backend::simd::active_simd_name;
use crate::backend::Backend;
use crate::backend::cpu::CpuBackend;
use crate::chat::{ChatMessage, ChatRole, ChatTemplate};
use crate::doctor::{escape_json, HostInfo, PreflightReport};
use crate::error::{NyrakError, Result};
use crate::generate::generate_tokens_with_control;
use crate::gguf::GgufFile;
use crate::kv_cache::KvCacheType;
use crate::model::Model;
use crate::registry::{load_model_auto, load_model_auto_with_ctx, LoadedModel};
use crate::sampler::{Sampler, SamplerConfig};
use crate::speculate::generate_speculative;
use crate::tokenizer::{Tokenizer, Utf8StreamDecoder};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const STUDIO_HTML: &str = include_str!("ui.html");
const MAX_BODY_BYTES: usize = 1024 * 1024;
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_HEADERS: usize = 128;
const MAX_CONCURRENT_CONNS: usize = 32;
const MAX_TOKENS_CAP: usize = 2048;

/// Server startup configuration supporting loopback or LAN access, API key auth, and context cap.
#[derive(Debug, Clone)]
pub struct ServerOptions {
    pub host: String,
    pub port: u16,
    pub models_dir: PathBuf,
    pub auto_port: bool,
    pub open_browser: bool,
    pub api_key: Option<String>,
    pub max_context_len: Option<usize>,
    pub kv_type: KvCacheType,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8787,
            models_dir: PathBuf::from("models"),
            auto_port: false,
            open_browser: false,
            api_key: None,
            max_context_len: None,
            kv_type: KvCacheType::F32,
        }
    }
}

struct CachedModel {
    filename: String,
    threads: usize,
    ctx_cap: Option<usize>,
    kv_type: KvCacheType,
    model: LoadedModel<CpuBackend>,
    tokenizer: Tokenizer,
    chat_template: ChatTemplate,
    stop_ids: Vec<usize>,
}

struct SharedConfig {
    models_dir: PathBuf,
    api_key: Option<String>,
    default_ctx_cap: Option<usize>,
    default_kv_type: KvCacheType,
    cancel_flag: Arc<AtomicBool>,
    busy: Arc<AtomicBool>,
}

struct ServerState {
    cached: Option<CachedModel>,
}

struct BusyGuard {
    flag: Arc<AtomicBool>,
}

impl BusyGuard {
    fn try_acquire(flag: &Arc<AtomicBool>) -> Option<Self> {
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self {
                flag: Arc::clone(flag),
            })
    }
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

/// Validates that `filename` resolves strictly to a `.gguf` file inside `models_dir`
/// (supports nested relative forward-slash subfolders for HuggingFace cache layouts).
///
/// Rejects path traversal (`..`), absolute paths, backslashes, drive prefixes, and non-GGUF files.
pub fn resolve_model_path(models_dir: &Path, filename: &str) -> Result<PathBuf> {
    if filename.is_empty()
        || filename.starts_with('/')
        || filename.starts_with('\\')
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
    serve_studio_configured(ServerOptions {
        port,
        models_dir,
        auto_port,
        open_browser,
        ..ServerOptions::default()
    })
}

/// Starts Nyrak Studio / OpenAI-compatible HTTP server with full `ServerOptions`.
pub fn serve_studio_configured(opts: ServerOptions) -> Result<()> {
    if !opts.models_dir.exists() {
        fs::create_dir_all(&opts.models_dir)?;
    }
    let models_display = fs::canonicalize(&opts.models_dir)
        .unwrap_or_else(|_| opts.models_dir.clone())
        .display()
        .to_string();
    let models_display = models_display
        .strip_prefix(r"\\?\")
        .unwrap_or(&models_display);
    let (listener, bound_port) = bind_studio_listener(&opts.host, opts.port, opts.auto_port)?;
    let display_host = if opts.host == "0.0.0.0" {
        "127.0.0.1"
    } else {
        opts.host.as_str()
    };
    let url = format!("http://{display_host}:{bound_port}/");
    let host_info = HostInfo::detect();
    let plan = AdaptationPlan::compute(HostProfile::Live, active_simd_name());

    println!("Nyrak v{} is running at {url}", env!("CARGO_PKG_VERSION"));
    println!("  Bound to:     {}:{}", opts.host, bound_port);
    if opts.host == "0.0.0.0" {
        println!("  LAN access:   enabled (OpenAI API at /v1/chat/completions)");
        if opts.api_key.is_none() {
            println!("  WARNING:      no --api-key set! Anyone on your Wi-Fi can access Nyrak.");
        } else {
            println!("  Auth:         Bearer API key required on /api/* and /v1/*");
        }
    }
    if let Some(c) = opts.max_context_len {
        println!("  Context cap:  {c} tokens (-c)");
    }
    println!("  Models dir:   {models_display}");
    println!(
        "  Host profile: {} ({} threads, {} recommended, {})",
        plan.tier, host_info.logical_threads, plan.recommended_threads, plan.simd
    );
    if opts.open_browser {
        println!("  Opening your browser automatically...");
        println!("  Tip: drop any .gguf model into the Models dir above, then click Refresh.");
        open_in_browser(&url);
    }
    println!("  Keep this window open while using Nyrak. Press Ctrl+C to stop.\n");

    let cfg = Arc::new(SharedConfig {
        models_dir: opts.models_dir,
        api_key: opts.api_key,
        default_ctx_cap: opts.max_context_len,
        default_kv_type: opts.kv_type,
        cancel_flag: Arc::new(AtomicBool::new(false)),
        busy: Arc::new(AtomicBool::new(false)),
    });
    let state = Arc::new(Mutex::new(ServerState { cached: None }));
    let active_conns = Arc::new(AtomicUsize::new(0));

    for stream in listener.incoming() {
        match stream {
            Ok(mut conn) => {
                if active_conns.load(Ordering::Acquire) >= MAX_CONCURRENT_CONNS {
                    let _ = write_json(
                        &mut conn,
                        503,
                        "Service Unavailable",
                        r#"{"error":"too many concurrent connections"}"#,
                    );
                    continue;
                }
                active_conns.fetch_add(1, Ordering::AcqRel);
                let active_c = Arc::clone(&active_conns);
                let cfg_c = Arc::clone(&cfg);
                let state_c = Arc::clone(&state);
                thread::spawn(move || {
                    struct ConnGuard(Arc<AtomicUsize>);
                    impl Drop for ConnGuard {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::Release);
                        }
                    }
                    let _guard = ConnGuard(active_c);
                    if let Err(err) = handle_connection(conn, &cfg_c, &state_c) {
                        eprintln!("[nyrak ui] connection error: {err}");
                    }
                });
            }
            Err(err) => eprintln!("[nyrak ui] accept error: {err}"),
        }
    }
    Ok(())
}

fn bind_studio_listener(host: &str, preferred_port: u16, auto_port: bool) -> Result<(TcpListener, u16)> {
    if !auto_port {
        let listener = TcpListener::bind(format!("{host}:{preferred_port}"))?;
        return Ok((listener, preferred_port));
    }
    let max_port = preferred_port.saturating_add(32);
    let mut last_err = None;
    for port in preferred_port..=max_port {
        match TcpListener::bind(format!("{host}:{port}")) {
            Ok(listener) => return Ok((listener, port)),
            Err(err) => last_err = Some(err),
        }
    }
    Err(NyrakError::Io(last_err.unwrap_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::AddrInUse, "no free port found")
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

fn read_bounded_line(reader: &mut BufReader<TcpStream>, max_bytes: usize) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let n = reader.by_ref().take((max_bytes + 1) as u64).read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > max_bytes {
        return Err(NyrakError::InvalidData {
            context: "http_header",
            message: "header line exceeds safety limit".to_string(),
        });
    }
    let s = String::from_utf8(buf).map_err(|_| NyrakError::InvalidData {
        context: "http_header",
        message: "invalid UTF-8 in HTTP header".to_string(),
    })?;
    Ok(Some(s))
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn handle_connection(
    stream: TcpStream,
    cfg: &Arc<SharedConfig>,
    state: &Arc<Mutex<ServerState>>,
) -> Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut writer = stream;

    let Some(request_line) = (match read_bounded_line(&mut reader, MAX_HEADER_BYTES) {
        Ok(v) => v,
        Err(_) => {
            return write_json(
                &mut writer,
                431,
                "Request Header Fields Too Large",
                r#"{"error":"request line exceeds limit"}"#,
            );
        }
    }) else {
        return Ok(());
    };
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_json(&mut writer, 400, "Bad Request", r#"{"error":"bad request line"}"#);
    }
    let method = parts[0];
    let target = parts[1];

    let mut content_length = 0usize;
    let mut auth_header: Option<String> = None;
    let mut header_count = 0usize;
    loop {
        let Some(line) = (match read_bounded_line(&mut reader, MAX_HEADER_BYTES) {
            Ok(v) => v,
            Err(_) => {
                return write_json(
                    &mut writer,
                    431,
                    "Request Header Fields Too Large",
                    r#"{"error":"header line exceeds limit"}"#,
                );
            }
        }) else {
            break;
        };
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADERS {
            return write_json(
                &mut writer,
                431,
                "Request Header Fields Too Large",
                r#"{"error":"too many HTTP headers"}"#,
            );
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = match val.trim().parse::<usize>() {
                    Ok(n) => n,
                    Err(_) => {
                        return write_json(
                            &mut writer,
                            400,
                            "Bad Request",
                            r#"{"error":"invalid Content-Length header"}"#,
                        );
                    }
                };
            } else if name.trim().eq_ignore_ascii_case("authorization") {
                auth_header = Some(val.trim().to_string());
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

    let (raw_path, query) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target, ""),
    };
    let mut path = raw_path;
    while let Some(stripped) = path.strip_prefix("//") {
        path = &raw_path[raw_path.len() - stripped.len() - 1..];
    }
    let qparams = parse_query(query);

    if (path.starts_with("/api/") || path.starts_with("/v1/")) && path != "/api/health" {
        if let Some(expected_key) = &cfg.api_key {
            let ok = auth_header
                .as_deref()
                .and_then(|h| {
                    h.get(..7)
                        .filter(|p| p.eq_ignore_ascii_case("bearer "))
                        .map(|_| &h[7..])
                })
                .map(|tok| ct_eq(tok.as_bytes(), expected_key.as_bytes()))
                .unwrap_or(false);
            if !ok {
                return write_json(&mut writer, 401, "Unauthorized", r#"{"error":"invalid or missing Bearer API key"}"#);
            }
        }
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => write_response(
            &mut writer,
            200,
            "OK",
            "text/html; charset=utf-8",
            STUDIO_HTML.as_bytes(),
        ),
        ("GET", "/api/health") => {
            let busy = cfg.busy.load(Ordering::Acquire);
            let payload = format!(
                "{{\"status\":\"ok\",\"version\":\"{}\",\"simd\":\"{}\",\"busy\":{busy}}}",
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
            let ctx_cap = qparams
                .get("ctx")
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v > 0)
                .or(cfg.default_ctx_cap);
            let host = profile.host_info();
            let payload = list_models_json(&cfg.models_dir, host, ctx_cap)?;
            write_json(&mut writer, 200, "OK", &payload)
        }
        ("GET", "/v1/models") => {
            let mut paths = Vec::new();
            collect_gguf_files(&cfg.models_dir, &cfg.models_dir, 0, &mut paths);
            paths.sort_by(|a, b| a.0.cmp(&b.0));
            let items: Vec<String> = paths
                .into_iter()
                .map(|(name, _)| {
                    format!(
                        "{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"nyrak\"}}",
                        escape_json(&name)
                    )
                })
                .collect();
            let payload = format!("{{\"object\":\"list\",\"data\":[{}]}}", items.join(","));
            write_json(&mut writer, 200, "OK", &payload)
        }
        ("POST", "/api/autotune") => {
            let payload = run_autotune_json();
            write_json(&mut writer, 200, "OK", &payload)
        }
        ("POST", "/api/stop") => {
            cfg.cancel_flag.store(true, Ordering::Release);
            write_json(&mut writer, 200, "OK", r#"{"status":"stopping"}"#)
        }
        ("POST", "/api/generate") => {
            let Some(_guard) = BusyGuard::try_acquire(&cfg.busy) else {
                return write_json(&mut writer, 409, "Conflict", r#"{"error":"generation already running; click Stop first"}"#);
            };
            let mut guard = state.lock().map_err(|_| NyrakError::InvalidData {
                context: "server_state",
                message: "internal server lock poisoned".to_string(),
            })?;
            handle_generate(&mut writer, cfg, &mut guard, &body)
        }
        ("POST", "/api/chat") => {
            let Some(_guard) = BusyGuard::try_acquire(&cfg.busy) else {
                return write_json(&mut writer, 409, "Conflict", r#"{"error":"generation already running; click Stop first"}"#);
            };
            let mut guard = state.lock().map_err(|_| NyrakError::InvalidData {
                context: "server_state",
                message: "internal server lock poisoned".to_string(),
            })?;
            handle_chat(&mut writer, cfg, &mut guard, &body)
        }
        ("POST", "/api/speculate") => {
            let Some(_guard) = BusyGuard::try_acquire(&cfg.busy) else {
                return write_json(&mut writer, 409, "Conflict", r#"{"error":"generation already running; click Stop first"}"#);
            };
            handle_speculate(&mut writer, cfg, &body)
        }
        ("POST", "/v1/chat/completions") => {
            let Some(_guard) = BusyGuard::try_acquire(&cfg.busy) else {
                return write_json(
                    &mut writer,
                    409,
                    "Conflict",
                    r#"{"error":{"message":"engine busy; try again or call /api/stop"}}"#,
                );
            };
            let mut guard = state.lock().map_err(|_| NyrakError::InvalidData {
                context: "server_state",
                message: "internal server lock poisoned".to_string(),
            })?;
            handle_openai_chat(&mut writer, cfg, &mut guard, &body)
        }
        ("GET", "/favicon.ico") => write_response(&mut writer, 204, "No Content", "text/plain", &[]),
        _ => write_json(&mut writer, 404, "Not Found", r#"{"error":"route not found"}"#),
    }
}

fn collect_gguf_files(root: &Path, dir: &Path, depth: usize, out: &mut Vec<(String, PathBuf)>) {
    if depth > 5 {
        return;
    }
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_gguf_files(root, &p, depth + 1, out);
        } else if p.is_file() {
            if let Ok(rel) = p.strip_prefix(root) {
                let name = rel.to_string_lossy().replace('\\', "/");
                if name.to_ascii_lowercase().ends_with(".gguf") {
                    out.push((name, p));
                }
            }
        }
    }
}

fn list_models_json(models_dir: &Path, host: HostInfo, ctx_cap: Option<usize>) -> Result<String> {
    let mut entries = Vec::new();
    let mut paths = Vec::new();
    collect_gguf_files(models_dir, models_dir, 0, &mut paths);
    paths.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, path) in paths {
        let file_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        match GgufFile::load_header(&path) {
            Ok(header) => {
                let report = PreflightReport::analyze_with_ctx(&header, host, ctx_cap);
                let arch = header.architecture().unwrap_or("");
                let tpl_meta = header
                    .metadata
                    .get("tokenizer.chat_template")
                    .and_then(|v| v.as_str());
                let detected_tpl = template_key(ChatTemplate::detect(tpl_meta, arch));
                entries.push(format!(
                    "{{\"name\":\"{}\",\"file_bytes\":{file_bytes},\"detected_template\":\"{detected_tpl}\",\"error\":null,\"report\":{}}}",
                    escape_json(&name),
                    report.to_json()
                ));
            }
            Err(err) => {
                entries.push(format!(
                    "{{\"name\":\"{}\",\"file_bytes\":{file_bytes},\"detected_template\":\"raw\",\"error\":\"{}\",\"report\":null}}",
                    escape_json(&name),
                    escape_json(&err.to_string())
                ));
            }
        }
    }
    Ok(format!("{{\"models\":[{}]}}", entries.join(",")))
}

fn template_key(t: ChatTemplate) -> &'static str {
    match t {
        ChatTemplate::Raw => "raw",
        ChatTemplate::ChatMl => "chatml",
        ChatTemplate::Llama3 => "llama3",
        ChatTemplate::Zephyr => "zephyr",
        ChatTemplate::Gemma => "gemma",
        ChatTemplate::Phi3 => "phi3",
        ChatTemplate::Grison => "grison",
    }
}

fn resolve_template(name: Option<&str>, detected: ChatTemplate) -> ChatTemplate {
    match name {
        Some("auto") | None => detected,
        Some(n) => ChatTemplate::parse(n).unwrap_or(detected),
    }
}

fn ensure_loaded<'a>(
    cfg: &SharedConfig,
    state: &'a mut ServerState,
    filename: &str,
    threads: usize,
    ctx_cap: Option<usize>,
    kv_type: Option<KvCacheType>,
) -> Result<&'a mut CachedModel> {
    let effective_ctx = ctx_cap.or(cfg.default_ctx_cap);
    let effective_kv = kv_type.unwrap_or(cfg.default_kv_type);
    let needs_reload = match &state.cached {
        Some(c) => c.filename != filename || c.threads != threads || c.ctx_cap != effective_ctx,
        None => true,
    };
    if needs_reload {
        let path = resolve_model_path(&cfg.models_dir, filename)?;
        let gguf = GgufFile::load(&path)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let arch = gguf.architecture().unwrap_or("");
        let tpl_meta = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str());
        let chat_template = ChatTemplate::detect(tpl_meta, arch);
        let stop_ids = tokenizer.stop_token_ids();
        let mut model =
            load_model_auto_with_ctx(&gguf, CpuBackend::new(threads), None, effective_ctx)?;
        model.set_kv_type(effective_kv);
        state.cached = Some(CachedModel {
            filename: filename.to_owned(),
            threads,
            ctx_cap: effective_ctx,
            kv_type: effective_kv,
            model,
            tokenizer,
            chat_template,
            stop_ids,
        });
    } else if let Some(c) = state.cached.as_mut() {
        if c.kv_type != effective_kv {
            c.model.set_kv_type(effective_kv);
            c.kv_type = effective_kv;
        }
    }
    Ok(state.cached.as_mut().expect("cached model just loaded"))
}

fn handle_generate(
    writer: &mut TcpStream,
    cfg: &SharedConfig,
    state: &mut ServerState,
    body: &[u8],
) -> Result<()> {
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

    let ctx_cap = fields
        .get("ctx")
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0);
    let kv_type = fields.get("kv_type").and_then(|v| KvCacheType::parse(v));
    let cancel_flag = Arc::clone(&cfg.cancel_flag);
    cancel_flag.store(false, Ordering::Release);

    let cached = match ensure_loaded(cfg, state, filename, threads, ctx_cap, kv_type) {
        Ok(c) => c,
        Err(err) => {
            let msg = format!("{{\"error\":\"{}\"}}", escape_json(&err.to_string()));
            return write_json(writer, 400, "Bad Request", &msg);
        }
    };

    let formatted_prompt = match fields.get("template").map(|s| s.as_str()) {
        Some("raw") => prompt.clone(),
        Some("auto") => cached
            .chat_template
            .format_messages(&[ChatMessage::user(prompt.clone())]),
        Some(name) => ChatTemplate::parse(name)
            .unwrap_or(cached.chat_template)
            .format_messages(&[ChatMessage::user(prompt.clone())]),
        None if fields.get("chat").map(|s| s == "true").unwrap_or(false) => cached
            .chat_template
            .format_messages(&[ChatMessage::user(prompt.clone())]),
        None => prompt.clone(),
    };

    let prompt_tokens = cached
        .tokenizer
        .encode(&formatted_prompt, cached.tokenizer.should_add_bos());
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
    let mut utf8 = Utf8StreamDecoder::new();
    let res = generate_tokens_with_control(
        &mut cached.model,
        &mut sampler,
        &prompt_tokens,
        max_tokens,
        &cached.stop_ids,
        Some(&cancel_flag),
        |tok| {
            if client_gone {
                return;
            }
            let piece = utf8.push_token(&cached.tokenizer, tok);
            if piece.is_empty() {
                return;
            }
            let data = format!("{{\"text\":\"{}\"}}", escape_json(&piece));
            if write_sse_event(writer, "token", &data).is_err() {
                client_gone = true;
                cancel_flag.store(true, Ordering::Relaxed);
            }
        },
    );
    let tail = utf8.flush();
    if !tail.is_empty() && !client_gone {
        let data = format!("{{\"text\":\"{}\"}}", escape_json(&tail));
        let _ = write_sse_event(writer, "token", &data);
    }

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

/// Parses OpenAI-style `"messages": [{"role":"user","content":"hi"}, ...]` using zero crates.
pub fn parse_chat_messages_json(input: &str) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    let Some(idx) = input.find("\"messages\"") else {
        return out;
    };
    let rest = &input[idx..];
    let Some(arr_start) = rest.find('[') else {
        return out;
    };
    let chars: Vec<char> = rest[arr_start + 1..].chars().collect();
    let mut i = 0usize;
    let n = chars.len();
    while i < n {
        while i < n && (chars[i].is_whitespace() || chars[i] == ',') {
            i += 1;
        }
        if i >= n || chars[i] == ']' {
            break;
        }
        if chars[i] != '{' {
            i += 1;
            continue;
        }
        let mut depth = 0usize;
        let obj_start = i;
        while i < n {
            if chars[i] == '"' {
                if let Some((_, next)) = read_json_string(&chars, i) {
                    i = next;
                    continue;
                }
            }
            if chars[i] == '{' {
                depth += 1;
            } else if chars[i] == '}' {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    i += 1;
                    break;
                }
            }
            i += 1;
        }
        let obj_str: String = chars[obj_start..i].iter().collect();
        let fields = parse_flat_json(&obj_str);
        if let Some(content) = fields.get("content") {
            let role = match fields.get("role").map(|s| s.as_str()) {
                Some("system") => ChatRole::System,
                Some("assistant") => ChatRole::Assistant,
                _ => ChatRole::User,
            };
            out.push(ChatMessage {
                role,
                content: content.clone(),
            });
        }
    }
    out
}

fn handle_chat(
    writer: &mut TcpStream,
    cfg: &SharedConfig,
    state: &mut ServerState,
    body: &[u8],
) -> Result<()> {
    let body_str = std::str::from_utf8(body).map_err(|_| NyrakError::InvalidData {
        context: "handle_chat",
        message: "request body is not valid UTF-8".to_string(),
    })?;
    let fields = parse_flat_json(body_str);
    let messages = parse_chat_messages_json(body_str);
    let Some(filename) = fields.get("model").filter(|s| !s.is_empty()) else {
        return write_json(writer, 400, "Bad Request", r#"{"error":"missing model field"}"#);
    };
    if messages.is_empty() {
        return write_json(
            writer,
            400,
            "Bad Request",
            r#"{"error":"messages array is required and cannot be empty"}"#,
        );
    }

    let max_tokens = fields
        .get("max_tokens")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(256)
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
    let repeat_penalty = fields
        .get("repeat_penalty")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(1.1)
        .clamp(1.0, 2.5);
    let min_p = fields
        .get("min_p")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    let seed = fields
        .get("seed")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(42);
    let host_threads = HostInfo::detect().logical_threads.max(1);
    let threads = fields
        .get("threads")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| AdaptationPlan::compute(HostProfile::Live, active_simd_name()).recommended_threads)
        .clamp(1, host_threads);
    let ctx_cap = fields
        .get("ctx")
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0);
    let kv_type = fields.get("kv_type").and_then(|v| KvCacheType::parse(v));

    let cancel_flag = Arc::clone(&cfg.cancel_flag);
    cancel_flag.store(false, Ordering::Release);

    let cached = match ensure_loaded(cfg, state, filename, threads, ctx_cap, kv_type) {
        Ok(c) => c,
        Err(err) => {
            let msg = format!("{{\"error\":\"{}\"}}", escape_json(&err.to_string()));
            return write_json(writer, 400, "Bad Request", &msg);
        }
    };

    let chosen_tpl = resolve_template(fields.get("template").map(|s| s.as_str()), cached.chat_template);
    let formatted_prompt = chosen_tpl.format_messages(&messages);
    let prompt_tokens = cached
        .tokenizer
        .encode(&formatted_prompt, cached.tokenizer.should_add_bos());
    let ctx_len = cached.model.config().context_len;
    if prompt_tokens.len() > ctx_len {
        let msg = format!(
            "{{\"error\":\"conversation ({} tokens) exceeds context length ({ctx_len}). Clear chat or raise Context (-c).\"}}",
            prompt_tokens.len()
        );
        return write_json(writer, 400, "Bad Request", &msg);
    }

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

    write_sse_headers(writer)?;
    let _ = write_sse_event(
        writer,
        "meta",
        &format!(
            "{{\"arch\":\"{}\",\"template\":\"{}\",\"weight_bytes\":{weights_bytes},\"threads\":{threads},\"ctx_len\":{ctx_len},\"prompt_tokens\":{}}}",
            escape_json(arch),
            template_key(chosen_tpl),
            prompt_tokens.len()
        ),
    );

    let mut client_gone = false;
    let mut utf8 = Utf8StreamDecoder::new();
    let res = generate_tokens_with_control(
        &mut cached.model,
        &mut sampler,
        &prompt_tokens,
        max_tokens,
        &cached.stop_ids,
        Some(&cancel_flag),
        |tok| {
            if client_gone {
                return;
            }
            let piece = utf8.push_token(&cached.tokenizer, tok);
            if piece.is_empty() {
                return;
            }
            let data = format!("{{\"text\":\"{}\"}}", escape_json(&piece));
            if write_sse_event(writer, "token", &data).is_err() {
                client_gone = true;
                cancel_flag.store(true, Ordering::Release);
            }
        },
    );
    let tail = utf8.flush();
    if !tail.is_empty() && !client_gone {
        let data = format!("{{\"text\":\"{}\"}}", escape_json(&tail));
        let _ = write_sse_event(writer, "token", &data);
    }

    let stopped = cancel_flag.load(Ordering::Acquire);
    match res {
        Ok((_, stats)) => {
            let done = format!(
                "{{\"prompt_tokens\":{},\"generated_tokens\":{},\"prefill_secs\":{:.6},\"decode_secs\":{:.6},\"elapsed_secs\":{:.6},\"pp_tokens_per_sec\":{:.2},\"tg_tokens_per_sec\":{:.2},\"tokens_per_sec\":{:.2},\"weight_bytes\":{weights_bytes},\"ctx_len\":{ctx_len},\"stopped\":{stopped},\"template\":\"{}\",\"arch\":\"{}\"}}",
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.prefill_secs,
                stats.decode_secs,
                stats.elapsed_secs,
                stats.prefill_tokens_per_sec(),
                stats.decode_tokens_per_sec(),
                stats.decode_tokens_per_sec(),
                template_key(chosen_tpl),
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

fn handle_openai_chat(
    writer: &mut TcpStream,
    cfg: &SharedConfig,
    state: &mut ServerState,
    body: &[u8],
) -> Result<()> {
    let body_str = std::str::from_utf8(body).map_err(|_| NyrakError::InvalidData {
        context: "handle_openai_chat",
        message: "request body is not valid UTF-8".to_string(),
    })?;
    let fields = parse_flat_json(body_str);
    let messages = parse_chat_messages_json(body_str);
    if messages.is_empty() {
        return write_json(
            writer,
            400,
            "Bad Request",
            r#"{"error":{"message":"messages array is required and cannot be empty"}}"#,
        );
    }

    let model_name = match fields.get("model").filter(|s| !s.is_empty()) {
        Some(m) => m.clone(),
        None => {
            let mut paths = Vec::new();
            collect_gguf_files(&cfg.models_dir, &cfg.models_dir, 0, &mut paths);
            paths.sort_by(|a, b| a.0.cmp(&b.0));
            match paths.first() {
                Some((n, _)) => n.clone(),
                None => {
                    return write_json(
                        writer,
                        400,
                        "Bad Request",
                        r#"{"error":{"message":"no models available"}}"#,
                    );
                }
            }
        }
    };

    let stream = fields.get("stream").map(|s| s == "true").unwrap_or(false);
    let max_tokens = fields
        .get("max_tokens")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(256)
        .clamp(1, MAX_TOKENS_CAP);
    let temperature = fields
        .get("temperature")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.7)
        .clamp(0.0, 2.0);
    let top_p = fields
        .get("top_p")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.9)
        .clamp(0.0, 1.0);
    let repeat_penalty = fields
        .get("repeat_penalty")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(1.0)
        .clamp(1.0, 2.5);
    let host_threads = HostInfo::detect().logical_threads.max(1);
    let threads = fields
        .get("threads")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| AdaptationPlan::compute(HostProfile::Live, active_simd_name()).recommended_threads)
        .clamp(1, host_threads);
    let top_k = fields
        .get("top_k")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(40);
    let seed = fields
        .get("seed")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(42);
    let ctx_cap = fields
        .get("ctx")
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0);
    let kv_type = fields.get("kv_type").and_then(|v| KvCacheType::parse(v));
    let cancel_flag = Arc::clone(&cfg.cancel_flag);
    cancel_flag.store(false, Ordering::Release);

    let cached = match ensure_loaded(cfg, state, &model_name, threads, ctx_cap, kv_type) {
        Ok(c) => c,
        Err(err) => {
            let msg = format!("{{\"error\":{{\"message\":\"{}\"}}}}", escape_json(&err.to_string()));
            return write_json(writer, 400, "Bad Request", &msg);
        }
    };

    let chosen_tpl = resolve_template(fields.get("template").map(|s| s.as_str()), cached.chat_template);
    let prompt = chosen_tpl.format_messages(&messages);
    let prompt_tokens = cached
        .tokenizer
        .encode(&prompt, cached.tokenizer.should_add_bos());
    let mut sampler = Sampler::new(SamplerConfig {
        temperature,
        top_k,
        top_p,
        repeat_penalty,
        seed,
        ..SamplerConfig::default()
    });

    if stream {
        write_sse_headers(writer)?;
        let mut client_gone = false;
        let mut utf8 = Utf8StreamDecoder::new();
        let _ = generate_tokens_with_control(
            &mut cached.model,
            &mut sampler,
            &prompt_tokens,
            max_tokens,
            &cached.stop_ids,
            Some(&cancel_flag),
            |tok| {
                if client_gone {
                    return;
                }
                let piece = utf8.push_token(&cached.tokenizer, tok);
                if piece.is_empty() {
                    return;
                }
                let chunk = format!(
                    "{{\"id\":\"nyrak-chat\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}",
                    escape_json(&model_name),
                    escape_json(&piece)
                );
                if writer.write_all(format!("data: {chunk}\n\n").as_bytes()).is_err()
                    || writer.flush().is_err()
                {
                    client_gone = true;
                    cancel_flag.store(true, Ordering::Relaxed);
                }
            },
        );
        let tail = utf8.flush();
        if !tail.is_empty() && !client_gone {
            let chunk = format!(
                "{{\"id\":\"nyrak-chat\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}",
                escape_json(&model_name),
                escape_json(&tail)
            );
            let _ = writer.write_all(format!("data: {chunk}\n\n").as_bytes());
        }
        let _ = writer.write_all(b"data: [DONE]\n\n");
        let _ = writer.flush();
        return Ok(());
    }

    let mut content = String::new();
    let mut utf8 = Utf8StreamDecoder::new();
    let res = generate_tokens_with_control(
        &mut cached.model,
        &mut sampler,
        &prompt_tokens,
        max_tokens,
        &cached.stop_ids,
        Some(&cancel_flag),
        |tok| {
            content.push_str(&utf8.push_token(&cached.tokenizer, tok));
        },
    );
    content.push_str(&utf8.flush());
    match res {
        Ok((_, stats)) => {
            let payload = format!(
                "{{\"id\":\"nyrak-chat\",\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                escape_json(&model_name),
                escape_json(&content),
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.prompt_tokens + stats.generated_tokens
            );
            write_json(writer, 200, "OK", &payload)
        }
        Err(err) => {
            let msg = format!("{{\"error\":{{\"message\":\"{}\"}}}}", escape_json(&err.to_string()));
            write_json(writer, 500, "Internal Server Error", &msg)
        }
    }
}

fn handle_speculate(writer: &mut TcpStream, cfg: &SharedConfig, body: &[u8]) -> Result<()> {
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

    let draft_path = match resolve_model_path(&cfg.models_dir, draft_name) {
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
    let target_path = match resolve_model_path(&cfg.models_dir, target_name) {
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

    let prompt_tokens = tokenizer.encode(&prompt, tokenizer.should_add_bos());
    write_sse_headers(writer)?;

    let mut client_gone = false;
    let mut utf8 = Utf8StreamDecoder::new();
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
            let piece = utf8.push_token(&tokenizer, tok);
            if piece.is_empty() {
                return;
            }
            let data = format!("{{\"text\":\"{}\"}}", escape_json(&piece));
            if write_sse_event(writer, "token", &data).is_err() {
                client_gone = true;
            }
        },
    );
    let tail = utf8.flush();
    if !tail.is_empty() && !client_gone {
        let data = format!("{{\"text\":\"{}\"}}", escape_json(&tail));
        let _ = write_sse_event(writer, "token", &data);
    }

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
        } else if chars[i] == '[' || chars[i] == '{' {
            // Skip nested JSON arrays/objects cleanly so trailing top-level keys are still parsed.
            let open = chars[i];
            let close = if open == '[' { ']' } else { '}' };
            let mut depth = 0usize;
            while i < n {
                if chars[i] == '"' {
                    if let Some((_, next)) = read_json_string(&chars, i) {
                        i = next;
                        continue;
                    }
                    break;
                }
                if chars[i] == open {
                    depth += 1;
                } else if chars[i] == close {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        i += 1;
                        break;
                    }
                }
                i += 1;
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
