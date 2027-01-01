//! Lightweight clickable Terminal UI (Claude Code / OpenCode style) in 100% pure Rust `std`.
//!
//! Features:
//! - Alternate screen buffer + raw terminal mode (`SetConsoleMode` on Windows, `termios` on Unix).
//! - SGR mouse tracking (`\x1b[?1000h\x1b[?1006h`) + wheel scroll + full keyboard navigation.
//! - Panic-safe `Drop` guard that always restores cursor, mouse mode, and terminal flags.
//! - Left sidebar (models with fit/arch badge + RAM bar + autotuned threads), top status strip,
//!   streaming chat area with collapsible `<think>...</think>` toggle, and clickable bottom chips.

use crate::adapt::{AdaptationPlan, HostProfile};
use crate::backend::cpu::CpuBackend;
use crate::backend::simd::active_simd_name;
use crate::chat::{ChatMessage, ChatRole, ChatTemplate};
use crate::doctor::{HostInfo, PreflightReport};
use crate::error::Result;
use crate::generate::generate_tokens_with_control;
use crate::gguf::GgufFile;
use crate::kv_cache::KvCacheType;
use crate::model::Model;
use crate::registry::{load_model_auto_with_ctx, LoadedModel};
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::{Tokenizer, Utf8StreamDecoder};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const CTX_PRESETS: &[usize] = &[512, 1024, 2048, 4096, 8192, 16384];
const KV_PRESETS: &[KvCacheType] = &[KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8_0];
const TPL_PRESETS: &[&str] = &["auto", "raw", "chatml", "llama3", "zephyr", "gemma", "phi3", "grison"];

/// Clickable rectangular hit-region recorded during each TUI render pass.
#[derive(Debug, Clone)]
struct HitBox {
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
    action: UiAction,
}

#[derive(Debug, Clone)]
enum UiAction {
    SelectModel(usize),
    CycleCtx,
    CycleKv,
    ToggleThink,
    CycleThreads,
    CycleTemp,
    CycleTopP,
    CycleTopK,
    CycleRepeat,
    CycleTemplate,
    Stop,
    Clear,
    Regenerate,
    Export,
    Send,
    Quit,
}

#[derive(Debug, Clone)]
struct ModelEntry {
    name: String,
    path: PathBuf,
    arch: String,
    verdict: String,
    file_mib: f64,
}

#[derive(Debug, Clone)]
struct TuiMessage {
    role: ChatRole,
    content: String,
    stats: String,
}

/// Interactive state for the pure-Rust clickable TUI.
pub struct TuiApp {
    models_dir: PathBuf,
    models: Vec<ModelEntry>,
    selected: usize,
    messages: Vec<TuiMessage>,
    input: String,
    status_note: String,
    ctx_idx: usize,
    kv_idx: usize,
    tpl_idx: usize,
    show_think: bool,
    threads: usize,
    max_threads: usize,
    temp_idx: usize,
    top_p_idx: usize,
    top_k_idx: usize,
    repeat_idx: usize,
    scroll: usize,
    last_tg: f64,
    last_pp: f64,
    loaded_key: Option<(PathBuf, usize, usize, KvCacheType)>,
    loaded: Option<(LoadedModel<CpuBackend>, Tokenizer, ChatTemplate, Vec<usize>)>,
    hits: Vec<HitBox>,
    cols: usize,
    rows: usize,
    cancel: Arc<AtomicBool>,
    should_quit: bool,
}

const TEMPS: &[f32] = &[0.0, 0.3, 0.5, 0.7, 1.0];
const TOP_PS: &[f32] = &[0.8, 0.9, 0.95, 1.0];
const TOP_KS: &[usize] = &[10, 20, 40, 80];
const REPEATS: &[f32] = &[1.0, 1.05, 1.1, 1.15, 1.25];

impl TuiApp {
    pub fn new(models_dir: PathBuf) -> Self {
        let host = HostInfo::detect();
        let plan = AdaptationPlan::compute(HostProfile::Live, active_simd_name());
        let models = scan_models(&models_dir, host);
        let (cols, rows) = term::terminal_size();
        Self {
            models_dir,
            models,
            selected: 0,
            messages: Vec::new(),
            input: String::new(),
            status_note: "Click chips or type a message · Enter=Send · Esc/Ctrl+C=Quit".to_string(),
            ctx_idx: 3, // 4096
            kv_idx: 2,  // q8_0 default for memory efficiency
            tpl_idx: 0, // auto
            show_think: false,
            threads: plan.recommended_threads.max(1),
            max_threads: host.logical_threads.max(1),
            temp_idx: 3,   // 0.7
            top_p_idx: 1,  // 0.9
            top_k_idx: 2,  // 40
            repeat_idx: 2, // 1.1
            scroll: 0,
            last_tg: 0.0,
            last_pp: 0.0,
            loaded_key: None,
            loaded: None,
            hits: Vec::new(),
            cols,
            rows,
            cancel: Arc::new(AtomicBool::new(false)),
            should_quit: false,
        }
    }

    fn ctx_cap(&self) -> usize {
        CTX_PRESETS[self.ctx_idx]
    }
    fn kv_type(&self) -> KvCacheType {
        KV_PRESETS[self.kv_idx]
    }
    fn tpl_name(&self) -> &'static str {
        TPL_PRESETS[self.tpl_idx]
    }
    fn temp(&self) -> f32 {
        TEMPS[self.temp_idx]
    }
    fn top_p(&self) -> f32 {
        TOP_PS[self.top_p_idx]
    }
    fn top_k(&self) -> usize {
        TOP_KS[self.top_k_idx]
    }
    fn repeat_penalty(&self) -> f32 {
        REPEATS[self.repeat_idx]
    }

    fn render(&mut self, out: &mut impl Write) -> io::Result<()> {
        let (c, r) = term::terminal_size();
        self.cols = c.max(60);
        self.rows = r.max(18);
        self.hits.clear();

        let host = HostInfo::detect();
        let ram_text = match (host.total_ram_bytes, host.avail_ram_bytes) {
            (Some(t), Some(a)) => format!(
                "{:.1}/{:.1} GiB",
                (t.saturating_sub(a)) as f64 / (1024.0 * 1024.0 * 1024.0),
                t as f64 / (1024.0 * 1024.0 * 1024.0)
            ),
            _ => "RAM n/a".to_string(),
        };
        let active_name = self
            .models
            .get(self.selected)
            .map(|m| m.name.as_str())
            .unwrap_or("none");

        let mut frame = String::with_capacity(8192);
        frame.push_str("\x1b[H\x1b[2J");

        // Row 1: Top status strip (warm charcoal + terracotta accent)
        let header = format!(
            " Nyrak  │  {}  │  {:.1} tg t/s  │  {:.0} pp t/s  │  RAM {}  │  {} ",
            truncate(active_name, 26),
            self.last_tg,
            self.last_pp,
            ram_text,
            truncate(active_simd_name(), 22)
        );
        frame.push_str("\x1b[1;1H\x1b[48;2;36;34;30m\x1b[38;2;237;232;223m");
        frame.push_str(&pad_to(&header, self.cols));
        frame.push_str("\x1b[0m");

        // Sidebar width
        let side_w = if self.cols >= 96 { 28usize } else { 22usize };
        let main_x = side_w + 2;
        let main_w = self.cols.saturating_sub(main_x).max(20);
        let body_top = 2usize;
        let body_bot = self.rows.saturating_sub(5).max(body_top + 4);
        let body_h = body_bot - body_top + 1;

        // Left sidebar: Models + RAM bar + Threads
        frame.push_str(&format!("\x1b[{body_top};1H\x1b[38;2;201;98;59m\x1b[1m Models\x1b[0m"));
        for (i, m) in self.models.iter().take(body_h.saturating_sub(4)).enumerate() {
            let y = body_top + 1 + i;
            let sel = i == self.selected;
            let badge = match m.verdict.as_str() {
                "FITS_COMFORTABLY" => "\x1b[38;2;120;179;139m●\x1b[0m",
                "TIGHT_FIT" => "\x1b[38;2;212;163;89m●\x1b[0m",
                _ => "\x1b[38;2;217;122;114m●\x1b[0m",
            };
            let bg = if sel { "\x1b[48;2;46;37;32m" } else { "" };
            let name = truncate(&m.name, side_w.saturating_sub(4));
            frame.push_str(&format!("\x1b[{y};1H{bg}{badge} {}\x1b[0m", pad_to(&name, side_w.saturating_sub(3))));
            self.hits.push(HitBox {
                x1: 1,
                y1: y,
                x2: side_w,
                y2: y,
                action: UiAction::SelectModel(i),
            });
        }
        if self.models.is_empty() {
            frame.push_str(&format!(
                "\x1b[{};1H\x1b[38;2;140;132;119m (drop .gguf in models/)\x1b[0m",
                body_top + 1
            ));
        }

        // Sidebar selected-model badge + RAM summary at bottom of sidebar
        if let Some(m) = self.models.get(self.selected) {
            let meta_y = body_bot.saturating_sub(2);
            let meta = format!(" {} · {:.1} MiB", m.arch, m.file_mib);
            frame.push_str(&format!(
                "\x1b[{meta_y};1H\x1b[38;2;140;132;119m{}\x1b[0m",
                truncate(&meta, side_w.saturating_sub(1))
            ));
        }
        let ram_y = body_bot.saturating_sub(1);
        frame.push_str(&format!(
            "\x1b[{ram_y};1H\x1b[38;2;176;168;154m {} · {}T\x1b[0m",
            truncate(&ram_text, side_w.saturating_sub(6)),
            self.threads
        ));

        // Vertical divider
        for y in body_top..=body_bot {
            frame.push_str(&format!("\x1b[{y};{}H\x1b[38;2;58;55;48m│\x1b[0m", side_w + 1));
        }

        // Main chat transcript (with collapsible <think>...</think>!)
        let mut lines: Vec<String> = Vec::new();
        if self.messages.is_empty() {
            lines.push(String::new());
            lines.push("\x1b[38;2;140;132;119mPick a model on the left, adjust chips below, and start chatting offline.\x1b[0m".to_string());
            lines.push(format!(
                "\x1b[38;2;140;132;119mModels dir: {}\x1b[0m",
                self.models_dir.display()
            ));
        } else {
            for msg in &self.messages {
                let (label, color) = match msg.role {
                    ChatRole::User => ("You", "\x1b[38;2;201;98;59m"),
                    ChatRole::Assistant => ("Nyrak", "\x1b[38;2;120;179;139m"),
                    ChatRole::System => ("Sys", "\x1b[38;2;176;168;154m"),
                };
                if msg.stats.is_empty() {
                    lines.push(format!("{color}\x1b[1m{label}\x1b[0m"));
                } else {
                    lines.push(format!("{color}\x1b[1m{label}\x1b[0m \x1b[38;2;140;132;119m{}\x1b[0m", msg.stats));
                }
                let display = filter_think_blocks(&msg.content, self.show_think);
                for wrapped in wrap_text(&display, main_w.saturating_sub(2)) {
                    lines.push(format!("  {wrapped}"));
                }
                lines.push(String::new());
            }
        }

        let max_scroll = lines.len().saturating_sub(body_h);
        if self.scroll > max_scroll {
            self.scroll = max_scroll;
        }
        let start = lines.len().saturating_sub(body_h + self.scroll);
        let end = (start + body_h).min(lines.len());
        for (row_off, line) in lines[start..end].iter().enumerate() {
            frame.push_str(&format!("\x1b[{};{}H{line}", body_top + row_off, main_x));
        }

        // Clickable Chips Row 1 (settings)
        let chip_y1 = body_bot + 1;
        let chips_r1 = [
            (format!("[c:{}]", self.ctx_cap()), UiAction::CycleCtx),
            (format!("[kv:{}]", self.kv_type().as_str()), UiAction::CycleKv),
            (
                format!("[think:{}]", if self.show_think { "show" } else { "hide" }),
                UiAction::ToggleThink,
            ),
            (format!("[T:{}]", self.threads), UiAction::CycleThreads),
            (format!("[temp:{:.1}]", self.temp()), UiAction::CycleTemp),
            (format!("[p:{:.2}]", self.top_p()), UiAction::CycleTopP),
            (format!("[k:{}]", self.top_k()), UiAction::CycleTopK),
            (format!("[rep:{:.2}]", self.repeat_penalty()), UiAction::CycleRepeat),
            (format!("[tpl:{}]", self.tpl_name()), UiAction::CycleTemplate),
        ];
        draw_chips(&mut frame, &mut self.hits, 1, chip_y1, self.cols, &chips_r1);

        // Clickable Chips Row 2 (actions)
        let chip_y2 = body_bot + 2;
        let chips_r2 = [
            ("[Send]".to_string(), UiAction::Send),
            ("[Stop]".to_string(), UiAction::Stop),
            ("[Clear]".to_string(), UiAction::Clear),
            ("[Regenerate]".to_string(), UiAction::Regenerate),
            ("[Export]".to_string(), UiAction::Export),
            ("[Quit]".to_string(), UiAction::Quit),
        ];
        draw_chips(&mut frame, &mut self.hits, 1, chip_y2, self.cols, &chips_r2);

        // Input Box Row
        let input_y = body_bot + 3;
        let prompt_line = format!("> {}", self.input);
        frame.push_str(&format!(
            "\x1b[{input_y};1H\x1b[48;2;45;43;38m\x1b[38;2;237;232;223m{}\x1b[0m",
            pad_to(&truncate(&prompt_line, self.cols.saturating_sub(1)), self.cols)
        ));

        // Status / Hint Row
        let status_y = body_bot + 4;
        if status_y <= self.rows {
            frame.push_str(&format!(
                "\x1b[{status_y};1H\x1b[38;2;140;132;119m {}\x1b[0m",
                truncate(&self.status_note, self.cols.saturating_sub(2))
            ));
        }

        // Move cursor to end of input
        let cur_x = (3 + self.input.chars().count()).min(self.cols);
        frame.push_str(&format!("\x1b[{input_y};{cur_x}H"));

        out.write_all(frame.as_bytes())?;
        out.flush()
    }

    fn apply_action(&mut self, action: UiAction, out: &mut impl Write) -> Result<()> {
        match action {
            UiAction::SelectModel(i) => {
                if i < self.models.len() {
                    self.selected = i;
                    self.status_note = format!("Selected {}", self.models[i].name);
                }
            }
            UiAction::CycleCtx => {
                self.ctx_idx = (self.ctx_idx + 1) % CTX_PRESETS.len();
                self.status_note = format!("Context cap set to {}", self.ctx_cap());
            }
            UiAction::CycleKv => {
                self.kv_idx = (self.kv_idx + 1) % KV_PRESETS.len();
                self.status_note = format!("KV cache set to {}", self.kv_type().as_str());
            }
            UiAction::ToggleThink => {
                self.show_think = !self.show_think;
                self.status_note = if self.show_think {
                    "Showing <think> blocks".to_string()
                } else {
                    "Collapsing <think> blocks".to_string()
                };
            }
            UiAction::CycleThreads => {
                self.threads = if self.threads >= self.max_threads {
                    1
                } else {
                    (self.threads + 1).min(self.max_threads)
                };
                self.status_note = format!("Threads set to {}", self.threads);
            }
            UiAction::CycleTemp => self.temp_idx = (self.temp_idx + 1) % TEMPS.len(),
            UiAction::CycleTopP => self.top_p_idx = (self.top_p_idx + 1) % TOP_PS.len(),
            UiAction::CycleTopK => self.top_k_idx = (self.top_k_idx + 1) % TOP_KS.len(),
            UiAction::CycleRepeat => self.repeat_idx = (self.repeat_idx + 1) % REPEATS.len(),
            UiAction::CycleTemplate => self.tpl_idx = (self.tpl_idx + 1) % TPL_PRESETS.len(),
            UiAction::Stop => {
                self.cancel.store(true, Ordering::Release);
                self.status_note = "Stop requested".to_string();
            }
            UiAction::Clear => {
                self.messages.clear();
                self.scroll = 0;
                self.status_note = "Cleared conversation".to_string();
            }
            UiAction::Regenerate => {
                while self.messages.last().map(|m| m.role == ChatRole::Assistant).unwrap_or(false) {
                    self.messages.pop();
                }
                if self.messages.iter().any(|m| m.role == ChatRole::User) {
                    self.generate_reply(out)?;
                }
            }
            UiAction::Export => {
                let path = PathBuf::from("nyrak-chat-export.md");
                let mut md = String::from("# Nyrak TUI Chat Export\n\n");
                for m in &self.messages {
                    let who = match m.role {
                        ChatRole::User => "User",
                        ChatRole::Assistant => "Assistant",
                        ChatRole::System => "System",
                    };
                    md.push_str(&format!("## {who}\n\n{}\n\n", m.content));
                }
                let _ = fs::write(&path, md);
                self.status_note = format!("Exported to {}", path.display());
            }
            UiAction::Send => {
                let text = self.input.trim().to_string();
                if !text.is_empty() {
                    self.input.clear();
                    self.messages.push(TuiMessage {
                        role: ChatRole::User,
                        content: text,
                        stats: String::new(),
                    });
                    self.scroll = 0;
                    self.generate_reply(out)?;
                }
            }
            UiAction::Quit => {
                self.should_quit = true;
            }
        }
        Ok(())
    }

    fn ensure_model_loaded(&mut self) -> Result<()> {
        let Some(entry) = self.models.get(self.selected) else {
            return Err(crate::error::NyrakError::InvalidData {
                context: "tui",
                message: "no .gguf models found in models directory".to_string(),
            });
        };
        let key = (entry.path.clone(), self.threads, self.ctx_cap(), self.kv_type());
        if self.loaded_key.as_ref() == Some(&key) && self.loaded.is_some() {
            return Ok(());
        }
        let gguf = GgufFile::load(&entry.path)?;
        let tok = Tokenizer::from_gguf(&gguf)?;
        let arch = gguf.architecture().unwrap_or("");
        let tpl_meta = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str());
        let detected = ChatTemplate::detect(tpl_meta, arch);
        let stops = tok.stop_token_ids();
        let mut model =
            load_model_auto_with_ctx(&gguf, CpuBackend::new(self.threads), None, Some(self.ctx_cap()))?;
        model.set_kv_type(self.kv_type());
        self.loaded = Some((model, tok, detected, stops));
        self.loaded_key = Some(key);
        Ok(())
    }

    fn generate_reply(&mut self, out: &mut impl Write) -> Result<()> {
        self.status_note = "Loading / generating…".to_string();
        let _ = self.render(out);

        if let Err(err) = self.ensure_model_loaded() {
            self.status_note = format!("Load error: {err}");
            return Ok(());
        }

        self.messages.push(TuiMessage {
            role: ChatRole::Assistant,
            content: String::new(),
            stats: String::new(),
        });
        let msg_idx = self.messages.len() - 1;
        let chat_msgs: Vec<ChatMessage> = self.messages[..msg_idx]
            .iter()
            .map(|m| ChatMessage {
                role: m.role,
                content: m.content.clone(),
            })
            .collect();

        let tpl_name = self.tpl_name();
        let temp = TEMPS[self.temp_idx];
        let top_p = TOP_PS[self.top_p_idx];
        let top_k = TOP_KS[self.top_k_idx];
        let repeat_penalty = REPEATS[self.repeat_idx];

        let mut loaded = self.loaded.take().unwrap();
        let chosen_tpl = match tpl_name {
            "auto" => loaded.2,
            name => ChatTemplate::parse(name).unwrap_or(loaded.2),
        };
        let prompt = chosen_tpl.format_messages(&chat_msgs);
        let prompt_ids = loaded.1.encode(&prompt, loaded.1.should_add_bos());
        let max_new = 512.min(loaded.0.config().context_len.saturating_sub(prompt_ids.len()));
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: temp,
            top_p,
            top_k,
            repeat_penalty,
            ..SamplerConfig::default()
        });

        self.cancel.store(false, Ordering::Release);
        let cancel_bg = Arc::clone(&self.cancel);
        let (tx, rx) = std::sync::mpsc::channel::<std::result::Result<String, String>>();
        let mut stop_hit = self
            .hits
            .iter()
            .find(|h| matches!(h.action, UiAction::Stop))
            .map(|h| (h.x1, h.y1, h.x2, h.y2));
        if stop_hit.is_none() {
            let _ = self.render(out);
            stop_hit = self
                .hits
                .iter()
                .find(|h| matches!(h.action, UiAction::Stop))
                .map(|h| (h.x1, h.y1, h.x2, h.y2));
        }

        let mut last_render = std::time::Instant::now();
        let mut final_res: Option<Result<(Vec<usize>, crate::generate::GenerationStats)>> = None;

        std::thread::scope(|s| {
            let tx_bg = tx.clone();
            let handle = s.spawn(move || {
                let (model, tok, _detected, stops) = &mut loaded;
                let mut utf8 = Utf8StreamDecoder::new();
                let res = generate_tokens_with_control(
                    model,
                    &mut sampler,
                    &prompt_ids,
                    max_new,
                    stops,
                    Some(&cancel_bg),
                    |id| {
                        let piece = utf8.push_token(tok, id);
                        if !piece.is_empty() {
                            let _ = tx_bg.send(Ok(piece));
                        }
                    },
                );
                let tail = utf8.flush();
                if !tail.is_empty() {
                    let _ = tx_bg.send(Ok(tail));
                }
                drop(tx_bg);
                (loaded, res)
            });
            drop(tx);

            loop {
                // Non-blocking poll for [Stop] click, Esc, or Ctrl+C while streaming live.
                if term::poll_cancel_input(stop_hit) {
                    self.cancel.store(true, Ordering::Release);
                    self.status_note = "Stopping…".to_string();
                    let _ = self.render(out);
                }

                let mut dirty = false;
                let mut disconnected = false;
                loop {
                    match rx.try_recv() {
                        Ok(Ok(piece)) => {
                            self.messages[msg_idx].content.push_str(&piece);
                            dirty = true;
                        }
                        Ok(Err(e)) => {
                            self.messages[msg_idx].content.push_str(&format!("[error: {e}]"));
                            dirty = true;
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            disconnected = true;
                            break;
                        }
                    }
                }
                if dirty && (disconnected || last_render.elapsed() >= std::time::Duration::from_millis(25)) {
                    let _ = self.render(out);
                    last_render = std::time::Instant::now();
                }
                if disconnected {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(12));
            }

            if let Ok((returned, res)) = handle.join() {
                self.loaded = Some(returned);
                final_res = Some(res);
            }
        });

        match final_res {
            Some(Ok((_, stats))) => {
                self.last_tg = stats.decode_tokens_per_sec();
                self.last_pp = stats.prefill_tokens_per_sec();
                let stopped = if stats.stopped_by_cancel { " · stopped" } else { "" };
                self.messages[msg_idx].stats = format!(
                    "{:.1} tg · {:.0} pp · {} tok{stopped}",
                    self.last_tg, self.last_pp, stats.generated_tokens
                );
                self.status_note = if stats.stopped_by_cancel {
                    "Stopped".to_string()
                } else {
                    "Ready".to_string()
                };
            }
            Some(Err(err)) => {
                self.messages[msg_idx].content = format!("[error: {err}]");
                self.status_note = "Generation error".to_string();
            }
            None => {
                self.status_note = "Generation interrupted".to_string();
            }
        }
        Ok(())
    }
}

/// Launches the clickable pure-Rust TUI in an alternate screen buffer with panic-safe cleanup.
pub fn run_tui(models_dir: PathBuf) -> Result<()> {
    if !models_dir.exists() {
        let _ = fs::create_dir_all(&models_dir);
    }
    let _guard = term::TermGuard::enter()?;
    let mut app = TuiApp::new(models_dir);
    let mut stdout = io::stdout();
    let mut stdin = io::stdin();
    let mut buf = [0u8; 64];

    app.render(&mut stdout)?;
    while !app.should_quit {
        let n = match stdin.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => continue,
        };
        let slice = &buf[..n];
        if slice == [3] {
            // Ctrl+C
            break;
        }
        if slice == [27] {
            // Standalone Esc quits cleanly
            break;
        }
        if slice.starts_with(b"\x1b[<") {
            // SGR mouse event: `\x1b[<btn;x;yM` (press) or `m` (release)
            if let Ok(s) = std::str::from_utf8(&slice[3..]) {
                if let Some((btn, x, y, press)) = parse_sgr_mouse(s) {
                    if btn == 64 {
                        app.scroll = app.scroll.saturating_add(3);
                    } else if btn == 65 {
                        app.scroll = app.scroll.saturating_sub(3);
                    } else if press && btn == 0 {
                        let hit = app
                            .hits
                            .iter()
                            .find(|h| x >= h.x1 && x <= h.x2 && y >= h.y1 && y <= h.y2)
                            .map(|h| h.action.clone());
                        if let Some(act) = hit {
                            app.apply_action(act, &mut stdout)?;
                        }
                    }
                }
            }
        } else if slice == b"\x1b[A" {
            // Up arrow selects previous model
            if app.selected > 0 {
                app.selected -= 1;
            }
        } else if slice == b"\x1b[B" {
            // Down arrow selects next model
            if app.selected + 1 < app.models.len() {
                app.selected += 1;
            }
        } else if slice == b"\x1b[C" {
            app.apply_action(UiAction::CycleCtx, &mut stdout)?;
        } else if slice == b"\x1b[D" {
            app.apply_action(UiAction::CycleKv, &mut stdout)?;
        } else if slice == b"\t" {
            if !app.models.is_empty() {
                app.selected = (app.selected + 1) % app.models.len();
            }
        } else if slice == b"\r" || slice == b"\n" {
            app.apply_action(UiAction::Send, &mut stdout)?;
        } else if slice == [127] || slice == [8] {
            app.input.pop();
        } else if let Ok(text) = std::str::from_utf8(slice) {
            for ch in text.chars() {
                if !ch.is_control() {
                    app.input.push(ch);
                }
            }
        }
        app.render(&mut stdout)?;
    }
    Ok(())
}

/// Filters or expands `<think>...</think>` reasoning blocks for collapsible display.
pub fn filter_think_blocks(content: &str, show_think: bool) -> String {
    if show_think {
        return content.to_string();
    }
    let mut out = String::with_capacity(content.len());
    let mut rest = content;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        if let Some(end) = rest[start..].find("</think>") {
            out.push_str("[thinking hidden — click [think:hide] to expand]");
            rest = &rest[start + end + "</think>".len()..];
        } else {
            out.push_str("[thinking… click [think:hide] to expand]");
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Parses SGR mouse sequence body (`"btn;x;yM"` or `"btn;x;ym"`).
pub fn parse_sgr_mouse(body: &str) -> Option<(u32, usize, usize, bool)> {
    let press = body.contains('M');
    let end = body.find(|c| c == 'M' || c == 'm')?;
    let mut parts = body[..end].split(';');
    let btn = parts.next()?.parse().ok()?;
    let x = parts.next()?.parse().ok()?;
    let y = parts.next()?.parse().ok()?;
    Some((btn, x, y, press))
}

fn draw_chips(
    frame: &mut String,
    hits: &mut Vec<HitBox>,
    start_x: usize,
    y: usize,
    max_cols: usize,
    chips: &[(String, UiAction)],
) {
    let mut x = start_x;
    for (label, act) in chips {
        let w = label.chars().count();
        if x + w > max_cols {
            break;
        }
        frame.push_str(&format!(
            "\x1b[{y};{x}H\x1b[48;2;45;43;38m\x1b[38;2;237;232;223m{label}\x1b[0m"
        ));
        hits.push(HitBox {
            x1: x,
            y1: y,
            x2: x + w.saturating_sub(1),
            y2: y,
            action: act.clone(),
        });
        x += w + 1;
    }
}

fn scan_models(models_dir: &Path, host: HostInfo) -> Vec<ModelEntry> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(models_dir) else {
        return out;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
        {
            let name = p
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let file_mib = fs::metadata(&p).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);
            let (arch, verdict) = match GgufFile::load_header(&p) {
                Ok(h) => {
                    let rep = PreflightReport::analyze(&h, host);
                    (rep.architecture, rep.verdict.as_str().to_string())
                }
                Err(_) => ("invalid".to_string(), "ERROR".to_string()),
            };
            out.push(ModelEntry {
                name,
                path: p,
                arch,
                verdict,
                file_mib,
            });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn pad_to(s: &str, width: usize) -> String {
    let len = s.chars().count();
    if len >= width {
        return s.to_string();
    }
    let mut out = String::with_capacity(width);
    out.push_str(s);
    for _ in 0..(width - len) {
        out.push(' ');
    }
    out
}

fn wrap_text(s: &str, width: usize) -> Vec<String> {
    let w = width.max(8);
    let mut lines = Vec::new();
    for para in s.split('\n') {
        if para.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut cur = String::new();
        for ch in para.chars() {
            if cur.chars().count() >= w {
                lines.push(std::mem::take(&mut cur));
            }
            cur.push(ch);
        }
        lines.push(cur);
    }
    lines
}

mod term {
    use crate::error::Result;
    use std::io::{self, Write};

    /// RAII guard enabling raw terminal + alternate screen + SGR mouse tracking, restored on Drop.
    pub struct TermGuard {
        #[cfg(target_os = "windows")]
        orig_in: u32,
        #[cfg(target_os = "windows")]
        orig_out: u32,
        #[cfg(unix)]
        orig_termios: Vec<u8>,
    }

    impl TermGuard {
        pub fn enter() -> Result<Self> {
            let guard = platform::enter_raw()?;
            let mut out = io::stdout();
            let _ = out.write_all(b"\x1b[?1049h\x1b[?1000h\x1b[?1006h\x1b[2J\x1b[H");
            let _ = out.flush();
            Ok(guard)
        }
    }

    impl Drop for TermGuard {
        fn drop(&mut self) {
            let mut out = io::stdout();
            let _ = out.write_all(b"\x1b[?1006l\x1b[?1000l\x1b[?1049l\x1b[?25h\x1b[0m");
            let _ = out.flush();
            platform::restore(self);
        }
    }

    pub fn terminal_size() -> (usize, usize) {
        platform::size().unwrap_or((100, 30))
    }

    /// Non-blocking check for Escape, Ctrl+C, or a click on the `[Stop]` hitbox during streaming.
    pub fn poll_cancel_input(stop_hit: Option<(usize, usize, usize, usize)>) -> bool {
        platform::poll_cancel(stop_hit)
    }

    #[cfg(target_os = "windows")]
    mod platform {
        use super::TermGuard;
        use crate::error::Result;
        use core::ffi::c_void;

        const STD_INPUT_HANDLE: u32 = (-10i32) as u32;
        const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
        const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
        const ENABLE_VIRTUAL_TERMINAL_INPUT: u32 = 0x0200;
        const ENABLE_MOUSE_INPUT: u32 = 0x0010;
        const ENABLE_WINDOW_INPUT: u32 = 0x0008;
        const ENABLE_LINE_INPUT: u32 = 0x0002;
        const ENABLE_ECHO_INPUT: u32 = 0x0004;
        const ENABLE_PROCESSED_INPUT: u32 = 0x0001;
        const ENABLE_QUICK_EDIT_MODE: u32 = 0x0040;
        const ENABLE_EXTENDED_FLAGS: u32 = 0x0080;

        #[repr(C)]
        struct SmallRect {
            left: i16,
            top: i16,
            right: i16,
            bottom: i16,
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Coord {
            x: i16,
            y: i16,
        }
        #[repr(C)]
        struct ConsoleScreenBufferInfo {
            size: Coord,
            cursor_pos: Coord,
            attributes: u16,
            window: SmallRect,
            max_window_size: Coord,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct KeyEventRecord {
            b_key_down: i32,
            w_repeat_count: u16,
            w_virtual_key_code: u16,
            w_virtual_scan_code: u16,
            u_char: u16,
            dw_control_key_state: u32,
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MouseEventRecord {
            dw_mouse_position: Coord,
            dw_button_state: u32,
            dw_control_key_state: u32,
            dw_event_flags: u32,
        }
        #[repr(C)]
        union InputEventUnion {
            key_event: KeyEventRecord,
            mouse_event: MouseEventRecord,
            _pad: [u32; 4],
        }
        #[repr(C)]
        struct InputRecord {
            event_type: u16,
            event: InputEventUnion,
        }

        const KEY_EVENT: u16 = 0x0001;
        const MOUSE_EVENT: u16 = 0x0002;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
            fn GetConsoleMode(h_console: *mut c_void, lp_mode: *mut u32) -> i32;
            fn SetConsoleMode(h_console: *mut c_void, dw_mode: u32) -> i32;
            fn GetConsoleScreenBufferInfo(
                h_console: *mut c_void,
                lp_info: *mut ConsoleScreenBufferInfo,
            ) -> i32;
            fn GetNumberOfConsoleInputEvents(h_console: *mut c_void, lpc_events: *mut u32) -> i32;
            fn ReadConsoleInputW(
                h_console: *mut c_void,
                lp_buffer: *mut InputRecord,
                n_length: u32,
                lp_events_read: *mut u32,
            ) -> i32;
        }

        pub fn poll_cancel(stop_hit: Option<(usize, usize, usize, usize)>) -> bool {
            unsafe {
                let h_in = GetStdHandle(STD_INPUT_HANDLE);
                let mut count = 0u32;
                if GetNumberOfConsoleInputEvents(h_in, &mut count) == 0 || count == 0 {
                    return false;
                }
                let to_read = count.min(16);
                let mut records: [InputRecord; 16] = std::mem::zeroed();
                let mut read = 0u32;
                if ReadConsoleInputW(h_in, records.as_mut_ptr(), to_read, &mut read) == 0 {
                    return false;
                }
                let slice = &records[..read as usize];
                let mut vt = String::new();
                for rec in slice {
                    if rec.event_type == KEY_EVENT {
                        let ke = rec.event.key_event;
                        if ke.b_key_down != 0 {
                            if ke.u_char == 3 {
                                return true;
                            }
                            if ke.u_char != 0 {
                                if let Some(ch) = char::from_u32(ke.u_char as u32) {
                                    vt.push(ch);
                                }
                            } else if ke.w_virtual_key_code == 0x1B && slice.len() == 1 {
                                return true;
                            }
                        }
                    } else if rec.event_type == MOUSE_EVENT {
                        let me = rec.event.mouse_event;
                        // Left button pressed (`0x01`) with no move flag (`0`).
                        if me.dw_event_flags == 0 && (me.dw_button_state & 0x01) != 0 {
                            if let Some((x1, y1, x2, y2)) = stop_hit {
                                let x = me.dw_mouse_position.x as usize + 1;
                                let y = me.dw_mouse_position.y as usize + 1;
                                if x >= x1 && x <= x2 && y >= y1 && y <= y2 {
                                    return true;
                                }
                            }
                        }
                    }
                }
                if vt == "\x1b" {
                    return true;
                }
                if let Some(rest) = vt.strip_prefix("\x1b[<") {
                    if let Some((btn, x, y, press)) = super::super::parse_sgr_mouse(rest) {
                        if press && btn == 0 {
                            if let Some((x1, y1, x2, y2)) = stop_hit {
                                if x >= x1 && x <= x2 && y >= y1 && y <= y2 {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            false
        }

        pub fn enter_raw() -> Result<TermGuard> {
            let mut orig_in = 0u32;
            let mut orig_out = 0u32;
            unsafe {
                let h_in = GetStdHandle(STD_INPUT_HANDLE);
                let h_out = GetStdHandle(STD_OUTPUT_HANDLE);
                GetConsoleMode(h_in, &mut orig_in);
                GetConsoleMode(h_out, &mut orig_out);
                let new_in = (orig_in
                    & !(ENABLE_LINE_INPUT
                        | ENABLE_ECHO_INPUT
                        | ENABLE_PROCESSED_INPUT
                        | ENABLE_QUICK_EDIT_MODE))
                    | ENABLE_VIRTUAL_TERMINAL_INPUT
                    | ENABLE_MOUSE_INPUT
                    | ENABLE_WINDOW_INPUT
                    | ENABLE_EXTENDED_FLAGS;
                let new_out = orig_out | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
                SetConsoleMode(h_in, new_in);
                SetConsoleMode(h_out, new_out);
            }
            Ok(TermGuard { orig_in, orig_out })
        }

        pub fn restore(g: &TermGuard) {
            unsafe {
                SetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), g.orig_in);
                SetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), g.orig_out);
            }
        }

        pub fn size() -> Option<(usize, usize)> {
            unsafe {
                let mut info = std::mem::zeroed::<ConsoleScreenBufferInfo>();
                if GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &mut info) != 0 {
                    let cols = (info.window.right - info.window.left + 1).max(1) as usize;
                    let rows = (info.window.bottom - info.window.top + 1).max(1) as usize;
                    return Some((cols, rows));
                }
            }
            None
        }
    }

    #[cfg(unix)]
    mod platform {
        use super::TermGuard;
        use crate::error::Result;
        use std::process::Command;

        pub fn enter_raw() -> Result<TermGuard> {
            let orig = Command::new("stty")
                .args(["-g"])
                .stdin(std::process::Stdio::inherit())
                .output()
                .map(|o| o.stdout)
                .unwrap_or_default();
            let _ = Command::new("stty")
                .args(["raw", "-echo", "-isig"])
                .stdin(std::process::Stdio::inherit())
                .status();
            Ok(TermGuard { orig_termios: orig })
        }

        pub fn restore(g: &TermGuard) {
            if let Ok(s) = std::str::from_utf8(&g.orig_termios) {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    let _ = Command::new("stty")
                        .arg(trimmed)
                        .stdin(std::process::Stdio::inherit())
                        .status();
                    return;
                }
            }
            let _ = Command::new("stty")
                .arg("sane")
                .stdin(std::process::Stdio::inherit())
                .status();
        }

        pub fn size() -> Option<(usize, usize)> {
            let out = Command::new("stty")
                .arg("size")
                .stdin(std::process::Stdio::inherit())
                .output()
                .ok()?;
            let s = String::from_utf8_lossy(&out.stdout);
            let mut it = s.split_whitespace();
            let rows = it.next()?.parse().ok()?;
            let cols = it.next()?.parse().ok()?;
            Some((cols, rows))
        }

        pub fn poll_cancel(_stop_hit: Option<(usize, usize, usize, usize)>) -> bool {
            false
        }
    }

    #[cfg(all(not(target_os = "windows"), not(unix)))]
    mod platform {
        use super::TermGuard;
        use crate::error::Result;

        pub fn enter_raw() -> Result<TermGuard> {
            Ok(TermGuard {})
        }
        pub fn restore(_g: &TermGuard) {}
        pub fn size() -> Option<(usize, usize)> {
            Some((100, 30))
        }
        pub fn poll_cancel(_stop_hit: Option<(usize, usize, usize, usize)>) -> bool {
            false
        }
    }
}
