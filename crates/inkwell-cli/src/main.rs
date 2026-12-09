//! Interactive REPL over whichever models were compiled in, switched at
//! **runtime** with `/model inkling` | `/model northmini`.
//!
//! Which models exist is still a build-time question (the `model-*` Cargo
//! features, both on by default); which one is loaded is not. Only one is
//! ever resident: `/model` drops the current session — model, caches, GPU
//! buffers and background threads — before booting the next one, and the
//! per-response stats line prints RSS so a leak is visible rather than
//! merely denied.
//!
//! ```text
//! cargo run --release -p inkwell-cli
//! inkwell(-)› /model inkling
//! inkwell(inkling)› Qual è la capitale della Francia?
//! ```

#[cfg(all(feature = "model-inkling", target_os = "macos"))]
use std::cell::RefCell;
use std::io::{IsTerminal, Write};
use std::time::Instant;

use inkwell_cli::command::{Command, ModelKind, parse};
use inkwell_cli::interrupt;
use inkwell_cli::repl_input;
use inkwell_cli::session_file;
use inkwell_cli::spinner::{Spinner, SpinnerKind};
use inkwell_cli::splash;
#[cfg(all(feature = "model-inkling", target_os = "macos"))]
use inkwell_cli::stats::gib;
use inkwell_cli::stats::{RssTracker, TurnStats, bytes_human, kb, physical_ram_bytes};

#[cfg(all(feature = "model-inkling", target_os = "macos"))]
use inkwell_cli::inkling::{InklingSession, Section};
#[cfg(all(feature = "model-northmini", target_os = "macos"))]
use inkwell_cli::northmini::{self, MAX_CONTEXT_TOKENS, NorthMiniSession};

#[cfg(not(any(feature = "model-inkling", feature = "model-northmini")))]
compile_error!(
    "enable at least one `model-*` feature (the default `models-all` enables both `model-inkling` and `model-northmini`)"
);

const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const RED: &str = "\x1b[31m";
const RESET: &str = "\x1b[0m";

/// ANSI on a terminal, plain text when piped — one flag, checked once.
#[derive(Clone, Copy)]
struct Paint {
    on: bool,
}

impl Paint {
    fn detect() -> Self {
        Self {
            on: std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
        }
    }

    fn wrap(self, code: &str, text: &str) -> String {
        if self.on {
            format!("{code}{text}{RESET}")
        } else {
            text.to_string()
        }
    }

    fn dim(self, text: &str) -> String {
        self.wrap(DIM, text)
    }

    fn bold(self, text: &str) -> String {
        self.wrap(BOLD, text)
    }

    fn red(self, text: &str) -> String {
        self.wrap(RED, text)
    }

    /// Whether ANSI is on. The prompt is the one string this type does not
    /// paint: `repl_input` owns it (cyan, as ever) on both paths, and needs
    /// the flag rather than the wrapper.
    fn colored(self) -> bool {
        self.on
    }
}

/// The one resident model, or none. Each variant owns its own backend, so
/// dropping the variant releases every GPU buffer that model allocated.
enum Loaded {
    None,
    #[cfg(all(feature = "model-northmini", target_os = "macos"))]
    NorthMini(Box<NorthMiniSession>),
    #[cfg(all(feature = "model-inkling", target_os = "macos"))]
    Inkling(Box<InklingSession>),
}

impl Loaded {
    fn label(&self) -> &'static str {
        match self {
            Self::None => "-",
            #[cfg(all(feature = "model-northmini", target_os = "macos"))]
            Self::NorthMini(_) => ModelKind::NorthMini.label(),
            #[cfg(all(feature = "model-inkling", target_os = "macos"))]
            Self::Inkling(_) => ModelKind::Inkling.label(),
        }
    }
}

struct Repl {
    paint: Paint,
    loaded: Loaded,
    /// Optional user cap on generated tokens (`/tokens N`). `None` — the
    /// default — means no cap: a response ends when the model emits a stop
    /// token, when the context is full, or when the user presses Ctrl-C.
    max_tokens: Option<usize>,
    last: Option<(&'static str, TurnStats)>,
    rss: RssTracker,
}

/// The value the sessions want: `0` is their "no cap".
fn cap_value(max_tokens: Option<usize>) -> usize {
    max_tokens.unwrap_or(0)
}

fn cap_label(max_tokens: Option<usize>) -> String {
    max_tokens.map_or_else(
        || "no length limit (Ctrl-C interrupts)".to_string(),
        |n| format!("max {n} tokens per reply"),
    )
}

/// The one status-line component for every "please wait" moment (model
/// load, the stretch before the first streamed token) — both models paint
/// through this, never their own ad hoc `print!`.
fn spinner(kind: SpinnerKind, label: impl Into<String>) -> Spinner<std::io::Stdout> {
    Spinner::start(
        std::io::stdout(),
        std::io::stdout().is_terminal(),
        kind,
        label,
    )
}

/// The names `/load` can complete: every saved session on disk, whichever
/// model it belongs to, deduplicated (the same name may exist for both) and
/// sorted. Read fresh on each completion, so a `/save` in this very session
/// shows up in the next menu.
fn session_names() -> Vec<String> {
    let tags: Vec<&str> = ModelKind::ALL.iter().map(|k| k.label()).collect();
    let Ok(entries) = session_file::list(&tags) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries.into_iter().map(|entry| entry.name).collect();
    names.sort();
    names.dedup();
    names
}

fn main() {
    inkwell_core::wolf_easter_egg();
    Repl::new().run();
}

impl Repl {
    fn new() -> Self {
        Self {
            paint: Paint::detect(),
            loaded: Loaded::None,
            max_tokens: None,
            last: None,
            rss: RssTracker::default(),
        }
    }

    fn run(&mut self) {
        // From here on SIGINT ends the current *generation*: the handler
        // only sets a flag, and both decode loops read it once per token.
        interrupt::install();
        // The line editor is built before the banner so its startup line (the
        // history file) can join the banner's own facts.
        let mut input = repl_input::LineReader::new(self.paint.colored(), Box::new(session_names));
        self.banner(input.history_path());
        loop {
            let line = match input.read(self.loaded.label(), self.max_tokens) {
                repl_input::Input::Eof => {
                    println!();
                    break; // Ctrl-D, or the end of a piped script
                }
                // Ctrl-C at the *prompt*, seen as a key by the line editor
                // because it holds the terminal in raw mode. Nothing to
                // interrupt: hint, and stay alive.
                repl_input::Input::Interrupted => {
                    interrupt::reset();
                    println!("{}", self.paint.dim("(/quit to exit, Ctrl-D too)"));
                    continue;
                }
                repl_input::Input::Line(line) => line,
            };
            // The same Ctrl-C, on the piped path, where the terminal is not in
            // raw mode and SIGINT is a signal. `read_line` retries on EINTR
            // (std does this inside `read_until`, regardless of SA_RESTART —
            // measured), so the flag surfaces here, on the next Enter, rather
            // than the instant the key is pressed.
            if interrupt::is_set() {
                interrupt::reset();
                println!("{}", self.paint.dim("(/quit to exit, Ctrl-D too)"));
                if parse(&line) == Command::Empty {
                    continue;
                }
            }
            match parse(&line) {
                Command::Empty => {}
                Command::Quit => break,
                Command::Help => self.help(),
                Command::Unknown(text) => {
                    self.error(&format!("unknown command: {text}"));
                    self.help();
                }
                Command::Load(kind) => self.load(kind),
                Command::Tokens(n) => self.set_max_tokens(n),
                Command::Stats => self.print_last_stats(),
                Command::Clear => self.clear(),
                Command::SaveSession(name) => self.save_session(&name),
                Command::LoadSession(name) => self.load_session(&name),
                Command::ListSessions => self.list_sessions(),
                Command::Prompt(text) => self.prompt(&text),
            }
        }
        self.unload();
        println!("bye.");
    }

    fn banner(&mut self, history_path: Option<&std::path::PathBuf>) {
        let backend = if cfg!(target_os = "macos") {
            "metal"
        } else {
            "cuda"
        };
        let mut extra = vec![
            "/help for commands, /model inkling|northmini to load a model".to_string(),
            format!("no model loaded · {}", cap_label(self.max_tokens)),
        ];
        if let Some(path) = history_path {
            extra.push(format!(
                "/ opens the command menu · ↑↓ history · Ctrl-R search · history in {}",
                path.display()
            ));
        }
        #[cfg(target_os = "macos")]
        let gpu = inkwell_backend_metal::device_info::device_summary();
        #[cfg(not(target_os = "macos"))]
        let gpu = None;
        let facts = splash::Facts {
            version: env!("CARGO_PKG_VERSION").to_string(),
            backend: backend.to_string(),
            ram_bytes: physical_ram_bytes(),
            free_ram_bytes: inkwell_cli::stats::free_ram_bytes(),
            cpu: inkwell_cli::stats::cpu_brand_string(),
            gpu,
        };
        let tty = std::io::stdout().is_terminal();
        let no_color = std::env::var_os("NO_COLOR").is_some();
        let no_splash = std::env::var_os("INKWELL_NO_SPLASH").is_some_and(|v| v == "1");
        splash::print(
            &mut std::io::stdout(),
            tty,
            no_color,
            no_splash,
            &facts,
            &extra,
        );
    }

    fn help(&self) {
        let lines = [
            ("/model inkling", "load Inkling-Small (chat)"),
            ("/model northmini", "load North-Mini (multi-turn chat)"),
            (
                "/tokens N",
                "optional token limit per reply (/tokens off clears it, default)",
            ),
            ("/stats", "reprint the last reply's stats"),
            ("/clear", "clear the loaded model's conversation"),
            ("/save <name>", "write this conversation to sessions/"),
            ("/load <name>", "resume a saved conversation"),
            ("/sessions", "list saved conversations"),
            ("/help", "this list"),
            ("/quit", "exit (Ctrl-D too)"),
            ("<text>", "generate with the loaded model"),
            (
                "Ctrl-C",
                "interrupts the current generation, not the process",
            ),
            (
                "/ · Tab · ↑↓",
                "command menu, completion, history (Ctrl-R searches it)",
            ),
        ];
        for (verb, what) in lines {
            println!("  {:<18} {}", self.paint.bold(verb), self.paint.dim(what));
        }
        println!(
            "  {}",
            self.paint
                .dim("alias: /m i · /m nm · /t N · /q — INKWELL_GGUF_PATH and INKWELL_INKLING_GGUF choose the files")
        );
    }

    // --- loading ---------------------------------------------------------

    /// Drops the current session (and everything it owns) before anything
    /// new is allocated. The two sessions never coexist: this is the whole
    /// reason `/model` is safe on a 16 GB machine.
    fn unload(&mut self) {
        match &mut self.loaded {
            Loaded::None => return,
            #[cfg(all(feature = "model-northmini", target_os = "macos"))]
            Loaded::NorthMini(session) => session.shutdown(), // frees the persistent GPU KV cache
            #[cfg(all(feature = "model-inkling", target_os = "macos"))]
            Loaded::Inkling(session) => session.shutdown(), // frees the device cache's buffers
        }
        // Dropping the session drops its backend, and with it every Metal
        // buffer it still owns; dropping the model closes the prefetch
        // queue, which is what ends the reader and route-predictor threads.
        self.loaded = Loaded::None;
        self.last = None;
        let (now, peak) = self.rss.sample();
        println!(
            "{}",
            self.paint.dim(&format!(
                "model unloaded · RSS {} (peak {})",
                kb(now),
                kb(peak)
            ))
        );
    }

    fn load(&mut self, kind: ModelKind) {
        self.unload();
        match kind {
            ModelKind::Inkling => self.load_inkling(),
            ModelKind::NorthMini => self.load_northmini(),
        }
    }

    #[cfg(all(feature = "model-inkling", target_os = "macos"))]
    fn load_inkling(&mut self) {
        let path = inkwell_cli::inkling::default_gguf_path();
        if !path.exists() {
            self.error(&format!(
                "missing {} — set INKWELL_INKLING_GGUF",
                path.display()
            ));
            return;
        }
        let mut wait = spinner(
            SpinnerKind::Loading,
            format!("loading inkling from {}", path.display()),
        );
        let started = Instant::now();
        let result = InklingSession::boot(&path);
        wait.finish();
        match result {
            Ok(mut session) => {
                // `/tokens N` set before the model was loaded still applies.
                session.set_max_new_tokens(cap_value(self.max_tokens));
                session.set_interrupt(interrupt::flag());
                let (budget, resident, cpu_f32) = session.footprint_bytes();
                println!(
                    "  {} layers · device cache {} · resident block {} · f32 CPU-side {} · context {} tokens",
                    session.num_layers(),
                    gib(budget),
                    gib(resident),
                    gib(cpu_f32),
                    session.context_limit(),
                );
                self.loaded = Loaded::Inkling(Box::new(session));
                self.report_load(started);
            }
            Err(error) => self.error(&format!("boot Inkling: {error}")),
        }
    }

    #[cfg(not(all(feature = "model-inkling", target_os = "macos")))]
    fn load_inkling(&mut self) {
        self.error(
            "Inkling is not in this build (needs the `model-inkling` feature on macOS/Metal)",
        );
    }

    #[cfg(all(feature = "model-northmini", target_os = "macos"))]
    fn load_northmini(&mut self) {
        let path = northmini::default_gguf_path();
        if !path.exists() {
            self.error(&format!(
                "missing {} — set INKWELL_GGUF_PATH",
                path.display()
            ));
            return;
        }
        let mut wait = spinner(
            SpinnerKind::Loading,
            format!(
                "loading northmini from {} (49 layers + token_embd)",
                path.display()
            ),
        );
        let started = Instant::now();
        let mut session = northmini::boot(path);
        wait.finish();
        session.set_max_new_tokens(cap_value(self.max_tokens));
        session.set_interrupt(interrupt::flag());
        self.loaded = Loaded::NorthMini(Box::new(session));
        self.report_load(started);
    }

    #[cfg(not(all(feature = "model-northmini", target_os = "macos")))]
    fn load_northmini(&mut self) {
        self.error(
            "North-Mini is not in this build (needs the `model-northmini` feature on macOS/Metal)",
        );
    }

    fn report_load(&mut self, started: Instant) {
        let (now, peak) = self.rss.sample();
        println!(
            "{}",
            self.paint.dim(&format!(
                "ready in {:.2}s · RSS {} (peak {}) · {}",
                started.elapsed().as_secs_f64(),
                kb(now),
                kb(peak),
                cap_label(self.max_tokens),
            ))
        );
    }

    // --- settings and state ----------------------------------------------

    fn set_max_tokens(&mut self, cap: Option<usize>) {
        self.max_tokens = cap;
        let n = cap_value(cap);
        #[cfg(all(feature = "model-northmini", target_os = "macos"))]
        if let Loaded::NorthMini(session) = &mut self.loaded {
            session.set_max_new_tokens(n);
        }
        #[cfg(all(feature = "model-inkling", target_os = "macos"))]
        if let Loaded::Inkling(session) = &mut self.loaded {
            session.set_max_new_tokens(n);
        }
        #[cfg(not(all(
            any(feature = "model-inkling", feature = "model-northmini"),
            target_os = "macos"
        )))]
        let _ = n;
        println!("{}", self.paint.dim(&cap_label(cap)));
    }

    fn clear(&mut self) {
        match &mut self.loaded {
            Loaded::None => self.error("no model loaded"),
            #[cfg(all(feature = "model-northmini", target_os = "macos"))]
            Loaded::NorthMini(session) => match session.reset_conversation() {
                Ok(()) => println!(
                    "{}",
                    self.paint.dim("conversation cleared (KV cache empty)")
                ),
                Err(error) => println!(
                    "{}",
                    self.paint.red(&format!("reset conversation: {error}"))
                ),
            },
            #[cfg(all(feature = "model-inkling", target_os = "macos"))]
            Loaded::Inkling(session) => {
                if session.is_chat() {
                    session.reset_conversation();
                    println!(
                        "{}",
                        self.paint
                            .dim("conversation cleared (sequence state reset)")
                    );
                } else {
                    println!(
                        "{}",
                        self.paint.dim(
                            "this GGUF has no chat control tokens: every prompt is its own completion, nothing to clear"
                        )
                    );
                }
            }
        }
    }

    fn error(&self, message: &str) {
        println!("{}", self.paint.red(message));
    }

    // --- sessions ---------------------------------------------------------

    /// `/save <name>`: writes the loaded model's conversation to
    /// `sessions/<model>-<name>.iws`.
    ///
    /// For Inkling that includes the sequence state the prefill produced, so
    /// the matching `/load` costs a file read instead of a forward pass over
    /// the whole conversation. For North-Mini it is the conversation alone
    /// (see `NorthMiniSession::to_session_file` for why), and `/load` says so.
    fn save_session(&mut self, name: &str) {
        let file = match &self.loaded {
            Loaded::None => {
                self.error("no model loaded — nothing to save");
                return;
            }
            #[cfg(all(feature = "model-northmini", target_os = "macos"))]
            Loaded::NorthMini(session) => session.to_session_file(),
            #[cfg(all(feature = "model-inkling", target_os = "macos"))]
            Loaded::Inkling(session) => session.to_session_file(),
        };
        let path = match session_file::path_for(self.loaded.label(), name) {
            Ok(path) => path,
            Err(error) => {
                self.error(&error.to_string());
                return;
            }
        };
        match session_file::write(&path, &file) {
            Ok(bytes) => {
                let resume = if file.state.is_some() {
                    "resumes with zero prefill"
                } else {
                    "re-prefills on load"
                };
                println!(
                    "{}",
                    self.paint.dim(&format!(
                        "session {name} saved · {} tokens · {} · {} · {resume}",
                        file.kv_len,
                        bytes_human(bytes),
                        path.display(),
                    ))
                );
            }
            Err(error) => self.error(&format!("save session: {error}")),
        }
    }

    /// `/load <name>`: installs a saved conversation into the *matching*
    /// model. A session belongs to the model it was saved from — loading it
    /// into another one would replay token ids that mean something else — so
    /// this refuses a mismatch, and boots the right model itself when nothing
    /// is loaded yet.
    fn load_session(&mut self, name: &str) {
        if let Err(error) = session_file::validate_name(name) {
            self.error(&error.to_string());
            return;
        }
        if matches!(self.loaded, Loaded::None) {
            let Some(kind) = Self::saved_session_model(name) else {
                self.error(&format!(
                    "no model loaded and no saved session named `{name}` — /model inkling first, or /sessions to list"
                ));
                return;
            };
            println!(
                "{}",
                self.paint.dim(&format!(
                    "session {name} belongs to {}, loading it",
                    kind.label()
                ))
            );
            self.load(kind);
            if matches!(self.loaded, Loaded::None) {
                return; // the model failed to boot; `load` already said why
            }
        }

        let model = self.loaded.label();
        let path = match session_file::path_for(model, name) {
            Ok(path) => path,
            Err(error) => {
                self.error(&error.to_string());
                return;
            }
        };
        let file = match session_file::read(&path) {
            Ok(file) => file,
            Err(error) => {
                self.error(&format!("load session {name}: {error}"));
                return;
            }
        };

        let zero_prefill = file.state.is_some();
        let outcome = match &mut self.loaded {
            Loaded::None => return,
            #[cfg(all(feature = "model-northmini", target_os = "macos"))]
            Loaded::NorthMini(session) => session.load_session_file(&file),
            #[cfg(all(feature = "model-inkling", target_os = "macos"))]
            Loaded::Inkling(session) => session.load_session_file(&file),
        };
        match outcome {
            Ok(tokens) => {
                self.last = None;
                let how = if zero_prefill {
                    "zero prefill".to_string()
                } else {
                    format!("re-prefilled {tokens} tokens")
                };
                println!(
                    "{}",
                    self.paint
                        .dim(&format!("session {name} loaded · {tokens} tokens · {how}"))
                );
            }
            Err(error) => self.error(&format!("load session {name}: {error}")),
        }
    }

    /// Which model a saved session named `name` belongs to, when exactly one
    /// model has a session by that name. Ambiguity is not resolved silently:
    /// two models with the same session name means the user has to say which.
    fn saved_session_model(name: &str) -> Option<ModelKind> {
        let tags: Vec<&str> = ModelKind::ALL.iter().map(|k| k.label()).collect();
        let listed = session_file::list(&tags).ok()?;
        let mut matches = listed.iter().filter(|entry| entry.name == name);
        let first = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        ModelKind::from_label(&first.model)
    }

    /// `/sessions`: every saved session, with its size, newest naming scheme
    /// first — model, then name, so the list groups the way `/load` thinks.
    fn list_sessions(&self) {
        let tags: Vec<&str> = ModelKind::ALL.iter().map(|k| k.label()).collect();
        match session_file::list(&tags) {
            Ok(entries) if entries.is_empty() => {
                println!(
                    "{}",
                    self.paint.dim(&format!(
                        "no saved sessions in {}",
                        session_file::sessions_dir().display()
                    ))
                );
            }
            Ok(entries) => {
                for entry in entries {
                    println!(
                        "  {:<18} {}",
                        self.paint.bold(&entry.name),
                        self.paint
                            .dim(&format!("{} · {}", entry.model, bytes_human(entry.bytes))),
                    );
                }
            }
            Err(error) => self.error(&format!("list sessions: {error}")),
        }
    }

    // --- generation -------------------------------------------------------

    fn prompt(&mut self, text: &str) {
        match &mut self.loaded {
            Loaded::None => {
                self.error("no model loaded — /model inkling or /model northmini");
            }
            #[cfg(all(feature = "model-northmini", target_os = "macos"))]
            Loaded::NorthMini(_) => self.prompt_northmini(text),
            #[cfg(all(feature = "model-inkling", target_os = "macos"))]
            Loaded::Inkling(_) => self.prompt_inkling(text),
        }
    }

    #[cfg(all(feature = "model-northmini", target_os = "macos"))]
    #[allow(clippy::too_many_lines)] // one straight-line turn, not library code
    fn prompt_northmini(&mut self, text: &str) {
        let Loaded::NorthMini(session) = &mut self.loaded else {
            return;
        };
        let kv_position = session.kv_position();
        if kv_position >= MAX_CONTEXT_TOKENS {
            self.error(&format!(
                "context full: {kv_position}/{MAX_CONTEXT_TOKENS} positions — /clear to start over"
            ));
            return;
        }

        // A Ctrl-C from before this turn must not kill it on the first token.
        interrupt::reset();
        let paint = self.paint;
        let mut wait = spinner(SpinnerKind::Generation, "thinking");
        let mut printed = false;
        let result = session.respond_streaming(text, |delta| {
            if !printed {
                wait.finish();
                printed = true;
            }
            print!("{delta}");
            std::io::stdout().flush().ok();
        });
        wait.finish();

        match result {
            Ok(response) => {
                if printed {
                    println!();
                } else {
                    println!("{response}");
                }
            }
            Err(error) => {
                println!("{}", paint.red(&format!("[generation error: {error}]")));
                return;
            }
        }

        let stats = session.last_turn_stats();
        let kv = session.kv_position();
        let note = stop_note(session.last_stop_reason());
        self.last = Some((ModelKind::NorthMini.label(), stats));
        let extra = format!(" · kv {kv}/{MAX_CONTEXT_TOKENS}{note}");
        self.print_stats_line(stats, &extra);
    }

    #[cfg(all(feature = "model-inkling", target_os = "macos"))]
    fn prompt_inkling(&mut self, text: &str) {
        // A Ctrl-C from before this turn must not kill it on the first token.
        interrupt::reset();
        let paint = self.paint;
        let Loaded::Inkling(session) = &mut self.loaded else {
            return;
        };
        let chat = session.is_chat();
        let layers = session.num_layers();

        // The first forward pass reads every weight it touches from disk and
        // takes minutes cold, so the spinner shows where it is; once tokens
        // start arriving it gets out of the way for good. Shared via
        // `RefCell` because both callbacks below need it, never at once.
        let streaming = std::cell::Cell::new(false);
        let wait = RefCell::new(spinner(SpinnerKind::Generation, "thinking"));
        let mut on_layer = |layer: usize| {
            if streaming.get() {
                return;
            }
            wait.borrow_mut().update(&format!("layer {layer}/{layers}"));
        };
        // Reasoning and answer arrive as one token stream, told apart only by
        // the control tokens `InklingSession` tracks for us. Reasoning is
        // printed dim behind a marker; the answer starts on its own line in
        // normal text.
        let shown = std::cell::Cell::new(None::<Section>);
        let mut on_section_delta = |section: Section, delta: &str| {
            if !streaming.get() {
                streaming.set(true);
                wait.borrow_mut().finish();
            }
            if shown.get() != Some(section) {
                match section {
                    Section::Thinking => print!("{}", paint.dim("· thinking: ")),
                    Section::Text => {
                        if shown.get().is_some() {
                            println!();
                        }
                    }
                    Section::Between => {}
                }
                shown.set(Some(section));
            }
            match section {
                Section::Thinking => print!("{}", paint.dim(delta)),
                _ => print!("{delta}"),
            }
            std::io::stdout().flush().ok();
        };
        let result = if chat {
            session.respond_streaming(text, &mut on_section_delta, &mut on_layer)
        } else {
            let mut on_delta = |delta: &str| on_section_delta(Section::Text, delta);
            session.complete_streaming(text, &mut on_delta, &mut on_layer)
        };
        wait.borrow_mut().finish();
        match result {
            Ok(_) => println!(),
            Err(error) => {
                println!("{}", paint.red(&format!("[generation error: {error}]")));
                return;
            }
        }

        let stats = session.last_turn_stats();
        let extra = format!(
            " · pos {}/{}{}",
            session.position(),
            session.context_limit(),
            stop_note(session.last_stop_reason()),
        );
        self.last = Some((ModelKind::Inkling.label(), stats));
        self.print_stats_line(stats, &extra);
    }

    // --- stats ------------------------------------------------------------

    fn print_stats_line(&mut self, stats: TurnStats, extra: &str) {
        let line = format!("⏱ {}{extra} · {}", stats.line(), self.rss.line());
        println!("{}\n", self.paint.dim(&line));
    }

    fn print_last_stats(&mut self) {
        match self.last {
            Some((model, stats)) => {
                let line = format!("⏱ [{model}] {} · {}", stats.line(), self.rss.line());
                println!("{}", self.paint.dim(&line));
            }
            None => println!("{}", self.paint.dim("no reply in this session yet")),
        }
    }
}

/// What to append to the stats line when a turn ended for anything other
/// than the model deciding it was done. An interrupted turn is closed like
/// any other — the note is the only trace it leaves.
#[cfg(all(
    any(feature = "model-inkling", feature = "model-northmini"),
    target_os = "macos"
))]
fn stop_note(reason: inkwell_chat::StopReason) -> &'static str {
    use inkwell_chat::StopReason;
    match reason {
        StopReason::StopToken => "",
        StopReason::MaxNewTokens => " · /tokens limit",
        StopReason::ContextFull => " · context full",
        StopReason::Interrupted => " · interrupted",
    }
}
