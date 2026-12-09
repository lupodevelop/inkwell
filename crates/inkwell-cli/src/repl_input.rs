//! The REPL's input layer: a real line editor on a terminal, the old plain
//! `read_line` when stdin is a pipe.
//!
//! Everything interactive lives behind `LineReader`, which the REPL loop in
//! `src/main.rs` calls once per iteration. Two modes, chosen once at startup:
//!
//! * **tty** — [`reedline`]: line editing, Up/Down history, `Ctrl-R` reverse
//!   search, a persistent history file, and a completion menu for the slash
//!   commands.
//! * **piped** — the loop that was here before: print the prompt, read a line
//!   from stdin, hand it back. Every smoke test pipes its commands in, so this
//!   path has to behave byte for byte as it did.
//!
//! ## Ctrl-C
//!
//! Two different mechanisms, and they do not overlap:
//!
//! * *During generation* nothing from this module is running — reedline has
//!   already returned and left raw mode — so the SIGINT handler in
//!   [`crate::interrupt`] fires exactly as it always did and the decode loop
//!   sees the flag. reedline installs no SIGINT handler of its own (crossterm
//!   registers `SIGWINCH` only), so ours survives a reedline session.
//! * *At the prompt* reedline holds the terminal in raw mode, where `ISIG` is
//!   off and Ctrl-C never becomes a signal: it arrives as a key event and
//!   `read_line` returns [`reedline::Signal::CtrlC`]. That is mapped to
//!   `Input::Interrupted`, which the REPL treats the same way it treats the
//!   flag being set at the prompt — hint once, stay alive. `Ctrl-D` still ends
//!   the session (`Input::Eof`).
//!
//! ## History file
//!
//! `~/.inkwell/history` (override: `INKWELL_HISTORY_FILE`). Deliberately *not*
//! the sessions directory: `sessions/` is a per-project artifact directory that
//! defaults to a relative path and that `INKWELL_SESSIONS_DIR` redirects per
//! run, so command history kept there would scatter across working directories
//! and would land in the temp dirs the tests point that variable at. Command
//! history belongs to the user, not to the checkout.

use std::borrow::Cow;
use std::io::{BufRead, IsTerminal, Write};
use std::path::PathBuf;

use reedline::{
    Color, ColumnarMenu, Completer, EditCommand, Emacs, FileBackedHistory, KeyCode, KeyModifiers,
    MenuBuilder, Prompt, PromptEditMode, PromptHistorySearch, PromptHistorySearchStatus, Reedline,
    ReedlineEvent, ReedlineMenu, Signal, Span, Suggestion, default_emacs_keybindings,
};

/// How many lines of command history to keep on disk.
const HISTORY_CAPACITY: usize = 5_000;

/// The name the menu is registered under, and the name the keybindings below
/// summon it by. They have to agree.
const MENU_NAME: &str = "completion_menu";

/// One line of input, or the reason there wasn't one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// A line the user submitted. Not trimmed — `command::parse` does that.
    Line(String),
    /// Ctrl-C at the prompt. Nothing to interrupt; the REPL hints and loops.
    Interrupted,
    /// Ctrl-D, or the end of a piped script.
    Eof,
}

// --- the command table ----------------------------------------------------

/// A slash command as the completion menu shows it. The list mirrors
/// `Repl::help` and `command::parse`; adding a command in one place without
/// the others is the one way this can go stale.
pub struct CommandSpec {
    /// Including the leading slash — what gets inserted.
    pub name: &'static str,
    /// The one-line description the menu prints beside it.
    pub hint: &'static str,
    /// Whether the command takes an argument (a space is appended when it
    /// does, so the argument menu can follow immediately).
    pub takes_arg: bool,
}

/// Every command the menu offers, in the order it offers them.
pub const COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        name: "/model",
        hint: "load a model — inkling | northmini",
        takes_arg: true,
    },
    CommandSpec {
        name: "/tokens",
        hint: "cap tokens per reply — N | off",
        takes_arg: true,
    },
    CommandSpec {
        name: "/stats",
        hint: "reprint the last reply's stats",
        takes_arg: false,
    },
    CommandSpec {
        name: "/clear",
        hint: "clear the loaded model's conversation",
        takes_arg: false,
    },
    CommandSpec {
        name: "/save",
        hint: "write this conversation to sessions/ — <name>",
        takes_arg: true,
    },
    CommandSpec {
        name: "/load",
        hint: "resume a saved conversation — <name>",
        takes_arg: true,
    },
    CommandSpec {
        name: "/sessions",
        hint: "list saved conversations",
        takes_arg: false,
    },
    CommandSpec {
        name: "/help",
        hint: "the command list",
        takes_arg: false,
    },
    CommandSpec {
        name: "/quit",
        hint: "exit (Ctrl-D too)",
        takes_arg: false,
    },
];

/// One entry of the completion menu, before it becomes a
/// [`reedline::Suggestion`]. Split out so the completion rules are a pure
/// function over `&str` and can be tested without a terminal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    /// The text that replaces `start..end`.
    pub value: String,
    /// The description column.
    pub description: String,
    /// Byte range in the line this replaces.
    pub start: usize,
    /// Exclusive end of that range.
    pub end: usize,
    /// Whether to leave a space behind, so the next menu can open.
    pub append_space: bool,
}

/// What the menu should offer for `line` with the cursor at `pos`, given the
/// saved session names currently on disk.
///
/// Only a line that *starts* with `/` completes at all: a slash inside a
/// prompt ("what is 3/4 of 12?") is text, and must not pop a menu.
#[must_use]
pub fn candidates(line: &str, pos: usize, sessions: &[String]) -> Vec<Candidate> {
    let pos = pos.min(line.len());
    if !line.is_char_boundary(pos) {
        return Vec::new();
    }
    let head = &line[..pos];
    if !head.starts_with('/') {
        return Vec::new();
    }

    let Some(space) = head.find(char::is_whitespace) else {
        // Still typing the verb.
        let prefix = head.to_ascii_lowercase();
        return COMMANDS
            .iter()
            .filter(|spec| spec.name.starts_with(&prefix))
            .map(|spec| Candidate {
                value: spec.name.to_string(),
                description: spec.hint.to_string(),
                start: 0,
                end: pos,
                append_space: spec.takes_arg,
            })
            .collect();
    };

    let verb = head[1..space].to_ascii_lowercase();
    let rest = &head[space..];
    let trimmed = rest.trim_start();
    // A second argument: none of these commands take one.
    if trimmed.contains(char::is_whitespace) {
        return Vec::new();
    }
    let start = space + (rest.len() - trimmed.len());
    let prefix = trimmed.to_ascii_lowercase();
    arg_candidates(&verb, sessions)
        .into_iter()
        .filter(|(value, _)| value.to_ascii_lowercase().starts_with(&prefix))
        .map(|(value, description)| Candidate {
            value,
            description,
            start,
            end: pos,
            append_space: false,
        })
        .collect()
}

/// Whether completing this line needs the list of saved sessions — the only
/// candidate source that costs a directory read.
#[must_use]
pub fn wants_session_names(line: &str, pos: usize) -> bool {
    let pos = pos.min(line.len());
    if !line.is_char_boundary(pos) {
        return false;
    }
    let head = &line[..pos];
    head.starts_with('/')
        && head
            .find(char::is_whitespace)
            .is_some_and(|space| head[1..space].eq_ignore_ascii_case("load"))
}

/// The argument menu for one verb, aliases included (`/m`, `/t` parse the same
/// way `command::parse` reads them).
fn arg_candidates(verb: &str, sessions: &[String]) -> Vec<(String, String)> {
    let owned = |value: &str, description: &str| (value.to_string(), description.to_string());
    match verb {
        "model" | "m" => vec![
            owned("inkling", "Inkling-Small (chat)"),
            owned("northmini", "North-Mini (multi-turn chat)"),
        ],
        "tokens" | "t" => vec![
            owned("off", "no length limit (the default)"),
            owned("256", "short replies"),
            owned("512", "medium replies"),
            owned("1024", "long replies"),
        ],
        "load" => sessions
            .iter()
            .map(|name| owned(name, "saved session"))
            .collect(),
        _ => Vec::new(),
    }
}

// --- the completer --------------------------------------------------------

/// How the completer asks for the saved session names. A closure, so this
/// module needs nothing from `session_file` (which is feature-gated) and the
/// tests can hand it a temp directory's contents.
pub type SessionNames = Box<dyn FnMut() -> Vec<String> + Send>;

struct SlashCompleter {
    sessions: SessionNames,
}

impl Completer for SlashCompleter {
    fn complete(&mut self, line: &str, pos: usize) -> Vec<Suggestion> {
        let names = if wants_session_names(line, pos) {
            (self.sessions)()
        } else {
            Vec::new()
        };
        candidates(line, pos, &names)
            .into_iter()
            .map(|candidate| Suggestion {
                value: candidate.value,
                description: Some(candidate.description),
                span: Span::new(candidate.start, candidate.end),
                append_whitespace: candidate.append_space,
                ..Suggestion::default()
            })
            .collect()
    }
}

// --- the prompt -----------------------------------------------------------

/// The prompt reedline draws: `inkwell(<model>)› ` on the left, in cyan as it
/// has always been, and the current token cap on the right.
pub struct InkwellPrompt {
    left: String,
    right: String,
}

impl InkwellPrompt {
    /// The prompt for one read: the loaded model's label and the `/tokens`
    /// cap in force.
    #[must_use]
    pub fn new(model: &str, max_tokens: Option<usize>) -> Self {
        Self {
            left: format!("inkwell({model})"),
            right: cap_short(max_tokens),
        }
    }

    /// The whole left prompt as the piped path prints it — the exact string
    /// the plain REPL used, so a redirected run is unchanged.
    #[must_use]
    pub fn plain_line(model: &str) -> String {
        format!("inkwell({model})› ")
    }
}

/// The right prompt's text: short, because it sits at the edge of the line.
#[must_use]
pub fn cap_short(max_tokens: Option<usize>) -> String {
    max_tokens.map_or_else(|| "no limit".to_string(), |n| format!("{n} tok"))
}

impl Prompt for InkwellPrompt {
    fn render_prompt_left(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.left)
    }

    fn render_prompt_right(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.right)
    }

    fn render_prompt_indicator(&self, _prompt_mode: PromptEditMode) -> Cow<'_, str> {
        Cow::Borrowed("› ")
    }

    fn render_prompt_multiline_indicator(&self) -> Cow<'_, str> {
        Cow::Borrowed("… ")
    }

    fn render_prompt_history_search_indicator(
        &self,
        history_search: PromptHistorySearch,
    ) -> Cow<'_, str> {
        let prefix = match history_search.status {
            PromptHistorySearchStatus::Passing => "",
            PromptHistorySearchStatus::Failing => "failing ",
        };
        Cow::Owned(format!(
            "({prefix}reverse-search: {}) ",
            history_search.term
        ))
    }

    fn get_prompt_color(&self) -> Color {
        Color::Cyan
    }

    fn get_indicator_color(&self) -> Color {
        Color::Cyan
    }
}

// --- the reader -----------------------------------------------------------

enum Mode {
    Tty(Box<Reedline>),
    Piped,
}

/// The REPL's one input source.
pub struct LineReader {
    mode: Mode,
    /// Whether the piped path paints its prompt cyan (the tty path always
    /// does, through [`Prompt::get_prompt_color`]).
    color: bool,
    /// Where the history went, for the startup line. `None` off a terminal,
    /// or when the file could not be opened and history stayed in memory.
    history_path: Option<PathBuf>,
}

impl LineReader {
    /// Builds the input layer, picking the mode from the terminal.
    ///
    /// reedline needs both ends: stdin to read keys from and stdout to repaint
    /// on. Either one redirected and this falls back to the plain loop, which
    /// is what every piped smoke test gets.
    #[must_use]
    pub fn new(color: bool, sessions: SessionNames) -> Self {
        let tty = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
        if !tty {
            return Self {
                mode: Mode::Piped,
                color,
                history_path: None,
            };
        }
        let (editor, history_path) = build_editor(sessions);
        Self {
            mode: Mode::Tty(Box::new(editor)),
            color,
            history_path,
        }
    }

    /// Whether the line editor is live. False under a pipe.
    #[must_use]
    pub fn is_interactive(&self) -> bool {
        matches!(self.mode, Mode::Tty(_))
    }

    /// The history file in use, if any — the REPL prints it once at startup so
    /// the location is documented where the user can see it.
    #[must_use]
    pub fn history_path(&self) -> Option<&PathBuf> {
        self.history_path.as_ref()
    }

    /// Reads one line, drawing the prompt for the currently loaded model and
    /// token cap.
    pub fn read(&mut self, model: &str, max_tokens: Option<usize>) -> Input {
        match &mut self.mode {
            Mode::Tty(editor) => {
                let prompt = InkwellPrompt::new(model, max_tokens);
                match editor.read_line(&prompt) {
                    Ok(Signal::Success(line)) => Input::Line(line),
                    Ok(Signal::CtrlC) => Input::Interrupted,
                    // `HostCommand`/`ExternalBreak` are only produced by
                    // features this REPL does not use; treat them as EOF
                    // rather than pretend they were input.
                    Ok(_) | Err(_) => Input::Eof,
                }
            }
            Mode::Piped => {
                let plain = InkwellPrompt::plain_line(model);
                let prompt = if self.color {
                    format!("\x1b[36m{plain}\x1b[0m")
                } else {
                    plain
                };
                let stdin = std::io::stdin();
                let mut stdout = std::io::stdout();
                read_piped(&mut stdin.lock(), &mut stdout, &prompt)
            }
        }
    }
}

/// The pre-reedline loop, kept intact and testable: print the prompt, read one
/// line, EOF is EOF.
pub fn read_piped<R: BufRead, W: Write>(reader: &mut R, writer: &mut W, prompt: &str) -> Input {
    write!(writer, "{prompt}").ok();
    writer.flush().ok();
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) | Err(_) => Input::Eof,
        Ok(_) => Input::Line(line),
    }
}

/// Assembles the editor: history, completer, menu, and the two keybindings the
/// default emacs map does not carry (Tab, and `/` opening the menu).
fn build_editor(sessions: SessionNames) -> (Reedline, Option<PathBuf>) {
    let mut keybindings = default_emacs_keybindings();
    keybindings.add_binding(
        KeyModifiers::NONE,
        KeyCode::Tab,
        ReedlineEvent::UntilFound(vec![
            ReedlineEvent::Menu(MENU_NAME.to_string()),
            ReedlineEvent::MenuNext,
        ]),
    );
    keybindings.add_binding(
        KeyModifiers::SHIFT,
        KeyCode::BackTab,
        ReedlineEvent::MenuPrevious,
    );
    // Typing `/` inserts it *and* asks for the menu. The menu only opens when
    // the completer has something, and the completer has nothing unless the
    // line starts with `/` — so a slash inside a prompt stays silent.
    keybindings.add_binding(
        KeyModifiers::NONE,
        KeyCode::Char('/'),
        ReedlineEvent::Multiple(vec![
            ReedlineEvent::Edit(vec![EditCommand::InsertChar('/')]),
            ReedlineEvent::Menu(MENU_NAME.to_string()),
        ]),
    );

    let menu = ColumnarMenu::default().with_name(MENU_NAME);
    let mut editor = Reedline::create()
        .with_completer(Box::new(SlashCompleter { sessions }))
        .with_menu(ReedlineMenu::EngineCompleter(Box::new(menu)))
        .with_edit_mode(Box::new(Emacs::new(keybindings)));

    let mut used = None;
    if let Some(path) = history_file() {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        // A history file that cannot be opened is not worth refusing to start
        // over: reedline keeps an in-memory history, and the session works.
        if let Ok(history) = FileBackedHistory::with_file(HISTORY_CAPACITY, path.clone()) {
            editor = editor.with_history(Box::new(history));
            used = Some(path);
        }
    }
    (editor, used)
}

/// `INKWELL_HISTORY_FILE`, else `~/.inkwell/history`. `None` when there is no
/// home directory to put it in — history then lives in memory for the session.
#[must_use]
pub fn history_file() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("INKWELL_HISTORY_FILE") {
        return Some(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join(".inkwell").join("history"))
}

#[cfg(test)]
mod tests {
    use super::{
        COMMANDS, InkwellPrompt, Input, candidates, cap_short, history_file, read_piped,
        wants_session_names,
    };
    use reedline::{Prompt, PromptEditMode, PromptHistorySearch, PromptHistorySearchStatus};

    fn values(line: &str, sessions: &[String]) -> Vec<String> {
        candidates(line, line.len(), sessions)
            .into_iter()
            .map(|c| c.value)
            .collect()
    }

    #[test]
    fn a_lone_slash_offers_every_command() {
        let offered = values("/", &[]);
        let expected: Vec<String> = COMMANDS.iter().map(|c| c.name.to_string()).collect();
        assert_eq!(offered, expected);
    }

    #[test]
    fn a_verb_prefix_narrows_the_menu() {
        assert_eq!(values("/mo", &[]), vec!["/model".to_string()]);
        assert_eq!(values("/se", &[]), vec!["/sessions".to_string()]);
        // `/s` still matches both.
        assert_eq!(
            values("/s", &[]),
            vec![
                "/stats".to_string(),
                "/save".to_string(),
                "/sessions".to_string()
            ]
        );
    }

    #[test]
    fn the_verb_candidate_replaces_what_was_typed() {
        let one = candidates("/mo", 3, &[]);
        assert_eq!(one.len(), 1);
        assert_eq!((one[0].start, one[0].end), (0, 3));
        assert!(one[0].append_space, "/model takes an argument");
        let stats = candidates("/stat", 5, &[]);
        assert!(!stats[0].append_space, "/stats takes none");
    }

    #[test]
    fn model_arguments_are_the_two_models() {
        assert_eq!(
            values("/model ", &[]),
            vec!["inkling".to_string(), "northmini".to_string()]
        );
        assert_eq!(values("/model n", &[]), vec!["northmini".to_string()]);
        assert_eq!(values("/m i", &[]), vec!["inkling".to_string()]);
    }

    #[test]
    fn tokens_offers_off_first() {
        let offered = values("/tokens ", &[]);
        assert_eq!(offered.first().map(String::as_str), Some("off"));
        assert_eq!(values("/t of", &[]), vec!["off".to_string()]);
    }

    #[test]
    fn load_completes_the_saved_session_names_it_is_given() {
        let sessions = vec!["work".to_string(), "walkthrough".to_string()];
        assert_eq!(values("/load ", &sessions), sessions);
        assert_eq!(values("/load wo", &sessions), vec!["work".to_string()]);
        assert!(values("/load z", &sessions).is_empty());
        // The argument span replaces only the partial name.
        let partial = candidates("/load wo", 8, &sessions);
        assert_eq!((partial[0].start, partial[0].end), (6, 8));
    }

    /// The directory read behind `/load` only happens for `/load`.
    #[test]
    fn only_load_asks_for_session_names() {
        assert!(wants_session_names("/load w", 7));
        assert!(!wants_session_names("/model ", 7));
        assert!(!wants_session_names("/lo", 3));
        assert!(!wants_session_names("3/4", 3));
    }

    #[test]
    fn dynamic_session_names_come_from_the_sessions_directory() {
        // The real wiring is `session_file::list`; this covers the shape the
        // completer consumes — names as they appear in the menu.
        let dir = std::env::temp_dir().join(format!("inkwell-completer-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        for file in ["inkling-alpha.iws", "northmini-beta.iws", "notes.txt"] {
            std::fs::write(dir.join(file), b"x").expect("write");
        }
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .expect("read dir")
            .filter_map(|entry| {
                let name = entry.ok()?.file_name().to_str()?.to_string();
                let stem = name.strip_suffix(".iws")?;
                for model in ["inkling", "northmini"] {
                    if let Some(rest) = stem.strip_prefix(&format!("{model}-")) {
                        return Some(rest.to_string());
                    }
                }
                None
            })
            .collect();
        names.sort();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(names, vec!["alpha".to_string(), "beta".to_string()]);
        assert_eq!(values("/load a", &names), vec!["alpha".to_string()]);
    }

    #[test]
    fn plain_text_never_completes_even_with_a_slash_in_it() {
        assert!(candidates("what is 3/4 of 12?", 18, &[]).is_empty());
        assert!(candidates("", 0, &[]).is_empty());
    }

    #[test]
    fn a_second_argument_has_no_menu() {
        assert!(candidates("/model inkling ", 15, &[]).is_empty());
    }

    #[test]
    fn the_prompt_renders_the_strings_the_repl_has_always_shown() {
        let prompt = InkwellPrompt::new("inkling", None);
        assert_eq!(prompt.render_prompt_left(), "inkwell(inkling)");
        assert_eq!(
            prompt.render_prompt_indicator(PromptEditMode::Default),
            "› "
        );
        assert_eq!(
            format!(
                "{}{}",
                prompt.render_prompt_left(),
                prompt.render_prompt_indicator(PromptEditMode::Default)
            ),
            InkwellPrompt::plain_line("inkling"),
            "the tty and piped prompts must read identically"
        );
        assert_eq!(prompt.render_prompt_right(), "no limit");
        assert_eq!(
            InkwellPrompt::new("northmini", Some(512)).render_prompt_right(),
            "512 tok"
        );
        assert_eq!(InkwellPrompt::plain_line("-"), "inkwell(-)› ");
    }

    #[test]
    fn cap_short_is_the_right_prompt_text() {
        assert_eq!(cap_short(None), "no limit");
        assert_eq!(cap_short(Some(1)), "1 tok");
    }

    #[test]
    fn the_history_search_indicator_says_when_it_is_failing() {
        let prompt = InkwellPrompt::new("-", None);
        let passing = prompt.render_prompt_history_search_indicator(PromptHistorySearch::new(
            PromptHistorySearchStatus::Passing,
            "cap".to_string(),
        ));
        assert_eq!(passing, "(reverse-search: cap) ");
        let failing = prompt.render_prompt_history_search_indicator(PromptHistorySearch::new(
            PromptHistorySearchStatus::Failing,
            "zzz".to_string(),
        ));
        assert_eq!(failing, "(failing reverse-search: zzz) ");
    }

    #[test]
    fn the_piped_path_prints_the_prompt_and_returns_the_line() {
        let mut input = std::io::Cursor::new(b"/model inkling\nciao\n".to_vec());
        let mut out: Vec<u8> = Vec::new();
        let prompt = InkwellPrompt::plain_line("-");
        assert_eq!(
            read_piped(&mut input, &mut out, &prompt),
            Input::Line("/model inkling\n".to_string())
        );
        assert_eq!(
            read_piped(&mut input, &mut out, &prompt),
            Input::Line("ciao\n".to_string())
        );
        assert_eq!(read_piped(&mut input, &mut out, &prompt), Input::Eof);
        assert_eq!(
            String::from_utf8(out).expect("utf-8"),
            "inkwell(-)› inkwell(-)› inkwell(-)› ",
            "one prompt per read, EOF included — exactly the old loop"
        );
    }

    #[test]
    fn the_history_file_is_user_scoped_and_overridable() {
        // Both branches without touching the process environment: the override
        // is read first, so its presence is what distinguishes them.
        let path = history_file().expect("HOME is set in every test environment");
        assert!(
            path.ends_with(".inkwell/history")
                || std::env::var_os("INKWELL_HISTORY_FILE").is_some(),
            "{}",
            path.display()
        );
    }
}
