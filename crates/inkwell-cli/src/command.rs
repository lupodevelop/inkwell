//! REPL command parsing, kept apart from the REPL loop so it is testable
//! without a model file, a GPU or a terminal: [`parse`] is a pure
//! `&str -> Command`.

/// Which model a `/model` command asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Inkling,
    NorthMini,
}

impl ModelKind {
    /// Every model this REPL knows about — the list `/sessions` walks to tell
    /// a session file's model apart from the rest of its name.
    pub const ALL: [Self; 2] = [Self::Inkling, Self::NorthMini];

    /// The name printed in the prompt and in status lines. Also the model tag
    /// inside a session file, so changing it invalidates saved sessions.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Inkling => "inkling",
            Self::NorthMini => "northmini",
        }
    }

    /// The inverse of [`Self::label`], for reading a model tag back out of a
    /// session file name.
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.label() == label)
    }
}

/// One parsed line of REPL input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// Load (or reload) a model, dropping whatever is loaded first.
    Load(ModelKind),
    /// Optional cap on new tokens per response. `None` is "no cap": the
    /// model then stops at a stop token or at the context ceiling, which is
    /// the default.
    Tokens(Option<usize>),
    /// Re-print the last response's stats line.
    Stats,
    /// Reset the loaded model's conversation state.
    Clear,
    /// Write the loaded model's conversation (and, where the model supports
    /// it, its sequence state) to `sessions/<model>-<name>.iws`.
    SaveSession(String),
    /// Read one back into the *already loaded* model.
    LoadSession(String),
    /// List every saved session.
    ListSessions,
    Help,
    Quit,
    /// Plain text: run inference on the loaded model.
    Prompt(String),
    /// Blank line: do nothing.
    Empty,
    /// A `/command` this REPL doesn't know; the loop prints help.
    Unknown(String),
}

/// Parses one line of REPL input. Everything that isn't a recognised
/// `/command` (and isn't blank or a bare `exit`/`quit`) is a prompt.
#[must_use]
pub fn parse(input: &str) -> Command {
    let line = input.trim();
    if line.is_empty() {
        return Command::Empty;
    }
    // Bare `exit`/`quit` predate the slash commands and still work.
    if line.eq_ignore_ascii_case("exit") || line.eq_ignore_ascii_case("quit") {
        return Command::Quit;
    }
    if !line.starts_with('/') {
        return Command::Prompt(line.to_string());
    }

    let mut parts = line[1..].split_whitespace();
    let Some(verb) = parts.next() else {
        return Command::Unknown(line.to_string());
    };
    let arg = parts.next();
    match verb.to_ascii_lowercase().as_str() {
        "model" | "m" => match arg.map(str::to_ascii_lowercase).as_deref() {
            Some("inkling" | "ink" | "i") => Command::Load(ModelKind::Inkling),
            Some("northmini" | "north-mini" | "north_mini" | "nm" | "north") => {
                Command::Load(ModelKind::NorthMini)
            }
            _ => Command::Unknown(line.to_string()),
        },
        // `/tokens off` (or `0`, or `none`) removes the cap; `/tokens N`
        // sets one. There is no default length — see `interrupt` and the
        // per-model context ceilings for what actually ends a generation.
        "tokens" | "t" => match arg.map(str::to_ascii_lowercase).as_deref() {
            Some("off" | "none" | "0") => Command::Tokens(None),
            Some(n) => match n.parse::<usize>() {
                Ok(n) if n > 0 => Command::Tokens(Some(n)),
                _ => Command::Unknown(line.to_string()),
            },
            None => Command::Unknown(line.to_string()),
        },
        "stats" | "s" => Command::Stats,
        "clear" | "reset" => Command::Clear,
        // `/save <name>` and `/load <name>` take a session name, never a
        // path: the name is turned into `sessions/<model>-<name>.iws` and
        // validated there (see `session_file::validate_name`).
        "save" => match arg {
            Some(name) => Command::SaveSession(name.to_string()),
            None => Command::Unknown(line.to_string()),
        },
        "load" => match arg {
            Some(name) => Command::LoadSession(name.to_string()),
            None => Command::Unknown(line.to_string()),
        },
        "sessions" => Command::ListSessions,
        "help" | "h" | "?" => Command::Help,
        "quit" | "exit" | "q" => Command::Quit,
        _ => Command::Unknown(line.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::{Command, ModelKind, parse};

    #[test]
    fn blank_input_is_empty() {
        assert_eq!(parse(""), Command::Empty);
        assert_eq!(parse("   \t "), Command::Empty);
    }

    #[test]
    fn plain_text_is_a_prompt_and_is_trimmed() {
        assert_eq!(
            parse("  the capital of France is  "),
            Command::Prompt("the capital of France is".to_string())
        );
    }

    #[test]
    fn a_prompt_may_contain_a_slash_inside_it() {
        assert_eq!(
            parse("what is 3/4 of 12?"),
            Command::Prompt("what is 3/4 of 12?".to_string())
        );
    }

    #[test]
    fn model_command_accepts_every_alias() {
        for input in ["/model inkling", "/model INK", "/m i"] {
            assert_eq!(parse(input), Command::Load(ModelKind::Inkling), "{input}");
        }
        for input in [
            "/model northmini",
            "/model north-mini",
            "/model NM",
            "/m north",
        ] {
            assert_eq!(parse(input), Command::Load(ModelKind::NorthMini), "{input}");
        }
    }

    #[test]
    fn model_without_a_known_argument_is_unknown() {
        assert_eq!(parse("/model"), Command::Unknown("/model".to_string()));
        assert_eq!(
            parse("/model llama"),
            Command::Unknown("/model llama".to_string())
        );
    }

    #[test]
    fn tokens_takes_a_positive_count() {
        assert_eq!(parse("/tokens 128"), Command::Tokens(Some(128)));
        assert_eq!(parse("/t 1"), Command::Tokens(Some(1)));
        assert_eq!(parse("/tokens"), Command::Unknown("/tokens".to_string()));
        assert_eq!(
            parse("/tokens many"),
            Command::Unknown("/tokens many".to_string())
        );
    }

    #[test]
    fn tokens_off_and_zero_remove_the_cap() {
        for input in ["/tokens off", "/tokens OFF", "/tokens 0", "/t none", "/t 0"] {
            assert_eq!(parse(input), Command::Tokens(None), "{input}");
        }
    }

    #[test]
    fn simple_verbs() {
        assert_eq!(parse("/help"), Command::Help);
        assert_eq!(parse("/?"), Command::Help);
        assert_eq!(parse("/stats"), Command::Stats);
        assert_eq!(parse("/clear"), Command::Clear);
        assert_eq!(parse("/reset"), Command::Clear);
        assert_eq!(parse("/quit"), Command::Quit);
        assert_eq!(parse("/q"), Command::Quit);
        assert_eq!(parse("exit"), Command::Quit);
        assert_eq!(parse("QUIT"), Command::Quit);
    }

    #[test]
    fn save_and_load_take_a_session_name() {
        assert_eq!(
            parse("/save work"),
            Command::SaveSession("work".to_string())
        );
        assert_eq!(
            parse("/load work"),
            Command::LoadSession("work".to_string())
        );
        assert_eq!(parse("/sessions"), Command::ListSessions);
        // The name is mandatory: an unnamed session could only overwrite
        // something the user did not name either.
        assert_eq!(parse("/save"), Command::Unknown("/save".to_string()));
        assert_eq!(parse("/load"), Command::Unknown("/load".to_string()));
    }

    #[test]
    fn load_is_the_session_verb_and_model_is_the_model_verb() {
        // `/load` never loads a *model* — that is `/model`. Confusing the two
        // would silently drop the conversation the user asked to keep.
        assert_eq!(
            parse("/load inkling"),
            Command::LoadSession("inkling".to_string())
        );
        assert_eq!(parse("/model inkling"), Command::Load(ModelKind::Inkling));
    }

    #[test]
    fn an_unknown_slash_command_keeps_its_text() {
        assert_eq!(
            parse("/nope now"),
            Command::Unknown("/nope now".to_string())
        );
    }

    #[test]
    fn model_labels_are_the_ones_the_prompt_prints() {
        assert_eq!(ModelKind::Inkling.label(), "inkling");
        assert_eq!(ModelKind::NorthMini.label(), "northmini");
    }

    #[test]
    fn labels_round_trip_through_from_label() {
        for kind in ModelKind::ALL {
            assert_eq!(ModelKind::from_label(kind.label()), Some(kind));
        }
        assert_eq!(ModelKind::from_label("llama"), None);
    }
}
