//! The `.iws` session file: what `/save` writes and `/load` reads.
//!
//! The point of the whole thing is **prefill avoidance**. Inkling's prefill is
//! the expensive half of a turn, so a saved conversation carries the sequence
//! state that prefill produced, and resuming it costs a file read instead of a
//! forward pass over the whole history. The conversation bookkeeping (turn
//! history and token ids) rides along because the state alone would leave the
//! chat template unable to close the previous model block.
//!
//! Hand-rolled little-endian, no serde: this crate only depends on serde
//! behind the `model-northmini` HTTP server feature, and a session file is not
//! a reason to widen that.
//!
//! ```text
//! magic        "IWS1"                    4 bytes
//! version      u64                       = FORMAT_VERSION
//! model        str                       "inkling" | "northmini"
//! fingerprint  u64 hidden_dim
//!              u64 num_layers
//!              u64 vocab_size
//! kv_len       u64      positions actually committed to the model's cache
//! history      u64 count, then per turn: u8 role (0 user, 1 assistant), str
//! token_ids    u64 count, then count * u32
//! state        u8 present; if 1: u64 len, len bytes (opaque, model-owned)
//! str          u64 byte length, then UTF-8
//! ```
//!
//! `state` is absent for a model whose cache cannot be read back off the
//! device — North-Mini, today. Such a session re-prefills `kv_len` tokens on
//! load, which is a second or two there and is stated as such in the REPL's
//! own status line, never silently.

use std::io;
use std::path::{Path, PathBuf};

use inkwell_chat::{Role, Turn};

/// File magic. `/load` refuses anything else outright.
const MAGIC: &[u8; 4] = b"IWS1";

/// Bumped when the layout above changes incompatibly. A file from another
/// version is refused with its number in the message rather than
/// misinterpreted.
pub const FORMAT_VERSION: u64 = 1;

/// File extension for saved sessions.
pub const EXTENSION: &str = "iws";

/// The three model dimensions a session is only valid against. Cheap to
/// carry, and enough to catch the mistake that matters: loading a session
/// saved from a different checkpoint of the "same" model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fingerprint {
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
}

/// A whole saved session, in memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionFile {
    /// Model tag, matching [`crate::command::ModelKind::label`].
    pub model: String,
    pub fingerprint: Fingerprint,
    /// Positions the model's own cache held when this was saved. For a
    /// state-carrying model this is a cross-check; for a re-prefilling one it
    /// is how many token ids to replay (which is *not* always
    /// `token_ids.len()`: a turn stopped by `/tokens`, the context ceiling or
    /// Ctrl-C leaves one generated id recorded but never fed to the model).
    pub kv_len: usize,
    pub history: Vec<Turn>,
    pub token_ids: Vec<u32>,
    /// The model's own sequence state, opaque here. `None` means "this model
    /// re-prefills on load".
    pub state: Option<Vec<u8>>,
}

impl SessionFile {
    /// How many tokens a `/load` of this file avoids re-prefilling. Zero when
    /// the file carries no state.
    #[must_use]
    pub fn zero_prefill_tokens(&self) -> usize {
        if self.state.is_some() { self.kv_len } else { 0 }
    }

    /// Refuses a file that belongs to another model or another checkpoint,
    /// *before* anything is installed into a live session.
    ///
    /// # Errors
    ///
    /// Returns an error naming the mismatch: the wrong model, or the
    /// dimension that differs.
    pub fn check(&self, model: &str, fingerprint: Fingerprint) -> io::Result<()> {
        if self.model != model {
            return Err(io::Error::other(format!(
                "session was saved from `{}`, but `{model}` is loaded",
                self.model
            )));
        }
        if self.fingerprint != fingerprint {
            return Err(io::Error::other(format!(
                "session does not match the loaded model \
                 (saved hidden {} layers {} vocab {}, loaded hidden {} layers {} vocab {})",
                self.fingerprint.hidden_dim,
                self.fingerprint.num_layers,
                self.fingerprint.vocab_size,
                fingerprint.hidden_dim,
                fingerprint.num_layers,
                fingerprint.vocab_size,
            )));
        }
        Ok(())
    }

    /// Serializes to the layout documented at the top of this module.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        put_str(&mut out, &self.model);
        put_u64(&mut out, self.fingerprint.hidden_dim);
        put_u64(&mut out, self.fingerprint.num_layers);
        put_u64(&mut out, self.fingerprint.vocab_size);
        put_u64(&mut out, self.kv_len);
        put_u64(&mut out, self.history.len());
        for turn in &self.history {
            out.push(match turn.role {
                Role::User => 0,
                Role::Assistant => 1,
            });
            put_str(&mut out, &turn.text);
        }
        put_u64(&mut out, self.token_ids.len());
        for id in &self.token_ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        match &self.state {
            Some(blob) => {
                out.push(1);
                put_u64(&mut out, blob.len());
                out.extend_from_slice(blob);
            }
            None => out.push(0),
        }
        out
    }

    /// Parses a session file.
    ///
    /// # Errors
    ///
    /// Returns an error for a wrong magic, an unknown format version, a
    /// truncated file, or a role byte / UTF-8 string that cannot be read.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err(io::Error::other("not an inkwell session file (bad magic)"));
        }
        let version = r.raw_u64()?;
        if version != FORMAT_VERSION {
            return Err(io::Error::other(format!(
                "session file version {version}, this build reads {FORMAT_VERSION}"
            )));
        }
        let model = r.string()?;
        let fingerprint = Fingerprint {
            hidden_dim: r.u64()?,
            num_layers: r.u64()?,
            vocab_size: r.u64()?,
        };
        let kv_len = r.u64()?;

        let turns = r.u64()?;
        let mut history = Vec::with_capacity(turns.min(1024));
        for _ in 0..turns {
            let role = match r.take(1)?[0] {
                0 => Role::User,
                1 => Role::Assistant,
                other => {
                    return Err(io::Error::other(format!(
                        "session file: unknown turn role byte {other}"
                    )));
                }
            };
            history.push(Turn {
                role,
                text: r.string()?,
            });
        }

        let id_count = r.u64()?;
        let mut token_ids = Vec::with_capacity(id_count.min(1 << 20));
        for _ in 0..id_count {
            let raw: [u8; 4] = r.take(4)?.try_into().map_err(io::Error::other)?;
            token_ids.push(u32::from_le_bytes(raw));
        }

        let state = match r.take(1)?[0] {
            0 => None,
            1 => {
                let len = r.u64()?;
                Some(r.take(len)?.to_vec())
            }
            other => {
                return Err(io::Error::other(format!(
                    "session file: unknown state marker {other}"
                )));
            }
        };

        Ok(Self {
            model,
            fingerprint,
            kv_len,
            history,
            token_ids,
            state,
        })
    }
}

// --- paths ------------------------------------------------------------------

/// Where sessions live: `./sessions`, relative to the working directory, so a
/// project keeps its own. `INKWELL_SESSIONS_DIR` overrides it.
#[must_use]
pub fn sessions_dir() -> PathBuf {
    std::env::var_os("INKWELL_SESSIONS_DIR")
        .map_or_else(|| PathBuf::from("sessions"), PathBuf::from)
}

/// A session name is a file name, not a path: it may not escape the sessions
/// directory, and it may not carry separators.
///
/// # Errors
///
/// Returns an error for an empty name, or one containing anything outside
/// `[A-Za-z0-9._-]` — which covers `/`, `..` and every other escape.
pub fn validate_name(name: &str) -> io::Result<()> {
    if name.is_empty() {
        return Err(io::Error::other("session name is empty"));
    }
    if name == "." || name == ".." {
        return Err(io::Error::other("session name must not be `.` or `..`"));
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err(io::Error::other(
            "session name may use letters, digits, `.`, `_` and `-` only",
        ));
    }
    Ok(())
}

/// `<sessions dir>/<model>-<name>.iws`.
///
/// # Errors
///
/// Returns an error if `name` is not a valid session name.
pub fn path_for(model: &str, name: &str) -> io::Result<PathBuf> {
    validate_name(name)?;
    Ok(sessions_dir().join(format!("{model}-{name}.{EXTENSION}")))
}

/// Writes `session` to `path`, creating the sessions directory if needed, and
/// returns the number of bytes written — the REPL prints it, because a session
/// file's size is the one thing about it a user can act on.
///
/// # Errors
///
/// Returns any I/O error from creating the directory or writing the file.
pub fn write(path: &Path, session: &SessionFile) -> io::Result<u64> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = session.to_bytes();
    std::fs::write(path, &bytes)?;
    Ok(bytes.len() as u64)
}

/// Reads a session file.
///
/// # Errors
///
/// Returns an I/O error if the file is missing or unreadable, or a parse error
/// if it is not a session file this build understands.
pub fn read(path: &Path) -> io::Result<SessionFile> {
    let bytes = std::fs::read(path)?;
    SessionFile::from_bytes(&bytes)
}

/// One row of `/sessions`: model tag, session name, file size in bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listed {
    pub model: String,
    pub name: String,
    pub bytes: u64,
}

/// Splits a `<model>-<name>.iws` file name back into its parts. Returns
/// `None` for anything that is not a session file (the sessions directory is
/// a normal directory and may hold other things).
#[must_use]
pub fn parse_file_name(file_name: &str, known_models: &[&str]) -> Option<(String, String)> {
    let stem = file_name.strip_suffix(&format!(".{EXTENSION}"))?;
    // Model tags may not contain `-`, but session names may, so match the
    // known tags rather than splitting on the first separator.
    known_models.iter().find_map(|model| {
        stem.strip_prefix(&format!("{model}-"))
            .filter(|name| !name.is_empty())
            .map(|name| ((*model).to_string(), name.to_string()))
    })
}

/// Every saved session, sorted by model then name. A missing sessions
/// directory is an empty list, not an error.
///
/// # Errors
///
/// Returns an I/O error if the directory exists but cannot be read.
pub fn list(known_models: &[&str]) -> io::Result<Vec<Listed>> {
    let dir = sessions_dir();
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir)? {
        let entry = entry?;
        let Some(file_name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Some((model, name)) = parse_file_name(&file_name, known_models) else {
            continue;
        };
        let bytes = entry.metadata().map_or(0, |m| m.len());
        out.push(Listed { model, name, bytes });
    }
    out.sort_by(|a, b| (&a.model, &a.name).cmp(&(&b.model, &b.name)));
    Ok(out)
}

// --- primitives ---------------------------------------------------------------

fn put_u64(out: &mut Vec<u8>, v: usize) {
    out.extend_from_slice(&(v as u64).to_le_bytes());
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u64(out, s.len());
    out.extend_from_slice(s.as_bytes());
}

/// Bounds-checked cursor: a truncated file is an error, never a panic.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .ok_or_else(|| io::Error::other("session file: length overflow"))?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| io::Error::other("session file: truncated"))?;
        self.at = end;
        Ok(slice)
    }

    fn raw_u64(&mut self) -> io::Result<u64> {
        let raw: [u8; 8] = self.take(8)?.try_into().map_err(io::Error::other)?;
        Ok(u64::from_le_bytes(raw))
    }

    fn u64(&mut self) -> io::Result<usize> {
        usize::try_from(self.raw_u64()?)
            .map_err(|_| io::Error::other("session file: length does not fit this machine"))
    }

    fn string(&mut self) -> io::Result<String> {
        let len = self.u64()?;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|_| io::Error::other("session file: text is not UTF-8"))
    }
}

#[cfg(test)]
mod tests {
    use super::{Fingerprint, SessionFile, parse_file_name, path_for, validate_name};
    use inkwell_chat::{Role, Turn};

    fn sample(state: Option<Vec<u8>>) -> SessionFile {
        SessionFile {
            model: "inkling".to_string(),
            fingerprint: Fingerprint {
                hidden_dim: 16,
                num_layers: 4,
                vocab_size: 32,
            },
            kv_len: 7,
            history: vec![
                Turn {
                    role: Role::User,
                    text: "qual è la capitale? — with ünïcode".to_string(),
                },
                Turn {
                    role: Role::Assistant,
                    text: String::new(), // an interrupted turn records an empty reply
                },
            ],
            token_ids: vec![0, 1, 2, 999_999],
            state,
        }
    }

    #[test]
    fn round_trips_with_a_state_blob() {
        let original = sample(Some(vec![1, 2, 3, 4, 5]));
        let parsed = SessionFile::from_bytes(&original.to_bytes()).expect("parses");
        assert_eq!(parsed, original);
        assert_eq!(parsed.zero_prefill_tokens(), 7);
    }

    #[test]
    fn round_trips_without_a_state_blob() {
        let original = sample(None);
        let parsed = SessionFile::from_bytes(&original.to_bytes()).expect("parses");
        assert_eq!(parsed, original);
        assert_eq!(
            parsed.zero_prefill_tokens(),
            0,
            "no state means the load re-prefills, and must say so"
        );
    }

    #[test]
    fn a_wrong_magic_is_refused() {
        let mut bytes = sample(None).to_bytes();
        bytes[1] = b'X';
        let error = SessionFile::from_bytes(&bytes).expect_err("not a session file");
        assert!(error.to_string().contains("bad magic"), "{error}");
    }

    #[test]
    fn a_future_version_is_refused_by_number() {
        let mut bytes = sample(None).to_bytes();
        bytes[4] = 9; // version u64 starts right after the magic
        let error = SessionFile::from_bytes(&bytes).expect_err("version 9 is not readable");
        assert!(error.to_string().contains("version 9"), "{error}");
    }

    #[test]
    fn a_truncated_file_is_an_error_not_a_panic() {
        let bytes = sample(Some(vec![7; 64])).to_bytes();
        let error = SessionFile::from_bytes(&bytes[..bytes.len() - 10]).expect_err("truncated");
        assert!(error.to_string().contains("truncated"), "{error}");
    }

    #[test]
    fn the_wrong_model_is_refused() {
        let file = sample(None);
        let error = file
            .check("northmini", file.fingerprint)
            .expect_err("an inkling session is not a northmini session");
        assert!(
            error.to_string().contains("saved from `inkling`"),
            "{error}"
        );
    }

    #[test]
    fn a_mismatched_fingerprint_is_refused() {
        let file = sample(None);
        let error = file
            .check(
                "inkling",
                Fingerprint {
                    hidden_dim: 4096,
                    num_layers: 4,
                    vocab_size: 32,
                },
            )
            .expect_err("a different checkpoint is a different model");
        assert!(error.to_string().contains("does not match"), "{error}");
    }

    #[test]
    fn a_matching_fingerprint_passes() {
        let file = sample(None);
        file.check("inkling", file.fingerprint).expect("same model");
    }

    #[test]
    fn a_file_written_to_disk_reads_back_identical() {
        // A real file, in the OS temp dir rather than the sessions dir, so
        // this test needs neither an env var (the workspace denies `unsafe`,
        // and `set_var` is unsafe) nor a fixture.
        let dir = std::env::temp_dir().join(format!(
            "inkwell-session-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("inkling-work.iws");
        let original = sample(Some(vec![42; 1024]));

        let written = super::write(&path, &original).expect("write");
        assert_eq!(
            written,
            std::fs::metadata(&path).expect("stat").len(),
            "the size reported to the user is the size on disk"
        );
        assert_eq!(super::read(&path).expect("read"), original);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn session_names_may_not_escape_the_directory() {
        for bad in ["", "..", "a/b", "../etc/passwd", "with space", "tilde~"] {
            assert!(validate_name(bad).is_err(), "{bad} must be refused");
        }
        for good in ["work", "turn-3", "a_b.2026"] {
            validate_name(good).unwrap_or_else(|e| panic!("{good} must be allowed: {e}"));
        }
        assert!(path_for("inkling", "../escape").is_err());
    }

    #[test]
    fn the_path_is_model_scoped() {
        let path = path_for("inkling", "work").expect("valid name");
        assert!(path.ends_with("inkling-work.iws"), "{}", path.display());
    }

    #[test]
    fn file_names_split_back_into_model_and_name() {
        let models = ["inkling", "northmini"];
        assert_eq!(
            parse_file_name("inkling-my-work.iws", &models),
            Some(("inkling".to_string(), "my-work".to_string())),
            "a session name may itself contain dashes"
        );
        assert_eq!(
            parse_file_name("northmini-a.iws", &models),
            Some(("northmini".to_string(), "a".to_string()))
        );
        assert_eq!(parse_file_name("notes.txt", &models), None);
        assert_eq!(parse_file_name("inkling-.iws", &models), None);
        assert_eq!(parse_file_name("other-x.iws", &models), None);
    }
}
