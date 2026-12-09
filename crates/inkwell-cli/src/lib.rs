//! Session types the REPL (`src/main.rs`) and the HTTP server
//! (`src/bin/server.rs`) share, one module per model, plus the REPL's own
//! command parsing and stats reporting.
//!
//! Both model modules are compiled when their feature is on, and the REPL
//! picks between them at runtime (`/model inkling` / `/model northmini`):
//! nothing here is chosen at compile time except which models exist at all.

pub mod command;
pub mod interrupt;
/// The REPL's input layer: the `reedline` line editor on a terminal, the plain
/// `read_line` loop under a pipe. Model- and backend-agnostic, so it is
/// compiled (and tested) whatever the `model-*` features say.
pub mod repl_input;
pub mod spinner;
pub mod splash;
pub mod stats;

/// The `.iws` session file `/save` and `/load` use. Model-agnostic and
/// platform-agnostic: it needs `inkwell-chat`'s turn types (hence the feature
/// gate) and nothing else.
#[cfg(any(feature = "model-inkling", feature = "model-northmini"))]
pub mod session_file;

#[cfg(all(feature = "model-inkling", target_os = "macos"))]
pub mod inkling;

/// North-Mini's session, and with it the REPL's `/model northmini` arm and
/// the HTTP server, are Metal-only for now: `inkwell-backend-metal` is a
/// dependency on macOS alone (see this crate's target-specific deps), and
/// nothing here has been wired to CUDA/ROCm yet. Off macOS the module
/// simply doesn't exist and the REPL says so at runtime.
#[cfg(all(feature = "model-northmini", target_os = "macos"))]
pub mod northmini;
