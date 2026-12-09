//! Writes the tiny Inkling GGUF the oracle's golden vectors describe.
//!
//! ```sh
//! cargo run -p inkwell-model-inkling --example make-tiny-inkling-gguf -- /tmp/tiny-inkling.gguf
//! ```
//!
//! The file is the same model `make_tiny_inkling_snapshot.py` builds for
//! `references/colibri/c/inkling.c`, re-expressed with the real Inkling-Small
//! tensor names and `inkling.*` metadata keys. The weights are cross-checked
//! against `weights-digest.json` before anything is written: if they differ by
//! a single bit the golden vectors describe a different model, so this aborts
//! rather than emit a file that would silently invalidate every comparison.
//!
//! Tests generate the same bytes in memory (`tiny::tiny_gguf_bytes`), so this
//! exists for inspection — `cargo run -p inkwell-gguf --example inspect` — and
//! for feeding other tools, not because any test needs it on disk.

use std::path::{Path, PathBuf};

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "tiny-inkling.gguf".to_string());

    let digest_path = digest_path();
    let digest = std::fs::read_to_string(&digest_path).unwrap_or_else(|e| {
        eprintln!("cannot read {}: {e}", digest_path.display());
        std::process::exit(1);
    });
    if let Err(why) = inkwell_model_inkling::tiny::verify_against_digest(&digest) {
        eprintln!("REFUSING TO WRITE: generated weights are not the oracle's.\n{why}");
        std::process::exit(1);
    }

    let bytes = inkwell_model_inkling::tiny::tiny_gguf_bytes();
    std::fs::write(&out, &bytes).unwrap_or_else(|e| {
        eprintln!("cannot write {out}: {e}");
        std::process::exit(1);
    });
    println!(
        "wrote {out}: {} bytes, weights verified against {}",
        bytes.len(),
        digest_path.display()
    );
}

fn digest_path() -> PathBuf {
    if let Some(p) = std::env::args().nth(2) {
        return PathBuf::from(p);
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../inkwell-core/tests/fixtures/inkling/weights-digest.json")
}
