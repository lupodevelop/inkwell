//! Reads every `_exps` tensor of a GGUF file one at a time, dropping each
//! buffer before reading the next, so peak memory stays at one tensor
//! regardless of file size.
//!
//! Run under `/usr/bin/time -l` (macOS) to see peak RSS stay far below the
//! file size:
//!
//! `/usr/bin/time -l cargo run --release -p inkwell-gguf --example stream_experts -- models/model.gguf`

use std::env;
use std::fs::File;
use std::io::BufReader;

use inkwell_gguf::{GgufFile, tensor_byte_span};

fn main() {
    let path = env::args()
        .nth(1)
        .expect("usage: stream_experts <path-to.gguf>");

    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("open for parse");
        GgufFile::parse(BufReader::new(f)).expect("parse gguf")
    };

    let expert_tensors: Vec<_> = gguf
        .tensors
        .iter()
        .filter(|t| t.name.contains("_exps"))
        .collect();
    println!("{} expert tensors across the file", expert_tensors.len());

    let mut reader = File::open(&path).expect("reopen for random-access reads");
    let mut total_bytes_streamed: u64 = 0;

    for tensor in &expert_tensors {
        let span = tensor_byte_span(&gguf, tensor, total_file_len);
        let bytes = inkwell_gguf::read_tensor_raw_span(&mut reader, &gguf, tensor, total_file_len)
            .unwrap_or_else(|e| panic!("read {}: {e}", tensor.name));
        assert_eq!(bytes.len() as u64, span);
        total_bytes_streamed += span;
        // `bytes` drops here, never accumulated across iterations.
    }

    #[allow(clippy::cast_precision_loss)] // human-readable summary, not exact
    let (streamed_gb, pct, file_gb) = (
        total_bytes_streamed as f64 / 1e9,
        100.0 * total_bytes_streamed as f64 / total_file_len as f64,
        total_file_len as f64 / 1e9,
    );
    println!(
        "streamed {streamed_gb:.2} GB across {} tensors ({pct:.1}% of the {file_gb:.2} GB file), one tensor at a time",
        expert_tensors.len(),
    );
}
