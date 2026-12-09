//! Streams every expert tensor through [`WeightSource`], one at a time, and
//! reports the total bytes read.
//!
//! Reads bypass the OS page cache (`F_NOCACHE` on macOS), so peak RSS
//! reflects streaming with the disk actually hit. Run under
//! `/usr/bin/time -l` to measure it:
//!
//! `/usr/bin/time -l cargo run --release -p inkwell-core --example stream_experts_nocache -- model.gguf`

use std::env;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use inkwell_core::WeightSource;
use inkwell_gguf::GgufFile;

fn main() {
    let path_arg = env::args()
        .nth(1)
        .expect("usage: stream_experts_nocache <path-to.gguf>");
    let path = Path::new(&path_arg);

    let gguf = {
        let f = File::open(path).expect("open for parse");
        GgufFile::parse(BufReader::new(f)).expect("parse gguf")
    };

    let expert_tensors: Vec<_> = gguf
        .tensors
        .iter()
        .filter(|t| t.name.contains("_exps"))
        .collect();
    println!("{} expert tensors across the file", expert_tensors.len());

    let source = WeightSource::open(path).expect("open with F_NOCACHE applied");
    let total_file_len = source.size().expect("stat via WeightSource");

    let mut total_bytes_streamed: u64 = 0;
    for tensor in &expert_tensors {
        let bytes = source
            .read_tensor_span(&gguf, tensor)
            .unwrap_or_else(|e| panic!("read {}: {e}", tensor.name));
        total_bytes_streamed += bytes.len() as u64;
        // `bytes` drops here: never accumulated across iterations.
    }

    #[allow(clippy::cast_precision_loss)] // human-readable summary, not exact
    let (streamed_gb, pct, file_gb) = (
        total_bytes_streamed as f64 / 1e9,
        100.0 * total_bytes_streamed as f64 / total_file_len as f64,
        total_file_len as f64 / 1e9,
    );
    println!(
        "streamed {streamed_gb:.2} GB across {} tensors ({pct:.1}% of the {file_gb:.2} GB file), F_NOCACHE, one tensor at a time",
        expert_tensors.len(),
    );
}
