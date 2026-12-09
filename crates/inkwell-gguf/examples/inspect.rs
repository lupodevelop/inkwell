//! Parses a GGUF file and prints its metadata and tensor list.
//!
//! Usage: `cargo run -p inkwell-gguf --example inspect -- path/to/model.gguf`

use std::env;
use std::fs::File;
use std::io::BufReader;

use inkwell_gguf::GgufFile;

fn main() {
    let path = env::args().nth(1).expect("usage: inspect <path-to.gguf>");
    let file = File::open(&path).unwrap_or_else(|e| panic!("open {path}: {e}"));
    let gguf = GgufFile::parse(BufReader::new(file)).expect("parse gguf");

    println!("version: {}", gguf.version);
    println!("alignment: {}", gguf.alignment);
    println!("data_section_offset: {}", gguf.data_section_offset);
    println!("metadata entries: {}", gguf.metadata.len());
    println!("tensors: {}", gguf.tensors.len());

    let mut keys: Vec<&String> = gguf.metadata.keys().collect();
    keys.sort();
    println!("\n-- metadata --");
    for key in keys {
        println!("{key} = {:?}", gguf.metadata[key]);
    }

    println!("\n-- first 20 tensors --");
    for t in gguf.tensors.iter().take(20) {
        println!(
            "{} shape={:?} type={:?} offset={}",
            t.name, t.shape, t.ggml_type, t.offset
        );
    }
}
