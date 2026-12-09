//! Parses a real Inkling GGUF's metadata with our own config loader.
use inkwell_core::ModelArchitecture as _;

fn main() {
    let path = std::env::args().nth(1).expect("usage: real-config <gguf>");
    let f = std::fs::File::open(&path).expect("open");
    let mut r = std::io::BufReader::new(f);
    let g = inkwell_gguf::GgufFile::parse(&mut r).expect("parse");
    for k in ["inkling.log_scaling_n_floor", "inkling.log_scaling_alpha"] {
        println!(
            "{k}: raw={:?} as_u64={:?}",
            g.metadata.get(k),
            g.metadata_u64(k)
        );
    }
    match inkwell_model_inkling::InklingModel::from_gguf(&g) {
        Ok(m) => println!("OK\n{:#?}", m.config()),
        Err(e) => println!("ERR: {e:?}"),
    }
}
