//! Gate measurement for prompt-lookup speculative decoding, before any of
//! it is built.
//!
//! Generates greedily, exactly as `benchmark` does, then replays the
//! resulting token sequence offline: at every generated position, look the
//! last few tokens up in the text produced so far and propose whatever
//! followed that match last time. The model's own output is the ground
//! truth, so this measures acceptance without needing the speculative
//! decoder to exist.
//!
//! Reports expected accepted tokens per step. Since a decode step here is
//! memory-bound at batch 1, verifying K drafted tokens costs about what one
//! token costs, so `1 + accepted` is the speedup ceiling this technique
//! could reach.
//!
//! Run with:
//!   cargo run -p inkwell-model-northmini --release --example `pld_gate`
//!
//! Requires `models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf`.

#![allow(clippy::cast_precision_loss)]
#![allow(clippy::too_many_lines)]

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use inkwell_backend_metal::MetalBackend;
use inkwell_core::{ModelArchitecture as _, Tokenizer as _};
use inkwell_gguf::GgufFile;
use inkwell_model_northmini::NorthMiniModel;
use inkwell_tokenizer_bpe::BpeTokenizer;

/// Longest n-gram tried first; shorter matches are more frequent but less
/// reliable, so the search walks down and takes the first hit.
const NGRAM_SIZES: [usize; 3] = [3, 2, 1];
/// Drafted tokens per step. Larger drafts only pay if acceptance holds.
const MAX_DRAFT: usize = 4;

/// Most recent earlier occurrence of `tokens[i - n..i]` in `tokens[..i]`,
/// returning the tokens that followed it.
fn lookup_draft(tokens: &[u32], i: usize, n: usize, k: usize) -> Option<Vec<u32>> {
    if i < n {
        return None;
    }
    let needle = &tokens[i - n..i];
    // Scan backwards: the most recent match is the best guess for repeated
    // structure like a loop body or a repeated identifier.
    for start in (0..i.saturating_sub(n)).rev() {
        if &tokens[start..start + n] == needle {
            let from = start + n;
            let end = (from + k).min(i);
            if end > from {
                return Some(tokens[from..end].to_vec());
            }
        }
    }
    None
}

fn main() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let tokenizer = BpeTokenizer::from_gguf(&gguf).expect("build tokenizer");
    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = MetalBackend::new();
    let mut attn_cache = inkwell_model_northmini::AttentionWeightCache::new();
    model
        .load_all_layers(&path, &gguf, &mut backend, &mut attn_cache)
        .expect("load all layers");

    let mut expert_cache = inkwell_gguf::ByteQuotaCache::new(4 * 1024 * 1024 * 1024);
    let mut gpu_expert_cache = inkwell_core::ExpertGpuCache::new(2560 * 1024 * 1024);
    let mut embd_handle = None;
    let vocab_size = tokenizer.vocab_size();

    // The realistic case for prompt lookup is a large existing file in
    // context, where the draft comes from the prompt rather than from
    // what has just been generated. A real source file is included for
    // that; the short prompts are the control.
    let source = include_str!("../src/lib.rs");
    let file_context = format!(
        "Here is a Rust file:\n\n```rust\n{}\n```\n\nAdd a method          `fn kv_dim_per_head(&self) -> usize` to the same impl block, in the same style:",
        &source[..source.len().min(6_000)]
    );
    let prompts: &[(&str, usize)] = &[(file_context.as_str(), 128)];

    let mut all: Vec<(String, Vec<u32>, usize)> = Vec::new();
    for &(prompt, n_new) in prompts {
        let mut token_ids = tokenizer.encode(prompt);
        let prompt_tokens = token_ids.len();
        let mut kv_cache = inkwell_core::KvCache::with_capacity(
            model.num_layers(),
            prompt_tokens + n_new,
            model.kv_dim(),
            model.head_dim(),
        );
        let x = model.embed_tokens(&token_ids);
        let hidden = model
            .forward_all_layers(
                &x,
                prompt_tokens,
                &path,
                &gguf,
                &mut backend,
                Some(&mut kv_cache),
                &mut expert_cache,
                &mut gpu_expert_cache,
            )
            .expect("prefill");
        let logits = model
            .compute_logits(
                &hidden,
                prompt_tokens,
                &path,
                &gguf,
                &mut backend,
                &mut embd_handle,
            )
            .expect("prefill logits");
        let last_row = &logits[(prompt_tokens - 1) * vocab_size..prompt_tokens * vocab_size];
        token_ids.push(u32::try_from(inkwell_core::argmax(last_row)).unwrap());

        for _ in 1..n_new {
            let last_token = [*token_ids.last().unwrap()];
            let x = model.embed_tokens(&last_token);
            let hidden = model
                .forward_all_layers(
                    &x,
                    1,
                    &path,
                    &gguf,
                    &mut backend,
                    Some(&mut kv_cache),
                    &mut expert_cache,
                    &mut gpu_expert_cache,
                )
                .expect("decode");
            let logits = model
                .compute_logits(&hidden, 1, &path, &gguf, &mut backend, &mut embd_handle)
                .expect("decode logits");
            token_ids.push(u32::try_from(inkwell_core::argmax(&logits)).unwrap());
        }
        model
            .free_gpu_kv_cache(&mut backend)
            .expect("free GPU KV cache");
        println!(
            "generated {} tokens for {:?}",
            token_ids.len() - prompt_tokens,
            &prompt[..prompt.len().min(48)]
        );
        println!("  -> {:?}\n", tokenizer.decode(&token_ids[prompt_tokens..]));
        all.push((prompt.to_string(), token_ids, prompt_tokens));
    }

    println!("\n{:-<96}", "");
    println!(
        "{:<52} {:>7} {:>8} {:>9} {:>9}",
        "prompt", "steps", "hit rate", "accepted", "ceiling"
    );
    println!("{:-<96}", "");

    // Greedy decoding on a small quantized model degenerates into
    // repetition after a while, and a loop inflates n-gram acceptance
    // without representing anything a real workload would ask for. The
    // windowed breakdown separates the two: honest structure shows up
    // early, degeneration shows up as acceptance climbing with position.
    println!("acceptance by position window (accepted tokens per step):");
    println!(
        "{:<52} {:>9} {:>9} {:>9}",
        "prompt", "tok 0-63", "64-127", "128-191"
    );
    for (prompt, tokens, prompt_tokens) in &all {
        let mut windows = [0usize; 3];
        let mut counts = [0usize; 3];
        for i in *prompt_tokens..tokens.len() {
            let w = ((i - prompt_tokens) / 64).min(2);
            counts[w] += 1;
            let draft = NGRAM_SIZES
                .iter()
                .find_map(|&n| lookup_draft(tokens, i, n, MAX_DRAFT));
            if let Some(draft) = draft {
                windows[w] += draft
                    .iter()
                    .zip(&tokens[i..])
                    .take_while(|(d, actual)| d == actual)
                    .count();
            }
        }
        println!(
            "{:<52} {:>9.2} {:>9.2} {:>9.2}",
            &prompt[..prompt.len().min(52)],
            windows[0] as f64 / counts[0].max(1) as f64,
            windows[1] as f64 / counts[1].max(1) as f64,
            windows[2] as f64 / counts[2].max(1) as f64,
        );
    }
    println!();

    let mut total_steps = 0usize;
    let mut total_hits = 0usize;
    let mut total_accepted = 0usize;
    for (prompt, tokens, prompt_tokens) in &all {
        let mut steps = 0usize;
        let mut hits = 0usize;
        let mut accepted = 0usize;
        for i in *prompt_tokens..tokens.len() {
            steps += 1;
            let draft = NGRAM_SIZES
                .iter()
                .find_map(|&n| lookup_draft(tokens, i, n, MAX_DRAFT));
            let Some(draft) = draft else { continue };
            hits += 1;
            // Accepted prefix: drafted tokens are verified in one pass and
            // the first mismatch ends the run.
            accepted += draft
                .iter()
                .zip(&tokens[i..])
                .take_while(|(d, actual)| d == actual)
                .count();
        }
        total_steps += steps;
        total_hits += hits;
        total_accepted += accepted;
        println!(
            "{:<52} {steps:>7} {:>7.1}% {:>9.2} {:>8.2}x",
            &prompt[..prompt.len().min(52)],
            100.0 * hits as f64 / steps as f64,
            accepted as f64 / steps as f64,
            1.0 + accepted as f64 / steps as f64,
        );
    }
    println!("{:-<96}", "");
    println!(
        "{:<52} {total_steps:>7} {:>7.1}% {:>9.2} {:>8.2}x",
        "ALL",
        100.0 * total_hits as f64 / total_steps as f64,
        total_accepted as f64 / total_steps as f64,
        1.0 + total_accepted as f64 / total_steps as f64,
    );
    println!(
        "\nCeiling assumes verifying {MAX_DRAFT} drafted tokens costs about what one \
         decode step costs,\nwhich holds only while decode is memory-bound at batch 1."
    );
}
