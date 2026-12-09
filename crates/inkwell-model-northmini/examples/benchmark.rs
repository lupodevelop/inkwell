//! Generation benchmark: several prompts of increasing length, each generated
//! greedily with a KV cache, reporting prefill/decode throughput, RSS, and
//! cache statistics as a table.
//!
//! Run with:
//!   cargo run -p inkwell-model-northmini --release --example benchmark
//!
//! Requires `models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf`; see the crate's
//! module doc comment for the download command.

#![allow(clippy::too_many_lines)]
#![allow(clippy::cast_precision_loss)]

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

use inkwell_backend_metal::MetalBackend;
use inkwell_core::{ModelArchitecture as _, Tokenizer as _};
use inkwell_gguf::GgufFile;
use inkwell_model_northmini::NorthMiniModel;
use inkwell_tokenizer_bpe::BpeTokenizer;

/// Returns this process's resident set size in KB, or 0 if `ps` is unusable.
///
/// Shells out to `ps` because the workspace denies `unsafe_code`.
fn rss_kb() -> u64 {
    let pid = std::process::id();
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output();
    out.ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

struct PromptResult {
    prompt: String,
    generated: String,
    prompt_tokens: usize,
    new_tokens: usize,
    prefill_secs: f64,
    decode_secs: f64,
    rss_before_kb: u64,
    rss_after_kb: u64,
    cache_hits: u64,
    cache_misses: u64,
    cache_resident_bytes: usize,
    top1_logit: f32,
}

fn main() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    let gguf = {
        let f = File::open(&path)
            .expect("download the North-Mini GGUF file first — see the crate's module doc comment");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let tokenizer = BpeTokenizer::from_gguf(&gguf).expect("build tokenizer from real vocab/merges");
    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = MetalBackend::new();
    let mut attn_cache = inkwell_model_northmini::AttentionWeightCache::new();
    println!("Loading all 49 layers + token_embd from disk...");
    let load_start = Instant::now();
    model
        .load_all_layers(&path, &gguf, &mut backend, &mut attn_cache)
        .expect("load all layers' weights");
    println!("  loaded in {:.2}s\n", load_start.elapsed().as_secs_f64());

    // Short completion, factual reasoning, code completion, and a long
    // multi-clause prompt that stresses prefill as well as decode.
    let prompts: &[(&str, usize)] = &[
        ("The capital of France is", 16),
        ("The three primary colors are red, blue, and", 16),
        (
            "Write a Python function that returns the nth Fibonacci number:\n\ndef fibonacci(n):",
            80,
        ),
        (
            "A binary search tree is a data structure where each node has at most two children. \
             The left child's value is always less than its parent, and the right child's value is \
             always greater. To search for a value, you start at the root and",
            16,
        ),
    ];

    // `backend`, the caches and `embd_handle` persist across prompts: shared
    // weights do not change between independent generations, only the
    // per-prompt `KvCache` is fresh.
    //
    // The default RAM budget is tuned for 16GB unified memory. A larger budget
    // raises the hit rate but costs the bandwidth-bound MoE kernels more than
    // the avoided reads save, so re-measure before raising it.
    let byte_cache_budget_bytes = std::env::var("INKWELL_BYTE_CACHE_BUDGET_BYTES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(4 * 1024 * 1024 * 1024);
    let mut expert_cache = inkwell_gguf::ByteQuotaCache::new(byte_cache_budget_bytes);
    // GPU-side budget, one tier up from the RAM budget above (RAM to GPU, not
    // disk to RAM). Kept smaller than the RAM budget: on unified memory a
    // GPU-resident expert is a second physical copy of a RAM-cached one, so
    // past a point extra residency causes memory pressure instead of speedup.
    let gpu_cache_budget_bytes = std::env::var("INKWELL_GPU_EXPERT_CACHE_BUDGET_BYTES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(2560 * 1024 * 1024);
    let mut gpu_expert_cache = inkwell_core::ExpertGpuCache::new(gpu_cache_budget_bytes);
    // Warm start: seed the selection history from a prior run's heat file so
    // historically-hot experts enter the eviction order at their real rank.
    // Opt-in via INKWELL_EXPERT_HEAT_FILE; a missing file is not an error.
    // Only the ranking is seeded, no weights are uploaded.
    let heat_file = std::env::var_os("INKWELL_EXPERT_HEAT_FILE").map(std::path::PathBuf::from);
    if let Some(heat_path) = &heat_file {
        match inkwell_core::ExpertGpuCache::load_heat_file(heat_path) {
            Ok(entries) => {
                println!("Warm start: seeded {} expert heat entries", entries.len());
                gpu_expert_cache.seed_selection_heat(&entries);
            }
            Err(e) => println!("Warm start: no usable heat file ({e})"),
        }
    }
    // Speculative expert prefetch driven by the router-lookahead predictor.
    // Opt-in via INKWELL_EXPERT_PREFETCH so the same benchmark can be run
    // with it off for comparison.
    if std::env::var_os("INKWELL_EXPERT_PREFETCH").is_some() {
        match inkwell_gguf::ExpertPrefetcher::new(&path, &inkwell_core::GpuBytesPool::default()) {
            Ok(prefetcher) => {
                println!("Expert prefetch: enabled (router-lookahead predictor)");
                expert_cache.set_prefetcher(Some(prefetcher));
            }
            Err(e) => println!("Expert prefetch: could not start ({e})"),
        }
    }
    let mut embd_handle = None;
    let vocab_size = tokenizer.vocab_size();

    let mut results = Vec::new();

    let run_start = Instant::now();
    for &(prompt, n_new) in prompts {
        let rss_before_kb = rss_kb();

        let mut token_ids = tokenizer.encode(prompt);
        let prompt_tokens = token_ids.len();
        let kv_dim = model.kv_dim();
        let mut kv_cache = inkwell_core::KvCache::with_capacity(
            model.num_layers(),
            prompt_tokens + n_new,
            kv_dim,
            model.head_dim(),
        );

        let prefill_start = Instant::now();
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
            .expect("prefill forward should succeed");
        let logits = model
            .compute_logits(
                &hidden,
                prompt_tokens,
                &path,
                &gguf,
                &mut backend,
                &mut embd_handle,
            )
            .expect("compute logits should succeed");
        let prefill_secs = prefill_start.elapsed().as_secs_f64();

        let last_row = &logits[(prompt_tokens - 1) * vocab_size..prompt_tokens * vocab_size];
        let top1_logit = last_row.iter().copied().fold(f32::MIN, f32::max);
        let mut next_id = inkwell_core::argmax(last_row);
        token_ids.push(u32::try_from(next_id).unwrap());

        let decode_start = Instant::now();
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
                .expect("decode forward should succeed");
            let logits = model
                .compute_logits(&hidden, 1, &path, &gguf, &mut backend, &mut embd_handle)
                .expect("decode logits should succeed");
            next_id = inkwell_core::argmax(&logits);
            token_ids.push(u32::try_from(next_id).unwrap());
        }
        let decode_secs = decode_start.elapsed().as_secs_f64();

        let generated = tokenizer.decode(&token_ids[prompt_tokens..]);
        let rss_after_kb = rss_kb();

        println!(
            "[{prompt_tokens} prompt tok, {n_new} generated] {prompt:?}\n  -> {generated:?}\n  \
             prefill {prefill_secs:.2}s ({:.1} tok/s), decode {decode_secs:.2}s ({:.1} tok/s), \
             RSS {rss_before_kb}KB -> {rss_after_kb}KB\n",
            prompt_tokens as f64 / prefill_secs.max(1e-9),
            (n_new - 1) as f64 / decode_secs.max(1e-9),
        );

        // Cumulative telemetry snapshot after each prompt, not a delta.
        println!(
            "--- snapshot after prompt (elapsed {:.2}s) ---",
            run_start.elapsed().as_secs_f64()
        );
        println!("{}", inkwell_telemetry::dump_text());

        // GPU KV state persists across decode calls, so it must be freed
        // before the next prompt reuses the same model instance.
        model
            .free_gpu_kv_cache(&mut backend)
            .expect("free GPU KV cache after prompt");

        results.push(PromptResult {
            prompt: prompt.to_string(),
            generated,
            prompt_tokens,
            new_tokens: n_new,
            prefill_secs,
            decode_secs,
            rss_before_kb,
            rss_after_kb,
            cache_hits: expert_cache.hits,
            cache_misses: expert_cache.misses,
            cache_resident_bytes: expert_cache.resident_bytes(),
            top1_logit,
        });
    }

    println!("\n=== Summary ===");
    println!(
        "| # | prompt tok | gen tok | prefill s | prefill tok/s | decode s | decode tok/s | \
         RSS before (MB) | RSS after (MB) | cache hits | cache misses | cache resident (KB) | \
         top-1 logit | prompt -> output |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (i, r) in results.iter().enumerate() {
        let prefill_tps = r.prompt_tokens as f64 / r.prefill_secs.max(1e-9);
        let decode_tps = (r.new_tokens - 1) as f64 / r.decode_secs.max(1e-9);
        println!(
            "| {} | {} | {} | {:.2} | {:.1} | {:.2} | {:.1} | {:.0} | {:.0} | {} | {} | {} | \
             {:.2} | {:?} -> {:?} |",
            i + 1,
            r.prompt_tokens,
            r.new_tokens,
            r.prefill_secs,
            prefill_tps,
            r.decode_secs,
            decode_tps,
            r.rss_before_kb as f64 / 1024.0,
            r.rss_after_kb as f64 / 1024.0,
            r.cache_hits,
            r.cache_misses,
            r.cache_resident_bytes / 1024,
            r.top1_logit,
            r.prompt,
            r.generated,
        );
    }

    let final_rss_mb = rss_kb() as f64 / 1024.0;
    println!("\nFinal process RSS: {final_rss_mb:.0}MB");
    println!(
        "Cumulative expert_cache (RAM): {} hits, {} misses, {}KB resident (budget {}KB)",
        expert_cache.hits,
        expert_cache.misses,
        expert_cache.resident_bytes() / 1024,
        4 * 1024 * 1024, // must match ByteQuotaCache::new(...) above
    );
    println!(
        "Cumulative gpu_expert_cache (GPU): {} hits, {} misses, {}KB resident (budget {}KB)",
        gpu_expert_cache.hits,
        gpu_expert_cache.misses,
        gpu_expert_cache.resident_bytes() / 1024,
        gpu_cache_budget_bytes / 1024,
    );
    println!(
        "Cumulative gpu_expert_cache evictions: {} in {:?} ({:?}/eviction)",
        gpu_expert_cache.evictions,
        gpu_expert_cache.evict_duration,
        gpu_expert_cache
            .evict_duration
            .checked_div(u32::try_from(gpu_expert_cache.evictions).unwrap_or(1))
            .unwrap_or_default(),
    );

    if let Some(heat_path) = &heat_file {
        match gpu_expert_cache.save_heat_file(heat_path) {
            Ok(()) => println!("Warm start: heat file written to {}", heat_path.display()),
            Err(e) => println!("Warm start: could not write heat file ({e})"),
        }
    }

    if let Some(prefetcher) = expert_cache.prefetcher() {
        let issued = prefetcher.issued.load(std::sync::atomic::Ordering::Relaxed);
        let consumed = prefetcher
            .consumed
            .load(std::sync::atomic::Ordering::Relaxed);
        println!(
            "Expert prefetch: {issued} speculative reads issued, {consumed} consumed ({:.1}% useful)",
            if issued == 0 {
                0.0
            } else {
                consumed as f64 * 100.0 / issued as f64
            },
        );
    }

    println!(
        "\nTotal real GPU command-buffer round trips this run: {}",
        inkwell_telemetry::gpu_commits_total()
    );
    println!("\n=== Per-phase timing (attention vs expert/FFN, all layers, all tokens) ===");
    println!("{}", inkwell_telemetry::dump_text());
}
