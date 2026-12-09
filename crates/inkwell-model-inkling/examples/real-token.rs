//! Generates real tokens from the real Inkling-Small UD-IQ1_S split, computing
//! on natively quantized weights through the Metal backend's fused
//! dequant-and-GEMV kernels (see [`StreamingInkling`]).
//!
//! ```text
//! scripts/bench-guard.sh cargo run --release -p inkwell-model-inkling \
//!     --example real-token -- models/UD-IQ1_S/Inkling-Small-UD-IQ1_S-00001-of-00003.gguf \
//!     "The capital of France is" 1
//! ```
//!
//! The 4.19 GB resident block stays *quantized* in an `ExpertGpuCache` whose
//! byte budget is derived from physical RAM, so a weight is read from disk
//! once rather than once per token, and no `f32` copy of it is ever built —
//! it would be ~24 GB. The routed experts (70 GB, 6 of 256 per layer) still
//! stream. Progress is printed and flushed per layer so a long run shows
//! where it is rather than looking hung.
//!
//! Nothing here is tuned toward an expected answer: the top-5 is printed
//! whatever it is.

use std::io::{BufReader, Write as _};
use std::time::Instant;

use inkwell_backend_metal::MetalBackend;
use inkwell_core::{ExpertGpuCache, Tokenizer as _};
use inkwell_model_inkling::InklingTrace;
use inkwell_model_inkling::real::StreamingInkling;
use inkwell_tokenizer_bpe::BpeTokenizer;

/// Prints one line per layer as the forward pass reaches it, so a run that
/// takes minutes shows where it is instead of looking hung. Records nothing:
/// the per-head and router detail tags are switched off, so this costs a
/// comparison per tag and no extra arithmetic.
struct ProgressTrace {
    last_layer: i32,
    start: Instant,
}

impl InklingTrace for ProgressTrace {
    fn record(&mut self, layer: i32, _tag: &str, _index: usize, _values: &[f32]) {
        if layer != self.last_layer {
            self.last_layer = layer;
            if layer >= 0 {
                eprintln!("    layer {layer:>2} at {:.1?}", self.start.elapsed());
            }
        }
    }

    fn wants_attention_detail(&self) -> bool {
        false
    }

    fn wants_router_detail(&self) -> bool {
        false
    }
}

/// TEMPORARY experiment code (branch `experiment/ngram-speculative`), gated on
/// `INKWELL_ROWS_BENCH=1`: what does a **warm** `rows == k` forward cost,
/// against `k` warm `rows == 1` decodes? That ratio is the whole economics of
/// batch-verify for n-gram speculative decoding.
///
/// Method: generate the continuation greedily once (recording ids), throw the
/// sequence state away, re-prefill, then **replay those same ids** in chunks
/// of `k`. Every forward is therefore a valid continuation of what the model
/// itself would have produced, and the routed-expert traffic is the traffic a
/// real verify step would see. `k`s are interleaved across reps so no `k`
/// systematically sits at longer context than another.
///
/// Note: the router-lookahead prefetch machinery used to arm only at
/// `s_len == 1`, which is what made `k > 1` look catastrophic here — the reads
/// it hides behind attention at decode were all on the critical path. It now
/// routes every row and warms their union, so this table measures a multi-row
/// forward with speculation on, as a real verify step would run.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn rows_bench(
    model: &mut StreamingInkling,
    backend: &mut MetalBackend,
    cache: &mut ExpertGpuCache,
    prompt_ids: &[u32],
) {
    const WARM: usize = 4;

    // `INKWELL_ROWS_BENCH_KS=1,2` / `INKWELL_ROWS_BENCH_REPS=2` keep a
    // diagnosis run short; the defaults are the full table.
    let ks: Vec<usize> = std::env::var("INKWELL_ROWS_BENCH_KS").map_or_else(
        |_| vec![1, 2, 3, 4, 6],
        |s| {
            s.split(',')
                .filter_map(|p| p.trim().parse().ok())
                .collect::<Vec<usize>>()
        },
    );
    let reps: usize = std::env::var("INKWELL_ROWS_BENCH_REPS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(4);

    let argmax = |logits: &[f32]| -> u32 {
        let mut best = 0usize;
        for (i, v) in logits.iter().enumerate() {
            if v > &logits[best] {
                best = i;
            }
        }
        u32::try_from(best).expect("id fits u32")
    };

    let need = WARM + reps * ks.iter().sum::<usize>();

    // --- 1. record a real continuation, one token at a time ---------------
    eprintln!("rows-bench: recording a {need}-token continuation");
    let mut state = model.new_state();
    let mut script: Vec<u32> = Vec::with_capacity(need);
    let mut input = prompt_ids.to_vec();
    for i in 0..need {
        let logits = model
            .forward(backend, cache, &mut state, &input)
            .expect("forward");
        let chosen = argmax(&logits);
        script.push(chosen);
        input = vec![chosen];
        if i % 8 == 0 {
            eprintln!("  recorded {}/{need}", i + 1);
        }
    }

    // --- 2. throw the state away and re-prefill ---------------------------
    // The byte/device caches stay warm on purpose: this measures the warm
    // steady state, not a cold start.
    let mut state = model.new_state();
    model
        .forward(backend, cache, &mut state, prompt_ids)
        .expect("re-prefill");
    for &id in &script[..WARM] {
        model
            .forward(backend, cache, &mut state, &[id])
            .expect("warm decode");
    }

    // --- 3. replay in chunks of k ----------------------------------------
    let mut samples: Vec<(usize, f64)> = Vec::new();
    let mut cursor = WARM;
    let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
    let mut prev_reads = model.read_stats();
    for rep in 0..reps {
        for &k in &ks {
            let chunk = script[cursor..cursor + k].to_vec();
            cursor += k;
            inkwell_telemetry::attrib::reset();
            cache.begin_forward_probe();
            let t = Instant::now();
            model
                .forward(backend, cache, &mut state, &chunk)
                .expect("replay forward");
            let secs = t.elapsed().as_secs_f64();
            inkwell_telemetry::attrib::dump(&format!("k{k}rep{rep}"));
            let reads = model.read_stats();
            eprintln!("  k={k} rep={rep} pos={cursor} {secs:.3}s");
            eprintln!(
                "    reads {} / {:.3} GiB / {:.2?}",
                reads.0 - prev_reads.0,
                gib(reads.1 - prev_reads.1),
                reads.2.saturating_sub(prev_reads.2),
            );
            prev_reads = reads;
            if let Some(p) = cache.forward_probe() {
                eprintln!(
                    "    probe: {} distinct keys asked, {} hits, {} miss-evicted-mid-forward, {} miss-never-present",
                    p.demanded.len(),
                    p.hits,
                    p.miss_evicted_since_start,
                    p.miss_never_present,
                );
                // Routed slices are the streaming traffic; everything else is
                // the block the model declared resident. Which of the two is
                // missing is the whole diagnosis.
                let routed = |k: &(String, usize)| k.0.contains("_exps");
                let (routed_miss, block_miss): (Vec<_>, Vec<_>) =
                    p.missed.iter().partition(|k| routed(k));
                let (routed_evict, block_evict): (Vec<_>, Vec<_>) =
                    p.evicted.iter().partition(|k| routed(k));
                eprintln!(
                    "    probe: misses by class — routed-expert {}, declared-resident {}; evictions — routed {}, declared-resident {}",
                    routed_miss.len(),
                    block_miss.len(),
                    routed_evict.len(),
                    block_evict.len(),
                );
                eprintln!(
                    "    probe: {} evictions ({:.3} GiB), {} of them keys that were resident at forward start; cache {:.2}/{:.2} GiB",
                    p.evictions,
                    gib(u64::try_from(p.evicted_bytes).unwrap_or(0)),
                    p.evicted_from_start_set,
                    cache.resident_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                    cache.budget_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
            samples.push((k, secs));
        }
    }

    // --- 4. the table -----------------------------------------------------
    let mean = |k: usize| -> f64 {
        let v: Vec<f64> = samples
            .iter()
            .filter(|&&(kk, _)| kk == k)
            .map(|&(_, s)| s)
            .collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let base = mean(ks[0]) / ks[0] as f64;
    println!("\n=== rows bench: {reps} reps per k, warm ===");
    println!("     k   mean s/forward     s/token   speedup vs k=1");
    for &k in &ks {
        let m = mean(k);
        println!(
            "  {k:>4}   {m:>13.4}   {:>9.4}   {:>14.2}x",
            m / k as f64,
            base * k as f64 / m
        );
    }
}

#[allow(clippy::too_many_lines, clippy::cast_precision_loss)] // a print-heavy runner
fn main() {
    let mut args = std::env::args().skip(1);
    let shard1 = args
        .next()
        .expect("usage: real-token <shard1.gguf> [prompt] [n_tokens]");
    let prompt = args
        .next()
        .unwrap_or_else(|| "The capital of France is".to_string());
    let n_tokens: usize = args.next().map_or(1, |s| s.parse().expect("n_tokens"));

    // --- tokenizer, from the real GGUF's own metadata -------------------
    let t0 = Instant::now();
    let tokenizer = {
        let f = std::fs::File::open(&shard1).expect("open shard 1");
        let header = inkwell_gguf::GgufFile::parse(BufReader::new(f)).expect("parse shard 1");
        // Printed, not assumed: whether BOS is prepended changes every
        // position in the forward pass.
        for key in [
            "tokenizer.ggml.model",
            "tokenizer.ggml.pre",
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_eos_token",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.padding_token_id",
        ] {
            println!("  {key} = {:?}", header.metadata.get(key));
        }
        BpeTokenizer::from_gguf(&header)
            .expect("build the GPT-2 BPE tokenizer from tokenizer.ggml.*")
    };
    println!(
        "tokenizer: vocab {} built in {:.2?}",
        tokenizer.vocab_size(),
        t0.elapsed()
    );

    let ids = tokenizer.encode(&prompt);
    println!("prompt {prompt:?} -> {ids:?}");
    for &id in &ids {
        println!("  {id:>6} {:?}", tokenizer.decode(&[id]));
    }
    println!("round-trip: {:?}", tokenizer.decode(&ids));

    // --- model ----------------------------------------------------------
    let t0 = Instant::now();
    let mut model = StreamingInkling::open(&shard1).expect("open the split set");
    let cfg = model.config().clone();
    println!(
        "model: {} layers, hidden {}, opened in {:.2?}",
        cfg.num_layers,
        cfg.hidden_dim,
        t0.elapsed()
    );
    assert!(
        ids.iter()
            .all(|&id| (id as usize) < cfg.unpadded_vocab_size),
        "encode() produced a padded-vocab id the model was never trained on"
    );

    // Inkling opts into the llama.cpp-derived GEMV kernels; the backend
    // defaults to the bit-stable ones. They are ~25% faster here (1.25 ->
    // 1.64 tok/s) and leave Inkling's continuations byte-identical, but they
    // reassociate the dot product's summation order, which flipped a
    // near-tied argmax on one of North-Mini's four benchmark prompts — so the
    // decision is per model, made here, and never a backend default.
    // `INKWELL_LCPP_KERNELS=0` forces the stable kernels back for A/B.
    // (`crates/inkwell-model-inkling/src/real.rs`'s test helper carries the
    // same policy; a shared one would mean this model crate depending on a
    // concrete backend outside dev-dependencies.)
    let mut backend = MetalBackend::new();
    backend.set_llamacpp_kernels(!std::env::var("INKWELL_LCPP_KERNELS").is_ok_and(|v| v == "0"));
    let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    // The device cache gets the process budget minus what the model holds
    // outside it, so the two together stay inside the adaptive budget.
    let budget = model.device_cache_budget_bytes();
    println!(
        "weight budget: {:.2} GiB total = {:.2} GiB device cache + {:.2} GiB CPU-side f32",
        gib(inkwell_model_inkling::real::adaptive_cache_budget_bytes()),
        gib(budget),
        gib(model.cpu_resident_f32_bytes()),
    );
    let mut cache = ExpertGpuCache::new(budget);
    // Attention, shared experts, dense FFN and `output.weight` are needed on
    // every token; the routed experts are ~1.20 GiB of distinct slices per
    // token that will never be hit again. Plain LFRU cannot tell them apart,
    // so the permanent block was being evicted and re-read every token —
    // 207 reads, 1.63 GiB, 23.6% of a decode token. Declaring it is a
    // preference, not a pin: the byte budget still bounds residency.
    model.declare_resident_weights(&mut cache);
    println!(
        "resident block: {:.2} GiB declared against a {:.2} GiB device cache ({:.2} GiB spare)",
        gib(model.resident_quant_bytes()),
        gib(budget),
        gib(budget.saturating_sub(model.resident_quant_bytes())),
    );
    // TEMPORARY experiment mode; see `rows_bench`.
    if std::env::var("INKWELL_ROWS_BENCH").is_ok_and(|v| v != "0") {
        rows_bench(&mut model, &mut backend, &mut cache, &ids);
        return;
    }

    let mut state = model.new_state();
    let mut generated: Vec<u32> = Vec::new();
    let mut input = ids.clone();

    let mut prev_reads = model.read_stats();
    // GPU command-buffer round trips, per step. One increment per
    // `commit -> waitUntilCompleted`, so this counts sync points rather than
    // work — the number Phase 3 is trying to bring down.
    let mut prev_commits = inkwell_telemetry::gpu_commits_total();
    // N-gram speculative decoding, `INKWELL_SPECULATIVE=1`. Off by default:
    // this is the A/B knob, and the verify forward only pays on text whose
    // n-grams repeat (see `speculative`'s module docs). The continuation is
    // the same either way — greedy accept means every committed token is an
    // argmax the model produced for that exact prefix.
    let mut spec = std::env::var("INKWELL_SPECULATIVE")
        .is_ok_and(|v| v != "0")
        .then(inkwell_model_inkling::speculative::SpeculativeDecoder::new);
    // Prompt + everything generated: what `draft_ngram` looks back over.
    let mut history = ids.clone();
    let run_start = Instant::now();
    let mut step = 0usize;
    while generated.len() < n_tokens {
        // Per-step, not cumulative: the whole point of the attribution is
        // that step 0 (cold cache) and the steady state are different runs.
        inkwell_telemetry::attrib::reset();
        let t = Instant::now();
        // The prefill has no pending token to draft from, so step 0 is always
        // an ordinary forward.
        let committed: Vec<u32> = if let Some(decoder) = spec.as_mut().filter(|_| step > 0) {
            {
                let rows = decoder
                    .step::<inkwell_gguf::GgufError, _>(&mut state, &history, |s, ids, want| {
                        let mut progress = ProgressTrace {
                            last_layer: i32::MIN,
                            start: Instant::now(),
                        };
                        model.forward_rows_traced(
                            &mut backend,
                            &mut cache,
                            s,
                            ids,
                            want,
                            &mut progress,
                        )
                    })
                    .expect("speculative step");
                let elapsed = t.elapsed();
                println!(
                    "\n=== step {step}: speculative, {} token(s) committed, {:.2?} ({:.4} tok/s) ===",
                    rows.len(),
                    elapsed,
                    rows.len() as f64 / elapsed.as_secs_f64()
                );
                rows
            }
        } else {
            {
                let mut progress = ProgressTrace {
                    last_layer: i32::MIN,
                    start: Instant::now(),
                };
                let logits = model
                    .forward_traced(&mut backend, &mut cache, &mut state, &input, &mut progress)
                    .expect("forward");
                let elapsed = t.elapsed();

                let mut order: Vec<usize> = (0..logits.len()).collect();
                order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));

                println!(
                    "\n=== step {step}: {} input token(s), {:.2?} ({:.4} tok/s) ===",
                    input.len(),
                    elapsed,
                    1.0 / elapsed.as_secs_f64()
                );
                for (rank, &id) in order.iter().take(5).enumerate() {
                    println!(
                        "  #{rank}  id {:>6}  logit {:>12.6}  {:?}",
                        id,
                        logits[id],
                        tokenizer.decode(&[u32::try_from(id).expect("id fits u32")])
                    );
                }
                vec![u32::try_from(order[0]).expect("id fits u32")]
            }
        };
        let elapsed = t.elapsed();
        generated.extend_from_slice(&committed);
        history.extend_from_slice(&committed);
        let chosen = *committed.last().expect("a step commits at least one token");
        println!("  chosen: {:?}", tokenizer.decode(&committed));
        println!("  so far: {:?}", tokenizer.decode(&generated));
        let reads = model.read_stats();
        let read_wall = reads.2.saturating_sub(prev_reads.2);
        println!(
            "  reads: {} misses, {:.2} GiB, {:.2?} ({:.0}% of the step)",
            reads.0 - prev_reads.0,
            (reads.1 - prev_reads.1) as f64 / (1024.0 * 1024.0 * 1024.0),
            read_wall,
            100.0 * read_wall.as_secs_f64() / elapsed.as_secs_f64()
        );
        prev_reads = reads;
        let commits = inkwell_telemetry::gpu_commits_total();
        println!("  gpu: {} command buffers", commits - prev_commits);
        prev_commits = commits;
        println!(
            "  cache: {:.2} GiB resident, {} hits / {} misses, {} evictions",
            cache.resident_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            cache.hits,
            cache.misses,
            cache.evictions
        );
        std::io::stdout().flush().ok();
        // TSV to stderr, one `ATTRIB` line per (stage, layer) bucket. Off
        // unless `INKWELL_ATTRIB` is set.
        if inkwell_telemetry::attrib::enabled() {
            eprintln!("ATTRIB_STEP\tstep{step}\t{}", elapsed.as_micros());
        }
        inkwell_telemetry::attrib::dump(&format!("step{step}"));

        input = vec![chosen];
        step += 1;
    }
    let run_wall = run_start.elapsed();
    println!(
        "\n=== run: {} tokens in {:.2?} over {step} steps ({:.4} tok/s) ===",
        generated.len(),
        run_wall,
        generated.len() as f64 / run_wall.as_secs_f64()
    );
    if let Some(decoder) = &spec {
        let s = decoder.stats;
        println!(
            "speculative: {} verify forwards ({} drafted, {} accepted), {} plain forwards, {} gate closures",
            s.draft_forwards, s.drafted, s.accepted, s.plain_forwards, s.gate_closures
        );
        if s.draft_forwards > 0 {
            println!(
                "  commits per verify: {:.2}   accept rate: {:.1}%",
                s.committed_by_verify as f64 / s.draft_forwards as f64,
                100.0 * s.accepted as f64 / s.drafted as f64
            );
        }
    }

    // --- router-lookahead recall ----------------------------------------
    // Only populated when INKWELL_MEASURE_ROUTE_RECALL is set (and only for
    // the decode steps, where a prefetcher would have something to overlap).
    // This is the gate for overlapping the routed-expert read with GPU exec:
    // no prefetcher gets built off a predictor that scores below it.
    let recall = [
        (
            "early  (layer L route from the layer-entry x, before attention)",
            inkwell_telemetry::prefetch_router_lookahead_early_candidates_total(),
            inkwell_telemetry::prefetch_router_lookahead_early_hits_total(),
        ),
        (
            "late   (layer L+1 route from layer L's post-attention x)",
            inkwell_telemetry::prefetch_router_lookahead_candidates_total(),
            inkwell_telemetry::prefetch_router_lookahead_hits_total(),
        ),
    ];
    if recall.iter().any(|&(_, candidates, _)| candidates > 0) {
        println!("\nrouter-lookahead recall (cumulative over the run):");
        for (name, candidates, hits) in recall {
            if candidates == 0 {
                println!("  {name}: no predictions recorded");
                continue;
            }
            println!(
                "  {name}: {hits} / {candidates} = {:.1}%",
                100.0 * hits as f64 / candidates as f64
            );
        }
    }

    // --- speculative routed-expert prefetch (INKWELL_EXPERT_PREFETCH) -----
    // `consumed / issued` is how much the 83%-recall predictor actually paid
    // off; `wait` is the part of those reads that did *not* fit behind the
    // attention block and still blocked the token.
    if let Some(prefetch) = model.prefetcher() {
        use std::sync::atomic::Ordering::Relaxed;
        let (issued, consumed) = (
            prefetch.issued.load(Relaxed),
            prefetch.consumed.load(Relaxed),
        );
        println!("\nspeculative expert prefetch:");
        println!(
            "  issued {issued}, consumed {consumed} ({:.1}%), blocked {:.1} ms total",
            if issued == 0 {
                0.0
            } else {
                100.0 * consumed as f64 / issued as f64
            },
            prefetch.wait_micros.load(Relaxed) as f64 / 1000.0,
        );
        // The prediction that feeds it runs on its own thread
        // (`INKWELL_ROUTE_PREDICT_ASYNC=0` puts it back inline for A/B).
        // `dropped` is rounds skipped because the predictor was still busy:
        // overlap not bought, never a correctness question.
        let (queued, dropped) = model.route_prediction_counters();
        println!("  prediction rounds queued {queued}, dropped {dropped}");
    }

    println!("\ngenerated ids: {generated:?}");
    println!("continuation:  {:?}", tokenizer.decode(&generated));
}
