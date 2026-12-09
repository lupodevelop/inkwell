//! End-to-end check of the Inkling forward path against the colibrì oracle.
//!
//! **What these numbers are.** The fixtures under
//! `crates/inkwell-core/tests/fixtures/inkling/` were produced by *executing*
//! `references/colibri/c/inkling.c` — the only existing implementation of the
//! Inkling architecture — on a tiny synthetic model. They therefore pin
//! **colibrì's semantics**, not HF-transformers ground truth: transformers has
//! no `InklingForCausalLM`, so the upstream cross-check could not be run here.
//! That cross-check is still open. What these tests protect against is *our* implementation
//! drifting from the reference — the actual risk while the 75 GB file does not
//! exist locally. They cannot catch an error the reference itself makes.
//!
//! **The rule that goes with that.** If a comparison here fails, the fix is
//! never to tune a constant until the numbers agree. The failure message names
//! the step, layer, tag, index and both values precisely so the disagreement
//! can be investigated; a located divergence is a useful result, a fudged match
//! is worthless.
//!
//! The model under test is generated on the fly by
//! `inkwell_model_inkling::tiny`, so the generator is exercised on every run
//! and no ~50 KB binary fixture has to live in git.

use std::io::Cursor;

use inkwell_backend_cpu::CpuBackend;
use inkwell_core::ModelArchitecture;
use inkwell_gguf::GgufFile;
use inkwell_model_inkling::{InklingModel, InklingTrace};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../inkwell-core/tests/fixtures/inkling"
);

/// One recorded activation from the oracle's JSONL dump.
#[derive(Debug, Clone)]
struct Record {
    step: i64,
    layer: i32,
    tag: String,
    index: usize,
    values: Vec<f32>,
}

fn load_dump(path: &str, step: i64) -> Vec<Record> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let v: serde_json::Value = serde_json::from_str(line).expect("fixture line is JSON");
            Record {
                step: v["step"].as_i64().expect("step"),
                layer: i32::try_from(v["layer"].as_i64().expect("layer")).expect("layer fits i32"),
                tag: v["tag"].as_str().expect("tag").to_string(),
                index: usize::try_from(v["i"].as_i64().expect("i")).expect("i is non-negative"),
                values: v["v"]
                    .as_array()
                    .expect("v is an array")
                    .iter()
                    .map(|x| {
                        #[allow(clippy::cast_possible_truncation)]
                        // the dump is f32 printed as JSON
                        let v = x.as_f64().expect("v element is a number") as f32;
                        v
                    })
                    .collect(),
            }
        })
        .filter(|r| r.step == step)
        .collect()
}

/// Collects what our forward pass computes, under the oracle's tag names.
#[derive(Default)]
struct Collector {
    records: Vec<(i32, String, usize, Vec<f32>)>,
}

impl InklingTrace for Collector {
    fn record(&mut self, layer: i32, tag: &str, index: usize, values: &[f32]) {
        self.records
            .push((layer, tag.to_string(), index, values.to_vec()));
    }
}

impl Collector {
    fn get(&self, layer: i32, tag: &str, index: usize) -> Option<&[f32]> {
        self.records
            .iter()
            .find(|(l, t, i, _)| *l == layer && t == tag && *i == index)
            .map(|(_, _, _, v)| v.as_slice())
    }
}

/// Absolute tolerance. The reference is f32 and our operation order matches it
/// closely but not identically (e.g. `self_attention` accumulates the context
/// head-major), so exact equality is not the right bar; 2e-4 is ~1e-3 relative
/// on these magnitudes and far tighter than any semantic mistake would survive.
const TOL: f32 = 2e-4;

struct Divergence {
    step: i64,
    layer: i32,
    tag: String,
    index: usize,
    element: usize,
    ours: f32,
    oracle: f32,
}

impl std::fmt::Display for Divergence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "step {} layer {} tag `{}` i={} element {}: ours {} vs oracle {} (delta {:e})",
            self.step,
            self.layer,
            self.tag,
            self.index,
            self.element,
            self.ours,
            self.oracle,
            (self.ours - self.oracle).abs(),
        )
    }
}

/// Runs the tiny model for the oracle's prompt plus its two greedy decode
/// steps, returning per-step (collector, golden records, our logits).
fn run_all() -> Vec<(i64, Collector, Vec<Record>, Vec<f32>)> {
    let bytes = inkwell_model_inkling::tiny::tiny_gguf_bytes();
    let total = u64::try_from(bytes.len()).expect("tiny file fits u64");
    let file = GgufFile::parse(Cursor::new(bytes.clone())).expect("generated GGUF parses");
    let mut model = InklingModel::from_gguf(&file).expect("generated GGUF has every key");
    let mut reader = Cursor::new(bytes);
    model
        .load_all(&mut reader, &file, total)
        .expect("all resident tensors load");

    let mut backend = CpuBackend::new();
    let mut state = model.new_state();

    let mut out = Vec::new();
    let mut ids: Vec<u32> = inkwell_model_inkling::tiny::PROMPT_IDS.to_vec();
    for (step, dump) in [
        (0i64, "golden-step0-prefill.jsonl"),
        (1, "golden-step1-decode.jsonl"),
        (2, "golden-step2-decode.jsonl"),
    ] {
        let mut collector = Collector::default();
        let logits = model
            .forward_traced(
                &mut backend,
                &mut reader,
                &file,
                total,
                &mut state,
                &ids,
                &mut collector,
            )
            .expect("forward succeeds");
        let golden = load_dump(&format!("{FIXTURES}/{dump}"), step);
        // Greedy: the next step's input is this step's argmax.
        ids = vec![u32::try_from(inkwell_core::argmax(&logits)).expect("argmax fits u32")];
        out.push((step, collector, golden, logits));
    }
    out
}

/// The end-to-end assertion: our unpadded logits, at every step, equal the ones
/// the reference produced — including the greedy ids `[1, 11, 23]` that chain
/// the three steps together.
#[test]
fn logits_match_the_oracle_at_every_step() {
    let golden: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{FIXTURES}/golden-logits.json")).unwrap(),
    )
    .expect("golden-logits.json parses");
    let steps = golden["steps"].as_array().expect("steps");
    let expected_ids: Vec<u32> = golden["generated_ids"]
        .as_array()
        .expect("generated_ids")
        .iter()
        .map(|v| u32::try_from(v.as_i64().expect("id")).expect("id fits u32"))
        .collect();

    let runs = run_all();
    let mut got_ids = Vec::new();
    let mut failures = Vec::new();

    for (i, (step, _, _, logits)) in runs.iter().enumerate() {
        let want: Vec<f32> = steps[i]["logits_last"]
            .as_array()
            .expect("logits_last")
            .iter()
            .map(|v| {
                #[allow(clippy::cast_possible_truncation)] // the dump is f32 printed as JSON
                let x = v.as_f64().expect("logit") as f32;
                x
            })
            .collect();
        assert_eq!(
            logits.len(),
            want.len(),
            "step {step}: logits must be sliced to the unpadded vocab"
        );
        for (e, (ours, oracle)) in logits.iter().zip(&want).enumerate() {
            if (ours - oracle).abs() > TOL {
                failures.push(Divergence {
                    step: *step,
                    layer: -1,
                    tag: "logits".into(),
                    index: 0,
                    element: e,
                    ours: *ours,
                    oracle: *oracle,
                });
            }
        }
        got_ids.push(u32::try_from(inkwell_core::argmax(logits)).unwrap());
    }

    assert!(
        failures.is_empty(),
        "{} logit divergences from the colibrì oracle; first: {}",
        failures.len(),
        failures[0]
    );
    assert_eq!(
        got_ids, expected_ids,
        "greedy continuation must match the oracle's"
    );
}

/// Every intermediate the oracle recorded — 28 tags, per layer, per token,
/// per head where applicable — must agree too.
///
/// This is what makes a failure diagnosable: the *first* disagreeing tag names
/// the exact operation that diverged, instead of leaving a wrong logit vector
/// to be bisected by hand.
#[test]
fn every_recorded_intermediate_matches_the_oracle() {
    let runs = run_all();
    let mut failures: Vec<Divergence> = Vec::new();
    let mut compared = 0usize;
    let mut missing: Vec<String> = Vec::new();
    let mut tags_seen = std::collections::BTreeSet::new();
    let mut shape_mismatches: Vec<String> = Vec::new();

    for (step, collector, golden, _) in &runs {
        for rec in golden {
            // `token_ids` is the dump's echo of its own input, not something
            // the forward pass computes.
            if rec.tag == "token_ids" {
                continue;
            }
            let Some(ours) = collector.get(rec.layer, &rec.tag, rec.index) else {
                missing.push(format!(
                    "step {step} layer {} tag `{}` i={}",
                    rec.layer, rec.tag, rec.index
                ));
                continue;
            };
            if ours.len() != rec.values.len() {
                shape_mismatches.push(format!(
                    "step {step} layer {} tag `{}` i={}: ours is {} wide, oracle's is {}",
                    rec.layer,
                    rec.tag,
                    rec.index,
                    ours.len(),
                    rec.values.len()
                ));
                continue;
            }
            tags_seen.insert(rec.tag.clone());
            for (e, (a, b)) in ours.iter().zip(&rec.values).enumerate() {
                compared += 1;
                if (a - b).abs() > TOL {
                    failures.push(Divergence {
                        step: *step,
                        layer: rec.layer,
                        tag: rec.tag.clone(),
                        index: rec.index,
                        element: e,
                        ours: *a,
                        oracle: *b,
                    });
                }
            }
        }
    }

    assert!(
        missing.is_empty(),
        "{} recorded tags our forward pass never produced; first: {}",
        missing.len(),
        missing[0]
    );
    assert!(
        shape_mismatches.is_empty(),
        "{} tags came out the wrong width; first: {}",
        shape_mismatches.len(),
        shape_mismatches[0]
    );
    assert!(
        failures.is_empty(),
        "{} of {compared} compared values diverge from the colibrì oracle.\n\
         Do NOT tune constants to close this — investigate the first one:\n  {}",
        failures.len(),
        failures[0]
    );
    // Guard against the comparison silently narrowing. The dumps carry 32
    // distinct tags; `token_ids` is the dump's echo of its own input and is
    // skipped above, leaving 31 that the forward pass actually computes.
    assert_eq!(
        tags_seen.len(),
        31,
        "expected all 31 computed tags to be compared, saw {tags_seen:?}"
    );
    assert_eq!(
        compared, 9_890,
        "the fixtures' element count changed; a shrinking comparison must be \
         noticed, not silently accepted"
    );
}

/// The scores tag carries two mechanisms that are only visible in row *length*:
/// the sliding-window cut on local layers and the full causal span on the one
/// global layer. Checking them explicitly keeps a silent window regression from
/// hiding inside the bulk comparison.
#[test]
fn attention_row_lengths_show_the_window_and_the_global_layer() {
    let runs = run_all();
    let (_, collector, _, _) = &runs[0];
    // Prefill, query position 5 (the sixth token), head 0.
    let local_row = collector.get(3, "scores", 5).expect("layer 3 scores");
    let global_row = collector.get(2, "scores", 5).expect("layer 2 scores");
    assert_eq!(local_row.len(), 4, "layer 3 is sliding, window 4");
    assert_eq!(global_row.len(), 6, "layer 2 is global, full causal span");
    // `rl` is as wide as the layer's relative-bias extent.
    assert_eq!(collector.get(3, "rl", 5).expect("rl").len(), 4);
    assert_eq!(collector.get(2, "rl", 5).expect("rl").len(), 8);
    // tau is 1 on sliding layers and, past the tiny log floor of 4, not 1 on
    // the global one.
    assert!((collector.get(3, "tau", 5).expect("tau")[0] - 1.0).abs() < 1e-9);
    assert!(collector.get(2, "tau", 5).expect("tau")[0] > 1.0);
}
