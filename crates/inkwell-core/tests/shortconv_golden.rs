//! Validates [`inkwell_core::shortconv_step`] / [`shortconv_prefill`] against
//! the committed colibrì golden vectors
//! (`crates/inkwell-core/tests/fixtures/inkling/`), not against hand
//! computation. The fixtures' README says how they were produced and what
//! they pin down.
//!
//! This test regenerates the tiny model's `shortconv_*` weights from the
//! documented PRNG (`weights-digest.json`'s `"prng"` field:
//! FNV-1a-64(name) seeds a splitmix64 stream), the same algorithm
//! `make_tiny_inkling_snapshot.py` uses, and cross-checks the regenerated
//! values against `weights-digest.json`'s recorded `first3` before using
//! them — so a PRNG mismatch fails loudly instead of silently comparing
//! against the wrong weights.
//!
//! Tags consumed: `k_proj`/`k_sconv`, `v_proj`/`v_sconv`,
//! `attn_oproj`/`attn_sconv`, `ffn_out`/`mlp_sconv`, across
//! `golden-step0-prefill.jsonl` (prefill) and `golden-step1-decode.jsonl` /
//! `golden-step2-decode.jsonl` (decode steps 1 and 2) — the decode steps are
//! what pins the "state holds raw pre-conv inputs" semantics; matching only
//! step 0 would not catch a post-conv-caching bug.

use inkwell_core::{ShortConvState, shortconv_prefill, shortconv_step};
use std::collections::HashMap;
use std::path::Path;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/inkling");

// ---------------------------------------------------------------------
// Deterministic weight PRNG, replicated from
// `tests/fixtures/inkling/make_tiny_inkling_snapshot.py` /
// `weights-digest.json`'s "prng" field:
//   seed(name) = FNV-1a-64(utf8 name)
//   splitmix64 stream from that seed
//   u = (next_u64() >> 32) / 2^32
//   value = (u - 0.5) * 0.5              (generic weights, norm=false)
//   value = 1.0 + (u - 0.5) * 0.5        (RMSNorm gains, norm=true)
//   stored as f32
// ---------------------------------------------------------------------

fn fnv1a64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn gen_weight(name: &str, n: usize) -> Vec<f32> {
    let mut r = SplitMix64(fnv1a64(name));
    (0..n)
        .map(|_| {
            let u = f64::from((r.next_u64() >> 32) as u32) / 4_294_967_296.0;
            #[allow(clippy::cast_possible_truncation)]
            let v = ((u - 0.5) * 0.5) as f32;
            v
        })
        .collect()
}

/// Sanity check the PRNG replication against `weights-digest.json`'s
/// recorded `first3`, for every `shortconv_*` tensor this test uses, before
/// trusting the regenerated weights for anything else.
fn gen_weight_checked(digest: &HashMap<String, Vec<f32>>, name: &str, n: usize) -> Vec<f32> {
    let w = gen_weight(name, n);
    let expected_first3 = digest
        .get(name)
        .unwrap_or_else(|| panic!("weights-digest.json has no entry for {name}"));
    for (i, &e) in expected_first3.iter().enumerate() {
        assert!(
            (w[i] - e).abs() < 1e-6,
            "PRNG mismatch for {name}[{i}]: regenerated {} vs digest {e}",
            w[i]
        );
    }
    w
}

/// Parses `weights-digest.json`'s `tensors` map down to just `name -> first3`
/// with a tiny hand-rolled scan (no `serde_json` dependency: the file's shape
/// is fixed and fully under our control).
fn load_first3_digest(path: &Path) -> HashMap<String, Vec<f32>> {
    let raw = std::fs::read_to_string(path).expect("read weights-digest.json");
    // The file is pretty-printed (multi-line); collapse whitespace outside
    // string content is unnecessary here since none of the keys/numbers we
    // scan for ever contain meaningful whitespace, so a blanket strip is safe.
    let text: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    let mut out = HashMap::new();
    // Tensor entries look like:
    // "model.layers.0.self_attn.k_sconv.conv1d.weight":{...,"first3":[a,b,c]}
    let mut rest = text.as_str();
    while let Some(key_start) = rest.find("\":{") {
        // Walk back to find the opening quote of the key.
        let before = &rest[..key_start];
        let quote_start = before.rfind('"').expect("malformed digest: no key quote");
        let name = &before[quote_start + 1..key_start];
        let after = &rest[key_start..];
        let first3_tag = "\"first3\":[";
        if let Some(f_start) = after.find(first3_tag) {
            let vals_start = f_start + first3_tag.len();
            let vals_end = after[vals_start..].find(']').expect("unterminated first3");
            let vals_str = &after[vals_start..vals_start + vals_end];
            let vals: Vec<f32> = vals_str
                .split(',')
                .map(|s| s.trim().parse::<f32>().expect("first3 value parse"))
                .collect();
            out.insert(name.to_string(), vals);
        }
        // Advance past this entry.
        let advance = key_start + 3;
        rest = &rest[advance..];
    }
    out
}

// ---------------------------------------------------------------------
// Minimal JSONL record reader for the golden fixtures. The format is
// fixed and produced by our own instrumentation
// (`inkling-ink-dump.patch`): one flat JSON object per line,
// `{"step":s,"layer":l,"tag":"...","i":idx,"v":[...]}` — a hand-rolled
// scanner keeps this test dependency-free.
// ---------------------------------------------------------------------

struct Record {
    layer: i64,
    tag: String,
    i: usize,
    v: Vec<f32>,
}

fn parse_i64_field(line: &str, key: &str) -> i64 {
    let pat = format!("\"{key}\":");
    let start = line
        .find(&pat)
        .unwrap_or_else(|| panic!("missing {key} in {line}"))
        + pat.len();
    let rest = &line[start..];
    let end = rest.find([',', '}']).unwrap();
    rest[..end]
        .trim()
        .parse::<i64>()
        .unwrap_or_else(|_| panic!("bad {key} in {line}"))
}

fn parse_str_field(line: &str, key: &str) -> String {
    let pat = format!("\"{key}\":\"");
    let start = line
        .find(&pat)
        .unwrap_or_else(|| panic!("missing {key} in {line}"))
        + pat.len();
    let rest = &line[start..];
    let end = rest.find('"').unwrap();
    rest[..end].to_string()
}

fn parse_v_field(line: &str) -> Vec<f32> {
    let pat = "\"v\":[";
    let start = line
        .find(pat)
        .unwrap_or_else(|| panic!("missing v in {line}"))
        + pat.len();
    let rest = &line[start..];
    let end = rest.find(']').unwrap();
    let body = &rest[..end];
    if body.trim().is_empty() {
        return Vec::new();
    }
    body.split(',')
        .map(|s| s.trim().parse::<f32>().expect("v value parse"))
        .collect()
}

fn parse_line(line: &str) -> Record {
    let i = parse_i64_field(line, "i");
    Record {
        layer: parse_i64_field(line, "layer"),
        tag: parse_str_field(line, "tag"),
        i: usize::try_from(i).unwrap_or_else(|_| panic!("negative i in {line}")),
        v: parse_v_field(line),
    }
}

/// All records for `(layer, tag)` in a fixture file, ordered by `i`.
fn load_tagged(path: &Path, layer: i64, tag: &str) -> Vec<Vec<f32>> {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut recs: Vec<Record> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(parse_line)
        .filter(|r| r.layer == layer && r.tag == tag)
        .collect();
    recs.sort_by_key(|r| r.i);
    recs.into_iter().map(|r| r.v).collect()
}

fn flatten(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() < 5e-4,
            "{label}[{i}]: actual {a} vs golden {e} (diff {})",
            (a - e).abs()
        );
    }
}

const CHANNELS: usize = 16; // both kvdim (layer 0, sliding) and D are 16
const KERNEL: usize = 4;

fn fixtures_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(FIXTURES)
}

/// Drives one `shortconv_*` tensor through prefill (golden-step0) then two
/// decode steps (golden-step1, golden-step2), asserting every stage matches
/// the recorded golden output. This is what pins down that the carried
/// state is raw pre-conv input, not post-conv output: a wrong
/// implementation matches step 0 and diverges at step 1 or 2.
fn check_conv_layer0(
    weight_name: &str,
    in_tag: &str,
    out_tag: &str,
    digest: &HashMap<String, Vec<f32>>,
) {
    let dir = fixtures_dir();
    let weight = gen_weight_checked(digest, weight_name, CHANNELS * KERNEL);

    // --- step 0: prefill, 6 positions ---
    let step0 = dir.join("golden-step0-prefill.jsonl");
    let in0 = flatten(&load_tagged(&step0, 0, in_tag));
    let expect0 = flatten(&load_tagged(&step0, 0, out_tag));
    let seq_len = in0.len() / CHANNELS;
    assert_eq!(seq_len, 6, "{in_tag}: expected 6-token prefill");

    let mut state = ShortConvState::new(CHANNELS, KERNEL);
    let mut out0 = vec![0.0f32; in0.len()];
    shortconv_prefill(&weight, &mut state, &in0, seq_len, &mut out0);
    assert_close(&out0, &expect0, &format!("{out_tag} step0"));

    // --- step 1: decode, position 6, using the state carried from prefill ---
    let step1 = dir.join("golden-step1-decode.jsonl");
    let in1 = flatten(&load_tagged(&step1, 0, in_tag));
    let expect1 = flatten(&load_tagged(&step1, 0, out_tag));
    assert_eq!(in1.len(), CHANNELS);
    let mut out1 = vec![0.0f32; CHANNELS];
    shortconv_step(&weight, &mut state, &in1, &mut out1);
    assert_close(&out1, &expect1, &format!("{out_tag} step1"));

    // --- step 2: decode, position 7, state carried again ---
    let step2 = dir.join("golden-step2-decode.jsonl");
    let in2 = flatten(&load_tagged(&step2, 0, in_tag));
    let expect2 = flatten(&load_tagged(&step2, 0, out_tag));
    assert_eq!(in2.len(), CHANNELS);
    let mut out2 = vec![0.0f32; CHANNELS];
    shortconv_step(&weight, &mut state, &in2, &mut out2);
    assert_close(&out2, &expect2, &format!("{out_tag} step2"));
}

#[test]
fn k_sconv_layer0_prefill_and_decode_match_golden() {
    let digest = load_first3_digest(&fixtures_dir().join("weights-digest.json"));
    check_conv_layer0(
        "model.layers.0.self_attn.k_sconv.conv1d.weight",
        "k_proj",
        "k_sconv",
        &digest,
    );
}

#[test]
fn v_sconv_layer0_prefill_and_decode_match_golden() {
    let digest = load_first3_digest(&fixtures_dir().join("weights-digest.json"));
    check_conv_layer0(
        "model.layers.0.self_attn.v_sconv.conv1d.weight",
        "v_proj",
        "v_sconv",
        &digest,
    );
}

#[test]
fn attn_sconv_layer0_prefill_and_decode_match_golden() {
    let digest = load_first3_digest(&fixtures_dir().join("weights-digest.json"));
    check_conv_layer0(
        "model.layers.0.attn_sconv.conv1d.weight",
        "attn_oproj",
        "attn_sconv",
        &digest,
    );
}

#[test]
fn mlp_sconv_layer0_prefill_and_decode_match_golden() {
    let digest = load_first3_digest(&fixtures_dir().join("weights-digest.json"));
    check_conv_layer0(
        "model.layers.0.mlp_sconv.conv1d.weight",
        "ffn_out",
        "mlp_sconv",
        &digest,
    );
}

/// A second layer/channel-count combination (layer 2's k/v sconv are
/// 8-wide, the global layer's `kvdim`), so the test suite is not only
/// exercising `CHANNELS == 16`.
#[test]
fn k_sconv_layer2_prefill_matches_golden() {
    let digest = load_first3_digest(&fixtures_dir().join("weights-digest.json"));
    let dir = fixtures_dir();
    let channels = 8;
    let weight = gen_weight_checked(
        &digest,
        "model.layers.2.self_attn.k_sconv.conv1d.weight",
        channels * KERNEL,
    );

    let step0 = dir.join("golden-step0-prefill.jsonl");
    let in0 = flatten(&load_tagged(&step0, 2, "k_proj"));
    let expect0 = flatten(&load_tagged(&step0, 2, "k_sconv"));
    let seq_len = in0.len() / channels;
    assert_eq!(seq_len, 6);

    let mut state = ShortConvState::new(channels, KERNEL);
    let mut out0 = vec![0.0f32; in0.len()];
    shortconv_prefill(&weight, &mut state, &in0, seq_len, &mut out0);
    assert_close(&out0, &expect0, "k_sconv layer2 step0");
}
