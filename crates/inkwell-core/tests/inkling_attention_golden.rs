//! The Inkling attention mechanism, checked against the committed golden
//! vectors in `tests/fixtures/inkling/`.
//!
//! Every expected number here comes out of `references/colibri/c/inkling.c`
//! executed on the tiny synthetic model. Nothing is hand-computed.
//!
//! The one thing the `.jsonl` dumps do *not* carry is the model's weights, so
//! the two tensors this file needs — the per-layer relative-position bank and
//! the QK-norm gains — are regenerated from the fully specified PRNG the
//! fixture README documents (FNV-1a-64 of the tensor name seeding splitmix64).
//! If that regeneration were wrong, every comparison below would fail loudly.
//!
//! Coverage: layers 0/1/3 are sliding (`window = ext = 4`, GQA group 1) and
//! layer 2 is global (`ext = 8`, GQA group 2, `tau != 1`); step 0 is the
//! 6-token prefill and steps 1/2 are single-token decodes at positions 6 and 7.

use inkwell_core::{
    AttentionParams, RelativePositionBias, log_length_tau, per_head_rms_norm, self_attention,
};

// ---------------------------------------------------------------------------
// The tiny model (tests/fixtures/inkling/tiny-config.json)
// ---------------------------------------------------------------------------

const LAYERS: usize = 4;
const HEAD_DIM: usize = 8;
const D_REL: usize = 4;
const EPS: f32 = 1e-6;
const PROMPT_LEN: usize = 6;
const LOG_FLOOR: f32 = 4.0;
const LOG_ALPHA: f32 = 0.1;

/// Per-layer geometry: layer 2 is the global layer, the rest are sliding.
struct Layer {
    num_heads: usize,
    num_kv_heads: usize,
    ext: usize,
    window: Option<usize>,
    global: bool,
}

fn layer(idx: usize) -> Layer {
    if idx == 2 {
        Layer {
            num_heads: 2,
            num_kv_heads: 1, // GQA group 2
            ext: 8,          // rel_extent
            window: None,
            global: true,
        }
    } else {
        Layer {
            num_heads: 2,
            num_kv_heads: 2, // GQA group 1
            ext: 4,          // == the sliding window
            window: Some(4),
            global: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Weight regeneration (fixtures/inkling/README.md, "Weights")
// ---------------------------------------------------------------------------

fn fnv1a64(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in name.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `value = (u - 0.5) * 0.5`, or `1.0 + (u - 0.5) * 0.5` for `RMSNorm` gains.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn weights(name: &str, n: usize, norm_gain: bool) -> Vec<f32> {
    let mut state = fnv1a64(name);
    (0..n)
        .map(|_| {
            let u = (splitmix64(&mut state) >> 32) as f64 / 4_294_967_296.0;
            let v = if norm_gain {
                (u - 0.5).mul_add(0.5, 1.0)
            } else {
                (u - 0.5) * 0.5
            };
            v as f32
        })
        .collect()
}

/// `[d_rel, ext]` row-major, indexed `bank[d * ext + e]`.
fn rel_bank(l: usize) -> Vec<f32> {
    weights(
        &format!("model.layers.{l}.self_attn.rel_logits_proj.proj"),
        D_REL * layer(l).ext,
        false,
    )
}

fn qk_norm_gain(l: usize, which: &str) -> Vec<f32> {
    weights(
        &format!("model.layers.{l}.self_attn.{which}_norm.weight"),
        HEAD_DIM,
        true,
    )
}

// ---------------------------------------------------------------------------
// A minimal reader for the fixtures' JSON Lines
// ---------------------------------------------------------------------------

struct Record {
    layer: isize,
    tag: String,
    i: usize,
    v: Vec<f32>,
}

/// The raw text between `key` and the next `,` or `}`.
fn field<'a>(line: &'a str, key: &str) -> &'a str {
    let start = line
        .find(key)
        .unwrap_or_else(|| panic!("no {key} in {line}"))
        + key.len();
    let rest = &line[start..];
    let end = rest.find([',', '}']).expect("unterminated field");
    &rest[..end]
}

fn parse_line(line: &str) -> Record {
    let vstart = line.find("\"v\":[").expect("no v array") + "\"v\":[".len();
    let vend = line[vstart..].find(']').expect("unterminated v array") + vstart;
    Record {
        layer: field(line, "\"layer\":").parse().expect("layer"),
        tag: field(line, "\"tag\":").trim_matches('"').to_string(),
        i: field(line, "\"i\":").parse().expect("i"),
        v: line[vstart..vend]
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<f32>().expect("v element"))
            .collect(),
    }
}

/// All three steps' records: `step[0]` is the prefill, `step[1..]` the decodes.
fn load_steps() -> Vec<Vec<Record>> {
    ["step0-prefill", "step1-decode", "step2-decode"]
        .iter()
        .map(|name| {
            let path = format!(
                "{}/tests/fixtures/inkling/golden-{name}.jsonl",
                env!("CARGO_MANIFEST_DIR")
            );
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            text.lines()
                .filter(|l| !l.trim().is_empty())
                .map(parse_line)
                .collect()
        })
        .collect()
}

fn get<'a>(recs: &'a [Record], l: usize, tag: &str, i: usize) -> &'a [f32] {
    recs.iter()
        .find(|r| usize::try_from(r.layer).is_ok_and(|rl| rl == l) && r.tag == tag && r.i == i)
        .unwrap_or_else(|| panic!("no {tag} i={i} on layer {l}"))
        .v
        .as_slice()
}

/// Token-major `[rows, width]` built from the per-token records of one tag.
fn rows(recs: &[Record], l: usize, tag: &str, count: usize) -> Vec<f32> {
    (0..count)
        .flat_map(|s| get(recs, l, tag, s).to_vec())
        .collect()
}

/// Query rows in this step, and the absolute position of the first one.
fn step_shape(step: usize) -> (usize, usize) {
    if step == 0 {
        (PROMPT_LEN, 0)
    } else {
        (1, PROMPT_LEN + step - 1)
    }
}

/// The whole K (or V) cache for one layer, concatenated across steps up to and
/// including `step`.
fn kv_cache(steps: &[Vec<Record>], l: usize, tag: &str, step: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for (s, recs) in steps.iter().enumerate().take(step + 1) {
        let (q_len, _) = step_shape(s);
        out.extend(rows(recs, l, tag, q_len));
    }
    out
}

/// `tau` for every query row of this step, from our own implementation.
fn tau_rows(l: usize, step: usize) -> Vec<f32> {
    let (q_len, start) = step_shape(step);
    (0..q_len)
        .map(|row| {
            if layer(l).global {
                log_length_tau(start + row, LOG_FLOOR, LOG_ALPHA)
            } else {
                1.0
            }
        })
        .collect()
}

/// The `AttentionParams` for one layer and step, plus the coefficient/bank
/// storage they borrow.
fn params_for<'a>(
    l: usize,
    step: usize,
    coeffs: &'a [f32],
    bank: &'a [f32],
    tau: &'a [f32],
) -> AttentionParams<'a> {
    let cfg = layer(l);
    let (q_len, start_pos) = step_shape(step);
    // Per-head QK-normed Q/K: the scale is 1/head_dim, not 1/sqrt(head_dim).
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / HEAD_DIM as f32;
    AttentionParams {
        q_len,
        kv_len: start_pos + q_len,
        start_pos,
        num_heads: cfg.num_heads,
        num_kv_heads: cfg.num_kv_heads,
        head_dim: HEAD_DIM,
        window: cfg.window,
        scale,
        rel: Some(RelativePositionBias {
            coeffs,
            bank,
            d_rel: D_REL,
            ext: cfg.ext,
        }),
        tau: Some(tau),
    }
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: length {} vs {}",
        got.len(),
        want.len()
    );
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{what}: element {i} {a} vs golden {b}\n got   {got:?}\n golden {want:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Item 3: per-head `RMSNorm` over `head_dim` slices with one shared weight.
/// Consumes `q_proj` -> `q_qknorm` and `k_sconv` -> `k_qknorm` (K is normed
/// *after* its shortconv, which is why the input is `k_sconv` not `k_proj`).
#[test]
fn per_head_qk_norm_reproduces_golden() {
    let steps = load_steps();
    for (step, recs) in steps.iter().enumerate() {
        let (q_len, _) = step_shape(step);
        for l in 0..LAYERS {
            let cfg = layer(l);
            let q_in = rows(recs, l, "q_proj", q_len);
            let got_q = per_head_rms_norm(
                &q_in,
                &qk_norm_gain(l, "q"),
                q_len,
                cfg.num_heads,
                HEAD_DIM,
                EPS,
            );
            assert_close(
                &got_q,
                &rows(recs, l, "q_qknorm", q_len),
                2e-6,
                &format!("q_qknorm step {step} layer {l}"),
            );

            let k_in = rows(recs, l, "k_sconv", q_len);
            let got_k = per_head_rms_norm(
                &k_in,
                &qk_norm_gain(l, "k"),
                q_len,
                cfg.num_kv_heads,
                HEAD_DIM,
                EPS,
            );
            assert_close(
                &got_k,
                &rows(recs, l, "k_qknorm", q_len),
                2e-6,
                &format!("k_qknorm step {step} layer {l}"),
            );
        }
    }
}

/// Item 1, first half: the bank mix `rl[e] = Σ_d r[h][d] * relp[d][e]`.
///
/// This is also the executable settlement of open question **O3**: the golden
/// `rl` rows are reproduced from the golden `r_proj` vector only when the
/// `d_rel` coefficients are sliced head-major (`r[h * d_rel + d]`). A `d`-major
/// slice of the same recorded vector gives different numbers.
#[test]
fn relative_bias_mix_reproduces_golden_and_is_head_major() {
    let steps = load_steps();
    for (step, recs) in steps.iter().enumerate() {
        let (q_len, _) = step_shape(step);
        for l in 0..LAYERS {
            let cfg = layer(l);
            let bank = rel_bank(l);
            let coeffs = rows(recs, l, "r_proj", q_len);
            let rel = RelativePositionBias {
                coeffs: &coeffs,
                bank: &bank,
                d_rel: D_REL,
                ext: cfg.ext,
            };
            for h in 0..cfg.num_heads {
                for row in 0..q_len {
                    let got = rel.mixed_row(row, h, cfg.num_heads);
                    assert_eq!(got.len(), cfg.ext, "rl width must be the layer's extent");
                    assert_close(
                        &got,
                        get(recs, l, "rl", h * q_len + row),
                        2e-6,
                        &format!("rl step {step} layer {l} head {h} row {row}"),
                    );
                }
            }
        }
    }
}

/// Item 2: `tau`, global layers only, identically 1 below the floor.
#[test]
fn log_length_tau_reproduces_golden() {
    let steps = load_steps();
    let mut saw_non_unit = false;
    for (step, recs) in steps.iter().enumerate() {
        let (q_len, _) = step_shape(step);
        for l in 0..LAYERS {
            let cfg = layer(l);
            let tau = tau_rows(l, step);
            for h in 0..cfg.num_heads {
                for row in 0..q_len {
                    let golden = get(recs, l, "tau", h * q_len + row);
                    assert_close(
                        &tau[row..=row],
                        golden,
                        1e-6,
                        &format!("tau step {step} layer {l} head {h} row {row}"),
                    );
                    if (golden[0] - 1.0).abs() > 1e-6 {
                        saw_non_unit = true;
                        assert!(cfg.global, "tau != 1 on a sliding layer");
                    }
                }
            }
        }
    }
    assert!(
        saw_non_unit,
        "fixtures must exercise tau != 1 at least once"
    );
}

/// Items 1+2+3 composed: `score = tau * ((q·k)/head_dim + rl[dist])`, added
/// before the softmax, with the sliding window doing the masking.
#[test]
fn pre_and_post_softmax_score_rows_reproduce_golden() {
    let steps = load_steps();
    for (step, recs) in steps.iter().enumerate() {
        let (q_len, _) = step_shape(step);
        for l in 0..LAYERS {
            let cfg = layer(l);
            let bank = rel_bank(l);
            let coeffs = rows(recs, l, "r_proj", q_len);
            let tau = tau_rows(l, step);
            let p = params_for(l, step, &coeffs, &bank, &tau);
            let q = rows(recs, l, "q_qknorm", q_len);
            let k = kv_cache(&steps, l, "k_qknorm", step);

            for h in 0..cfg.num_heads {
                for row in 0..q_len {
                    let what = format!("step {step} layer {l} head {h} row {row}");
                    assert_close(
                        &p.score_row(&q, &k, h, row),
                        get(recs, l, "scores", h * q_len + row),
                        2e-6,
                        &format!("pre-softmax scores {what}"),
                    );
                    assert_close(
                        &p.probs_row(&q, &k, h, row),
                        get(recs, l, "attn_probs", h * q_len + row),
                        2e-6,
                        &format!("post-softmax probs {what}"),
                    );
                }
            }
        }
    }
}

/// End to end: the attention context `self_attention` returns, against
/// `attn_ctx` — every layer, every step, sliding and global alike.
#[test]
fn attention_context_reproduces_golden() {
    let steps = load_steps();
    for (step, recs) in steps.iter().enumerate() {
        let (q_len, _) = step_shape(step);
        for l in 0..LAYERS {
            let bank = rel_bank(l);
            let coeffs = rows(recs, l, "r_proj", q_len);
            let tau = tau_rows(l, step);
            let p = params_for(l, step, &coeffs, &bank, &tau);
            let q = rows(recs, l, "q_qknorm", q_len);
            let k = kv_cache(&steps, l, "k_qknorm", step);
            let v = kv_cache(&steps, l, "v_sconv", step);

            assert_close(
                &self_attention(&q, &k, &v, &p),
                &rows(recs, l, "attn_ctx", q_len),
                2e-6,
                &format!("attn_ctx step {step} layer {l}"),
            );
        }
    }
}

/// Guard on the two traps the notes call out, stated against the fixtures
/// rather than against our own reading:
///
/// - the sliding layers' score rows are cut by the *window*, and cap at 4;
/// - the global layer's rows are not cut at all, and grow past `ext`-free
///   territory only because causality bounds them.
///
/// A port that masked on `dist >= ext` instead of biasing zero, or that forgot
/// the window, would produce differently sized rows here.
#[test]
fn score_row_lengths_match_the_windowing_the_fixtures_recorded() {
    let steps = load_steps();
    for (step, recs) in steps.iter().enumerate() {
        let (q_len, start) = step_shape(step);
        for l in 0..LAYERS {
            let cfg = layer(l);
            let bank = rel_bank(l);
            let coeffs = rows(recs, l, "r_proj", q_len);
            let tau = tau_rows(l, step);
            let p = params_for(l, step, &coeffs, &bank, &tau);
            for row in 0..q_len {
                let golden = get(recs, l, "scores", row).len();
                assert_eq!(
                    p.visible_columns(row).len(),
                    golden,
                    "visible column count, step {step} layer {l} row {row}"
                );
                if cfg.window.is_none() {
                    assert_eq!(golden, start + row + 1, "global layer must be fully causal");
                }
            }
        }
    }
}
