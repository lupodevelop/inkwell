//! Speculative decoding must be *free of consequence*: a verify forward whose
//! draft is rejected has to leave the sequence exactly where a plain decode
//! would have left it — not approximately, bit for bit.
//!
//! Rejected rows are not hypothetical. They really run: their K/V lands in the
//! cache and their raw inputs land in all four shortconv histories per layer.
//! The KV half rolls back by truncation; the shortconv half is what
//! [`inkwell_model_inkling::speculative::ConvRewind`] exists for, and what this
//! test polices — with a *forced wrong* draft, so the rewind is always
//! exercised and never accidentally skipped by a lucky guess.
//!
//! Runs the tiny synthetic Inkling on the CPU backend: no 75 GB file, no GPU.

use std::io::Cursor;

use inkwell_backend_cpu::CpuBackend;
use inkwell_core::ModelArchitecture as _;
use inkwell_gguf::GgufFile;
use inkwell_model_inkling::speculative::{SpeculativeDecoder, argmax, draft_ngram};
use inkwell_model_inkling::{InklingModel, InklingState, NoTrace};

struct Tiny {
    model: InklingModel,
    file: GgufFile,
    reader: Cursor<Vec<u8>>,
    total: u64,
}

fn tiny() -> Tiny {
    let bytes = inkwell_model_inkling::tiny::tiny_gguf_bytes();
    let total = u64::try_from(bytes.len()).expect("tiny file fits u64");
    let file = GgufFile::parse(Cursor::new(bytes.clone())).expect("generated GGUF parses");
    let mut model = InklingModel::from_gguf(&file).expect("generated GGUF has every key");
    let mut reader = Cursor::new(bytes);
    model
        .load_all(&mut reader, &file, total)
        .expect("all resident tensors load");
    Tiny {
        model,
        file,
        reader,
        total,
    }
}

impl Tiny {
    fn rows(&mut self, state: &mut InklingState, ids: &[u32], want: usize) -> Vec<Vec<f32>> {
        self.model
            .forward_rows_traced(
                &mut CpuBackend::default(),
                &mut self.reader,
                &self.file,
                self.total,
                state,
                ids,
                want,
                &mut NoTrace,
            )
            .expect("forward succeeds")
    }

    fn step(&mut self, state: &mut InklingState, ids: &[u32]) -> Vec<f32> {
        self.rows(state, ids, 1).pop().expect("one row")
    }
}

fn assert_bit_identical(after_rollback: &[f32], sequential: &[f32], what: &str) {
    assert_eq!(
        after_rollback.len(),
        sequential.len(),
        "{what}: logit count"
    );
    for (i, (a, b)) in after_rollback.iter().zip(sequential).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}: logit {i} differs — rolled back {a} vs sequential {b}"
        );
    }
}

const PROMPT: [u32; 5] = [3, 1, 4, 1, 5];

/// A verify forward with a deliberately wrong draft, rolled back, must leave a
/// state that decodes exactly like one that never speculated.
#[test]
fn a_rejected_draft_leaves_no_trace_in_the_state() {
    // --- the reference run: plain single-token decodes ------------------
    let mut t = tiny();
    let mut state = t.model.new_state();
    let pending = argmax(&t.step(&mut state, &PROMPT));
    let l1 = t.step(&mut state, &[pending]);
    let t1 = argmax(&l1);
    let l2 = t.step(&mut state, &[t1]);
    let t2 = argmax(&l2);
    let l3 = t.step(&mut state, &[t2]);
    let reference_pos = state.pos();

    // --- the speculative run, drafting tokens the model will reject -----
    let mut state = t.model.new_state();
    let same_pending = argmax(&t.step(&mut state, &PROMPT));
    assert_eq!(same_pending, pending, "the two runs must start together");
    let pos_before = state.pos();

    // Two drafts, the first of them wrong by construction: the model cannot
    // agree with a token that is not its argmax.
    let wrong = (t1 + 1) % 7;
    assert_ne!(wrong, t1, "the forced draft has to actually be wrong");
    let draft = [wrong, wrong];

    state.arm_rewind();
    let rows = t.rows(&mut state, &[pending, draft[0], draft[1]], 3);
    assert_eq!(rows.len(), 3);
    assert_eq!(state.pos(), pos_before + 3, "all three rows really ran");
    assert_eq!(
        argmax(&rows[0]),
        t1,
        "row 0 must decode what a plain step decoded"
    );

    // Nothing accepted: keep row 0 (the pending token), undo rows 1 and 2.
    assert!(state.rewind_after_row(0), "there is a tape to rewind with");
    assert_eq!(
        state.pos(),
        pos_before + 1,
        "position back to one committed"
    );

    // The correction is row 0's argmax, exactly the token the plain run
    // produced — and from here the two runs must be indistinguishable.
    let l2_spec = t.step(&mut state, &[t1]);
    assert_bit_identical(&l2_spec, &l2, "the step right after a rollback");
    let l3_spec = t.step(&mut state, &[argmax(&l2_spec)]);
    assert_bit_identical(&l3_spec, &l3, "the second step after a rollback");
    assert_eq!(state.pos(), reference_pos, "positions end level");
    assert_eq!(
        state.to_bytes(),
        {
            // Rebuild the reference state's bytes: the rolled-back run must
            // match the whole KV cache and every conv history, not just the
            // logits it happened to produce.
            let mut s = t.model.new_state();
            t.step(&mut s, &PROMPT);
            t.step(&mut s, &[pending]);
            t.step(&mut s, &[t1]);
            t.step(&mut s, &[t2]);
            s.to_bytes()
        },
        "the whole sequence state, not only the logits"
    );
}

/// Not just "rejected everything": accepting at *every* cut point of a 6-row
/// verify has to land on exactly the state a sequential run reaches after the
/// same tokens — the whole KV cache and all four conv histories per layer,
/// byte for byte.
#[test]
fn every_cut_point_of_a_verify_rewinds_exactly() {
    const ROWS: usize = 6;
    let mut t = tiny();

    // The token script the verify will replay, produced one at a time so it
    // is a real continuation and every prefix of it is reachable plainly.
    let mut state = t.model.new_state();
    let mut script = vec![argmax(&t.step(&mut state, &PROMPT))];
    for _ in 1..ROWS {
        let next = argmax(&t.step(&mut state, &[*script.last().expect("non-empty")]));
        script.push(next);
    }

    for cut in 0..ROWS {
        // Sequential reference: prefill, then rows 0..=cut one at a time.
        let mut plain = t.model.new_state();
        t.step(&mut plain, &PROMPT);
        for &id in &script[..=cut] {
            t.step(&mut plain, &[id]);
        }
        let reference = plain.to_bytes();

        // Speculative: run all six rows, then rewind to `cut`.
        let mut spec = t.model.new_state();
        t.step(&mut spec, &PROMPT);
        spec.arm_rewind();
        t.rows(&mut spec, &script, ROWS);
        assert!(spec.rewind_after_row(cut), "there is a tape");
        assert_eq!(
            spec.to_bytes(),
            reference,
            "cut at row {cut}: the rewound state is not the sequential one"
        );

        // And it keeps decoding identically from there.
        let next = argmax(&t.step(&mut plain, &[script[cut]]));
        let spec_next = argmax(&t.step(&mut spec, &[script[cut]]));
        assert_eq!(next, spec_next, "cut at row {cut}: divergent next token");
        assert_eq!(spec.to_bytes(), plain.to_bytes());
    }
}

/// A draft the model *does* agree with commits every drafted token plus the
/// correction, and needs no rollback at all — the same continuation, fewer
/// forwards.
#[test]
fn an_accepted_draft_matches_the_sequential_continuation() {
    let mut t = tiny();

    // Reference: five plain decodes.
    let mut state = t.model.new_state();
    let mut pending = argmax(&t.step(&mut state, &PROMPT));
    let mut sequential = vec![pending];
    for _ in 0..4 {
        pending = argmax(&t.step(&mut state, &[pending]));
        sequential.push(pending);
    }

    // Speculative: draft exactly what the model is going to say.
    let mut state = t.model.new_state();
    let pending = argmax(&t.step(&mut state, &PROMPT));
    let draft = &sequential[1..4];
    let mut input = vec![pending];
    input.extend_from_slice(draft);
    state.arm_rewind();
    let rows = t.rows(&mut state, &input, input.len());
    for (i, &d) in draft.iter().enumerate() {
        assert_eq!(argmax(&rows[i]), d, "row {i} must accept its draft");
    }
    let correction = argmax(&rows[draft.len()]);
    assert_eq!(correction, sequential[4], "and predict the next one");
    // Full accept: the rewind is a no-op that only drops the tape.
    assert!(state.rewind_after_row(draft.len()));
    assert_eq!(state.pos(), PROMPT.len() + 1 + draft.len());
}

/// The decoder end to end: whatever it commits, it commits the sequential
/// continuation.
#[test]
fn the_decoder_reproduces_the_sequential_continuation() {
    const N: usize = 24;
    let mut t = tiny();

    let mut state = t.model.new_state();
    let mut pending = argmax(&t.step(&mut state, &PROMPT));
    let mut sequential = vec![pending];
    for _ in 1..N {
        pending = argmax(&t.step(&mut state, &[pending]));
        sequential.push(pending);
    }

    let mut state = t.model.new_state();
    let first = argmax(&t.step(&mut state, &PROMPT));
    let mut history: Vec<u32> = PROMPT.to_vec();
    history.push(first);
    let mut generated = vec![first];
    let mut decoder = SpeculativeDecoder::new();
    while generated.len() < N {
        let committed = decoder
            .step::<inkwell_gguf::GgufError, _>(&mut state, &history, |s, ids, want| {
                Ok(t.rows(s, ids, want))
            })
            .expect("a speculative step");
        assert!(
            !committed.is_empty(),
            "every step commits at least one token"
        );
        history.extend_from_slice(&committed);
        generated.extend_from_slice(&committed);
    }
    // The last verify may commit past N; the sequence state knows about all
    // of it, the comparison only about the first N.
    assert_eq!(state.pos(), PROMPT.len() + generated.len() - 1);
    generated.truncate(N);
    assert_eq!(
        generated, sequential,
        "speculative decoding is greedy decoding, in fewer forwards"
    );
    assert!(
        decoder.stats.draft_forwards > 0,
        "a repetitive tiny model must have drafted at least once"
    );
}

/// The gate has to close on a stream that keeps rejecting, and reopen after
/// its cooldown — driven here by a fake forward, so no model is involved.
#[test]
fn the_gate_closes_on_a_stream_of_rejections_and_reopens() {
    use inkwell_model_inkling::speculative::{GATE_COOLDOWN_TOKENS, GATE_WINDOW};

    // A "model" that always decodes 0, so every non-zero draft is rejected
    // and every verify commits exactly one token.
    let vocab_argmax_zero =
        |want: usize| -> Vec<Vec<f32>> { (0..want).map(|_| vec![1.0, 0.0, 0.0, 0.0]).collect() };
    let t = tiny();
    let mut state = t.model.new_state();
    let cfg_state = &mut state;

    let mut decoder = SpeculativeDecoder::new();
    // History with a repeating 2-gram so `draft_ngram` always proposes.
    let history: Vec<u32> = vec![1, 2, 3, 1, 2];
    assert!(!draft_ngram(&history, 5).is_empty());
    let mut verifies = 0usize;
    for _ in 0..GATE_WINDOW {
        let committed = decoder
            .step::<(), _>(cfg_state, &history, |_, ids, want| {
                if ids.len() > 1 {
                    verifies += 1;
                }
                Ok(vocab_argmax_zero(want))
            })
            .expect("no error");
        assert_eq!(committed, vec![0], "one correction, nothing accepted");
        // The history is deliberately *not* advanced: this test is about the
        // gate's arithmetic, and a frozen history keeps every draft the same
        // rejected one.
    }
    assert_eq!(verifies, GATE_WINDOW);
    assert!(
        decoder.gated_off(),
        "1 commit per verify must close the gate"
    );
    assert_eq!(decoder.stats.gate_closures, 1);

    for _ in 0..GATE_COOLDOWN_TOKENS {
        assert!(decoder.gated_off());
        let committed = decoder
            .step::<(), _>(cfg_state, &history, |_, ids, want| {
                assert_eq!(ids.len(), 1, "the gate is closed: no drafting");
                Ok(vocab_argmax_zero(want))
            })
            .expect("no error");
        assert_eq!(committed, vec![0]);
    }
    assert!(!decoder.gated_off(), "the cooldown is a probe, not a stop");
}
