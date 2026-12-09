//! Saving and resuming a sequence must be *free of consequence*: the turn
//! after a `/load` has to produce exactly what it would have produced had the
//! session never been saved at all.
//!
//! This runs the tiny synthetic Inkling (no 75 GB file, no GPU) twice:
//!
//! * once straight through — prefill, then two decode steps;
//! * once with the state serialized after the prefill, dropped, restored into
//!   a *fresh* state, and only then decoded.
//!
//! The logits of the resumed steps are compared bit for bit, not within a
//! tolerance: a resumed session that is merely close is a different session.

use std::io::Cursor;

use inkwell_backend_cpu::CpuBackend;
use inkwell_core::ModelArchitecture as _;
use inkwell_gguf::GgufFile;
use inkwell_model_inkling::{InklingModel, InklingState, NoTrace};

/// The tiny model, its parsed header, and a reader over its bytes.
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
    fn step(
        &mut self,
        backend: &mut CpuBackend,
        state: &mut InklingState,
        ids: &[u32],
    ) -> Vec<f32> {
        self.model
            .forward_traced(
                backend,
                &mut self.reader,
                &self.file,
                self.total,
                state,
                ids,
                &mut NoTrace,
            )
            .expect("forward succeeds")
    }
}

/// Bit-exact equality, reported per element so a failure names the position
/// rather than just "vectors differ".
fn assert_bit_identical(resumed: &[f32], continuous: &[f32], what: &str) {
    assert_eq!(resumed.len(), continuous.len(), "{what}: logit count");
    for (i, (a, b)) in resumed.iter().zip(continuous).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}: logit {i} differs — resumed {a} vs continuous {b}"
        );
    }
}

#[test]
fn a_restored_state_decodes_bit_identically_to_the_unsaved_session() {
    let prompt: Vec<u32> = inkwell_model_inkling::tiny::PROMPT_IDS.to_vec();

    // --- the session that was never saved ---------------------------------
    let mut t = tiny();
    let mut backend = CpuBackend::new();
    let mut state = t.model.new_state();
    let first = t.step(&mut backend, &mut state, &prompt);
    let next_id = u32::try_from(inkwell_core::argmax(&first)).expect("argmax fits u32");
    // Snapshot exactly here: this is `/save` after turn 1.
    let saved = state.to_bytes();
    let continuous_a = t.step(&mut backend, &mut state, &[next_id]);
    let id_a = u32::try_from(inkwell_core::argmax(&continuous_a)).expect("argmax fits u32");
    let continuous_b = t.step(&mut backend, &mut state, &[id_a]);

    // --- a fresh session that loads the saved state ------------------------
    let mut t2 = tiny();
    let mut backend2 = CpuBackend::new();
    let mut fresh = t2.model.new_state();
    fresh
        .restore_from_bytes(&saved)
        .expect("the state of this very model restores");
    assert_eq!(
        fresh.pos(),
        prompt.len(),
        "a loaded session resumes at the saved position — zero re-prefill"
    );
    let resumed_a = t2.step(&mut backend2, &mut fresh, &[next_id]);
    let resumed_id_a = u32::try_from(inkwell_core::argmax(&resumed_a)).expect("argmax fits u32");
    let resumed_b = t2.step(&mut backend2, &mut fresh, &[resumed_id_a]);

    assert_bit_identical(&resumed_a, &continuous_a, "first token after load");
    assert_eq!(resumed_id_a, id_a, "the same token must be chosen");
    assert_bit_identical(&resumed_b, &continuous_b, "second token after load");
}

#[test]
fn a_fresh_state_without_the_load_diverges() {
    // The guard on the test above: if the tiny model happened to ignore its
    // sequence state, the comparison would pass for the wrong reason.
    let prompt: Vec<u32> = inkwell_model_inkling::tiny::PROMPT_IDS.to_vec();
    let mut t = tiny();
    let mut backend = CpuBackend::new();

    let mut state = t.model.new_state();
    let first = t.step(&mut backend, &mut state, &prompt);
    let next_id = u32::try_from(inkwell_core::argmax(&first)).expect("argmax fits u32");
    let with_history = t.step(&mut backend, &mut state, &[next_id]);

    let mut blank = t.model.new_state();
    let without_history = t.step(&mut backend, &mut blank, &[next_id]);

    assert!(
        with_history
            .iter()
            .zip(&without_history)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "the sequence state must actually matter, or the resume test proves nothing"
    );
}
