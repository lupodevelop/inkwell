//! N-gram (prompt-lookup) speculative decoding: draft from the sequence's own
//! history, verify k+1 rows in one forward, keep the prefix the model agrees
//! with.
//!
//! Greedy-only, and therefore **exact by construction**: every committed token
//! is an `argmax` the model itself produced for that exact prefix, so the
//! continuation is the one sequential decoding would have written. Nothing
//! here samples, tempers, or trades quality for speed — the only thing at
//! stake is how many forwards it takes.
//!
//! Three pieces:
//!
//! 1. [`draft_ngram`] — a pure function over the token history. Among the last
//!    few earlier occurrences of the trailing 2-gram, take the one whose
//!    context agrees longest and propose whatever followed it. No draft model, no extra weights.
//! 2. The verify forward — `[pending, d0, …]` through the ordinary multi-row
//!    path (the prefill path), asking for a logit row per position.
//!    `argmax(row_i)` is what the model would have decoded after `d_{i-1}`,
//!    so accepting the agreeing prefix costs nothing extra, and the first
//!    disagreeing row *is* the correction: every verify commits at least one
//!    token and never needs a second forward.
//! 3. The rewind — the rows past the accepted prefix were really executed, so
//!    their KV entries and shortconv history have to go. [`ConvRewind`] is the
//!    tape that makes the shortconv half exact; see its docs.
//!
//! Why it is off by default (`INKWELL_SPECULATIVE=1` in
//! `examples/real-token.rs`): the verify forward is not free. On the real file
//! a 1-row forward is 0.603 s and a 6-row one 2.925 s, so a 6-row verify only
//! repays itself above ~4.9 committed tokens, while a 3-row one repays above
//! ~1.9 — the short drafts are the ones with margin. The measured A/B on the
//! real split (60 tokens, warm, both directions) came out capitals −0.7%,
//! prose +7.2%, code −2.0% at a 5-token ceiling, and code +1.6% with the
//! ceiling cut to 2 — i.e. this is a small win on repetitive text, break-even
//! elsewhere, and the draft *length* matters more than the accept rate does.
//! [`draft_budget`] is where that ceiling lives.

use std::collections::VecDeque;

use inkwell_core::ShortConvState;

use crate::InklingState;

/// How many tokens one draft proposes at most. The per-token cost curve
/// bottoms out at 6 rows, but break-even does not: with t(1)=0.60 s and
/// t(6)=2.93 s a 6-row verify must commit >4.9 tokens to repay, while a
/// 3-row one repays at >1.9 — and the measured accept rates (57-100%) live
/// in the second regime, not the first. Measured on the real split: cap 5
/// loses 2% on code; cap 2 wins 1.6% there and changes nothing on prose
/// (100% accept was already all 2-row verifies) or capitals (2.0
/// drafted/verify already).
pub const MAX_DRAFT: usize = 2;

/// The context the lookup matches on. Two tokens: long enough to be
/// meaningfully predictive, short enough to hit often.
pub const NGRAM: usize = 2;

/// How many draft-verifies the gate averages over.
pub const GATE_WINDOW: usize = 4;

/// The gate fires when the mean commit per draft-verify drops below
/// `GATE_MIN_COMMITS_NUM / GATE_MIN_COMMITS_DEN` — 3/2, i.e. 1.5. Kept as a
/// fraction of integers because the comparison is `sum * DEN < NUM * len`,
/// which needs no float and no cast.
pub const GATE_MIN_COMMITS_NUM: usize = 3;
/// Denominator of [`GATE_MIN_COMMITS_NUM`].
pub const GATE_MIN_COMMITS_DEN: usize = 2;

/// How many plain single-row tokens run before drafting is probed again.
pub const GATE_COOLDOWN_TOKENS: usize = 16;

/// Which of the four per-layer shortconvs a rewind tape belongs to.
#[derive(Clone, Copy)]
pub enum ConvSlot {
    /// `shortconv_k`, on the K projection.
    K,
    /// `shortconv_v`, on the V projection.
    V,
    /// `shortconv_attn`, between `o_proj` and the residual add.
    Attn,
    /// `shortconv_mlp`, between the FFN and the residual add.
    Mlp,
}

impl ConvSlot {
    const ALL: [ConvSlot; 4] = [ConvSlot::K, ConvSlot::V, ConvSlot::Attn, ConvSlot::Mlp];

    fn index(self) -> usize {
        match self {
            ConvSlot::K => 0,
            ConvSlot::V => 1,
            ConvSlot::Attn => 2,
            ConvSlot::Mlp => 3,
        }
    }
}

/// One shortconv's tape for one layer.
struct Tape {
    channels: usize,
    kernel: usize,
    /// `concat(history_before, inputs)`, `[K - 1 + rows, channels]`.
    rows: Vec<f32>,
}

/// The raw pre-conv inputs a verify forward fed to every shortconv, with the
/// history the state carried into it prepended.
///
/// The KV cache can be rolled back by truncation — it is append-only. A
/// [`ShortConvState`] cannot: it holds the last `K - 1` **raw inputs**, so
/// undoing three rows means knowing what the inputs were three rows ago, which
/// a pre-forward snapshot no longer contains. It is, however, entirely
/// determined by that window: with
/// `tape = concat(history_before, inputs[0..rows])`, the state as of row `j` is
/// exactly `tape[j + 1 ..= j + K - 1]`. So the tape is recorded once, during
/// the forward, and any row's state is a slice of it — no replay, no second
/// forward.
///
/// Cost: `4 × layers × channels × (K - 1 + rows)` floats, ~9 MB for a 6-row
/// verify on the real model, allocated only when a verify is actually armed.
pub struct ConvRewind {
    /// Absolute position the forward started at.
    pos0: usize,
    /// Rows the forward processed.
    rows: usize,
    /// `[slot][layer]`, `None` for a layer the forward never reached.
    tapes: [Vec<Option<Tape>>; 4],
}

impl ConvRewind {
    pub(crate) fn new(num_layers: usize, pos0: usize, rows: usize) -> Self {
        Self {
            pos0,
            rows,
            tapes: std::array::from_fn(|_| (0..num_layers).map(|_| None).collect()),
        }
    }

    /// Records `xs`, the raw input this shortconv is about to consume, behind
    /// the history `state` carries into it. Called *before*
    /// `shortconv_prefill` advances the state.
    pub(crate) fn tape(
        &mut self,
        slot: ConvSlot,
        layer: usize,
        state: &ShortConvState,
        xs: &[f32],
    ) {
        let mut tape = Vec::with_capacity(state.history().len() + xs.len());
        tape.extend_from_slice(state.history());
        tape.extend_from_slice(xs);
        self.tapes[slot.index()][layer] = Some(Tape {
            channels: state.channels(),
            kernel: state.kernel(),
            rows: tape,
        });
    }
}

impl InklingState {
    /// Makes the next forward record a [`ConvRewind`], so it can be rolled
    /// back to any of its rows.
    pub fn arm_rewind(&mut self) {
        self.rewind_armed = true;
        self.rewind = None;
    }

    /// Rolls the sequence back to the state it had after processing row `row`
    /// of the last armed forward — that forward's rows `row + 1 ..` are undone
    /// as if they had never run.
    ///
    /// Consumes the tape either way (a rewind is a one-shot), and disarms:
    /// an ordinary forward should not pay for a tape nobody asked for.
    ///
    /// Returns `false` when there is no tape to rewind with, in which case
    /// nothing is touched.
    ///
    /// # Panics
    ///
    /// Panics if `row` is past the last row the taped forward processed.
    pub fn rewind_after_row(&mut self, row: usize) -> bool {
        self.rewind_armed = false;
        let Some(rewind) = self.rewind.take() else {
            return false;
        };
        assert!(
            row < rewind.rows,
            "row {row} is past the forward's last row"
        );

        let kept = rewind.pos0 + row + 1;
        for slot in ConvSlot::ALL {
            let states = match slot {
                ConvSlot::K => &mut self.conv_k,
                ConvSlot::V => &mut self.conv_v,
                ConvSlot::Attn => &mut self.conv_attn,
                ConvSlot::Mlp => &mut self.conv_mlp,
            };
            for (layer, taped) in rewind.tapes[slot.index()].iter().enumerate() {
                let Some(tape) = taped else {
                    continue;
                };
                // The `K - 1` raw inputs ending at row `row`.
                let start = (row + 1) * tape.channels;
                let end = start + tape.channels * (tape.kernel - 1);
                if let Some(restored) = ShortConvState::from_history(
                    tape.channels,
                    tape.kernel,
                    tape.rows[start..end].to_vec(),
                ) {
                    states[layer] = restored;
                }
            }
        }
        // The KV cache is append-only, one `channels`-wide row per position,
        // so undoing rows is a truncation.
        for layer in 0..self.k.len() {
            let width = self.conv_k[layer].channels();
            self.k[layer].truncate(kept * width);
            self.v[layer].truncate(kept * width);
        }
        self.pos = kept;
        true
    }
}

/// How many earlier occurrences of the trailing [`NGRAM`]-gram a lookup
/// compares, most recent first. Bounds the scan on long, repetitive
/// histories; capy-flash's suffix drafter keeps the same four.
pub const LOOKUP_WAYS: usize = 4;

/// The best earlier occurrence of the trailing [`NGRAM`]-gram, and up to
/// `max_draft` of the tokens that followed it.
///
/// Best means the longest agreeing context among the [`LOOKUP_WAYS`] most
/// recent occurrences, the most recent on a tie. When the history ends
/// before `max_draft` tokens follow the occurrence, the draft continues
/// with the period the match implies, so a run of one token drafts in full.
///
/// `history` is the whole sequence — prompt plus everything generated —
/// ending with the token that has *not* been forwarded yet. Empty when the
/// history is too short or the n-gram never occurred before, which the caller
/// reads as "take a plain single-row step".
#[must_use]
pub fn draft_ngram(history: &[u32], max_draft: usize) -> Vec<u32> {
    draft_ngram_with_match(history, max_draft).0
}

/// [`draft_ngram`], also reporting how many tokens of context the occurrence
/// it drafted from actually matched — at least [`NGRAM`], more when the
/// repetition runs deeper.
///
/// The length is a free confidence signal (`ds4`'s `DSpark` prunes low-confidence
/// suffixes the same way): a bare 2-gram hit is a coincidence as often as not,
/// while a 6-token match is usually a real repetition. [`SpeculativeDecoder`]
/// spends it as draft budget, so a weak match buys fewer verify rows.
#[must_use]
pub fn draft_ngram_with_match(history: &[u32], max_draft: usize) -> (Vec<u32>, usize) {
    if max_draft == 0 || history.len() <= NGRAM {
        return (Vec::new(), 0);
    }
    let len = history.len();
    let key = &history[len - NGRAM..];
    // (start, matched) of the best occurrence so far. Scanning backwards and
    // replacing only on a strictly longer match keeps the most recent on ties.
    let mut best: Option<(usize, usize)> = None;
    let occurrences = (0..len - NGRAM)
        .rev()
        .filter(|&start| &history[start..start + NGRAM] == key)
        .take(LOOKUP_WAYS);
    for start in occurrences {
        // How far back the two contexts agree, the key included.
        let mut matched = NGRAM;
        while matched < len - NGRAM
            && start > matched - NGRAM
            && history[start + NGRAM - 1 - matched] == history[len - 1 - matched]
        {
            matched += 1;
        }
        if best.is_none_or(|(_, longest)| matched > longest) {
            best = Some((start, matched));
        }
    }
    let Some((start, matched)) = best else {
        return (Vec::new(), 0);
    };
    // Copy forward from the occurrence; past the end of the history the copy
    // reads its own output, which repeats the period `len - from`.
    let from = start + NGRAM;
    let mut draft = Vec::with_capacity(max_draft);
    for i in 0..max_draft {
        let at = from + i;
        draft.push(if at < len {
            history[at]
        } else {
            draft[at - len]
        });
    }
    (draft, matched)
}

/// How many tokens a match of `match_len` tokens is trusted for: itself, up to
/// [`MAX_DRAFT`].
///
/// A verify's cost is roughly linear in its rows while its payoff is not, so
/// the weakest possible match — a bare 2-gram — buys two rows of draft rather
/// than five. Deliberately the laziest monotone rule there is; the rolling
/// accept window below is what corrects it when it is wrong.
#[must_use]
pub fn draft_budget(match_len: usize) -> usize {
    match_len.min(MAX_DRAFT)
}

/// What a run of [`SpeculativeDecoder::step`] did, for the A/B report.
#[derive(Default, Clone, Copy, Debug)]
pub struct SpecStats {
    /// Verify forwards (`> 1` row).
    pub draft_forwards: usize,
    /// Plain single-row forwards: no n-gram match, or the gate is closed.
    pub plain_forwards: usize,
    /// Tokens proposed by [`draft_ngram`].
    pub drafted: usize,
    /// Drafted tokens the model agreed with.
    pub accepted: usize,
    /// Tokens committed out of verify forwards (accepted + one correction
    /// each).
    pub committed_by_verify: usize,
    /// Times the gate closed drafting for [`GATE_COOLDOWN_TOKENS`].
    pub gate_closures: usize,
}

/// Drafts, verifies, rewinds — and decides when drafting is not worth it.
///
/// Reusable across models: the forward is a closure, so this holds no
/// backend, no weights and no cache.
#[derive(Default)]
pub struct SpeculativeDecoder {
    /// Commits per verify over the last [`GATE_WINDOW`] verifies.
    recent: VecDeque<usize>,
    /// Plain tokens still owed before drafting is probed again.
    cooldown: usize,
    /// Run totals.
    pub stats: SpecStats,
}

impl SpeculativeDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the gate currently has drafting switched off.
    #[must_use]
    pub fn gated_off(&self) -> bool {
        self.cooldown > 0
    }

    /// Advances the sequence by at least one token and returns everything it
    /// committed, in order.
    ///
    /// `history` is prompt + generated, ending with the pending token — the
    /// last one decoded and **not** yet fed to a forward. `forward` runs the
    /// model over the rows it is given and returns one logit row per input
    /// row (`want_rows == ids.len()`).
    ///
    /// The caller appends the returned tokens to its own history; the last of
    /// them is the new pending token.
    ///
    /// # Errors
    ///
    /// Whatever `forward` returns.
    ///
    /// # Panics
    ///
    /// Panics if `history` is empty, or `forward` returns fewer rows than it
    /// was given tokens.
    pub fn step<E, F>(
        &mut self,
        state: &mut InklingState,
        history: &[u32],
        mut forward: F,
    ) -> Result<Vec<u32>, E>
    where
        F: FnMut(&mut InklingState, &[u32], usize) -> Result<Vec<Vec<f32>>, E>,
    {
        let pending = *history.last().expect("a step needs a pending token");
        let draft = if self.cooldown > 0 {
            Vec::new()
        } else {
            let (mut draft, matched) = draft_ngram_with_match(history, MAX_DRAFT);
            draft.truncate(draft_budget(matched));
            draft
        };

        if draft.is_empty() {
            self.cooldown = self.cooldown.saturating_sub(1);
            self.stats.plain_forwards += 1;
            let rows = forward(state, &[pending], 1)?;
            return Ok(vec![argmax(&rows[0])]);
        }

        let mut input = Vec::with_capacity(draft.len() + 1);
        input.push(pending);
        input.extend_from_slice(&draft);
        state.arm_rewind();
        let rows = forward(state, &input, input.len())?;
        assert_eq!(rows.len(), input.len(), "verify wants a row per position");

        // Greedy accept: row `i` is what the model decodes after the prefix
        // ending at `input[i]`, so it either agrees with `draft[i]` or it is
        // the correction that replaces it.
        let mut accepted = draft.len();
        let mut correction = argmax(&rows[draft.len()]);
        for (i, &d) in draft.iter().enumerate() {
            let am = argmax(&rows[i]);
            if am != d {
                accepted = i;
                correction = am;
                break;
            }
        }
        // Rows `accepted + 1 ..` really ran; undo them. On a full accept this
        // is a no-op that only drops the tape.
        state.rewind_after_row(accepted);

        let mut committed = draft[..accepted].to_vec();
        committed.push(correction);

        self.stats.draft_forwards += 1;
        self.stats.drafted += draft.len();
        self.stats.accepted += accepted;
        self.stats.committed_by_verify += committed.len();

        // The gate: over the last GATE_WINDOW verifies, is a verify still
        // buying more than GATE_MIN_COMMITS tokens? If not, stop paying for
        // the extra rows for a while, then probe again.
        self.recent.push_back(committed.len());
        if self.recent.len() > GATE_WINDOW {
            self.recent.pop_front();
        }
        if self.recent.len() == GATE_WINDOW {
            let sum: usize = self.recent.iter().sum();
            if sum * GATE_MIN_COMMITS_DEN < GATE_MIN_COMMITS_NUM * GATE_WINDOW {
                self.cooldown = GATE_COOLDOWN_TOKENS;
                self.recent.clear();
                self.stats.gate_closures += 1;
            }
        }
        Ok(committed)
    }
}

/// First index of the maximum, the same tie-break the sequential decode loop
/// uses (`>`, so the earliest of equal maxima wins).
///
/// # Panics
///
/// Panics on an empty slice, or one longer than `u32::MAX`.
#[must_use]
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, v) in logits.iter().enumerate() {
        if v > &logits[best] {
            best = i;
        }
    }
    u32::try_from(best).expect("a vocabulary id fits u32")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_match_drafts_nothing() {
        assert!(draft_ngram(&[1, 2, 3, 4], MAX_DRAFT).is_empty());
        assert!(draft_ngram(&[1, 2], MAX_DRAFT).is_empty());
        assert!(draft_ngram(&[], MAX_DRAFT).is_empty());
    }

    #[test]
    fn drafts_what_followed_the_last_occurrence() {
        // "1 2" occurred at 0 and again at the end; what followed it was 3 4 5.
        assert_eq!(draft_ngram(&[1, 2, 3, 4, 5, 1, 2], 5), vec![3, 4, 5, 1, 2]);
    }

    #[test]
    fn prefers_the_most_recent_occurrence() {
        // "9 9" occurs at 0 (followed by 1) and at 3 (followed by 2).
        assert_eq!(draft_ngram(&[9, 9, 1, 9, 9, 2, 9, 9], 2), vec![2, 9]);
    }

    #[test]
    fn honours_the_draft_ceiling() {
        assert_eq!(draft_ngram(&[1, 2, 7, 8, 9, 1, 2], 2), vec![7, 8]);
        assert!(draft_ngram(&[1, 2, 7, 1, 2], 0).is_empty());
    }

    #[test]
    fn continues_the_repetition_past_the_end_of_the_history() {
        // Only "7 1 2" follows the match before the history ends; the period
        // is three, so the draft goes on with "7 1".
        assert_eq!(draft_ngram(&[5, 1, 2, 7, 1, 2], 5), vec![7, 1, 2, 7, 1]);
    }

    #[test]
    fn a_run_of_one_token_drafts_the_full_budget() {
        // The match overlaps the key, so one token follows it in the history.
        assert_eq!(draft_ngram(&[3, 7, 7, 7], 2), vec![7, 7]);
    }

    #[test]
    fn the_longest_context_wins_over_the_most_recent() {
        // "1 2" occurs at 6 (preceded by 6) and at 2 (preceded by "4 5", as
        // the key is now). The older one agrees on four tokens.
        let history = [4, 5, 1, 2, 8, 6, 1, 2, 3, 4, 5, 1, 2];
        assert_eq!(draft_ngram_with_match(&history, 2), (vec![8, 6], 4));
    }

    #[test]
    fn only_the_most_recent_occurrences_are_compared() {
        // The deep match at 2 is LOOKUP_WAYS bare occurrences back, so it is
        // never scored and the most recent bare one drafts.
        let mut history = vec![4, 5, 1, 2, 8];
        for _ in 0..LOOKUP_WAYS {
            history.extend_from_slice(&[6, 1, 2, 3]);
        }
        history.extend_from_slice(&[4, 5, 1, 2]);
        assert_eq!(draft_ngram_with_match(&history, 2), (vec![3, 4], NGRAM));
    }

    #[test]
    fn a_bare_two_gram_match_reports_the_minimum_length() {
        // "1 2" matches at 0, but 5 != 7, so the context agrees on two tokens.
        let (draft, matched) = draft_ngram_with_match(&[1, 2, 9, 7, 1, 2], 4);
        assert_eq!(draft, vec![9, 7, 1, 2]);
        assert_eq!(matched, NGRAM);
        assert_eq!(draft_budget(matched), 2);
    }

    #[test]
    fn a_deeper_repetition_reports_its_real_length() {
        // The trailing "4 5 1 2" repeats "4 5 1 2" from index 0.
        let (_, matched) = draft_ngram_with_match(&[4, 5, 1, 2, 8, 4, 5, 1, 2], 5);
        assert_eq!(matched, 4);
        // The budget still caps at MAX_DRAFT however deep the match runs.
        assert_eq!(draft_budget(matched), MAX_DRAFT);
    }

    #[test]
    fn the_budget_never_exceeds_the_ceiling() {
        assert_eq!(draft_budget(usize::MAX), MAX_DRAFT);
        assert_eq!(draft_budget(0), 0);
    }

    #[test]
    fn argmax_takes_the_first_of_equal_maxima() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    }
}
