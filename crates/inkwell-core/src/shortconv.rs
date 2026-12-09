//! Depthwise causal short convolution (`shortconv`), kernel width `K`.
//!
//! Formula, as in colibrì's reference `inkling.c`:
//!
//! ```text
//! out[t][c] = sum_{j<K} w[c][j] * in_pad[t + j][c] + in[t][c]
//! in_pad     = concat(state[c][0..K-1], in[0..S][c])   # left pad = carried history
//! state[c]  <- last K-1 RAW inputs after the call
//! ```
//!
//! Two things that are easy to get wrong, both load-bearing for the golden
//! fixtures under `tests/fixtures/inkling/`:
//!
//! - The `+ in[t][c]` residual is *inside* the conv, not the block residual.
//! - The carried state holds **raw pre-conv inputs**, not post-conv outputs.
//!   An implementation that caches post-conv values instead matches at the
//!   first decode step and silently diverges at the second — [`ShortConvState`]
//!   is shaped so that mistake is not the natural thing to write.
//!
//! Weights are `[channels, K]` row-major, exactly as the GGUF
//! `shortconv_{attn,k,v,mlp}` tensors store them: `w[c * K + j]`.

/// Rolling state for one `shortconv` instance (one tensor, one layer).
///
/// Holds the last `K - 1` **raw pre-conv inputs**, per channel, oldest
/// first — never post-conv outputs. Reset it whenever the KV cache resets
/// (new sequence).
#[derive(Clone, Debug)]
pub struct ShortConvState {
    channels: usize,
    kernel: usize,
    /// `[K - 1, channels]` row-major, oldest history row first.
    history: Vec<f32>,
}

impl ShortConvState {
    /// A fresh state for `channels` channels and kernel width `kernel`,
    /// history zero-initialized (the causal left-pad at sequence start).
    ///
    /// # Panics
    ///
    /// Panics if `kernel == 0`.
    #[must_use]
    pub fn new(channels: usize, kernel: usize) -> Self {
        assert!(kernel > 0, "kernel width must be non-zero");
        Self {
            channels,
            kernel,
            history: vec![0.0f32; channels * (kernel - 1)],
        }
    }

    /// Zeroes the carried history in place (sequence/KV-cache reset).
    pub fn reset(&mut self) {
        self.history.iter_mut().for_each(|v| *v = 0.0);
    }

    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    #[must_use]
    pub fn kernel(&self) -> usize {
        self.kernel
    }

    /// The carried history, `[K - 1, channels]` row-major, oldest row first.
    /// Exposed so a session can be written to disk and resumed without
    /// re-running the prefill that produced it.
    #[must_use]
    pub fn history(&self) -> &[f32] {
        &self.history
    }

    /// Rebuilds a state from a previously saved [`Self::history`].
    ///
    /// Returns `None` when `history.len()` is not exactly
    /// `channels * (kernel - 1)` — a shape mismatch means the saved state
    /// belongs to a different model, and restoring it would silently corrupt
    /// the sequence rather than fail.
    #[must_use]
    pub fn from_history(channels: usize, kernel: usize, history: Vec<f32>) -> Option<Self> {
        if kernel == 0 || history.len() != channels * (kernel - 1) {
            return None;
        }
        Some(Self {
            channels,
            kernel,
            history,
        })
    }

    fn hist_rows(&self) -> usize {
        self.kernel - 1
    }
}

/// One decode step: convolves a single position's `channels`-wide input
/// and advances `state` in place with the raw input just consumed.
///
/// `weight` is `[channels, kernel]` row-major. `x` and `out` are
/// `[channels]`; `out` may not alias `x`.
///
/// # Panics
///
/// Panics if `weight.len() != channels * kernel`, or `x.len() != channels`,
/// or `out.len() != channels`.
pub fn shortconv_step(weight: &[f32], state: &mut ShortConvState, x: &[f32], out: &mut [f32]) {
    let c_n = state.channels;
    let k = state.kernel;
    let h = state.hist_rows();
    assert_eq!(weight.len(), c_n * k, "weight must be channels*kernel");
    assert_eq!(x.len(), c_n, "x must be channels wide");
    assert_eq!(out.len(), c_n, "out must be channels wide");

    for c in 0..c_n {
        let w = &weight[c * k..c * k + k];
        // in_pad's last (newest) tap is this call's raw input; the K-1
        // taps before it are the carried history, oldest first.
        let mut acc = w[k - 1] * x[c];
        for (j, &wj) in w.iter().enumerate().take(h) {
            acc += wj * state.history[j * c_n + c];
        }
        out[c] = acc + x[c]; // residual is inside the conv
    }

    // Advance history: drop the oldest row, append this call's raw input.
    if h > 0 {
        state.history.copy_within(c_n.., 0);
        state.history[(h - 1) * c_n..h * c_n].copy_from_slice(x);
    }
}

/// Prefill form: convolves a whole `[seq_len, channels]` row-major sequence
/// in one call, advancing `state` exactly as `seq_len` calls to
/// [`shortconv_step`] would (state starts wherever it was, e.g. freshly
/// reset for a first prefill).
///
/// `weight` is `[channels, kernel]` row-major. `xs` and `out` are
/// `[seq_len, channels]` row-major; `out` may not alias `xs`.
///
/// # Panics
///
/// Panics if `weight.len() != channels * kernel`, or `xs.len()` /
/// `out.len() != seq_len * channels`.
pub fn shortconv_prefill(
    weight: &[f32],
    state: &mut ShortConvState,
    xs: &[f32],
    seq_len: usize,
    out: &mut [f32],
) {
    let c_n = state.channels;
    assert_eq!(xs.len(), seq_len * c_n, "xs must be seq_len*channels");
    assert_eq!(out.len(), seq_len * c_n, "out must be seq_len*channels");

    for (x_t, out_t) in xs
        .chunks_exact(c_n)
        .zip(out.chunks_exact_mut(c_n))
        .take(seq_len)
    {
        shortconv_step(weight, state, x_t, out_t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Kernel width 2, 1 channel, hand-computed: `w = [a, b]`.
    /// step0: `x0`, history=[0] -> out0 = b*x0 + a*0 + x0 = (b+1)*x0
    /// step1: `x1`, history=[x0] -> out1 = b*x1 + a*x0 + x1 = (b+1)*x1 + a*x0
    #[test]
    fn two_step_decode_matches_hand_computation() {
        let a = 0.3f32;
        let b = -0.7f32;
        let weight = [a, b]; // channels=1, kernel=2: w[0*2+0]=a, w[0*2+1]=b
        let mut state = ShortConvState::new(1, 2);

        let x0 = [2.0f32];
        let mut out0 = [0.0f32];
        shortconv_step(&weight, &mut state, &x0, &mut out0);
        assert!((out0[0] - (b + 1.0) * x0[0]).abs() < 1e-6, "out0={out0:?}");

        let x1 = [5.0f32];
        let mut out1 = [0.0f32];
        shortconv_step(&weight, &mut state, &x1, &mut out1);
        let expect1 = (b + 1.0) * x1[0] + a * x0[0];
        assert!((out1[0] - expect1).abs() < 1e-6, "out1={out1:?}");
    }

    /// Prefilling a sequence in one call must equal stepping through it
    /// one position at a time from the same starting state.
    #[test]
    fn prefill_matches_sequential_steps() {
        let channels = 3;
        let kernel = 4;
        #[allow(clippy::cast_precision_loss)] // tiny loop bound, exact in f32
        let weight: Vec<f32> = (0..channels * kernel)
            .map(|i| i as f32 * 0.1 - 0.5)
            .collect();
        #[allow(clippy::cast_precision_loss)] // tiny loop bound, exact in f32
        let xs: Vec<f32> = (0..5 * channels).map(|i| (i as f32).sin()).collect();

        let mut state_prefill = ShortConvState::new(channels, kernel);
        let mut out_prefill = vec![0.0f32; xs.len()];
        shortconv_prefill(&weight, &mut state_prefill, &xs, 5, &mut out_prefill);

        let mut state_step = ShortConvState::new(channels, kernel);
        let mut out_step = vec![0.0f32; xs.len()];
        for t in 0..5 {
            let x_t = &xs[t * channels..(t + 1) * channels];
            let mut o = vec![0.0f32; channels];
            shortconv_step(&weight, &mut state_step, x_t, &mut o);
            out_step[t * channels..(t + 1) * channels].copy_from_slice(&o);
        }

        assert_eq!(out_prefill, out_step);
        assert_eq!(state_prefill.history, state_step.history);
    }

    /// A state whose history caches *post-conv* values instead of raw
    /// inputs matches step 0 but must diverge by step 1 for a
    /// non-identity kernel — the exact failure mode the golden decode
    /// fixtures are designed to catch. This test builds a deliberately
    /// wrong implementation to prove [`ShortConvState`]'s real behavior
    /// differs from it.
    #[test]
    fn caching_post_conv_values_would_diverge_at_step_two() {
        let a = 0.5f32;
        let b = -0.9f32;
        let weight = [a, b];

        // Correct: state holds raw inputs.
        let mut correct = ShortConvState::new(1, 2);
        let x0 = [1.0f32];
        let x1 = [2.0f32];
        let mut o0 = [0.0f32];
        let mut o1 = [0.0f32];
        shortconv_step(&weight, &mut correct, &x0, &mut o0);
        shortconv_step(&weight, &mut correct, &x1, &mut o1);

        // Wrong: history holds the *post-conv output* instead of the raw
        // input, replicating the bug the fixtures were built to catch.
        let wrong_step = |hist_is_post_conv: f32, x: f32| -> (f32, f32) {
            let out = b * x + a * hist_is_post_conv + x;
            (out, out) // new "history" (wrongly) is the output, not x
        };
        let (wrong_o0, wrong_hist0) = wrong_step(0.0, x0[0]);
        let (wrong_o1, _wrong_hist1) = wrong_step(wrong_hist0, x1[0]);

        assert!(
            (wrong_o0 - o0[0]).abs() < 1e-6,
            "step 0 matches by construction"
        );
        assert!(
            (wrong_o1 - o1[0]).abs() > 1e-3,
            "step 1 must diverge: wrong={wrong_o1} correct={}",
            o1[0]
        );
    }
}
