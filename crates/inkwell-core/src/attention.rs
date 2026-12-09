//! `RoPE` and causal multi-head self-attention, as a plain CPU reference.
//!
//! Inference only: no backward pass, no batching beyond one sequence, and
//! `O(seq_len^2 * head_dim)` per head. This is the correctness reference
//! backends are checked against, not the fast path.

/// Which pair of dimensions `RoPE` rotates together.
///
/// Not a universal convention: each model family fixes its own, it is not
/// derivable from GGUF metadata, and picking the wrong one does not error —
/// it silently scrambles positional information.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    /// Pairs `(i, i + head_dim/2)`, GPT-NeoX style — llama.cpp's
    /// `LLAMA_ROPE_TYPE_NEOX`. Used by most `LLaMA`-family models.
    Neox,
    /// Pairs adjacent dimensions `(2i, 2i+1)`, the original `RoPE` paper's
    /// GPT-J layout — llama.cpp's `LLAMA_ROPE_TYPE_NORM`. Used by the
    /// Cohere/Command-R family. Same rotation angle as [`RopeStyle::Neox`];
    /// only the pairing differs.
    Norm,
}

/// Rotary position embedding, applied in-place. `x` is token-major `[seq_len,
/// num_heads * head_dim]`. Rotates dimension pairs per `style` (see
/// [`RopeStyle`]) within each head, per token position.
///
/// `freq_base` comes from the model's GGUF metadata
/// (`<arch>.rope.freq_base`); it is not a universal constant.
///
/// # Panics
///
/// Panics if `x.len() != seq_len * num_heads * head_dim`.
#[allow(clippy::many_single_char_names)] // a/b/s/c are the RoPE rotation's own variable names
pub fn apply_rope(
    x: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    freq_base: f32,
    style: RopeStyle,
) {
    apply_rope_at(x, 0, seq_len, num_heads, head_dim, freq_base, style);
}

/// Same rotation as [`apply_rope`], but `x`'s first row is at absolute
/// position `start_pos`.
///
/// A KV-cache decode step passes only the new tokens, whose rotation angles
/// still depend on their true positions in the whole sequence.
/// [`apply_rope`] is the `start_pos == 0` case.
///
/// # Panics
///
/// Panics if `x.len() != seq_len * num_heads * head_dim`.
#[allow(clippy::many_single_char_names)]
pub fn apply_rope_at(
    x: &mut [f32],
    start_pos: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    freq_base: f32,
    style: RopeStyle,
) {
    let half = head_dim / 2;
    let stride = num_heads * head_dim;
    assert_eq!(
        x.len(),
        seq_len * stride,
        "x must be seq_len * num_heads * head_dim"
    );

    for pos in start_pos..start_pos + seq_len {
        let row = pos - start_pos;
        #[allow(clippy::cast_precision_loss)] // seq positions are small
        let pos_f = pos as f32;
        for h in 0..num_heads {
            let base = row * stride + h * head_dim;
            for i in 0..half {
                #[allow(clippy::cast_precision_loss)]
                let exponent = -2.0 * (i as f32) / (head_dim as f32);
                let theta = pos_f * freq_base.powf(exponent);
                let (s, c) = theta.sin_cos();
                let (idx_a, idx_b) = match style {
                    RopeStyle::Neox => (base + i, base + i + half),
                    RopeStyle::Norm => (base + 2 * i, base + 2 * i + 1),
                };
                let a = x[idx_a];
                let b = x[idx_b];
                x[idx_a] = a * c - b * s;
                x[idx_b] = a * s + b * c;
            }
        }
    }
}

/// Per-head `RMSNorm` over `head_dim`-wide slices, one shared `[head_dim]`
/// weight reused across every head.
///
/// This is what the Inkling family's `attn_q_norm` / `attn_k_norm` `[head_dim]`
/// tensors do — *not* a norm over the whole hidden vector. `x` is token-major
/// `[seq_len, num_heads * head_dim]`, so the head slices are already contiguous
/// and the whole thing is [`crate::rms_norm`] with `rows = seq_len * num_heads`
/// and `dim = head_dim`. No new primitive: this wrapper only pins the row/dim
/// pairing so a call site cannot get it backwards.
///
/// Note the consequence for the attention score: once Q and K are per-head
/// RMS-normed, the score scale is `1/head_dim`, not `1/sqrt(head_dim)` — see
/// [`AttentionParams::scale`].
///
/// # Panics
///
/// Panics if `x.len() != seq_len * num_heads * head_dim` or
/// `weight.len() != head_dim`.
#[must_use]
pub fn per_head_rms_norm(
    x: &[f32],
    weight: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Vec<f32> {
    assert_eq!(
        x.len(),
        seq_len * num_heads * head_dim,
        "x must be seq_len * num_heads * head_dim"
    );
    crate::rms_norm(x, weight, seq_len * num_heads, head_dim, eps)
}

/// The log-length query scale `tau`, a per-query-position multiplier applied to
/// the *whole* pre-softmax score (dot product and relative bias alike).
///
/// `tau = 1 + alpha * ln((pos + 1) / n_floor)` once `pos + 1` exceeds
/// `n_floor`, and identically `1.0` below it (and for any non-positive
/// `n_floor`). Inkling applies it on global layers only; sliding-window layers
/// pass `tau = 1`.
///
/// With Inkling-Small's `log_scaling_n_floor = 128000` this is inert for any
/// context under 128k tokens — correct to implement, cheap to ignore.
#[must_use]
pub fn log_length_tau(pos: usize, n_floor: f32, alpha: f32) -> f32 {
    if n_floor <= 0.0 {
        return 1.0;
    }
    #[allow(clippy::cast_precision_loss)] // sequence positions are small
    let n = (pos + 1) as f32;
    if n > n_floor {
        alpha.mul_add((n / n_floor).ln(), 1.0)
    } else {
        1.0
    }
}

/// A content-dependent relative-position bias bank.
///
/// The bias added to a score is a learned function of the *backward distance*
/// `dist = q_pos - key_pos`, whose `d_rel` mixing coefficients come from the
/// query token's own hidden state (a fifth projection alongside Q/K/V/O) and
/// whose `ext` basis vectors are per-layer parameters:
///
/// ```text
/// rl[e] = Σ_{d < d_rel} coeffs[row][head][d] * bank[d][e]
/// bias  = dist < ext ? rl[dist] : 0
/// ```
///
/// **`dist >= ext` means zero bias, not a mask.** A key further back than the
/// bank is wide is still attended to; it simply carries no positional signal.
/// Masking is [`AttentionParams::window`]'s job and nothing else's. On a
/// sliding-window layer `ext == window`, so the branch never fires.
pub struct RelativePositionBias<'a> {
    /// `[q_len, num_heads, d_rel]`, head-major: `coeffs[(row * num_heads + head) * d_rel + d]`.
    pub coeffs: &'a [f32],
    /// `[d_rel, ext]` row-major: `bank[d * ext + e]`.
    pub bank: &'a [f32],
    /// Width of the mixing coefficient vector per head.
    pub d_rel: usize,
    /// Number of backward distances the bank covers.
    pub ext: usize,
}

impl RelativePositionBias<'_> {
    /// The mixed bias row `rl` for one query row and head — `ext` wide, indexed
    /// by backward distance.
    ///
    /// # Panics
    ///
    /// Panics if `coeffs` is too short for `(row, head)`.
    #[must_use]
    pub fn mixed_row(&self, row: usize, head: usize, num_heads: usize) -> Vec<f32> {
        let base = (row * num_heads + head) * self.d_rel;
        assert!(
            base + self.d_rel <= self.coeffs.len(),
            "coeffs must be q_len * num_heads * d_rel"
        );
        let c = &self.coeffs[base..base + self.d_rel];
        let mut rl = vec![0.0f32; self.ext];
        for (d, &cd) in c.iter().enumerate() {
            let row_d = &self.bank[d * self.ext..(d + 1) * self.ext];
            for (e, &b) in row_d.iter().enumerate() {
                rl[e] += cd * b;
            }
        }
        rl
    }
}

/// Everything one causal-attention call needs beyond Q/K/V.
///
/// Deliberately *one* struct rather than a family of entry points: sliding
/// windows, the `1/head_dim` score scale, the relative-position bias and the
/// log-length `tau` are all edits to the same score expression, and growing the
/// argument list four times would leave four near-duplicate code paths to keep
/// in sync.
///
/// The score for query row `row` (absolute position `start_pos + row`) against
/// key position `t` is
///
/// ```text
/// score = tau[row] * ( (q·k) * scale + rel_bias(row, head, q_pos - t) )
/// ```
///
/// with `t` restricted by causality and by [`Self::window`].
pub struct AttentionParams<'a> {
    /// Number of new query rows.
    pub q_len: usize,
    /// Total key/value positions available; must equal `start_pos + q_len`.
    pub kv_len: usize,
    /// Absolute position of the first query row.
    pub start_pos: usize,
    /// Query heads.
    pub num_heads: usize,
    /// Key/value heads; each backs `num_heads / num_kv_heads` query heads.
    pub num_kv_heads: usize,
    /// Width of one head.
    pub head_dim: usize,
    /// Sliding attention window. `Some(w)` admits only `q_pos - t < w`.
    pub window: Option<usize>,
    /// Multiplier on the raw dot product.
    ///
    /// **This is not always `1/sqrt(head_dim)`.** A model that per-head
    /// RMS-norms Q and K before attending (see [`per_head_rms_norm`]) has
    /// already fixed each head vector's norm and uses `1/head_dim` instead;
    /// passing `1/sqrt(head_dim)` there is a silent quality bug, not a crash.
    pub scale: f32,
    /// Relative-position bias added *before* the softmax, `None` for models
    /// that position-encode elsewhere (`RoPE`).
    pub rel: Option<RelativePositionBias<'a>>,
    /// Per-query-row log-length scale, `[q_len]`. `None` means all-ones.
    pub tau: Option<&'a [f32]>,
}

impl AttentionParams<'_> {
    /// Plain causal attention: `1/sqrt(head_dim)` scale, no window, no bias,
    /// no `tau`. The shape every `RoPE` model uses.
    #[must_use]
    pub fn causal(
        q_len: usize,
        kv_len: usize,
        start_pos: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        #[allow(clippy::cast_precision_loss)] // head_dim is a small tensor dimension
        let scale = 1.0 / (head_dim as f32).sqrt();
        Self {
            q_len,
            kv_len,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            window: None,
            scale,
            rel: None,
            tau: None,
        }
    }

    /// Key positions query row `row` may attend to, oldest first.
    #[must_use]
    pub fn visible_columns(&self, row: usize) -> std::ops::Range<usize> {
        let causal_limit = self.start_pos + row;
        let lo = self
            .window
            .map_or(0, |w| (causal_limit + 1).saturating_sub(w));
        lo..causal_limit + 1
    }

    /// The pre-softmax score row for one query row and head, oldest column
    /// first — exactly what [`self_attention`] feeds its softmax.
    ///
    /// # Panics
    ///
    /// Panics if `q` or `k` is too short for the configured shapes.
    #[must_use]
    pub fn score_row(&self, q: &[f32], k: &[f32], head: usize, row: usize) -> Vec<f32> {
        let group_size = self.num_heads / self.num_kv_heads;
        let kv_h = head / group_size;
        let q_stride = self.num_heads * self.head_dim;
        let kv_stride = self.num_kv_heads * self.head_dim;
        let q_off = row * q_stride + head * self.head_dim;
        let q_row = &q[q_off..q_off + self.head_dim];

        // The `[d_rel, ext]` mixing is the only part of a score row whose cost
        // is independent of `kv_len`, so it is timed apart from the dot
        // products (`INKWELL_ATTRIB`; no clock is read when that is unset).
        let t_rel = inkwell_telemetry::attrib::enabled().then(std::time::Instant::now);
        let rl = self
            .rel
            .as_ref()
            .map(|rel| rel.mixed_row(row, head, self.num_heads));
        if let Some(t_rel) = t_rel {
            inkwell_telemetry::attrib::add_rel(inkwell_telemetry::attrib::elapsed_us(t_rel));
        }
        let tau = self.tau.map_or(1.0, |t| t[row]);
        let q_pos = self.start_pos + row;

        let cols = self.visible_columns(row);
        let mut scores = Vec::with_capacity(cols.len());
        for col in cols {
            let k_off = col * kv_stride + kv_h * self.head_dim;
            let k_row = &k[k_off..k_off + self.head_dim];
            let dot: f32 = q_row.iter().zip(k_row).map(|(a, b)| a * b).sum();
            let mut score = dot * self.scale;
            if let Some(rl) = rl.as_ref() {
                // dist >= ext is zero bias, not a mask.
                let dist = q_pos - col;
                if dist < rl.len() {
                    score += rl[dist];
                }
            }
            scores.push(score * tau);
        }
        scores
    }

    /// [`Self::score_row`] after the softmax — the attention probabilities for
    /// one query row and head, oldest column first.
    ///
    /// # Panics
    ///
    /// Panics if `q` or `k` is too short for the configured shapes.
    #[must_use]
    pub fn probs_row(&self, q: &[f32], k: &[f32], head: usize, row: usize) -> Vec<f32> {
        let mut scores = self.score_row(q, k, head, row);
        softmax_in_place(&mut scores);
        scores
    }
}

/// Softmax in place over one score row.
fn softmax_in_place(scores: &mut [f32]) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
    }
    for s in scores.iter_mut() {
        *s /= sum;
    }
}

/// Causal self-attention, fully parameterized by [`AttentionParams`].
///
/// `q` is token-major `[q_len, num_heads * head_dim]`, `k`/`v` are
/// `[kv_len, num_kv_heads * head_dim]`, and the result is `[q_len, num_heads *
/// head_dim]` — the attention context, before any output projection.
///
/// # Panics
///
/// Panics if any slice length disagrees with `p`, if `kv_len != start_pos +
/// q_len`, if `num_heads` isn't a nonzero multiple of `num_kv_heads`, or if a
/// supplied `tau` / relative bank has the wrong length.
#[must_use]
pub fn self_attention(q: &[f32], k: &[f32], v: &[f32], p: &AttentionParams) -> Vec<f32> {
    assert!(
        p.num_kv_heads > 0 && p.num_heads % p.num_kv_heads == 0,
        "num_heads ({}) must be a nonzero multiple of num_kv_heads ({})",
        p.num_heads,
        p.num_kv_heads
    );
    let q_stride = p.num_heads * p.head_dim;
    let kv_stride = p.num_kv_heads * p.head_dim;
    assert_eq!(
        q.len(),
        p.q_len * q_stride,
        "q must be q_len * num_heads * head_dim"
    );
    assert_eq!(
        k.len(),
        p.kv_len * kv_stride,
        "k must be kv_len * num_kv_heads * head_dim"
    );
    assert_eq!(
        v.len(),
        p.kv_len * kv_stride,
        "v must be kv_len * num_kv_heads * head_dim"
    );
    assert_eq!(
        p.kv_len,
        p.start_pos + p.q_len,
        "kv_len must equal start_pos + q_len"
    );
    if let Some(tau) = p.tau {
        assert_eq!(tau.len(), p.q_len, "tau must be q_len long");
    }
    if let Some(rel) = p.rel.as_ref() {
        assert_eq!(
            rel.coeffs.len(),
            p.q_len * p.num_heads * rel.d_rel,
            "rel.coeffs must be q_len * num_heads * d_rel"
        );
        assert_eq!(
            rel.bank.len(),
            rel.d_rel * rel.ext,
            "rel.bank must be d_rel * ext"
        );
    }

    let group_size = p.num_heads / p.num_kv_heads;
    let mut out = vec![0.0f32; p.q_len * q_stride];

    for h in 0..p.num_heads {
        let kv_h = h / group_size;
        for row in 0..p.q_len {
            let scores = p.probs_row(q, k, h, row);

            let out_off = row * q_stride + h * p.head_dim;
            let out_row = &mut out[out_off..out_off + p.head_dim];
            for (i, &weight) in scores.iter().enumerate() {
                let col = p.visible_columns(row).start + i;
                let v_off = col * kv_stride + kv_h * p.head_dim;
                let v_row = &v[v_off..v_off + p.head_dim];
                for d in 0..p.head_dim {
                    // Kept as a separate multiply and add, not an FMA: this is
                    // the reference North-Mini's committed logits are locked to.
                    out_row[d] += weight * v_row[d];
                }
            }
        }
    }
    out
}

/// Causal multi-head self-attention.
///
/// `q`, `k`, and `v` are token-major `[seq_len, num_heads * head_dim]`, and
/// the result has the same shape. Token `row` attends to columns `0..=row`
/// only, with scores scaled by `1/sqrt(head_dim)` before the softmax.
///
/// # Panics
///
/// Panics if `q`, `k`, or `v` isn't `seq_len * num_heads * head_dim` long.
#[must_use]
pub fn causal_self_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    causal_self_attention_with_cache(
        q, k, v, seq_len, seq_len, 0, num_heads, num_heads, head_dim, None,
    )
}

/// [`causal_self_attention`] generalized over a KV cache, grouped-query
/// attention, and an optional sliding attention window.
///
/// `q` holds `q_len` new tokens' queries while `k`/`v` hold all `kv_len`
/// positions seen so far, so `kv_len` must equal `start_pos + q_len`. Query
/// row `i` is at absolute position `start_pos + i` and attends to columns
/// `0..=start_pos + i`. With `num_kv_heads < num_heads`, each KV head backs
/// `num_heads / num_kv_heads` consecutive query heads.
///
/// `window` restricts that further: when `Some(w)`, query position `q` may
/// only see key position `t` when `q - t < w` (in addition to causality), so
/// a query at position `q` attends to at most `w` columns:
/// `q.saturating_sub(w - 1)..=q`. `window = Some(1)` means "self only".
/// `None` (or a window `>= kv_len`) is plain unbounded causal attention.
///
/// [`causal_self_attention`] is the `start_pos == 0`, `q_len == kv_len`,
/// `num_kv_heads == num_heads`, `window == None` case.
///
/// # Panics
///
/// Panics if `q` isn't `q_len * num_heads * head_dim` long, `k`/`v` aren't
/// `kv_len * num_kv_heads * head_dim` long, `kv_len != start_pos + q_len`,
/// or `num_heads` isn't a multiple of `num_kv_heads`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn causal_self_attention_with_cache(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
    start_pos: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
) -> Vec<f32> {
    let mut params =
        AttentionParams::causal(q_len, kv_len, start_pos, num_heads, num_kv_heads, head_dim);
    params.window = window;
    self_attention(q, k, v, &params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_token_attends_only_to_itself() {
        // seq_len=1: causal mask leaves exactly one column, softmax of a
        // single score is always 1.0, so output must equal V exactly.
        let q = vec![1.0, 2.0, 3.0, 4.0]; // 1 head, head_dim=4
        let k = vec![5.0, 6.0, 7.0, 8.0];
        let v = vec![9.0, 10.0, 11.0, 12.0];
        let out = causal_self_attention(&q, &k, &v, 1, 1, 4);
        assert_eq!(out, v);
    }

    /// The property a KV cache depends on: decoding one token at a time must
    /// produce exactly the same output as running the whole sequence in one
    /// call.
    #[test]
    fn incremental_decode_matches_full_recompute() {
        let head_dim = 4;
        let num_heads = 1;
        let q = vec![
            1.0, 0.5, -0.5, 2.0, 0.1, 0.2, 0.3, 0.4, -0.2, 0.7, 0.1, -0.3,
        ];
        let k = vec![0.9, 0.1, 0.2, -0.3, 1.0, 1.0, 1.0, 1.0, 0.4, -0.4, 0.2, 0.2];
        let v = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, -1.0, -2.0, -3.0, -4.0,
        ];
        let seq_len = 3;

        let full = causal_self_attention(&q, &k, &v, seq_len, num_heads, head_dim);

        let mut incremental = Vec::new();
        for pos in 0..seq_len {
            let q_row = &q[pos * head_dim..(pos + 1) * head_dim];
            let k_so_far = &k[..(pos + 1) * head_dim];
            let v_so_far = &v[..(pos + 1) * head_dim];
            let out = causal_self_attention_with_cache(
                q_row,
                k_so_far,
                v_so_far,
                1,
                pos + 1,
                pos,
                num_heads,
                num_heads,
                head_dim,
                None,
            );
            incremental.extend(out);
        }

        assert_eq!(full.len(), incremental.len());
        for (a, b) in full.iter().zip(&incremental) {
            assert!(
                (a - b).abs() < 1e-6,
                "full={full:?} incremental={incremental:?}"
            );
        }
    }

    /// GQA against an independent reference: duplicating each KV head
    /// `group_size` times and running plain MHA is mathematically identical,
    /// so the fast path — which never materializes those duplicates — must
    /// match it exactly.
    #[test]
    fn gqa_matches_manually_expanded_kv_heads_reference() {
        let head_dim = 3;
        let num_heads = 4;
        let num_kv_heads = 2;
        let group_size = num_heads / num_kv_heads;
        let seq_len = 3;

        // Deterministic pseudo-random fill, not constants: a mixed-up
        // query-to-KV-head mapping must not match by symmetry.
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[allow(clippy::cast_precision_loss)]
            let v = (state % 2000) as f32 / 1000.0 - 1.0; // roughly [-1, 1)
            v
        };

        let q: Vec<f32> = (0..seq_len * num_heads * head_dim)
            .map(|_| next())
            .collect();
        let k: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
            .map(|_| next())
            .collect();
        let v: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
            .map(|_| next())
            .collect();

        let gqa_out = causal_self_attention_with_cache(
            &q,
            &k,
            &v,
            seq_len,
            seq_len,
            0,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
        );

        // Repeat each KV head block group_size times in query-head order,
        // the mapping `kv_h = h / group_size` computes.
        let expand = |src: &[f32]| -> Vec<f32> {
            let kv_stride = num_kv_heads * head_dim;
            let mut out = Vec::with_capacity(seq_len * num_heads * head_dim);
            for row in 0..seq_len {
                for h in 0..num_heads {
                    let kv_h = h / group_size;
                    let block = &src[row * kv_stride + kv_h * head_dim
                        ..row * kv_stride + kv_h * head_dim + head_dim];
                    out.extend_from_slice(block);
                }
            }
            out
        };
        let k_expanded = expand(&k);
        let v_expanded = expand(&v);

        let mha_out = causal_self_attention_with_cache(
            &q,
            &k_expanded,
            &v_expanded,
            seq_len,
            seq_len,
            0,
            num_heads,
            num_heads, // plain MHA over the expanded (duplicated) KV heads
            head_dim,
            None,
        );

        assert_eq!(gqa_out.len(), mha_out.len());
        for (a, b) in gqa_out.iter().zip(&mha_out) {
            assert!(
                (a - b).abs() < 1e-6,
                "GQA fast path must exactly match the expand-then-MHA reference: {a} vs {b}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "must be a nonzero multiple")]
    fn gqa_rejects_num_heads_not_a_multiple_of_num_kv_heads() {
        let head_dim = 4;
        let q = vec![0.0f32; 3 * head_dim];
        let k = vec![0.0f32; 2 * head_dim];
        let v = vec![0.0f32; 2 * head_dim];
        // 3 query heads, 2 KV heads — 3 is not a multiple of 2.
        let _ = causal_self_attention_with_cache(&q, &k, &v, 1, 1, 0, 3, 2, head_dim, None);
    }

    #[test]
    fn rope_preserves_vector_norm() {
        // Rotation preserves length: a formula-agnostic check for a broken
        // sign or index.
        let mut x = vec![1.0, 2.0, 3.0, 4.0]; // 1 head, head_dim=4, seq_len=1
        let original_norm: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        apply_rope(&mut x, 1, 1, 4, 10000.0, RopeStyle::Neox);
        let rotated_norm: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((original_norm - rotated_norm).abs() < 1e-4);
    }

    #[test]
    fn apply_rope_at_matches_apply_rope_per_position() {
        // Rotating row p alone at start_pos=p must match rotating the whole
        // sequence at once — what a KV-cache decode step relies on.
        let head_dim = 4;
        let num_heads = 1;
        let mut whole = vec![
            1.0, 0.5, -0.5, 2.0, 0.1, 0.2, 0.3, 0.4, -0.2, 0.7, 0.1, -0.3,
        ];
        let seq_len = 3;
        apply_rope(
            &mut whole,
            seq_len,
            num_heads,
            head_dim,
            10000.0,
            RopeStyle::Neox,
        );

        let original = [
            1.0f32, 0.5, -0.5, 2.0, 0.1, 0.2, 0.3, 0.4, -0.2, 0.7, 0.1, -0.3,
        ];
        for pos in 0..seq_len {
            let mut row = original[pos * head_dim..(pos + 1) * head_dim].to_vec();
            apply_rope_at(
                &mut row,
                pos,
                1,
                num_heads,
                head_dim,
                10000.0,
                RopeStyle::Neox,
            );
            let expected = &whole[pos * head_dim..(pos + 1) * head_dim];
            for (a, b) in row.iter().zip(expected) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "pos {pos}: row={row:?} expected={expected:?}"
                );
            }
        }
    }

    #[test]
    fn rope_is_identity_at_position_zero() {
        // theta = pos * base^(...) = 0 at pos=0 regardless of base/head_dim,
        // so cos=1, sin=0 — no rotation for the first token.
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        let original = x.clone();
        apply_rope(&mut x, 1, 1, 4, 10000.0, RopeStyle::Neox);
        for (a, b) in x.iter().zip(&original) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    /// What causal masking guarantees: token 0's output is identical whether
    /// it is the only token or the first of many.
    #[test]
    fn earlier_token_output_is_unaffected_by_later_tokens() {
        let head_dim = 4;
        let q = vec![1.0, 0.5, -0.5, 2.0, 0.1, 0.2, 0.3, 0.4];
        let k = vec![0.9, 0.1, 0.2, -0.3, 1.0, 1.0, 1.0, 1.0];
        let v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        let out_two_tokens = causal_self_attention(&q, &k, &v, 2, 1, head_dim);

        let out_one_token = causal_self_attention(
            &q[..head_dim],
            &k[..head_dim],
            &v[..head_dim],
            1,
            1,
            head_dim,
        );

        assert_eq!(&out_two_tokens[..head_dim], &out_one_token[..]);
    }

    /// `seq_len == 0` is legal and must return an empty vec, not divide by
    /// zero on an empty softmax.
    #[test]
    fn zero_length_sequence_returns_empty_output() {
        let out = causal_self_attention(&[], &[], &[], 0, 1, 4);
        assert!(out.is_empty());
    }

    /// Deterministic pseudo-random fill shared by the window tests below —
    /// not constants, so a masking bug that happens to zero out on symmetric
    /// data would still be caught.
    fn pseudo_random_fill(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[allow(clippy::cast_precision_loss)]
            let v = (state % 2000) as f32 / 1000.0 - 1.0; // roughly [-1, 1)
            v
        };
        (0..count).map(|_| next()).collect()
    }

    /// Regression guard: a window at least as large as the sequence must
    /// mask nothing, so the windowed call must match the unwindowed call
    /// exactly (same set of columns summed in the same order).
    #[test]
    fn window_at_least_seq_len_matches_unwindowed_exactly() {
        let head_dim = 3;
        let num_heads = 2;
        let seq_len = 5;
        let q = pseudo_random_fill(seq_len * num_heads * head_dim, 0x1111_2222_3333_4444);
        let k = pseudo_random_fill(seq_len * num_heads * head_dim, 0x5555_6666_7777_8888);
        let v = pseudo_random_fill(seq_len * num_heads * head_dim, 0x9999_aaaa_bbbb_cccc);

        let unwindowed = causal_self_attention_with_cache(
            &q, &k, &v, seq_len, seq_len, 0, num_heads, num_heads, head_dim, None,
        );
        let windowed = causal_self_attention_with_cache(
            &q,
            &k,
            &v,
            seq_len,
            seq_len,
            0,
            num_heads,
            num_heads,
            head_dim,
            Some(seq_len), // exactly large enough to cover every causal column
        );

        assert_eq!(unwindowed, windowed);
    }

    /// Hand-verifiable case: 5 tokens, window 2. A windowed row must equal
    /// running plain (unwindowed) attention over just that row's queries
    /// against the K/V slice the window actually admits — an independent
    /// way to state "columns outside the window are masked".
    #[test]
    fn window_smaller_than_seq_len_masks_exact_positions() {
        let head_dim = 2;
        let num_heads = 1;
        let seq_len = 5;
        let window = 2;
        let q = pseudo_random_fill(seq_len * head_dim, 0x1234_5678_9abc_def1);
        let k = pseudo_random_fill(seq_len * head_dim, 0x0fed_cba9_8765_4321);
        let v = pseudo_random_fill(seq_len * head_dim, 0xdead_beef_cafe_1234);

        let windowed = causal_self_attention_with_cache(
            &q,
            &k,
            &v,
            seq_len,
            seq_len,
            0,
            num_heads,
            num_heads,
            head_dim,
            Some(window),
        );

        for row in 0..seq_len {
            // Row `row` (absolute position `row`, since start_pos=0) may see
            // columns `row.saturating_sub(window-1)..=row`.
            let col_lo = row.saturating_sub(window - 1);
            let kv_slice_len = row + 1 - col_lo;
            let q_row = &q[row * head_dim..(row + 1) * head_dim];
            let k_slice = &k[col_lo * head_dim..(row + 1) * head_dim];
            let v_slice = &v[col_lo * head_dim..(row + 1) * head_dim];

            let expected = causal_self_attention_with_cache(
                q_row,
                k_slice,
                v_slice,
                1,
                kv_slice_len,
                kv_slice_len - 1, // this row is the last (and only) query row
                num_heads,
                num_heads,
                head_dim,
                None,
            );

            let actual = &windowed[row * head_dim..(row + 1) * head_dim];
            for (a, b) in actual.iter().zip(&expected) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "row {row}: actual={actual:?} expected={expected:?}"
                );
            }
        }
    }

    /// The KV-cache variant: `start_pos > 0` so the window straddles keys
    /// that were already in the cache before this call's query row.
    #[test]
    fn window_straddles_cached_keys_when_start_pos_is_nonzero() {
        let head_dim = 2;
        let num_heads = 1;
        let window = 3;
        // 6 cached positions (0..=5); this call's one new query is at
        // absolute position 6, so kv_len = 7, start_pos = 6.
        let cached_len = 6;
        let start_pos = cached_len;
        let kv_len = start_pos + 1;

        let q_row = pseudo_random_fill(head_dim, 0x0a0b_0c0d_0e0f_1011);
        let k = pseudo_random_fill(kv_len * head_dim, 0x1213_1415_1617_1819);
        let v = pseudo_random_fill(kv_len * head_dim, 0x2021_2223_2425_2627);

        let windowed = causal_self_attention_with_cache(
            &q_row,
            &k,
            &v,
            1,
            kv_len,
            start_pos,
            num_heads,
            num_heads,
            head_dim,
            Some(window),
        );

        // Query position 6, window 3 => visible columns 4..=6 (3 keys), i.e.
        // 2 of the 6 cached keys plus the new one.
        let col_lo = start_pos + 1 - window;
        let k_slice = &k[col_lo * head_dim..kv_len * head_dim];
        let v_slice = &v[col_lo * head_dim..kv_len * head_dim];
        let expected = causal_self_attention_with_cache(
            &q_row,
            k_slice,
            v_slice,
            1,
            window,
            window - 1,
            num_heads,
            num_heads,
            head_dim,
            None,
        );

        for (a, b) in windowed.iter().zip(&expected) {
            assert!(
                (a - b).abs() < 1e-6,
                "windowed={windowed:?} expected={expected:?}"
            );
        }
    }

    /// `window == 1`: only self, for every row — a stricter version of
    /// [`single_token_attends_only_to_itself`] that must hold across a
    /// multi-token sequence, not just a length-1 one.
    #[test]
    fn window_of_one_attends_only_to_self_for_every_row() {
        let head_dim = 3;
        let num_heads = 2;
        let seq_len = 4;
        let q = pseudo_random_fill(seq_len * num_heads * head_dim, 0x3333_1111_2222_4444);
        let k = pseudo_random_fill(seq_len * num_heads * head_dim, 0x7777_5555_6666_8888);
        let v = pseudo_random_fill(seq_len * num_heads * head_dim, 0xbbbb_9999_aaaa_cccc);

        let out = causal_self_attention_with_cache(
            &q,
            &k,
            &v,
            seq_len,
            seq_len,
            0,
            num_heads,
            num_heads,
            head_dim,
            Some(1),
        );

        // Single visible column per row => softmax weight 1.0 => output
        // equals V at that row exactly, for every row (not just row 0).
        assert_eq!(out, v);
    }

    /// Trap (a) from the architecture notes: a key further back than the
    /// relative bank is wide gets **zero bias**, it is not masked out. If the
    /// `dist >= ext` branch were implemented as a mask, the row would shrink
    /// and the softmax would redistribute — this test would then fail on both
    /// the row length and the values.
    #[test]
    fn distance_beyond_the_bank_extent_is_zero_bias_not_a_mask() {
        let head_dim = 2;
        let num_heads = 1;
        let q_len = 4;
        let d_rel = 2;
        let ext = 2; // covers dist 0 and 1 only; dist 2 and 3 fall off the bank
        let q = pseudo_random_fill(q_len * head_dim, 0x0102_0304_0506_0708);
        let k = pseudo_random_fill(q_len * head_dim, 0x1112_1314_1516_1718);
        let v = pseudo_random_fill(q_len * head_dim, 0x2122_2324_2526_2728);
        let coeffs = pseudo_random_fill(q_len * num_heads * d_rel, 0x3132_3334_3536_3738);
        let bank = pseudo_random_fill(d_rel * ext, 0x4142_4344_4546_4748);

        let params = AttentionParams {
            q_len,
            kv_len: q_len,
            start_pos: 0,
            num_heads,
            num_kv_heads: num_heads,
            head_dim,
            window: None,
            #[allow(clippy::cast_precision_loss)]
            scale: 1.0 / head_dim as f32,
            rel: Some(RelativePositionBias {
                coeffs: &coeffs,
                bank: &bank,
                d_rel,
                ext,
            }),
            tau: None,
        };

        // Last row sees all four columns: causality bounds it, not `ext`.
        let scores = params.score_row(&q, &k, 0, q_len - 1);
        assert_eq!(scores.len(), q_len, "ext must not mask any column");

        // Independent reference: dot/head_dim plus rl[dist] for dist < ext.
        let rl = params
            .rel
            .as_ref()
            .unwrap()
            .mixed_row(q_len - 1, 0, num_heads);
        for (col, &got) in scores.iter().enumerate() {
            let dot: f32 = q[(q_len - 1) * head_dim..q_len * head_dim]
                .iter()
                .zip(&k[col * head_dim..(col + 1) * head_dim])
                .map(|(a, b)| a * b)
                .sum();
            #[allow(clippy::cast_precision_loss)]
            let mut want = dot / head_dim as f32;
            let dist = q_len - 1 - col;
            if dist < ext {
                want += rl[dist];
            }
            assert!((got - want).abs() < 1e-6, "col {col}: {got} vs {want}");
        }

        // And the full call still produces one output row per query.
        let out = self_attention(&q, &k, &v, &params);
        assert_eq!(out.len(), q_len * head_dim);
    }

    /// The bias enters *before* the softmax, so a constant added to every
    /// visible column must cancel out — a shape-independent check that the
    /// bias is not applied to the probabilities or to V.
    #[test]
    fn a_constant_bias_over_every_column_cancels_in_the_softmax() {
        let head_dim = 2;
        let q_len = 3;
        let d_rel = 1;
        let ext = 3;
        let q = pseudo_random_fill(q_len * head_dim, 0x5152_5354_5556_5758);
        let k = pseudo_random_fill(q_len * head_dim, 0x6162_6364_6566_6768);
        let v = pseudo_random_fill(q_len * head_dim, 0x7172_7374_7576_7778);
        // coeffs all 1, bank all 0.75 => rl[e] = 0.75 for every distance.
        let coeffs = vec![1.0f32; q_len * d_rel];
        let bank = vec![0.75f32; d_rel * ext];

        let mut params = AttentionParams::causal(q_len, q_len, 0, 1, 1, head_dim);
        let plain = self_attention(&q, &k, &v, &params);
        params.rel = Some(RelativePositionBias {
            coeffs: &coeffs,
            bank: &bank,
            d_rel,
            ext,
        });
        let biased = self_attention(&q, &k, &v, &params);

        for (a, b) in plain.iter().zip(&biased) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    /// `tau` scales the whole pre-softmax row, bias included.
    #[test]
    fn tau_multiplies_the_whole_score_row() {
        let head_dim = 2;
        let q_len = 2;
        let q = pseudo_random_fill(q_len * head_dim, 0x8182_8384_8586_8788);
        let k = pseudo_random_fill(q_len * head_dim, 0x9192_9394_9596_9798);
        let coeffs = pseudo_random_fill(q_len, 0xa1a2_a3a4_a5a6_a7a8);
        let bank = pseudo_random_fill(2, 0xb1b2_b3b4_b5b6_b7b8);

        let mut params = AttentionParams::causal(q_len, q_len, 0, 1, 1, head_dim);
        params.rel = Some(RelativePositionBias {
            coeffs: &coeffs,
            bank: &bank,
            d_rel: 1,
            ext: 2,
        });
        let unscaled = params.score_row(&q, &k, 0, 1);

        let tau = [1.0f32, 2.5];
        params.tau = Some(&tau);
        let scaled = params.score_row(&q, &k, 0, 1);

        for (a, b) in unscaled.iter().zip(&scaled) {
            assert!((a * 2.5 - b).abs() < 1e-6, "{a} * 2.5 vs {b}");
        }
    }

    /// `tau` is identically 1 below the floor, and never fires for a
    /// non-positive floor.
    #[test]
    fn log_length_tau_is_one_below_the_floor() {
        for pos in 0..128 {
            assert!((log_length_tau(pos, 128.0, 0.1) - 1.0).abs() < f32::EPSILON);
        }
        // pos = 128 => n = 129 > 128 => the branch fires.
        assert!(log_length_tau(128, 128.0, 0.1) > 1.0);
        assert!((log_length_tau(1_000_000, 0.0, 0.1) - 1.0).abs() < f32::EPSILON);
    }

    /// The notes' claim, checked: per-head norm is `rms_norm` with
    /// `rows = seq_len * num_heads`, `dim = head_dim`, one shared weight.
    #[test]
    fn per_head_rms_norm_normalizes_each_head_slice_independently() {
        let head_dim = 4;
        let num_heads = 2;
        let seq_len = 2;
        // Head 0 is all 2.0, head 1 is all 6.0: independent normalization
        // takes both to 1.0, a joint one would not.
        let mut x = Vec::new();
        for _ in 0..seq_len {
            x.extend(std::iter::repeat_n(2.0f32, head_dim));
            x.extend(std::iter::repeat_n(6.0f32, head_dim));
        }
        let weight = vec![1.0f32; head_dim];
        let out = per_head_rms_norm(&x, &weight, seq_len, num_heads, head_dim, 1e-6);
        for v in &out {
            assert!((v - 1.0).abs() < 1e-3, "got {v}");
        }
        assert_eq!(
            out,
            crate::rms_norm(&x, &weight, seq_len * num_heads, head_dim, 1e-6),
            "must be exactly rms_norm(rows = seq_len * num_heads, dim = head_dim)"
        );
    }
}
