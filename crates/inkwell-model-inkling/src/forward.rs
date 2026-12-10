//! Inkling relative attention, shortconv, and dense/shared/routed FFN execution.

use super::speculative;
#[cfg(any(test, feature = "experimental-grouped-prefill"))]
#[path = "grouped_prefill.rs"]
mod grouped_prefill;
use super::{
    AttentionParams, ComputeBackend, DeviceHandle, ExpertGpuCache, FfnPart, FfnSlot, GgufError,
    InklingConfig, InklingState, InklingTrace, InklingWeights, LayerWeights, Mat,
    RelativePositionBias, RoutingDecision, apply_mat, resolve_quant,
};
#[cfg(any(test, feature = "experimental-grouped-prefill"))]
pub(super) use grouped_prefill::grouped_moe_ffn;

use super::routing::{
    dump_route_line, measure_route_recall, predict_route, record_lookahead_recall, route_dump,
    route_from_logits, route_normed_with, sigmoid,
};

/// One forward pass, shared by the fully-resident and the streaming paths.
///
/// The only difference between them is where `weights` gets its numbers from;
/// every arithmetic step below is identical, which is what lets the tiny
/// model's oracle fixtures also police the real-file path.
#[allow(clippy::too_many_lines)] // one transformer block, kept in the order it executes
#[allow(clippy::many_single_char_names)] // d/h/kv/hd/q/k/v are the architecture notes' symbols
#[allow(clippy::too_many_arguments)] // weights source + device cache + trace
pub(crate) fn forward_impl<B: ComputeBackend, W: InklingWeights, T: InklingTrace + ?Sized>(
    cfg: &InklingConfig,
    weights: &mut W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    state: &mut InklingState,
    token_ids: &[u32],
    want_rows: usize,
    trace: &mut T,
) -> Result<Vec<Vec<f32>>, GgufError> {
    assert!(!token_ids.is_empty(), "forward needs at least one token");
    assert!(
        want_rows >= 1,
        "a forward returns at least one row of logits"
    );
    let d = cfg.hidden_dim;
    let s_len = token_ids.len();
    let pos0 = state.pos;
    // Route-recall measurement, decode only: with more than one position in
    // flight the two lookahead points would have to be evaluated per row,
    // and a prefetcher built on this would have nothing to overlap anyway.
    let measure_recall = s_len == 1 && measure_route_recall();
    // Route recording (`INKWELL_DUMP_ROUTES`), decode only for the same
    // reason: the replay question is about one position at a time. Recording
    // only — the dumped route is the one the layer is about to take anyway.
    let dump_sink = if s_len == 1 { route_dump() } else { None };

    // The device-cache residency mirror the background route predictor
    // reads, taken once per forward while `cache` is still free of borrows.
    // [`None`] in every case that keeps the prediction on this thread: no
    // reader attached, prefill, or measurement mode — where the prediction
    // has to be inline because the score below is taken against the very
    // same stored prediction, in the same layer, on this thread.
    // No `s_len == 1` gate any more. It used to be one, which made a
    // multi-row forward pay for the routed reads the prefetcher hides at
    // decode: measured on this file, ~84% of a 1-row forward's routed-expert
    // reads are served out of the landing area, and none of a 2-row one's
    // were. `predict_route_params` routes every row and unions the result,
    // so the reader warms the set the whole forward will ask for.
    let residency = (weights.prefetch_enabled() && !measure_recall).then(|| cache.residency_view());

    // The shortconv rewind tape, armed only by a speculative verify step
    // (`speculative::SpeculativeDecoder`). A local, not a field, so recording
    // it never borrows `state` twice; it is handed back at the end.
    let mut rewind = state
        .rewind_armed
        .then(|| speculative::ConvRewind::new(cfg.num_layers, pos0, s_len));

    // Embedding, then `token_embd_norm` — an RMSNorm on the embedding row
    // itself, before layer 0's `attn_norm` (open question O8).
    let mut x = vec![0.0f32; s_len * d];
    inkwell_telemetry::attrib::set_layer(-1);
    {
        let _span = inkwell_telemetry::attrib::span("embed");
        for (s, &id) in token_ids.iter().enumerate() {
            let row = weights.embed_row(id)?;
            trace.record(-1, "embed_raw", s, &row);
            let normed = inkwell_core::rms_norm(&row, weights.token_embd_norm(), 1, d, cfg.rms_eps);
            trace.record(-1, "embed_out", s, &normed);
            x[s * d..(s + 1) * d].copy_from_slice(&normed);
        }
    }

    for layer in 0..cfg.num_layers {
        inkwell_telemetry::attrib::set_layer(i32::try_from(layer).unwrap_or(-1));
        {
            let _span = inkwell_telemetry::attrib::span("load_layer");
            weights.load_layer(layer)?;
        }
        let _layer_span = inkwell_telemetry::attrib::span("layer");
        let w = weights.layer();
        let (h, kv, hd) = (w.num_heads, w.num_kv_heads, cfg.head_dim);
        let (qdim, kvdim) = (h * hd, kv * hd);
        let local = cfg.is_local(layer);

        // Prediction point 1 (early): `x` is still the layer-entry residual —
        // nothing of this layer has been dispatched. Running this layer's own
        // `ffn_norm` + router here is the earliest moment a speculative read
        // of its routed experts could start, and the whole attention block is
        // then free to overlap with it.
        if measure_recall && cfg.is_sparse(layer) {
            if let Some(predicted) = predict_route(cfg, w, &x) {
                state.lookahead_early[layer] = predicted;
            }
        }

        // K3 item 3, the same prediction point put to work: the predicted
        // route is handed to the background reader here, so its disk reads
        // run *while* this layer's attention block is on the GPU instead of
        // starting after it. Cache warm only — `moe_ffn` below still routes
        // on the real router's output, and a mispredicted expert is read
        // synchronously exactly as it is today, so a wrong prediction costs
        // bandwidth and never a different token.
        //
        // The router matvec this costs (~1 M MACs per sparse layer) and the
        // per-slice location lookups behind the queueing measured 41 ms of a
        // 610 ms token — pure CPU, in front of everything. So the *handoff*
        // is what happens here: a copy of the 16 KB layer-entry row into a
        // bounded queue, and the predictor thread does the rest while this
        // thread goes straight into attention. `moe_prefetch` therefore now
        // spans the handoff only, which is the point.
        //
        // Measurement mode keeps the old inline shape: the recall harness
        // scores this layer's stored prediction against the route its real
        // router takes a few dozen lines below, and a prediction still in
        // flight would score as a miss that never happened.
        if cfg.is_sparse(layer) {
            if let Some(residency) = &residency {
                let _span = inkwell_telemetry::attrib::span("moe_prefetch");
                weights.queue_route_prediction(layer, &x, residency);
            } else if measure_recall && weights.prefetch_enabled() {
                let _span = inkwell_telemetry::attrib::span("moe_prefetch");
                if let Some(predicted) = predict_route(cfg, w, &x) {
                    weights.prefetch_routed(layer, &predicted, cache);
                }
            }
        }

        let normed = {
            let _span = inkwell_telemetry::attrib::span("attn_norm");
            inkwell_core::rms_norm(&x, &w.attn_norm, s_len, d, cfg.rms_eps)
        };
        for s in 0..s_len {
            trace.record(
                i32::try_from(layer).unwrap_or(-1),
                "attn_norm",
                s,
                &normed[s * d..(s + 1) * d],
            );
        }
        let li = i32::try_from(layer).unwrap_or(-1);

        // Q, K, V and the fifth projection R. R is unlike Q/K in every way
        // downstream — neither short-conved nor RMS-normed, head-major
        // `[H, d_rel]` output (O3) — but it multiplies the *same* `normed`
        // row, so it belongs in the same dispatch group.
        //
        // The reads still land on their own spans (`attn_rproj` owns R's
        // miss), and all four dispatches land on `attn_qkv`.
        let (mut q, mut k, mut v, rr) = {
            let handles = {
                let _span = inkwell_telemetry::attrib::span("attn_qkv");
                let qkv: Option<Vec<DeviceHandle>> = [&w.wq, &w.wk, &w.wv]
                    .into_iter()
                    .map(|m| resolve_quant(weights, backend, cache, m))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .collect();
                qkv
            };
            let r_handle = {
                let _span = inkwell_telemetry::attrib::span("attn_rproj");
                resolve_quant(weights, backend, cache, &w.wr)?
            };
            let _span = inkwell_telemetry::attrib::span("attn_qkv");
            if let (Some(mut group), Some(r)) = (handles, r_handle) {
                group.push(r);
                let mut outs = backend
                    .attn_projections(&group, &normed, s_len, d)
                    .map_err(|e| GgufError::Io(std::io::Error::other(e.to_string())))?;
                let rr = outs.pop().expect("attn_projections returns 4 outputs");
                let v = outs.pop().expect("attn_projections returns 4 outputs");
                let k = outs.pop().expect("attn_projections returns 4 outputs");
                let q = outs.pop().expect("attn_projections returns 4 outputs");
                (q, k, v, rr)
            } else {
                // The tiny oracle model hands out `Mat::F32`, which has no
                // device residency and no group to form.
                (
                    apply_mat(weights, backend, cache, &w.wq, &normed, s_len, d, qdim)?,
                    apply_mat(weights, backend, cache, &w.wk, &normed, s_len, d, kvdim)?,
                    apply_mat(weights, backend, cache, &w.wv, &normed, s_len, d, kvdim)?,
                    apply_mat(
                        weights,
                        backend,
                        cache,
                        &w.wr,
                        &normed,
                        s_len,
                        d,
                        h * cfg.d_rel,
                    )?,
                )
            }
        };
        for s in 0..s_len {
            trace.record(li, "q_proj", s, &q[s * qdim..(s + 1) * qdim]);
            trace.record(li, "k_proj", s, &k[s * kvdim..(s + 1) * kvdim]);
            trace.record(li, "v_proj", s, &v[s * kvdim..(s + 1) * kvdim]);
            trace.record(
                li,
                "r_proj",
                s,
                &rr[s * h * cfg.d_rel..(s + 1) * h * cfg.d_rel],
            );
        }

        // Shortconv on K and V, *between* projection and QK-norm.
        let sconv_span = inkwell_telemetry::attrib::span("attn_shortconv_kv");
        if let Some(rw) = &mut rewind {
            rw.tape(speculative::ConvSlot::K, layer, &state.conv_k[layer], &k);
            rw.tape(speculative::ConvSlot::V, layer, &state.conv_v[layer], &v);
        }
        let mut k_conv = vec![0.0f32; k.len()];
        let mut v_conv = vec![0.0f32; v.len()];
        inkwell_core::shortconv_prefill(
            &w.conv_k,
            &mut state.conv_k[layer],
            &k,
            s_len,
            &mut k_conv,
        );
        inkwell_core::shortconv_prefill(
            &w.conv_v,
            &mut state.conv_v[layer],
            &v,
            s_len,
            &mut v_conv,
        );
        k = k_conv;
        v = v_conv;
        drop(sconv_span);
        for s in 0..s_len {
            trace.record(li, "k_sconv", s, &k[s * kvdim..(s + 1) * kvdim]);
            trace.record(li, "v_sconv", s, &v[s * kvdim..(s + 1) * kvdim]);
        }

        // Per-head RMSNorm over `head_dim` — and therefore a `1/head_dim`
        // score scale below, not `1/sqrt(head_dim)`.
        {
            let _span = inkwell_telemetry::attrib::span("attn_qknorm");
            q = inkwell_core::per_head_rms_norm(&q, &w.q_norm, s_len, h, hd, cfg.rms_eps);
            k = inkwell_core::per_head_rms_norm(&k, &w.k_norm, s_len, kv, hd, cfg.rms_eps);
        }
        for s in 0..s_len {
            trace.record(li, "q_qknorm", s, &q[s * qdim..(s + 1) * qdim]);
            trace.record(li, "k_qknorm", s, &k[s * kvdim..(s + 1) * kvdim]);
        }

        // The cache holds post-conv, post-norm K/V, so it and the conv
        // state advance in lockstep.
        {
            let _span = inkwell_telemetry::attrib::span("attn_kv_append");
            state.k[layer].extend_from_slice(&k);
            state.v[layer].extend_from_slice(&v);
        }
        let kv_len = pos0 + s_len;

        let tau: Vec<f32> = (0..s_len)
            .map(|s| {
                if local {
                    1.0
                } else {
                    inkwell_core::log_length_tau(
                        pos0 + s,
                        cfg.log_scaling_n_floor,
                        cfg.log_scaling_alpha,
                    )
                }
            })
            .collect();

        #[allow(clippy::cast_precision_loss)] // head_dim is a small tensor dimension
        let params = AttentionParams {
            q_len: s_len,
            kv_len,
            start_pos: pos0,
            num_heads: h,
            num_kv_heads: kv,
            head_dim: hd,
            window: if local {
                Some(cfg.sliding_window)
            } else {
                None
            },
            scale: 1.0 / hd as f32,
            rel: Some(RelativePositionBias {
                coeffs: &rr,
                bank: &w.rel_bank,
                d_rel: cfg.d_rel,
                ext: w.extent,
            }),
            tau: Some(&tau),
        };
        if trace.wants_attention_detail() {
            for head in 0..h {
                for s in 0..s_len {
                    let rl = params
                        .rel
                        .as_ref()
                        .expect("rel is Some")
                        .mixed_row(s, head, h);
                    trace.record(li, "rl", head * s_len + s, &rl);
                    trace.record(li, "tau", head * s_len + s, &tau[s..=s]);
                    trace.record(
                        li,
                        "scores",
                        head * s_len + s,
                        &params.score_row(&q, &state.k[layer], head, s),
                    );
                    trace.record(
                        li,
                        "attn_probs",
                        head * s_len + s,
                        &params.probs_row(&q, &state.k[layer], head, s),
                    );
                }
            }
        }
        let ctx = {
            let _span = inkwell_telemetry::attrib::span("attn_scores");
            inkwell_core::self_attention(&q, &state.k[layer], &state.v[layer], &params)
        };
        for s in 0..s_len {
            trace.record(li, "attn_ctx", s, &ctx[s * qdim..(s + 1) * qdim]);
        }

        let o_proj = {
            let _span = inkwell_telemetry::attrib::span("attn_oproj");
            apply_mat(weights, backend, cache, &w.wo, &ctx, s_len, qdim, d)?
        };
        for s in 0..s_len {
            trace.record(li, "attn_oproj", s, &o_proj[s * d..(s + 1) * d]);
        }
        // `shortconv_attn` sits between `o_proj` and the residual add, not
        // inside the attention block.
        let asc_span = inkwell_telemetry::attrib::span("attn_sconv_residual");
        if let Some(rw) = &mut rewind {
            rw.tape(
                speculative::ConvSlot::Attn,
                layer,
                &state.conv_attn[layer],
                &o_proj,
            );
        }
        let mut attn_out = vec![0.0f32; o_proj.len()];
        inkwell_core::shortconv_prefill(
            &w.conv_attn,
            &mut state.conv_attn[layer],
            &o_proj,
            s_len,
            &mut attn_out,
        );
        for s in 0..s_len {
            trace.record(li, "attn_sconv", s, &attn_out[s * d..(s + 1) * d]);
        }
        for (dst, src) in x.iter_mut().zip(&attn_out) {
            *dst += src;
        }
        drop(asc_span);
        for s in 0..s_len {
            trace.record(li, "x_after_attn", s, &x[s * d..(s + 1) * d]);
        }

        // Prediction point 2 (late): `x` is now this layer's post-attention
        // residual, which is exactly this layer's own router input before the
        // norm — predicting *this* layer from it would score a meaningless
        // 100%. It is aimed a layer ahead instead: layer L+1's route, missing
        // only layer L's FFN term.
        if measure_recall && layer + 1 < cfg.num_layers && cfg.is_sparse(layer + 1) {
            if let Some(predicted) = weights
                .peek_layer(layer + 1)
                .and_then(|next| predict_route(cfg, next, &x))
            {
                state.lookahead_late[layer + 1] = predicted;
            }
        }

        // The same point put to work, and the reason it is worth predicting a
        // layer ahead at all: the early round at layer L+1's own entry has
        // only L+1's attention to overlap with, which M6-M8 shrank to ~0.4 ms
        // a layer, while the reads it starts were leaving the demand path
        // blocked ~75 ms a token. Issued here, L+1's reads get the rest of
        // layer L — its routed reads and its whole FFN — plus L+1's attention
        // before anything asks for them.
        //
        // Additional to the early round, not a replacement: this residual is
        // missing layer L's FFN term (75.8% recall) where the early one is
        // missing L+1's attention term (83%), they miss different experts, and
        // the reader reads a key both predict exactly once.
        //
        // Not under `measure_recall`: measurement mode keeps every prediction
        // inline and scored, and `residency` is `None` there anyway.
        if layer + 1 < cfg.num_layers && cfg.is_sparse(layer + 1) {
            if let Some(residency) = &residency {
                let _span = inkwell_telemetry::attrib::span("moe_prefetch_lookahead");
                weights.queue_lookahead_prediction(layer, &x, residency);
            }
        }

        let ffn_in = {
            let _span = inkwell_telemetry::attrib::span("ffn_norm");
            inkwell_core::rms_norm(&x, &w.ffn_norm, s_len, d, cfg.rms_eps)
        };

        // Both variants' predictions for this layer are scored against the
        // route its real router is about to take. `route_normed_with` is the
        // same call `moe_ffn` makes on the same input, so this is the actual
        // route and not a re-derivation of it; the repeated router matmul is
        // paid only under the measurement flag.
        if (measure_recall || dump_sink.is_some()) && cfg.is_sparse(layer) {
            let actual = route_normed_with(cfg, w, &ffn_in).routed_experts;
            if measure_recall {
                record_lookahead_recall(state, layer, &actual);
            }
            if let Some(sink) = dump_sink {
                dump_route_line(sink, cache, pos0, layer, &actual);
            }
        }
        for s in 0..s_len {
            trace.record(li, "ffn_norm", s, &ffn_in[s * d..(s + 1) * d]);
        }

        #[cfg(feature = "experimental-grouped-prefill")]
        let grouped = cfg.is_sparse(layer) && s_len > 1;
        #[cfg(not(feature = "experimental-grouped-prefill"))]
        let grouped = false;
        let mut ffn_out = vec![0.0f32; s_len * d];
        #[cfg(feature = "experimental-grouped-prefill")]
        if grouped {
            ffn_out = grouped_moe_ffn(cfg, w, weights, backend, cache, layer, &ffn_in, trace)?;
        }
        for s in 0..s_len {
            if grouped {
                trace.record(li, "ffn_out", s, &ffn_out[s * d..(s + 1) * d]);
                continue;
            }
            let row = &ffn_in[s * d..(s + 1) * d];
            let out = if cfg.is_sparse(layer) {
                moe_ffn(cfg, w, weights, backend, cache, layer, row, s, trace)?
            } else {
                dense_ffn(cfg, weights, backend, cache, layer, row, w.gscale)?
            };
            trace.record(li, "ffn_out", s, &out);
            ffn_out[s * d..(s + 1) * d].copy_from_slice(&out);
        }

        let msc_span = inkwell_telemetry::attrib::span("mlp_sconv_residual");
        if let Some(rw) = &mut rewind {
            rw.tape(
                speculative::ConvSlot::Mlp,
                layer,
                &state.conv_mlp[layer],
                &ffn_out,
            );
        }
        let mut mlp_conv = vec![0.0f32; ffn_out.len()];
        inkwell_core::shortconv_prefill(
            &w.conv_mlp,
            &mut state.conv_mlp[layer],
            &ffn_out,
            s_len,
            &mut mlp_conv,
        );
        for s in 0..s_len {
            trace.record(li, "mlp_sconv", s, &mlp_conv[s * d..(s + 1) * d]);
        }
        for (dst, src) in x.iter_mut().zip(&mlp_conv) {
            *dst += src;
        }
        drop(msc_span);
        for s in 0..s_len {
            trace.record(li, "x_after_ffn", s, &x[s * d..(s + 1) * d]);
        }

        // Everything this layer resolved is pinned in the device cache until
        // it is unpinned, and a pinned entry cannot be evicted. Unpinning per
        // *layer* rather than per token is what keeps the peak bounded: a
        // token touches ~5.3 GB of weights on the real model, a layer ~130 MB,
        // and only the latter has to fit under the budget at once.
        {
            let _span = inkwell_telemetry::attrib::span("unpin");
            cache.unpin_all();
        }
    }
    inkwell_telemetry::attrib::set_layer(-1);

    state.pos += s_len;
    state.rewind = rewind;

    // The trailing `want_rows` positions, normed row by row and then sent
    // through the output head as one `[rows, hidden]` block. `want_rows == 1`
    // is the ordinary forward and reduces to exactly what it always did.
    let want = want_rows.min(s_len);
    let first = s_len - want;
    let mut scaled = vec![0.0f32; want * d];
    for s in first..s_len {
        let row = &x[s * d..(s + 1) * d];
        let final_norm = {
            let _span = inkwell_telemetry::attrib::span("final_norm");
            inkwell_core::rms_norm(row, weights.output_norm(), 1, d, cfg.rms_eps)
        };
        trace.record(-1, "final_norm", s, &final_norm);
        // `logit_scale_denom` (`mup`) is a constant divisor on the hidden
        // state, not a position-dependent term — that is `tau`, and it lives
        // inside attention.
        let out = &mut scaled[(s - first) * d..(s - first + 1) * d];
        for (dst, v) in out.iter_mut().zip(&final_norm) {
            *dst = v / cfg.logit_scale_denom;
        }
        trace.record(-1, "final_mup", s, out);
    }
    let all = {
        let _span = inkwell_telemetry::attrib::span("output_head");
        weights.output_logits(backend, cache, &scaled, want)?
    };
    let stride = all.len() / want;
    let mut rows = Vec::with_capacity(want);
    for (i, chunk) in all.chunks_exact(stride).enumerate() {
        let mut logits = chunk.to_vec();
        logits.truncate(cfg.unpadded_vocab_size);
        trace.record(-1, "logits", first + i, &logits);
        rows.push(logits);
    }
    Ok(rows)
}

/// `down(silu(gate(x)) * up(x))`, then the layer's `ffn_gscale`.
///
/// The three matrices are fetched one at a time and dropped as soon as they
/// have been used: on the real model each is 268 MB as `f32`.
#[allow(clippy::too_many_arguments)] // weights source + device cache
fn dense_ffn<B: ComputeBackend, W: InklingWeights>(
    cfg: &InklingConfig,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    x: &[f32],
    gscale: f32,
) -> Result<Vec<f32>, GgufError> {
    let _span = inkwell_telemetry::attrib::span("dense_ffn");
    let (d, i_dim) = (cfg.hidden_dim, cfg.dense_ffn_dim);
    let gate = {
        let m = weights.ffn_mat(layer, FfnPart::Gate, FfnSlot::Dense)?;
        apply_mat(weights, backend, cache, &m, x, 1, d, i_dim)?
    };
    let up = {
        let m = weights.ffn_mat(layer, FfnPart::Up, FfnSlot::Dense)?;
        apply_mat(weights, backend, cache, &m, x, 1, d, i_dim)?
    };
    let act = inkwell_core::swiglu(&gate, &up);
    let mut out = {
        let m = weights.ffn_mat(layer, FfnPart::Down, FfnSlot::Dense)?;
        apply_mat(weights, backend, cache, &m, &act, 1, i_dim, d)?
    };
    for v in &mut out {
        *v *= gscale;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)] // weights source + trace context
#[allow(clippy::many_single_char_names)] // d/x/g/u/o mirror the expert-body formula
pub(super) fn moe_ffn<B: ComputeBackend, W: InklingWeights, T: InklingTrace + ?Sized>(
    cfg: &InklingConfig,
    w: &LayerWeights,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    x: &[f32],
    token: usize,
    trace: &mut T,
) -> Result<Vec<f32>, GgufError> {
    let li = i32::try_from(layer).unwrap_or(-1);
    let device_logits = {
        let _span = inkwell_telemetry::attrib::span("router");
        device_router_logits(w, backend, cache, layer, x)?
    };
    let decision = route_for_ffn(cfg, w, x, li, token, trace, device_logits.as_deref());
    moe_ffn_decision(
        cfg, weights, backend, cache, layer, x, token, trace, &decision,
    )
}

#[allow(clippy::too_many_arguments)]
fn moe_ffn_decision<B: ComputeBackend, W: InklingWeights, T: InklingTrace + ?Sized>(
    cfg: &InklingConfig,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    x: &[f32],
    token: usize,
    trace: &mut T,
    decision: &RoutingDecision,
) -> Result<Vec<f32>, GgufError> {
    let d = cfg.hidden_dim;
    let li = i32::try_from(layer).unwrap_or(-1);
    // One command buffer for every routed expert's gate/up/SwiGLU/down and
    // their weighted sum, when the backend can fuse this layer's format
    // triple; otherwise the per-expert body below, which is 12 command
    // buffers and 8 host round trips per expert.
    let routed_span = inkwell_telemetry::attrib::span("moe_routed");
    let routed = if let Some(routed) =
        fused_routed_experts(cfg, weights, backend, cache, layer, x, decision)?
    {
        routed
    } else {
        let mut routed = vec![0.0f32; d];
        for (slot, &e) in decision.routed_experts.iter().enumerate() {
            let out = expert_body(
                cfg,
                weights,
                backend,
                cache,
                layer,
                FfnSlot::Routed(e as usize),
                x,
            )?;
            let weight = decision.routed_weights[slot];
            for (dst, src) in routed.iter_mut().zip(&out) {
                *dst += weight * src;
            }
        }
        routed
    };
    drop(routed_span);
    trace.record(li, "moe_routed", token, &routed);

    shared_ffn(cfg, weights, backend, cache, layer, x, decision, routed)
}

/// Preserve the fused-versus-fallback shared reduction in both schedules.
#[allow(clippy::too_many_arguments)]
fn shared_ffn<B: ComputeBackend, W: InklingWeights>(
    cfg: &InklingConfig,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    x: &[f32],
    decision: &RoutingDecision,
    routed: Vec<f32>,
) -> Result<Vec<f32>, GgufError> {
    // Shared experts are added on top of the routed sum with their own
    // weights out of the same gate — not unit-weighted, not a fixed add-on.
    // They are just more (gate, up, down) triples with their own weights, so
    // they go through the same fused path, which since the grouped K-quant
    // kernels accepts their format triples too.
    let _shared_span = inkwell_telemetry::attrib::span("moe_shared");
    let shared_slots: Vec<FfnSlot> = (0..decision.shared_weights.len())
        .map(FfnSlot::Shared)
        .collect();
    let mut out = routed;
    if let Some(shared) = fused_expert_group(
        cfg,
        weights,
        backend,
        cache,
        layer,
        x,
        &shared_slots,
        &decision.shared_weights,
    )? {
        for (dst, src) in out.iter_mut().zip(&shared) {
            *dst += src;
        }
        return Ok(out);
    }
    for (j, &weight) in decision.shared_weights.iter().enumerate() {
        let o = expert_body(cfg, weights, backend, cache, layer, FfnSlot::Shared(j), x)?;
        for (dst, src) in out.iter_mut().zip(&o) {
            *dst += weight * src;
        }
    }
    Ok(out)
}

/// The routed experts' whole body — gate, up, `SwiGLU`, down and the
/// router-weighted sum — in one command buffer, or `Ok(None)` if this layer's
/// format triple has no fused kernel.
///
/// Thin wrapper over [`fused_expert_group`]: the routed experts of one layer
/// all live in the same three `ffn_*_exps` tensors, so they share a format
/// triple by construction.
#[allow(clippy::too_many_arguments)] // weights source + device cache + routing
fn fused_routed_experts<B: ComputeBackend, W: InklingWeights>(
    cfg: &InklingConfig,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    x: &[f32],
    decision: &RoutingDecision,
) -> Result<Option<Vec<f32>>, GgufError> {
    let slots: Vec<FfnSlot> = decision
        .routed_experts
        .iter()
        .map(|&e| FfnSlot::Routed(e as usize))
        .collect();
    fused_expert_group(
        cfg,
        weights,
        backend,
        cache,
        layer,
        x,
        &slots,
        &decision.routed_weights,
    )
}

/// `sum_i w_i * down_i(silu(gate_i(x)) * up_i(x))` for a group of experts
/// that share a `(gate, up, down)` quantization triple, issued as a single
/// GPU command buffer by [`ComputeBackend::moe_experts_fused_weighted`].
///
/// `Ok(None)` — caller must fall back to [`expert_body`] per expert — when:
/// the group is empty; any matrix is a [`Mat::F32`] (the tiny oracle model,
/// which has no device residency to fuse); the experts disagree on format;
/// the backend has no fused kernel for the triple
/// ([`ComputeBackend::moe_experts_fused_eligible_format`]); or the backend
/// declines the call. Nothing here is Inkling-specific beyond the tensor
/// names: the joint routed+shared normalization is already baked into
/// `expert_weights` by [`route_normed_with`], and the fused call takes
/// arbitrary weights.
///
/// On the real UD-IQ1_S file this covers all 40 `MoE` layers' routed experts
/// (`IQ1_S`/`IQ1_S`/`IQ3_XXS` × 27, `IQ2_XXS`/`IQ2_XXS`/`IQ3_XXS` × 11,
/// `IQ2_XXS`/`IQ2_XXS`/`IQ4_XS` × 2) and, since the grouped K-quant
/// kernels, all 40 layers' 2 shared experts as well
/// (`Q5_K`/`Q5_K`/`Q6_K` × 39, `Q6_K`/`Q6_K`/`Q8_0` × 1).
#[allow(clippy::too_many_arguments)] // weights source + device cache + group
fn fused_expert_group<B: ComputeBackend, W: InklingWeights>(
    cfg: &InklingConfig,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    x: &[f32],
    slots: &[FfnSlot],
    expert_weights: &[f32],
) -> Result<Option<Vec<f32>>, GgufError> {
    if slots.is_empty() || slots.len() != expert_weights.len() {
        return Ok(None);
    }
    let mats: Vec<(Mat, Mat, Mat)> = slots
        .iter()
        .map(|&slot| {
            Ok((
                weights.ffn_mat(layer, FfnPart::Gate, slot)?,
                weights.ffn_mat(layer, FfnPart::Up, slot)?,
                weights.ffn_mat(layer, FfnPart::Down, slot)?,
            ))
        })
        .collect::<Result<_, GgufError>>()?;
    // Formats first, before a single byte is read: an ineligible layer must
    // cost nothing beyond three index lookups per expert.
    let quant_type = |m: &Mat| match m {
        Mat::Quant { ggml_type, .. } => Some(*ggml_type),
        Mat::F32(_) => None,
    };
    let Some(triple) = mats
        .first()
        .and_then(|(g, u, dn)| Some((quant_type(g)?, quant_type(u)?, quant_type(dn)?)))
    else {
        return Ok(None);
    };
    if !backend.moe_experts_fused_eligible_format(triple.0, triple.1, triple.2)
        || mats.iter().any(|(g, u, dn)| {
            (quant_type(g), quant_type(u), quant_type(dn))
                != (Some(triple.0), Some(triple.1), Some(triple.2))
        })
    {
        return Ok(None);
    }
    let mut handles: Vec<(DeviceHandle, DeviceHandle, DeviceHandle)> =
        Vec::with_capacity(mats.len());
    for (gate, up, down) in &mats {
        let (Some(gate), Some(up), Some(down)) = (
            resolve_quant(weights, backend, cache, gate)?,
            resolve_quant(weights, backend, cache, up)?,
            resolve_quant(weights, backend, cache, down)?,
        ) else {
            return Ok(None);
        };
        handles.push((gate, up, down));
    }
    backend
        .moe_experts_fused_weighted(
            &handles,
            expert_weights,
            x,
            cfg.hidden_dim,
            cfg.expert_ffn_dim,
            cfg.hidden_dim,
        )
        .map_err(|e| GgufError::Io(std::io::Error::other(e.to_string())))
}

/// One expert's `down(silu(gate(x)) * up(x))`, with each matrix fetched and
/// dropped in turn so only one is resident at a time.
#[allow(clippy::many_single_char_names)] // d/x/g/u/m mirror the expert-body formula
fn expert_body<B: ComputeBackend, W: InklingWeights>(
    cfg: &InklingConfig,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    slot: FfnSlot,
    x: &[f32],
) -> Result<Vec<f32>, GgufError> {
    let (d, i_dim) = (cfg.hidden_dim, cfg.expert_ffn_dim);
    let g = {
        let m = weights.ffn_mat(layer, FfnPart::Gate, slot)?;
        apply_mat(weights, backend, cache, &m, x, 1, d, i_dim)?
    };
    let u = {
        let m = weights.ffn_mat(layer, FfnPart::Up, slot)?;
        apply_mat(weights, backend, cache, &m, x, 1, d, i_dim)?
    };
    let act = inkwell_core::swiglu(&g, &u);
    let m = weights.ffn_mat(layer, FfnPart::Down, slot)?;
    apply_mat(weights, backend, cache, &m, &act, 1, i_dim, d)
}

/// Keep routing arithmetic and trace tags identical across FFN schedules.
/// The router's gate logits from the backend's
/// [`ComputeBackend::matvec_exact`], or `None` where the backend has none and
/// the host sums them. Bit-identical either way, so the routing decision is
/// too. The router matrix is uploaded once per layer and kept in `cache` as a
/// resident entry, never evicted.
fn device_router_logits<B: ComputeBackend>(
    w: &LayerWeights,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    x: &[f32],
) -> Result<Option<Vec<f32>>, GgufError> {
    if !backend.matvec_exact_enabled() {
        return Ok(None);
    }
    let to_io = |e: inkwell_core::BackendError| GgufError::Io(std::io::Error::other(e.to_string()));
    // `usize::MAX` keeps the key clear of every real tensor slice.
    let key = (format!("blk.{layer}.ffn_gate_inp.weight"), usize::MAX);
    let handle = if let Some(handle) = cache.get(&key) {
        handle
    } else {
        let bytes: Vec<u8> = w.router.iter().flat_map(|v| v.to_le_bytes()).collect();
        let element_count = u64::try_from(w.router.len()).unwrap_or(u64::MAX);
        cache.mark_resident([key.clone()]);
        cache
            .insert(
                backend,
                &key,
                inkwell_gguf::GgmlType::F32,
                &bytes,
                element_count,
            )
            .map_err(to_io)?
    };
    backend.matvec_exact(handle, x).map(Some).map_err(to_io)
}

fn route_for_ffn<T: InklingTrace + ?Sized>(
    cfg: &InklingConfig,
    w: &LayerWeights,
    x: &[f32],
    li: i32,
    token: usize,
    trace: &mut T,
    device_logits: Option<&[f32]>,
) -> RoutingDecision {
    let d = cfg.hidden_dim;
    if trace.wants_router_detail() {
        // Recompute the gate logits for the trace only. `route_normed_with`
        // repeats this matmul; keeping it behind the trace flag means the
        // routing rule still lives in exactly one place, without paying for
        // a second 258-row matmul on every token of a real run.
        let logits: Vec<f32> = (0..cfg.num_experts + cfg.shared_experts)
            .map(|e| {
                let row = &w.router[e * d..(e + 1) * d];
                x.iter().zip(row).map(|(a, b)| a * b).sum()
            })
            .collect();
        trace.record(li, "router_logits", token, &logits);
        let choice: Vec<f32> = (0..cfg.num_experts)
            .map(|e| sigmoid(logits[e]) + w.router_bias[e])
            .collect();
        trace.record(li, "router_choice", token, &choice);
    }

    let decision = if let Some(logits) = device_logits {
        route_from_logits(cfg, &w.router_bias, w.gscale, logits)
    } else {
        let _span = inkwell_telemetry::attrib::span("router");
        route_normed_with(cfg, w, x)
    };
    #[allow(clippy::cast_precision_loss)] // expert ids are small
    let idx_as_f32: Vec<f32> = decision.routed_experts.iter().map(|&e| e as f32).collect();
    trace.record(li, "router_idx", token, &idx_as_f32);
    let mut all_w = decision.routed_weights.clone();
    all_w.extend_from_slice(&decision.shared_weights);
    trace.record(li, "router_w", token, &all_w);

    decision
}
