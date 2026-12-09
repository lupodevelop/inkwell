//! Fused expert dispatch and format eligibility.

use super::{
    BackendError, DeviceHandle, MetalBackend, PendingMoeState, ROWS_PER_SIMDGROUP, gpu,
    simdgroups_for,
};
use objc2_metal::MTLComputePipelineState;

pub(super) struct FusedExpertBuffers {
    output: gpu::Buffer<f32>,
    weighted: Option<gpu::Buffer<f32>>,
    expert_count: usize,
    output_dim: usize,
}

/// Outcome of the fused `MoE` expert path: either finished device buffers or
/// a deferred submission the caller must later wait on.
#[allow(clippy::too_many_lines)]
pub(super) enum MoeFusedOutcome {
    Ready(FusedExpertBuffers),
    Pending(inkwell_core::MoePending),
}

/// Runs up to 8 experts whose gate/up weights are `IQ2_XXS`/`IQ2_S`/`IQ1_S`
/// and whose down weights are `IQ3_XXS`/`IQ4_XS` in one command encoder: two
/// grouped GEMVs (gate and up share the input), one flat `SwiGLU`, and one
/// grouped down GEMV that binds the same flat `SwiGLU` buffer at eight
/// different byte offsets via the multix kernel.
///
/// `rows` repeats an unweighted group with bounded, reused scratch.
/// `input_per_expert` uses one input per virtual expert slot for `IQ1_S`
/// multi-token batches; weighted and deferred calls retain one shared input.
///
/// Returns `Ok(None)` when the experts are ineligible — a mismatched
/// format, shape, or expert count, or a `defer` request without `weights`,
/// which has no readback path — so the caller can fall back.
///
/// # Errors
///
/// Propagates `BackendError` from buffer setup and dispatch.
#[allow(clippy::too_many_arguments)]
// Gate, up, SwiGLU and down are encoded into one command buffer against
// one set of pooled buffers. Splitting the body would mean handing those
// buffers and their lifetimes across function boundaries for no gain.
#[allow(clippy::too_many_lines)]
pub(super) fn moe_experts_fused_grouped_iq2_iq3_device(
    backend: &mut MetalBackend,
    experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
    input: &[f32],
    input_dim: usize,
    intermediate_dim: usize,
    output_dim: usize,
    weights: Option<&[f32]>,
    defer: bool,
    rows: usize,
    input_per_expert: bool,
) -> Result<Option<MoeFusedOutcome>, BackendError> {
    // Deferred submission needs the weighted reducer's single output
    // buffer, so a defer request without weights cannot be served.
    if input_per_expert && (defer || weights.is_some()) {
        return Ok(None);
    }
    if !(1..=16).contains(&rows) || (rows > 1 && (defer || weights.is_some())) {
        return Ok(None);
    }
    if defer && weights.is_none() {
        return Ok(None);
    }
    if !(1..=8).contains(&experts.len())
        || input_dim
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(if input_per_expert { experts.len() } else { 1 }))
            != Some(input.len())
    {
        return Ok(None);
    }
    if weights.is_some_and(|weights| weights.len() != experts.len()) {
        return Ok(None);
    }
    let prep_start = std::time::Instant::now();
    let mut gate_weights = Vec::with_capacity(experts.len());
    let mut up_weights = Vec::with_capacity(experts.len());
    let mut down_weights = Vec::with_capacity(experts.len());
    let mut gate_format: Option<inkwell_gguf::GgmlType> = None;
    let mut down_format: Option<inkwell_gguf::GgmlType> = None;
    for &(gate, up, down) in experts {
        let Some((gate_type, gate_w, _)) = backend.quantized_buffers.get(&gate.0) else {
            return Ok(None);
        };
        let Some((up_type, up_w, _)) = backend.quantized_buffers.get(&up.0) else {
            return Ok(None);
        };
        let Some((down_type, down_w, _)) = backend.quantized_buffers.get(&down.0) else {
            return Ok(None);
        };
        // `down` may be IQ3_XXS or IQ4_XS; both have a fused multix kernel,
        // selected below. Every expert in one call must agree on the format.
        // `IQ1_S` gate/up (Inkling's dominant routed format) is always
        // paired with an `IQ3_XXS` down in practice; the `down` match below
        // does not special-case that pairing since `IQ3_XXS` is already
        // accepted for the `IQ2_XXS` combination.
        if !matches!(
            *gate_type,
            inkwell_gguf::GgmlType::Iq2Xxs
                | inkwell_gguf::GgmlType::Iq2S
                | inkwell_gguf::GgmlType::Iq1S
        ) || *up_type != *gate_type
            || gate_format.is_some_and(|first| first != *gate_type)
            || !matches!(
                *down_type,
                inkwell_gguf::GgmlType::Iq3Xxs | inkwell_gguf::GgmlType::Iq4Xs
            )
            || down_format.is_some_and(|first| first != *down_type)
            || MetalBackend::quantized_n(*gate_type, gate_w, input_dim) != Some(intermediate_dim)
            || MetalBackend::quantized_n(*up_type, up_w, input_dim) != Some(intermediate_dim)
            || MetalBackend::quantized_n(*down_type, down_w, intermediate_dim) != Some(output_dim)
        {
            return Ok(None);
        }
        if input_per_expert && *gate_type != inkwell_gguf::GgmlType::Iq1S {
            return Ok(None);
        }
        gate_format = Some(*gate_type);
        down_format = Some(*down_type);
        gate_weights.push(gate_w);
        up_weights.push(up_w);
        down_weights.push(down_w);
    }

    // Intermediates are pooled and released after the synchronous
    // `run_labeled` below; `output`/`weighted` escape to the caller inside
    // `FusedExpertBuffers` and are released there.
    let pool = &backend.buffer_pool;
    let input_buf = backend.gpu.buffer_pooled(pool, input);
    let gate_out: gpu::Buffer<f32> = backend
        .gpu
        .alloc_pooled(pool, experts.len() * intermediate_dim);
    let up_out: gpu::Buffer<f32> = backend
        .gpu
        .alloc_pooled(pool, experts.len() * intermediate_dim);
    let activated: gpu::Buffer<f32> = backend
        .gpu
        .alloc_pooled(pool, experts.len() * intermediate_dim);
    let output_len = experts
        .len()
        .checked_mul(output_dim)
        .and_then(|n| n.checked_mul(rows))
        .ok_or_else(|| BackendError::Compute("expert batch output shape overflows usize".into()))?;
    let output: gpu::Buffer<f32> = backend.gpu.alloc_pooled(pool, output_len);
    let input_dim_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(input_dim).map_err(|_| {
            BackendError::Compute("expert input dimension overflows u32".to_string())
        })?],
    );
    let intermediate_dim_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(intermediate_dim).map_err(|_| {
            BackendError::Compute("expert intermediate dimension overflows u32".to_string())
        })?],
    );
    let output_dim_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(output_dim).map_err(|_| {
            BackendError::Compute("expert output dimension overflows u32".to_string())
        })?],
    );
    let swiglu_total_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(experts.len() * intermediate_dim)
            .map_err(|_| BackendError::Compute("SwiGLU size overflows u32".to_string()))?],
    );
    let count_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(experts.len())
            .map_err(|_| BackendError::Compute("expert count overflows u32".to_string()))?],
    );
    let weighted_output = weights.map(|_| backend.gpu.alloc_pooled(pool, output_dim));
    let weights_buf = weights.map(|weights| backend.gpu.buffer_pooled(pool, weights));
    let weighted_threads = backend
        .weighted_sum_experts_pipeline
        .maxTotalThreadsPerThreadgroup()
        .max(1)
        .min(output_dim.max(1));

    let mut gate_slots = gate_weights.clone();
    let mut up_slots = up_weights.clone();
    let mut down_slots = down_weights.clone();
    while gate_slots.len() < 8 {
        gate_slots.push(gate_weights[gate_weights.len() - 1]);
        up_slots.push(up_weights[up_weights.len() - 1]);
        down_slots.push(down_weights[down_weights.len() - 1]);
    }
    // IQ2_XXS and IQ1_S gate/up use SIMD-cooperative kernels (one simdgroup
    // per output row, coalesced reads + `simd_sum`); IQ2_S still uses the
    // one-thread-per-row `grouped8` kernel (no SIMD-cooperative variant
    // written for it). Three different formats, two dispatch geometries,
    // hence the pipeline match below rather than a bool flag.
    let gate_simd = !matches!(gate_format, Some(inkwell_gguf::GgmlType::Iq2S));
    let gate_pipeline = match gate_format {
        Some(inkwell_gguf::GgmlType::Iq1S) if input_per_expert && backend.llamacpp_kernels => {
            &backend.gemv_iq1s_llamacpp_multix_pipeline
        }
        Some(inkwell_gguf::GgmlType::Iq1S) if input_per_expert => {
            &backend.gemv_iq1s_grouped8_multix_simd_pipeline
        }
        Some(inkwell_gguf::GgmlType::Iq2S) => &backend.gemv_iq2s_grouped8_pipeline,
        // The ported kernel stages 32 activations into registers once per
        // sub-block and reuses them across the simdgroup's 4 rows, where the
        // kernel below re-reads `x` from device memory per element per row.
        // Measured 0.783 -> 0.465 ms per 6-expert dispatch, and 0.234 once
        // the 16KB codebook is staged into threadgroup memory as well
        // (12.6 -> 21.1 -> 42.1 GB/s). Still ~4x off the memory floor: the
        // codebook gather, not weight bandwidth, is what bounds IQ1_S.
        Some(inkwell_gguf::GgmlType::Iq1S) if backend.llamacpp_kernels => {
            &backend.gemv_iq1s_llamacpp_pipeline
        }
        Some(inkwell_gguf::GgmlType::Iq1S) => &backend.gemv_iq1s_grouped8_simd_pipeline,
        // Same structural change as IQ1_S above, same identical geometry.
        // Measured 34.4 -> 55.6 GB/s per 6-expert dispatch; like IQ1_S it
        // stays far below the memory floor because the codebook gather, not
        // weight bandwidth, is what bounds it.
        Some(inkwell_gguf::GgmlType::Iq2Xxs) if backend.llamacpp_kernels => {
            &backend.gemv_iq2xxs_llamacpp_grouped8_pipeline
        }
        _ => &backend.gemv_iq2xxs_grouped8_simd_pipeline,
    };
    let gate_simdgroups = simdgroups_for(gate_pipeline);
    let gate_threads = if gate_simd {
        gate_simdgroups * 32
    } else {
        gate_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1)
            .min(intermediate_dim)
    };
    // Three dispatch geometries here, not two. The llama.cpp-derived ports
    // tile `ROWS_PER_SIMDGROUP` output rows per simdgroup; the `IQ3_XXS`
    // kernel they replace is SIMD-cooperative but at ONE row per simdgroup;
    // the `IQ4_XS` one is one thread per row. `down_rows_per_sg` carries the
    // difference into `down_groups` below — dividing the grid by the wrong
    // factor computes a fraction of the output rows and reports a
    // correspondingly inflated throughput, which is exactly how the
    // `IQ3_XXS` baseline was first mismeasured.
    let down_lcpp = backend.llamacpp_kernels;
    let (down_pipeline, down_simd, down_rows_per_sg) = match (down_lcpp, down_format) {
        (true, Some(inkwell_gguf::GgmlType::Iq4Xs)) => (
            &backend.gemv_iq4xs_llamacpp_multix_pipeline,
            true,
            ROWS_PER_SIMDGROUP,
        ),
        (true, _) => (
            &backend.gemv_iq3xxs_llamacpp_multix_pipeline,
            true,
            ROWS_PER_SIMDGROUP,
        ),
        (false, Some(inkwell_gguf::GgmlType::Iq4Xs)) => {
            (&backend.gemv_iq4xs_grouped8_multix_pipeline, false, 1)
        }
        (false, _) => (&backend.gemv_iq3xxs_grouped8_multix_simd_pipeline, true, 1),
    };
    let down_simdgroups = simdgroups_for(down_pipeline);
    let down_threads = if down_simd {
        down_simdgroups * 32
    } else {
        down_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1)
            .min(output_dim)
    };
    let swiglu_threads = backend
        .swiglu_pipeline
        .maxTotalThreadsPerThreadgroup()
        .max(1);
    let gate_groups = if gate_simd {
        intermediate_dim.div_ceil(gate_simdgroups * ROWS_PER_SIMDGROUP)
    } else {
        intermediate_dim.div_ceil(gate_threads)
    };
    let down_groups = if down_simd {
        output_dim.div_ceil(down_simdgroups * down_rows_per_sg)
    } else {
        output_dim.div_ceil(down_threads)
    };
    let swiglu_total = experts.len() * intermediate_dim;
    let swiglu_groups = swiglu_total.div_ceil(swiglu_threads);

    inkwell_telemetry::record_moe_fused_prep(
        u64::try_from(prep_start.elapsed().as_micros()).unwrap_or(u64::MAX),
    );
    let encoder_body = |enc: &objc2::runtime::ProtocolObject<
        dyn objc2_metal::MTLComputeCommandEncoder,
    >| {
        for row in 0..rows {
            let input_offset = row
                * input_dim
                * (if input_per_expert { experts.len() } else { 1 })
                * size_of::<f32>();
            let mut gate_bufs = Vec::with_capacity(13);
            gate_bufs.push((&*input_buf.raw, input_offset));
            gate_bufs.extend(gate_slots.iter().map(|w| (&*w.raw, 0)));
            gate_bufs.push((&*gate_out.raw, 0));
            gate_bufs.push((&*input_dim_buf.raw, 0));
            gate_bufs.push((&*intermediate_dim_buf.raw, 0));
            gate_bufs.push((&*count_buf.raw, 0));
            gpu::dispatch_with_offsets(
                enc,
                gate_pipeline,
                &gate_bufs,
                gpu::size(gate_groups, experts.len()),
                gpu::size(gate_threads, 1),
            );

            let mut up_bufs = Vec::with_capacity(13);
            up_bufs.push((&*input_buf.raw, input_offset));
            up_bufs.extend(up_slots.iter().map(|w| (&*w.raw, 0)));
            up_bufs.push((&*up_out.raw, 0));
            up_bufs.push((&*input_dim_buf.raw, 0));
            up_bufs.push((&*intermediate_dim_buf.raw, 0));
            up_bufs.push((&*count_buf.raw, 0));
            gpu::dispatch_with_offsets(
                enc,
                gate_pipeline,
                &up_bufs,
                gpu::size(gate_groups, experts.len()),
                gpu::size(gate_threads, 1),
            );

            // Gate and up are independent — same read-only `input_buf`,
            // disjoint outputs — so on a concurrent encoder they overlap.
            // SwiGLU reads both of their outputs: barrier.
            gpu::barrier(enc);
            gpu::dispatch(
                enc,
                &backend.swiglu_pipeline,
                &[
                    &gate_out.raw,
                    &up_out.raw,
                    &activated.raw,
                    &swiglu_total_buf.raw,
                ],
                gpu::size(swiglu_groups, 1),
                gpu::size(swiglu_threads, 1),
            );
            // Down reads `activated`, which SwiGLU just wrote.
            gpu::barrier(enc);

            let mut down_bufs = Vec::with_capacity(20);
            for expert in 0..8 {
                down_bufs.push((
                    &*activated.raw,
                    expert.min(experts.len() - 1) * intermediate_dim * size_of::<f32>(),
                ));
            }
            for w in &down_slots {
                down_bufs.push((&*w.raw, 0));
            }
            down_bufs.push((
                &*output.raw,
                row * experts.len() * output_dim * size_of::<f32>(),
            ));
            down_bufs.push((&*intermediate_dim_buf.raw, 0));
            down_bufs.push((&*output_dim_buf.raw, 0));
            down_bufs.push((&*count_buf.raw, 0));
            gpu::dispatch_with_offsets(
                enc,
                down_pipeline,
                &down_bufs,
                gpu::size(down_groups, experts.len()),
                gpu::size(down_threads, 1),
            );
            if let (Some(weighted_output), Some(weights_buf)) = (&weighted_output, &weights_buf) {
                // The reducer reads `output`, which the down GEMV just wrote.
                gpu::barrier(enc);
                gpu::dispatch(
                    enc,
                    &backend.weighted_sum_experts_pipeline,
                    &[
                        &output.raw,
                        &weights_buf.raw,
                        &weighted_output.raw,
                        &count_buf.raw,
                        &output_dim_buf.raw,
                    ],
                    gpu::size(output_dim.div_ceil(weighted_threads), 1),
                    gpu::size(weighted_threads, 1),
                );
            }
            // Intermediates are reused by the next row on a concurrent encoder.
            if row + 1 < rows {
                gpu::barrier(enc);
            }
        }
    };

    if defer {
        // Commit without waiting: the caller may do CPU work while this
        // buffer computes. All pooled buffers stay parked until
        // `moe_experts_fused_weighted_finish`.
        let pending_cb = backend.gpu.submit_concurrent(encoder_body);
        let weighted = weighted_output.expect("defer implies weights, checked at function entry");
        let f32_bufs = {
            let mut bufs = vec![input_buf, gate_out, up_out, activated, output];
            if let Some(weights_buf) = weights_buf {
                bufs.push(weights_buf);
            }
            bufs
        };
        let u32_bufs = vec![
            input_dim_buf,
            intermediate_dim_buf,
            output_dim_buf,
            swiglu_total_buf,
            count_buf,
        ];
        let id = backend.next_pending_moe;
        backend.next_pending_moe += 1;
        backend.pending_moe.insert(
            id,
            PendingMoeState {
                cb: pending_cb,
                f32_bufs,
                u32_bufs,
                weighted,
            },
        );
        return Ok(Some(MoeFusedOutcome::Pending(inkwell_core::MoePending(id))));
    }

    backend.gpu.run_profiled_concurrent(
        "moe_fused",
        encoder_body,
        inkwell_telemetry::record_moe_fused_encode,
        inkwell_telemetry::record_moe_fused_wait,
        inkwell_telemetry::record_moe_fused_gpu,
        inkwell_telemetry::record_moe_fused_sched,
    );
    let finish_start = std::time::Instant::now();
    // `run_labeled` is synchronous (commit + waitUntilCompleted), so the
    // GPU is done with every intermediate: return them to the pool.
    backend.buffer_pool.release(input_buf);
    backend.buffer_pool.release(gate_out);
    backend.buffer_pool.release(up_out);
    backend.buffer_pool.release(activated);
    backend.buffer_pool.release(input_dim_buf);
    backend.buffer_pool.release(intermediate_dim_buf);
    backend.buffer_pool.release(output_dim_buf);
    backend.buffer_pool.release(swiglu_total_buf);
    backend.buffer_pool.release(count_buf);
    if let Some(weights_buf) = weights_buf {
        backend.buffer_pool.release(weights_buf);
    }
    inkwell_telemetry::record_moe_fused_finish(
        u64::try_from(finish_start.elapsed().as_micros()).unwrap_or(u64::MAX),
    );
    Ok(Some(MoeFusedOutcome::Ready(FusedExpertBuffers {
        output,
        weighted: weighted_output,
        expert_count: experts.len(),
        output_dim,
    })))
}

pub(super) fn moe_experts_fused_grouped_iq2_iq3(
    backend: &mut MetalBackend,
    experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
    input: &[f32],
    input_dim: usize,
    intermediate_dim: usize,
    output_dim: usize,
) -> Result<Option<Vec<Vec<f32>>>, BackendError> {
    let Some(MoeFusedOutcome::Ready(run)) = moe_experts_fused_grouped_iq2_iq3_device(
        backend,
        experts,
        input,
        input_dim,
        intermediate_dim,
        output_dim,
        None,
        false,
        1,
        false,
    )?
    else {
        return Ok(None);
    };
    let flat = run.output.as_slice();
    let per_expert: Vec<Vec<f32>> = (0..run.expert_count)
        .map(|expert| flat[expert * run.output_dim..(expert + 1) * run.output_dim].to_vec())
        .collect();
    backend.buffer_pool.release(run.output);
    if let Some(weighted) = run.weighted {
        backend.buffer_pool.release(weighted);
    }
    Ok(Some(per_expert))
}

pub(super) fn moe_experts_fused_grouped_iq2_iq3_weighted(
    backend: &mut MetalBackend,
    experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
    weights: &[f32],
    input: &[f32],
    input_dim: usize,
    intermediate_dim: usize,
    output_dim: usize,
) -> Result<Option<Vec<f32>>, BackendError> {
    let Some(MoeFusedOutcome::Ready(run)) = moe_experts_fused_grouped_iq2_iq3_device(
        backend,
        experts,
        input,
        input_dim,
        intermediate_dim,
        output_dim,
        Some(weights),
        false,
        1,
        false,
    )?
    else {
        return Ok(None);
    };
    let out = run.weighted.map(|weighted| {
        let v = weighted.as_slice().to_vec();
        backend.buffer_pool.release(weighted);
        v
    });
    backend.buffer_pool.release(run.output);
    Ok(out)
}

/// Runs 1 or 2 experts of Inkling's *shared*-expert K-quant triples —
/// `Q5_K`/`Q5_K`/`Q6_K` (39 layers) or `Q6_K`/`Q6_K`/`Q8_0` (layer 41) — in
/// one command encoder: **one** gate+up GEMV, one flat `SwiGLU`, down GEMV,
/// and — when `weights` is given — the device weighted sum. Same shape as
/// `moe_experts_fused_grouped_iq2_iq3_device`, against
/// `gemv_q5k_grouped4_simd` / `gemv_q6k_grouped4_simd` /
/// `gemv_q8_0_grouped4_simd`.
///
/// Exactly 2 experts in every one of the 40 `MoE` layers, previously 3
/// command buffers per expert on the per-expert fallback. `Q6_K` appears in
/// both roles across the two triples — up projection in the first, gate/up
/// in the second, down projection in the first — so the grouped kernels take
/// an `x_stride`: 0 for gate/up (every expert reads the same hidden state),
/// `intermediate_dim` for down (each expert reads its own row of the flat
/// `SwiGLU` buffer).
///
/// Gate and up share a format within a layer, so they are packed into a
/// single dispatch as four *virtual* experts — `[gate_0, gate_1, up_0,
/// up_1]` writing one `gu_out` buffer — doubling that dispatch's physical
/// row count (4096 -> 8192 on the `Q5_K` layers). Down cannot join them: it
/// is a different format with a different `k`, and unlike gate/up there is
/// no second projection of its own format to pack alongside.
///
/// Returns `Ok(None)` — caller falls back — on a mismatched format, shape
/// or expert count.
///
/// # Errors
///
/// Propagates `BackendError` from buffer setup and dispatch.
// Gate, up, SwiGLU, down and the reducer are encoded into one command
// buffer against one set of pooled buffers; splitting the body would mean
// handing those buffers and their lifetimes across function boundaries.
#[allow(clippy::too_many_lines)]
pub(super) fn moe_experts_fused_grouped_q5q6q8_device(
    backend: &mut MetalBackend,
    experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
    input: &[f32],
    input_dim: usize,
    intermediate_dim: usize,
    output_dim: usize,
    weights: Option<&[f32]>,
) -> Result<Option<FusedExpertBuffers>, BackendError> {
    if !(1..=2).contains(&experts.len()) || input.len() != input_dim {
        return Ok(None);
    }
    if weights.is_some_and(|weights| weights.len() != experts.len()) {
        return Ok(None);
    }
    let prep_start = std::time::Instant::now();
    let mut gate_weights = Vec::with_capacity(experts.len());
    let mut up_weights = Vec::with_capacity(experts.len());
    let mut down_weights = Vec::with_capacity(experts.len());
    // Which of the two K-quant triples this group is; every expert in one
    // call must agree, as in the IQ path.
    let mut group_types: Option<(inkwell_gguf::GgmlType, inkwell_gguf::GgmlType)> = None;
    for &(gate, up, down) in experts {
        let Some((gate_type, gate_w, _)) = backend.quantized_buffers.get(&gate.0) else {
            return Ok(None);
        };
        let Some((up_type, up_w, _)) = backend.quantized_buffers.get(&up.0) else {
            return Ok(None);
        };
        let Some((down_type, down_w, _)) = backend.quantized_buffers.get(&down.0) else {
            return Ok(None);
        };
        // `moe_fused_format_eligible` also covers the IQ triples, which this
        // function has no kernels for; the K-quant gate check narrows it.
        // `*up_type != *gate_type` is redundant with
        // `moe_fused_format_eligible` (both K-quant triples it accepts have
        // gate == up) and is stated anyway: gate and up sharing a format is
        // the precondition for packing them into ONE grouped4 dispatch as
        // virtual experts below, and that precondition should fail locally
        // rather than be inferred from a table in another function.
        if !moe_fused_format_eligible(*gate_type, *up_type, *down_type)
            || *up_type != *gate_type
            || !matches!(
                *gate_type,
                inkwell_gguf::GgmlType::Q5K | inkwell_gguf::GgmlType::Q6K
            )
            || group_types.is_some_and(|first| first != (*gate_type, *down_type))
            || MetalBackend::quantized_n(*gate_type, gate_w, input_dim) != Some(intermediate_dim)
            || MetalBackend::quantized_n(*up_type, up_w, input_dim) != Some(intermediate_dim)
            || MetalBackend::quantized_n(*down_type, down_w, intermediate_dim) != Some(output_dim)
        {
            return Ok(None);
        }
        group_types = Some((*gate_type, *down_type));
        gate_weights.push(gate_w);
        up_weights.push(up_w);
        down_weights.push(down_w);
    }
    let Some((gate_type, down_type)) = group_types else {
        return Ok(None);
    };

    // Intermediates are pooled and released after the synchronous
    // `run_profiled` below; `output`/`weighted` escape to the caller inside
    // `FusedExpertBuffers` and are released there.
    let pool = &backend.buffer_pool;
    let input_buf = backend.gpu.buffer_pooled(pool, input);
    // Gate and up outputs share ONE buffer, laid out as the grouped4
    // kernel's flat `[slot, row]`: gate for every expert first, then up for
    // every expert. That is what lets both projections ride one dispatch —
    // and it costs nothing downstream, because SwiGLU reads the two halves
    // as two bindings into this same buffer at different byte offsets.
    let gu_out: gpu::Buffer<f32> = backend
        .gpu
        .alloc_pooled(pool, 2 * experts.len() * intermediate_dim);
    let activated: gpu::Buffer<f32> = backend
        .gpu
        .alloc_pooled(pool, experts.len() * intermediate_dim);
    let output: gpu::Buffer<f32> = backend.gpu.alloc_pooled(pool, experts.len() * output_dim);
    let input_dim_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(input_dim).map_err(|_| {
            BackendError::Compute("expert input dimension overflows u32".to_string())
        })?],
    );
    let intermediate_dim_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(intermediate_dim).map_err(|_| {
            BackendError::Compute("expert intermediate dimension overflows u32".to_string())
        })?],
    );
    let output_dim_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(output_dim).map_err(|_| {
            BackendError::Compute("expert output dimension overflows u32".to_string())
        })?],
    );
    let swiglu_total_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(experts.len() * intermediate_dim)
            .map_err(|_| BackendError::Compute("SwiGLU size overflows u32".to_string()))?],
    );
    let count_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(experts.len())
            .map_err(|_| BackendError::Compute("expert count overflows u32".to_string()))?],
    );
    let weighted_output = weights.map(|_| backend.gpu.alloc_pooled(pool, output_dim));
    let weights_buf = weights.map(|weights| backend.gpu.buffer_pooled(pool, weights));
    let weighted_threads = backend
        .weighted_sum_experts_pipeline
        .maxTotalThreadsPerThreadgroup()
        .max(1)
        .min(output_dim.max(1));

    // Slot count for the packed gate+up dispatch: two virtual experts per
    // real one. `count_buf` still holds the real count, which is what the
    // down GEMV and the reducer want.
    let gu_count_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(2 * experts.len()).map_err(|_| {
            BackendError::Compute("packed gate/up slot count overflows u32".to_string())
        })?],
    );

    // The kernels take four weight bindings, and a *slot* is a virtual
    // expert: gate and up share a format here (checked above), so both
    // projections of both experts go in one dispatch as
    // `[gate_0, gate_1, up_0, up_1]` — 4 slots over `2 * intermediate_dim`
    // physical rows instead of two dispatches of `intermediate_dim` each.
    //
    // The slot order is the output layout: slot `e` writes row block `e` of
    // `gu_out`, so gate occupies the first `count` blocks and up the next
    // `count`, which is exactly the two halves SwiGLU reads.
    //
    // A lone expert binds its own matrices into the spare slots and
    // `gu_count`/`count` keep those from ever being read.
    let last = experts.len() - 1;
    // One expert packs as `[gate_0, up_0, dup, dup]`, two as
    // `[gate_0, gate_1, up_0, up_1]` — up always starts at slot
    // `experts.len()`, which is what keeps `gu_out`'s two halves contiguous.
    let gu_slots = if experts.len() == 1 {
        [
            gate_weights[0],
            up_weights[0],
            gate_weights[0],
            up_weights[0],
        ]
    } else {
        [
            gate_weights[0],
            gate_weights[last],
            up_weights[0],
            up_weights[last],
        ]
    };
    let gu_count = 2 * experts.len();
    let down_slots = [
        down_weights[0],
        down_weights[last],
        down_weights[0],
        down_weights[last],
    ];

    // Gate and up always share a format; down is the other half of the
    // triple. `Q6_K` can be either, which is what `x_stride` disambiguates.
    //
    // The llama.cpp-derived grouped ports replace all three when the switch
    // is on, measured at Inkling's real shapes by
    // `diagnostic_shared_expert_grouped_packing`: gate/up Q5_K 40.8 -> 165.6
    // GB/s, down Q6_K 16.7 -> 181.5, down Q8_0 112.2 -> 262.1. Q8_0's old
    // kernel was already the least bad of the three — its flat layout gave
    // one lane per 32-element block a sequential read — which is why its
    // margin is the narrowest here.
    let (gate_pipeline, gate_rows_per_sg) =
        backend.lcpp_grouped4_for(gate_type).unwrap_or_else(|| {
            (
                if gate_type == inkwell_gguf::GgmlType::Q5K {
                    &backend.gemv_q5k_grouped4_simd_pipeline
                } else {
                    &backend.gemv_q6k_grouped4_simd_pipeline
                },
                1,
            )
        });
    let (down_pipeline, down_rows_per_sg) =
        backend.lcpp_grouped4_for(down_type).unwrap_or_else(|| {
            (
                if down_type == inkwell_gguf::GgmlType::Q6K {
                    &backend.gemv_q6k_grouped4_simd_pipeline
                } else {
                    &backend.gemv_q8zero_grouped4_simd_pipeline
                },
                1,
            )
        });
    // Simdgroups per threadgroup (the THREAD count) and output rows per
    // simdgroup (which shrinks the GRID) are separate factors: folding them
    // together would launch `nr0` times too many threads.
    let gate_simdgroups = simdgroups_for(gate_pipeline);
    let down_simdgroups = simdgroups_for(down_pipeline);
    // Gate and up read the one hidden state; down strides into the flat
    // `[count, intermediate_dim]` SwiGLU buffer.
    let shared_x_buf = backend.gpu.buffer_pooled(pool, &[0u32]);
    let down_x_stride_buf = backend.gpu.buffer_pooled(
        pool,
        &[u32::try_from(intermediate_dim).map_err(|_| {
            BackendError::Compute("expert intermediate dimension overflows u32".to_string())
        })?],
    );
    let swiglu_threads = backend
        .swiglu_pipeline
        .maxTotalThreadsPerThreadgroup()
        .max(1);
    let swiglu_total = experts.len() * intermediate_dim;
    let swiglu_groups = swiglu_total.div_ceil(swiglu_threads);

    inkwell_telemetry::record_moe_fused_prep(
        u64::try_from(prep_start.elapsed().as_micros()).unwrap_or(u64::MAX),
    );
    backend.gpu.run_profiled_concurrent(
        "moe_fused",
        |enc| {
            // Gate and up in ONE dispatch: `gu_count` slots over the
            // concatenated row space, `x_stride` 0 so every slot reads the
            // one hidden state. This is the whole experiment — the same
            // bytes and the same arithmetic as the two dispatches it
            // replaces, at double the physical rows per dispatch.
            gpu::dispatch(
                enc,
                gate_pipeline,
                &[
                    &input_buf.raw,
                    &gu_slots[0].raw,
                    &gu_slots[1].raw,
                    &gu_slots[2].raw,
                    &gu_slots[3].raw,
                    &gu_out.raw,
                    &input_dim_buf.raw,
                    &intermediate_dim_buf.raw,
                    &gu_count_buf.raw,
                    &shared_x_buf.raw,
                ],
                gpu::size(
                    intermediate_dim.div_ceil(gate_simdgroups * gate_rows_per_sg),
                    gu_count,
                ),
                gpu::size(gate_simdgroups * 32, 1),
            );
            // SwiGLU reads what that dispatch just wrote: barrier.
            gpu::barrier(enc);
            // Both SwiGLU inputs are the same buffer, distinguished by byte
            // offset: gate is `gu_out[0..]`, up is
            // `gu_out[experts * intermediate_dim..]`. The kernel indexes
            // both bindings with one `i`, so the offsets do the splitting
            // and `swiglu_f32` is untouched.
            gpu::dispatch_with_offsets(
                enc,
                &backend.swiglu_pipeline,
                &[
                    (&*gu_out.raw, 0),
                    (
                        &*gu_out.raw,
                        experts.len() * intermediate_dim * size_of::<f32>(),
                    ),
                    (&*activated.raw, 0),
                    (&*swiglu_total_buf.raw, 0),
                ],
                gpu::size(swiglu_groups, 1),
                gpu::size(swiglu_threads, 1),
            );
            // No per-expert byte offsets: `x_stride` makes the down kernel
            // stride into the flat `[count, intermediate_dim]` SwiGLU
            // buffer itself.
            //
            // Down reads `activated`, which SwiGLU just wrote.
            gpu::barrier(enc);
            gpu::dispatch(
                enc,
                down_pipeline,
                &[
                    &activated.raw,
                    &down_slots[0].raw,
                    &down_slots[1].raw,
                    &down_slots[2].raw,
                    &down_slots[3].raw,
                    &output.raw,
                    &intermediate_dim_buf.raw,
                    &output_dim_buf.raw,
                    &count_buf.raw,
                    &down_x_stride_buf.raw,
                ],
                gpu::size(
                    output_dim.div_ceil(down_simdgroups * down_rows_per_sg),
                    experts.len(),
                ),
                gpu::size(down_simdgroups * 32, 1),
            );
            if let (Some(weighted_output), Some(weights_buf)) = (&weighted_output, &weights_buf) {
                // The reducer reads `output`, which the down GEMV just wrote.
                gpu::barrier(enc);
                gpu::dispatch(
                    enc,
                    &backend.weighted_sum_experts_pipeline,
                    &[
                        &output.raw,
                        &weights_buf.raw,
                        &weighted_output.raw,
                        &count_buf.raw,
                        &output_dim_buf.raw,
                    ],
                    gpu::size(output_dim.div_ceil(weighted_threads), 1),
                    gpu::size(weighted_threads, 1),
                );
            }
        },
        inkwell_telemetry::record_moe_fused_encode,
        inkwell_telemetry::record_moe_fused_wait,
        inkwell_telemetry::record_moe_fused_gpu,
        inkwell_telemetry::record_moe_fused_sched,
    );
    let finish_start = std::time::Instant::now();
    backend.buffer_pool.release(input_buf);
    backend.buffer_pool.release(gu_out);
    backend.buffer_pool.release(activated);
    backend.buffer_pool.release(input_dim_buf);
    backend.buffer_pool.release(intermediate_dim_buf);
    backend.buffer_pool.release(output_dim_buf);
    backend.buffer_pool.release(swiglu_total_buf);
    backend.buffer_pool.release(count_buf);
    backend.buffer_pool.release(gu_count_buf);
    backend.buffer_pool.release(shared_x_buf);
    backend.buffer_pool.release(down_x_stride_buf);
    if let Some(weights_buf) = weights_buf {
        backend.buffer_pool.release(weights_buf);
    }
    inkwell_telemetry::record_moe_fused_finish(
        u64::try_from(finish_start.elapsed().as_micros()).unwrap_or(u64::MAX),
    );
    Ok(Some(FusedExpertBuffers {
        output,
        weighted: weighted_output,
        expert_count: experts.len(),
        output_dim,
    }))
}

pub(super) fn moe_experts_fused_grouped_q5q6q8_weighted(
    backend: &mut MetalBackend,
    experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
    weights: &[f32],
    input: &[f32],
    input_dim: usize,
    intermediate_dim: usize,
    output_dim: usize,
) -> Result<Option<Vec<f32>>, BackendError> {
    let Some(run) = moe_experts_fused_grouped_q5q6q8_device(
        backend,
        experts,
        input,
        input_dim,
        intermediate_dim,
        output_dim,
        Some(weights),
    )?
    else {
        return Ok(None);
    };
    let out = run.weighted.map(|weighted| {
        let v = weighted.as_slice().to_vec();
        backend.buffer_pool.release(weighted);
        v
    });
    backend.buffer_pool.release(run.output);
    Ok(out)
}

pub(super) fn moe_experts_fused_grouped_q5q6q8(
    backend: &mut MetalBackend,
    experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
    input: &[f32],
    input_dim: usize,
    intermediate_dim: usize,
    output_dim: usize,
) -> Result<Option<Vec<Vec<f32>>>, BackendError> {
    let Some(run) = moe_experts_fused_grouped_q5q6q8_device(
        backend,
        experts,
        input,
        input_dim,
        intermediate_dim,
        output_dim,
        None,
    )?
    else {
        return Ok(None);
    };
    let flat = run.output.as_slice();
    let per_expert: Vec<Vec<f32>> = (0..run.expert_count)
        .map(|expert| flat[expert * run.output_dim..(expert + 1) * run.output_dim].to_vec())
        .collect();
    backend.buffer_pool.release(run.output);
    Ok(Some(per_expert))
}

/// True for the expert format triples `moe_experts_fused` can fuse into a
/// single command buffer via the zero-copy group-bind path
/// (`moe_experts_fused_grouped_iq2_iq3_device`): `Iq2Xxs`/`Iq2Xxs`/(`Iq3Xxs`
/// or `Iq4Xs`), `Iq2S`/`Iq2S`/`Iq4Xs`, and `Iq1S`/`Iq1S`/`Iq3Xxs` (Inkling's
/// dominant routed-expert format: 27 of its 40 `MoE` layers) — plus
/// `Q5K`/`Q5K`/`Q6K` and `Q6K`/`Q6K`/`Q8_0` on the separate
/// `moe_experts_fused_grouped_q5q6q8_device` path (Inkling's shared
/// experts, 2 in every one of its 40 `MoE` layers: the first triple in 39
/// of them, the second in layer 41 alone).
///
/// Deliberately narrower than what the group-bind path's own inline check
/// would accept in principle (e.g. it would also take `Iq2S`/`Iq2S`/
/// `Iq3Xxs`): this is the triples real models actually use, kept in sync
/// with them by the tests below rather than by construction.
pub(super) fn moe_fused_format_eligible(
    gate: inkwell_gguf::GgmlType,
    up: inkwell_gguf::GgmlType,
    down: inkwell_gguf::GgmlType,
) -> bool {
    (gate == inkwell_gguf::GgmlType::Iq2Xxs
        && up == inkwell_gguf::GgmlType::Iq2Xxs
        && matches!(
            down,
            inkwell_gguf::GgmlType::Iq3Xxs | inkwell_gguf::GgmlType::Iq4Xs
        ))
        || (gate == inkwell_gguf::GgmlType::Iq2S
            && up == inkwell_gguf::GgmlType::Iq2S
            && down == inkwell_gguf::GgmlType::Iq4Xs)
        || (gate == inkwell_gguf::GgmlType::Iq1S
            && up == inkwell_gguf::GgmlType::Iq1S
            && down == inkwell_gguf::GgmlType::Iq3Xxs)
        || (gate == inkwell_gguf::GgmlType::Q5K
            && up == inkwell_gguf::GgmlType::Q5K
            && down == inkwell_gguf::GgmlType::Q6K)
        || (gate == inkwell_gguf::GgmlType::Q6K
            && up == inkwell_gguf::GgmlType::Q6K
            && down == inkwell_gguf::GgmlType::Q8_0)
}

impl MetalBackend {
    /// Fuses a layer whose IQ weights have already been CPU-dequantized
    /// into ordinary f32 buffers, issuing every expert into one command
    /// buffer instead of one round trip per expert.
    #[allow(clippy::items_after_statements, clippy::too_many_lines)]
    pub(super) fn moe_experts_fused_dequantized_device(
        &self,
        experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
        input: &[f32],
        input_dim: usize,
        intermediate_dim: usize,
        output_dim: usize,
        weights: Option<&[f32]>,
    ) -> Result<Option<FusedExpertBuffers>, BackendError> {
        if experts.is_empty() || input.len() != input_dim {
            return Ok(None);
        }
        if weights.is_some_and(|weights| weights.len() != experts.len()) {
            return Ok(None);
        }
        let Some((gate_type, up_type, down_type)) =
            experts.first().and_then(|&(gate, up, down)| {
                Some((
                    *self.dequantized_formats.get(&gate.0)?,
                    *self.dequantized_formats.get(&up.0)?,
                    *self.dequantized_formats.get(&down.0)?,
                ))
            })
        else {
            return Ok(None);
        };
        if !moe_fused_format_eligible(gate_type, up_type, down_type)
            || experts.iter().any(|&(gate, up, down)| {
                self.dequantized_formats.get(&gate.0) != Some(&gate_type)
                    || self.dequantized_formats.get(&up.0) != Some(&up_type)
                    || self.dequantized_formats.get(&down.0) != Some(&down_type)
            })
        {
            return Ok(None);
        }
        let Some(gate_len) = input_dim.checked_mul(intermediate_dim) else {
            return Ok(None);
        };
        let Some(down_len) = intermediate_dim.checked_mul(output_dim) else {
            return Ok(None);
        };
        let input_buf = self.gpu.buffer(input);
        let input_dim_buf = self.gpu.buffer(&[u32::try_from(input_dim).map_err(|_| {
            BackendError::Compute("expert input dimension overflows u32".to_string())
        })?]);
        let intermediate_dim_buf =
            self.gpu
                .buffer(&[u32::try_from(intermediate_dim).map_err(|_| {
                    BackendError::Compute("expert intermediate dimension overflows u32".to_string())
                })?]);
        let output_dim_buf = self.gpu.buffer(&[u32::try_from(output_dim).map_err(|_| {
            BackendError::Compute("expert output dimension overflows u32".to_string())
        })?]);
        let threads_for = |n: usize| {
            self.gemv_pipeline
                .maxTotalThreadsPerThreadgroup()
                .max(1)
                .min(n.max(1))
        };
        let gate_threads = threads_for(intermediate_dim);
        let down_threads = threads_for(output_dim);
        struct Prepared<'a> {
            gate: &'a gpu::Buffer<f32>,
            up: &'a gpu::Buffer<f32>,
            down: &'a gpu::Buffer<f32>,
            gate_out: gpu::Buffer<f32>,
            up_out: gpu::Buffer<f32>,
            activated: gpu::Buffer<f32>,
        }
        let output = self.gpu.alloc(experts.len() * output_dim);
        let weighted_output = weights.map(|_| self.gpu.alloc(output_dim));
        let weights_buf = weights.map(|weights| self.gpu.buffer(weights));
        let count_buf = self.gpu.buffer(&[u32::try_from(experts.len())
            .map_err(|_| BackendError::Compute("expert count overflows u32".to_string()))?]);
        let weighted_threads = self
            .weighted_sum_experts_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1)
            .min(output_dim.max(1));
        let mut prepared = Vec::with_capacity(experts.len());
        for &(gate, up, down) in experts {
            let Some(gate) = self.buffers.get(&gate.0) else {
                return Ok(None);
            };
            let Some(up) = self.buffers.get(&up.0) else {
                return Ok(None);
            };
            let Some(down) = self.buffers.get(&down.0) else {
                return Ok(None);
            };
            if gate.len != gate_len || up.len != gate_len || down.len != down_len {
                return Ok(None);
            }
            prepared.push(Prepared {
                gate,
                up,
                down,
                gate_out: self.gpu.alloc(intermediate_dim),
                up_out: self.gpu.alloc(intermediate_dim),
                activated: self.gpu.alloc(intermediate_dim),
            });
        }
        self.gpu.run_labeled("moe_fused_ud", |enc| {
            for (expert, p) in prepared.iter().enumerate() {
                gpu::dispatch_with_offsets(
                    enc,
                    &self.gemv_pipeline,
                    &[
                        (&input_buf.raw, 0),
                        (&p.gate.raw, 0),
                        (&p.gate_out.raw, 0),
                        (&input_dim_buf.raw, 0),
                        (&intermediate_dim_buf.raw, 0),
                    ],
                    gpu::size(intermediate_dim.div_ceil(gate_threads), 1),
                    gpu::size(gate_threads, 1),
                );
                gpu::dispatch_with_offsets(
                    enc,
                    &self.gemv_pipeline,
                    &[
                        (&input_buf.raw, 0),
                        (&p.up.raw, 0),
                        (&p.up_out.raw, 0),
                        (&input_dim_buf.raw, 0),
                        (&intermediate_dim_buf.raw, 0),
                    ],
                    gpu::size(intermediate_dim.div_ceil(gate_threads), 1),
                    gpu::size(gate_threads, 1),
                );
                gpu::dispatch_with_offsets(
                    enc,
                    &self.swiglu_pipeline,
                    &[
                        (&p.gate_out.raw, 0),
                        (&p.up_out.raw, 0),
                        (&p.activated.raw, 0),
                        (&intermediate_dim_buf.raw, 0),
                    ],
                    gpu::size(intermediate_dim, 1),
                    gpu::size(1, 1),
                );
                gpu::dispatch_with_offsets(
                    enc,
                    &self.gemv_pipeline,
                    &[
                        (&p.activated.raw, 0),
                        (&p.down.raw, 0),
                        (
                            &output.raw,
                            expert * output_dim * std::mem::size_of::<f32>(),
                        ),
                        (&intermediate_dim_buf.raw, 0),
                        (&output_dim_buf.raw, 0),
                    ],
                    gpu::size(output_dim.div_ceil(down_threads), 1),
                    gpu::size(down_threads, 1),
                );
            }
            if let (Some(weighted_output), Some(weights_buf)) = (&weighted_output, &weights_buf) {
                gpu::dispatch(
                    enc,
                    &self.weighted_sum_experts_pipeline,
                    &[
                        &output.raw,
                        &weights_buf.raw,
                        &weighted_output.raw,
                        &count_buf.raw,
                        &output_dim_buf.raw,
                    ],
                    gpu::size(output_dim.div_ceil(weighted_threads), 1),
                    gpu::size(weighted_threads, 1),
                );
            }
        });
        Ok(Some(FusedExpertBuffers {
            output,
            weighted: weighted_output,
            expert_count: experts.len(),
            output_dim,
        }))
    }

    pub(super) fn moe_experts_fused_dequantized(
        &self,
        experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
        input: &[f32],
        input_dim: usize,
        intermediate_dim: usize,
        output_dim: usize,
    ) -> Result<Option<Vec<Vec<f32>>>, BackendError> {
        let Some(run) = self.moe_experts_fused_dequantized_device(
            experts,
            input,
            input_dim,
            intermediate_dim,
            output_dim,
            None,
        )?
        else {
            return Ok(None);
        };
        let flat = run.output.as_slice();
        Ok(Some(
            (0..run.expert_count)
                .map(|expert| flat[expert * run.output_dim..(expert + 1) * run.output_dim].to_vec())
                .collect(),
        ))
    }

    pub(super) fn moe_experts_fused_dequantized_weighted(
        &self,
        experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
        weights: &[f32],
        input: &[f32],
        input_dim: usize,
        intermediate_dim: usize,
        output_dim: usize,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        let Some(run) = self.moe_experts_fused_dequantized_device(
            experts,
            input,
            input_dim,
            intermediate_dim,
            output_dim,
            Some(weights),
        )?
        else {
            return Ok(None);
        };
        Ok(run.weighted.map(|weighted| weighted.as_slice().to_vec()))
    }
}

/// One expert, multiple input rows, using the exact single-token fused kernels.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_expert_batch(
    backend: &mut MetalBackend,
    expert: (DeviceHandle, DeviceHandle, DeviceHandle),
    input: &[f32],
    rows: usize,
    input_dim: usize,
    intermediate_dim: usize,
    output_dim: usize,
) -> Result<Option<Vec<f32>>, BackendError> {
    if !(1..=16).contains(&rows) {
        return Ok(None);
    }
    // Existing grouped SIMD lanes become tokens of one expert; every slot
    // binds the same weights but reads its own input. Divisors avoid padding.
    let count = (1..=8).rev().find(|n| rows % n == 0).unwrap_or(1);
    let experts = vec![expert; count];
    let Some(MoeFusedOutcome::Ready(run)) = moe_experts_fused_grouped_iq2_iq3_device(
        backend,
        &experts,
        input,
        input_dim,
        intermediate_dim,
        output_dim,
        None,
        false,
        rows / count,
        true,
    )?
    else {
        return Ok(None);
    };
    let result = run.output.as_slice().to_vec();
    backend.buffer_pool.release(run.output);
    Ok(Some(result))
}
