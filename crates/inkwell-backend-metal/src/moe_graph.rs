//! Bounded expert-major command graph. Only the final routed sum leaves the GPU.
//! All weight handles are validated before encoding; scratch is reused between
//! groups, and a serial encoder orders every producer/consumer dependency.

use super::{BackendError, MetalBackend, gpu, simdgroups_for};
use inkwell_core::RoutedExpert;
use inkwell_gguf::GgmlType;
use objc2_metal::MTLComputePipelineState;

pub(super) struct Pipelines {
    pub(super) optimized: bool,
    gather: gpu::Pipeline,
    scatter: gpu::Pipeline,
    gate_up: gpu::Pipeline,
}

impl Pipelines {
    pub fn new(gpu: &gpu::Gpu) -> Self {
        Self {
            optimized: true,
            gather: gpu.pipeline("moe_graph_gather"),
            scatter: gpu.pipeline("moe_graph_scatter"),
            gate_up: gpu.pipeline("moe_graph_gate_up"),
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn run(
    backend: &MetalBackend,
    experts: &[RoutedExpert],
    input: &[f32],
    routing_weights: &[f32],
    rows: usize,
    slots: usize,
    input_dim: usize,
    intermediate_dim: usize,
    output_dim: usize,
) -> Result<Option<Vec<f32>>, BackendError> {
    let Some(pipelines) = &backend.moe_graph else {
        return Ok(None);
    };
    if !(1..=16).contains(&rows) || !(1..=8).contains(&slots) || !(1..=8).contains(&experts.len()) {
        return Ok(None);
    }
    let bad = || BackendError::Compute("invalid routed batch shape or destinations".into());
    let routes = rows * slots;
    // Metal kernels use uint element offsets. Check before allocation/encoding.
    for dim in [input_dim, intermediate_dim, output_dim] {
        if dim == 0
            || routes
                .max(8)
                .checked_mul(dim)
                .is_none_or(|n| n > u32::MAX as usize)
        {
            return Err(bad());
        }
    }
    if input.len() != rows * input_dim || routing_weights.len() != routes {
        return Err(bad());
    }
    let mut seen = vec![false; routes];
    let mut destinations = Vec::with_capacity(routes);
    let mut jobs = Vec::new();
    let mut buffers = Vec::new();
    for expert in experts {
        if expert.destinations.is_empty() {
            return Err(bad());
        }
        for &destination in &expert.destinations {
            if destination >= routes || seen[destination] {
                return Err(bad());
            }
            seen[destination] = true;
        }
        let (Some((gt, gate, _)), Some((ut, up, _)), Some((dt, down, _))) = (
            backend.quantized_buffers.get(&expert.weights.0.0),
            backend.quantized_buffers.get(&expert.weights.1.0),
            backend.quantized_buffers.get(&expert.weights.2.0),
        ) else {
            return Ok(None);
        };
        if *gt != GgmlType::Iq1S
            || ut != gt
            || !matches!(*dt, GgmlType::Iq3Xxs | GgmlType::Iq4Xs)
            || MetalBackend::quantized_n(*gt, gate, input_dim) != Some(intermediate_dim)
            || MetalBackend::quantized_n(*ut, up, input_dim) != Some(intermediate_dim)
            || MetalBackend::quantized_n(*dt, down, intermediate_dim) != Some(output_dim)
        {
            return Ok(None);
        }
        let index = buffers.len();
        buffers.push((gate, up, down, *dt));
        for chunk in expert.destinations.chunks(8) {
            jobs.push((index, destinations.len(), chunk.len()));
            for &destination in chunk {
                destinations.push(u32::try_from(destination).map_err(|_| bad())?);
            }
        }
    }
    if seen.iter().any(|&present| !present) {
        return Err(bad());
    }
    let dims: Vec<u32> = [input_dim, intermediate_dim, output_dim, slots]
        .into_iter()
        .map(|n| u32::try_from(n).map_err(|_| bad()))
        .collect::<Result<_, _>>()?;
    // Eight virtual expert slots represent eight tokens of the same expert.
    let gpu = &backend.gpu;
    let pool = &backend.buffer_pool;
    let x = gpu.buffer_pooled(pool, input);
    let weights = gpu.buffer_pooled(pool, routing_weights);
    let mapping = gpu.buffer_pooled(pool, &destinations);
    let dimensions = gpu.buffer_pooled(pool, &dims);
    let counts = gpu.buffer_pooled(pool, &[1u32, 2, 3, 4, 5, 6, 7, 8]);
    let activation_counts =
        gpu.buffer_pooled(pool, &(1..=8).map(|n| n * dims[1]).collect::<Vec<_>>());
    let gathered: gpu::Buffer<f32> = gpu.alloc_pooled(pool, 8 * input_dim);
    let fused = pipelines.optimized && backend.llamacpp_kernels;
    let gate: Option<gpu::Buffer<f32>> =
        (!fused).then(|| gpu.alloc_pooled(pool, 8 * intermediate_dim));
    let up: Option<gpu::Buffer<f32>> =
        (!fused).then(|| gpu.alloc_pooled(pool, 8 * intermediate_dim));
    let activated: gpu::Buffer<f32> = gpu.alloc_pooled(pool, 8 * intermediate_dim);
    let down: gpu::Buffer<f32> = gpu.alloc_pooled(pool, 8 * output_dim);
    let parts: gpu::Buffer<f32> = gpu.alloc_pooled(pool, routes * output_dim);
    let output: gpu::Buffer<f32> = gpu.alloc_pooled(pool, rows * output_dim);
    let gate_pipeline = if backend.llamacpp_kernels {
        &backend.gemv_iq1s_llamacpp_multix_pipeline
    } else {
        &backend.gemv_iq1s_grouped8_multix_simd_pipeline
    };
    let gate_sg = simdgroups_for(gate_pipeline);
    let threads = |p: &gpu::Pipeline| p.maxTotalThreadsPerThreadgroup().clamp(1, 256);
    // Serial encoding is intentional: scratch is shared by every job. No
    // dependence on INKWELL_CONCURRENT_ENCODERS or cross-encoder fences.
    gpu.run_labeled("moe_routed_graph", |encoder| {
        for &(expert, first, count) in &jobs {
            let route_offset = first * size_of::<u32>();
            let count_offset = (count - 1) * size_of::<u32>();
            let (gw, uw, dw, dt) = buffers[expert];
            let t = threads(&pipelines.gather);
            gpu::dispatch_with_offsets(
                encoder,
                &pipelines.gather,
                &[
                    (&*x.raw, 0),
                    (&*mapping.raw, route_offset),
                    (&*gathered.raw, 0),
                    (&*dimensions.raw, 0),
                    (&*dimensions.raw, 12),
                    (&*counts.raw, count_offset),
                ],
                gpu::size((count * input_dim).div_ceil(t), 1),
                gpu::size(t, 1),
            );
            if fused {
                let p = &pipelines.gate_up;
                let sg = simdgroups_for(p);
                gpu::dispatch_with_offsets(
                    encoder,
                    p,
                    &[
                        (&*gathered.raw, 0),
                        (&*gw.raw, 0),
                        (&*uw.raw, 0),
                        (&*activated.raw, 0),
                        (&*dimensions.raw, 0),
                        (&*dimensions.raw, 4),
                        (&*counts.raw, count_offset),
                    ],
                    gpu::size(intermediate_dim.div_ceil(sg * 4), count),
                    gpu::size(sg * 32, 1),
                );
            } else if let (Some(gate), Some(up)) = (&gate, &up) {
                for (w, result) in [(gw, gate), (uw, up)] {
                    let mut bindings = vec![(&*gathered.raw, 0)];
                    bindings.extend((0..8).map(|_| (&*w.raw, 0)));
                    bindings.extend([
                        (&*result.raw, 0),
                        (&*dimensions.raw, 0),
                        (&*dimensions.raw, 4),
                        (&*counts.raw, count_offset),
                    ]);
                    gpu::dispatch_with_offsets(
                        encoder,
                        gate_pipeline,
                        &bindings,
                        gpu::size(intermediate_dim.div_ceil(gate_sg * 4), count),
                        gpu::size(gate_sg * 32, 1),
                    );
                }
                let t = threads(&backend.swiglu_pipeline);
                gpu::dispatch_with_offsets(
                    encoder,
                    &backend.swiglu_pipeline,
                    &[
                        (&*gate.raw, 0),
                        (&*up.raw, 0),
                        (&*activated.raw, 0),
                        (&*activation_counts.raw, count_offset),
                    ],
                    gpu::size((count * intermediate_dim).div_ceil(t), 1),
                    gpu::size(t, 1),
                );
            }
            let (p, cooperative, rows_per_sg) = match (backend.llamacpp_kernels, dt) {
                (true, GgmlType::Iq4Xs) => (&backend.gemv_iq4xs_llamacpp_multix_pipeline, true, 4),
                (true, _) => (&backend.gemv_iq3xxs_llamacpp_multix_pipeline, true, 4),
                (false, GgmlType::Iq4Xs) => {
                    (&backend.gemv_iq4xs_grouped8_multix_pipeline, false, 1)
                }
                (false, _) => (&backend.gemv_iq3xxs_grouped8_multix_simd_pipeline, true, 1),
            };
            let t = if cooperative {
                simdgroups_for(p) * 32
            } else {
                threads(p).min(output_dim)
            };
            let coverage = if cooperative { t / 32 * rows_per_sg } else { t };
            let mut bindings: Vec<_> = (0..8)
                .map(|slot| {
                    (
                        &*activated.raw,
                        slot.min(count - 1) * intermediate_dim * size_of::<f32>(),
                    )
                })
                .collect();
            bindings.extend((0..8).map(|_| (&*dw.raw, 0)));
            bindings.extend([
                (&*down.raw, 0),
                (&*dimensions.raw, 4),
                (&*dimensions.raw, 8),
                (&*counts.raw, count_offset),
            ]);
            gpu::dispatch_with_offsets(
                encoder,
                p,
                &bindings,
                gpu::size(output_dim.div_ceil(coverage), count),
                gpu::size(t, 1),
            );
            let t = threads(&pipelines.scatter);
            gpu::dispatch_with_offsets(
                encoder,
                &pipelines.scatter,
                &[
                    (&*down.raw, 0),
                    (&*mapping.raw, route_offset),
                    (&*parts.raw, 0),
                    (&*dimensions.raw, 8),
                    (&*counts.raw, count_offset),
                ],
                gpu::size((count * output_dim).div_ceil(t), 1),
                gpu::size(t, 1),
            );
        }
        let p = &backend.weighted_sum_experts_pipeline;
        let t = threads(p).min(output_dim);
        for row in 0..rows {
            gpu::dispatch_with_offsets(
                encoder,
                p,
                &[
                    (&*parts.raw, row * slots * output_dim * size_of::<f32>()),
                    (&*weights.raw, row * slots * size_of::<f32>()),
                    (&*output.raw, row * output_dim * size_of::<f32>()),
                    (&*dimensions.raw, 12),
                    (&*dimensions.raw, 8),
                ],
                gpu::size(output_dim.div_ceil(t), 1),
                gpu::size(t, 1),
            );
        }
    });
    let result = output.as_slice().to_vec();
    for buffer in [x, weights, gathered, activated, down, parts, output] {
        pool.release(buffer);
    }
    for buffer in [gate, up].into_iter().flatten() {
        pool.release(buffer);
    }
    for buffer in [mapping, dimensions, counts, activation_counts] {
        pool.release(buffer);
    }
    Ok(Some(result))
}
