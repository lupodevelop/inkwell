//! Experimental routed-expert-major schedule. Each chunk bounds activation
//! scratch. The optional command graph pins a budget-admitted resident group;
//! the fallback releases pins between synchronous expert calls.
//! Shared experts retain their existing fused path and reduction order.
//!
//! Eligible backends keep each expert batch fused on device. Unsupported
//! formats retain the separate-matrix fallback. Measure representative route
//! overlap with `benchmark_grouped_prefill_iq1s` before enabling this experiment.

use super::RoutingDecision;
use super::{
    ComputeBackend, ExpertGpuCache, FfnPart, FfnSlot, GgufError, InklingConfig, InklingTrace,
    InklingWeights, LayerWeights, Mat, apply_mat, moe_ffn_decision, resolve_quant, route_for_ffn,
    shared_ffn,
};

const CHUNK_ROWS: usize = 16;

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn grouped_moe_ffn<B: ComputeBackend, W: InklingWeights, T: InklingTrace + ?Sized>(
    cfg: &InklingConfig,
    w: &LayerWeights,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    input: &[f32],
    trace: &mut T,
) -> Result<Vec<f32>, GgufError> {
    let dim = cfg.hidden_dim;
    let routed_count = cfg.experts_used.min(cfg.num_experts);
    let slots = routed_count;
    let li = i32::try_from(layer).unwrap_or(-1);
    let mut output = Vec::with_capacity(input.len());
    // Attention has completed; no device handle from it is in flight here.
    cache.unpin_all();
    for (chunk_index, chunk) in input.chunks(CHUNK_ROWS * dim).enumerate() {
        let decisions: Vec<_> = chunk
            .chunks_exact(dim)
            .enumerate()
            .map(|(row, x)| {
                route_for_ffn(cfg, w, x, li, chunk_index * CHUNK_ROWS + row, trace, None)
            })
            .collect();
        let rows = decisions.len();
        // Preserve each token's routing order, independently of expert execution order.
        let groups = group_assignments(cfg.num_experts, &decisions);
        if let Some(reduced) = try_routed_graph(
            cfg, weights, backend, cache, layer, chunk, &decisions, &groups,
        )? {
            output.extend(finish_shared(
                cfg,
                weights,
                backend,
                cache,
                layer,
                chunk,
                &decisions,
                &reduced,
                chunk_index * CHUNK_ROWS,
                trace,
            )?);
            continue;
        }

        // The older per-expert fallback needs at least a halving in submissions.
        // Reject it before scratch allocation or format reads when sharing is low.
        let active = groups.iter().filter(|group| !group.is_empty()).count();
        let should_group = 2 * (active + 1) <= rows
            && match groups.iter().position(|group| !group.is_empty()) {
                Some(expert) => {
                    batch_format_supported(weights, backend, layer, FfnSlot::Routed(expert))?
                }
                None => false,
            };
        if !should_group {
            for (row, decision) in decisions.iter().enumerate() {
                let result = moe_ffn_decision(
                    cfg,
                    weights,
                    backend,
                    cache,
                    layer,
                    &chunk[row * dim..(row + 1) * dim],
                    chunk_index * CHUNK_ROWS + row,
                    trace,
                    decision,
                );
                cache.unpin_all();
                output.extend(result?);
            }
            continue;
        }
        let mut parts = vec![0.0f32; rows * slots * dim];
        let mut all_fused = true;
        let routed_span = inkwell_telemetry::attrib::span("moe_routed");
        for (expert, assignments) in groups.iter().enumerate() {
            if assignments.is_empty() {
                continue;
            }
            let slot = FfnSlot::Routed(expert);
            let mut gathered = Vec::with_capacity(assignments.len() * dim);
            for &(row, _) in assignments {
                gathered.extend_from_slice(&chunk[row * dim..(row + 1) * dim]);
            }
            let (values, fused) = expert_batch(
                cfg,
                weights,
                backend,
                cache,
                layer,
                slot,
                &gathered,
                assignments.len(),
            )?;
            all_fused &= fused;
            for (batch_row, &(row, rank)) in assignments.iter().enumerate() {
                let offset = (row * slots + rank) * dim;
                parts[offset..offset + dim]
                    .copy_from_slice(&values[batch_row * dim..(batch_row + 1) * dim]);
            }
        }
        let reduced = reduce_routed(backend, &parts, &decisions, dim, all_fused)?;
        drop(routed_span);
        output.extend(finish_shared(
            cfg,
            weights,
            backend,
            cache,
            layer,
            chunk,
            &decisions,
            &reduced,
            chunk_index * CHUNK_ROWS,
            trace,
        )?);
    }
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn fused_batch<B: ComputeBackend, W: InklingWeights>(
    cfg: &InklingConfig,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    slot: FfnSlot,
    input: &[f32],
    rows: usize,
) -> Result<Option<Vec<f32>>, GgufError> {
    let gate = weights.ffn_mat(layer, FfnPart::Gate, slot)?;
    let up = weights.ffn_mat(layer, FfnPart::Up, slot)?;
    let down = weights.ffn_mat(layer, FfnPart::Down, slot)?;
    let quant = |matrix: &Mat| match matrix {
        Mat::Quant { ggml_type, .. } => Some(*ggml_type),
        Mat::F32(_) => None,
    };
    let (Some(gate_type), Some(up_type), Some(down_type)) =
        (quant(&gate), quant(&up), quant(&down))
    else {
        return Ok(None);
    };
    if !backend.moe_expert_batch_eligible_format(gate_type, up_type, down_type) {
        return Ok(None);
    }
    let (Some(gate), Some(up), Some(down)) = (
        resolve_quant(weights, backend, cache, &gate)?,
        resolve_quant(weights, backend, cache, &up)?,
        resolve_quant(weights, backend, cache, &down)?,
    ) else {
        return Ok(None);
    };
    backend
        .moe_expert_batch(
            (gate, up, down),
            input,
            rows,
            cfg.hidden_dim,
            cfg.expert_ffn_dim,
            cfg.hidden_dim,
        )
        .map_err(|error| GgufError::Io(std::io::Error::other(error.to_string())))
}

#[allow(clippy::too_many_arguments)]
fn unfused_batch<B: ComputeBackend, W: InklingWeights>(
    cfg: &InklingConfig,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    slot: FfnSlot,
    input: &[f32],
    rows: usize,
) -> Result<Vec<f32>, GgufError> {
    let (dim, intermediate) = (cfg.hidden_dim, cfg.expert_ffn_dim);
    let mut apply = |part, x: &[f32], in_dim, out_dim| {
        let result = (|| {
            let matrix = weights.ffn_mat(layer, part, slot)?;
            apply_mat(weights, backend, cache, &matrix, x, rows, in_dim, out_dim)
        })();
        // matmul returns host output synchronously. Also release on errors.
        cache.unpin_all();
        result
    };
    let gate = apply(FfnPart::Gate, input, dim, intermediate)?;
    let up = apply(FfnPart::Up, input, dim, intermediate)?;
    let activated = inkwell_core::swiglu(&gate, &up);
    apply(FfnPart::Down, &activated, intermediate, dim)
}

/// Routed experts are slices of the same three layer tensors, so one triple
/// describes the layer. F32 keeps the oracle's host fallback available.
fn batch_format_supported<B: ComputeBackend, W: InklingWeights>(
    weights: &W,
    backend: &B,
    layer: usize,
    slot: FfnSlot,
) -> Result<bool, GgufError> {
    let gate = weights.ffn_mat(layer, FfnPart::Gate, slot)?;
    let up = weights.ffn_mat(layer, FfnPart::Up, slot)?;
    let down = weights.ffn_mat(layer, FfnPart::Down, slot)?;
    match (gate, up, down) {
        (
            Mat::Quant {
                ggml_type: gate, ..
            },
            Mat::Quant { ggml_type: up, .. },
            Mat::Quant {
                ggml_type: down, ..
            },
        ) => Ok(backend.moe_expert_batch_eligible_format(gate, up, down)),
        _ => Ok(true),
    }
}

fn reduce_routed<B: ComputeBackend>(
    backend: &B,
    parts: &[f32],
    decisions: &[RoutingDecision],
    dim: usize,
    fused: bool,
) -> Result<Vec<f32>, GgufError> {
    let rows = decisions.len();
    let slots = decisions[0].routed_weights.len();
    if fused {
        let weights: Vec<_> = decisions
            .iter()
            .flat_map(|decision| decision.routed_weights.iter().copied())
            .collect();
        if let Some(result) = backend
            .moe_weighted_sum(parts, &weights, rows, slots, dim)
            .map_err(|error| GgufError::Io(std::io::Error::other(error.to_string())))?
        {
            return Ok(result);
        }
    }
    let mut result = vec![0.0; rows * dim];
    for (row, decision) in decisions.iter().enumerate() {
        for (rank, &weight) in decision.routed_weights.iter().enumerate() {
            let offset = (row * slots + rank) * dim;
            for (dst, &value) in result[row * dim..(row + 1) * dim]
                .iter_mut()
                .zip(&parts[offset..offset + dim])
            {
                *dst += weight * value;
            }
        }
    }
    Ok(result)
}

fn group_assignments(experts: usize, decisions: &[RoutingDecision]) -> Vec<Vec<(usize, usize)>> {
    let mut groups = vec![Vec::new(); experts];
    for (row, decision) in decisions.iter().enumerate() {
        for (rank, &expert) in decision.routed_experts.iter().enumerate() {
            groups[expert as usize].push((row, rank));
        }
    }
    groups
}

/// Release the whole expert's pins before fallback, return, or error propagation.
#[allow(clippy::too_many_arguments)]
fn expert_batch<B: ComputeBackend, W: InklingWeights>(
    cfg: &InklingConfig,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    slot: FfnSlot,
    input: &[f32],
    rows: usize,
) -> Result<(Vec<f32>, bool), GgufError> {
    let result = fused_batch(cfg, weights, backend, cache, layer, slot, input, rows);
    cache.unpin_all();
    if let Some(values) = result? {
        return Ok((values, true));
    }
    unfused_batch(cfg, weights, backend, cache, layer, slot, input, rows)
        .map(|values| (values, false))
}

/// Keep the original shared-expert reduction and trace order after either schedule.
#[allow(clippy::too_many_arguments)]
fn finish_shared<B: ComputeBackend, W: InklingWeights, T: InklingTrace + ?Sized>(
    cfg: &InklingConfig,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    input: &[f32],
    decisions: &[RoutingDecision],
    reduced: &[f32],
    row_offset: usize,
    trace: &mut T,
) -> Result<Vec<f32>, GgufError> {
    let dim = cfg.hidden_dim;
    let mut output = Vec::with_capacity(reduced.len());
    for (row, decision) in decisions.iter().enumerate() {
        let sum = reduced[row * dim..(row + 1) * dim].to_vec();
        trace.record(
            i32::try_from(layer).unwrap_or(-1),
            "moe_routed",
            row_offset + row,
            &sum,
        );
        let result = shared_ffn(
            cfg,
            weights,
            backend,
            cache,
            layer,
            &input[row * dim..(row + 1) * dim],
            decision,
            sum,
        );
        cache.unpin_all();
        output.extend(result?);
    }
    Ok(output)
}

/// Resolve a bounded set only after proving that the packed weights fit beside
/// the cache's resident class. Pins cover the entire synchronous command graph.
#[allow(clippy::too_many_arguments)]
fn try_routed_graph<B: ComputeBackend, W: InklingWeights>(
    cfg: &InklingConfig,
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    layer: usize,
    input: &[f32],
    decisions: &[RoutingDecision],
    groups: &[Vec<(usize, usize)>],
) -> Result<Option<Vec<f32>>, GgufError> {
    let active = groups.iter().filter(|group| !group.is_empty()).count();
    let slots = cfg.experts_used.min(cfg.num_experts);
    if !backend.moe_routed_batch_enabled()
        || !(1..=8).contains(&active)
        || !(1..=8).contains(&slots)
        || decisions.len() < 8
    {
        return Ok(None);
    }
    let mut matrices = Vec::with_capacity(active);
    let mut bytes = 0usize;
    for (expert, assignments) in groups.iter().enumerate() {
        if assignments.is_empty() {
            continue;
        }
        let slot = FfnSlot::Routed(expert);
        let triple = [
            weights.ffn_mat(layer, FfnPart::Gate, slot)?,
            weights.ffn_mat(layer, FfnPart::Up, slot)?,
            weights.ffn_mat(layer, FfnPart::Down, slot)?,
        ];
        let mut formats = Vec::with_capacity(3);
        for matrix in &triple {
            let Mat::Quant {
                ggml_type,
                elements,
                ..
            } = matrix
            else {
                return Ok(None);
            };
            formats.push(*ggml_type);
            let Some(size) = inkwell_gguf::quantized_byte_len(*ggml_type, *elements)
                .and_then(|size| usize::try_from(size).ok())
            else {
                return Ok(None);
            };
            let Some(total) = bytes.checked_add(size) else {
                return Ok(None);
            };
            bytes = total;
        }
        if !backend.moe_expert_batch_eligible_format(formats[0], formats[1], formats[2]) {
            return Ok(None);
        }
        matrices.push((triple, assignments));
    }
    if bytes
        > cache
            .budget_bytes()
            .saturating_sub(cache.resident_class_bytes().0)
    {
        return Ok(None);
    }
    let result = (|| {
        let _routed_span = inkwell_telemetry::attrib::span("moe_routed");
        let mut experts = Vec::with_capacity(active);
        for (triple, assignments) in &matrices {
            let mut handles = Vec::with_capacity(3);
            for matrix in triple {
                let Some(handle) = resolve_quant(weights, backend, cache, matrix)? else {
                    return Ok(None);
                };
                handles.push(handle);
            }
            experts.push(inkwell_core::RoutedExpert {
                weights: (handles[0], handles[1], handles[2]),
                destinations: assignments
                    .iter()
                    .map(|&(row, rank)| row * slots + rank)
                    .collect(),
            });
        }
        let routing_weights: Vec<_> = decisions
            .iter()
            .flat_map(|decision| decision.routed_weights.iter().copied())
            .collect();
        backend
            .moe_routed_batch(
                &experts,
                input,
                &routing_weights,
                decisions.len(),
                slots,
                cfg.hidden_dim,
                cfg.expert_ffn_dim,
                cfg.hidden_dim,
            )
            .map_err(|error| GgufError::Io(std::io::Error::other(error.to_string())))
    })();
    cache.unpin_all();
    result
}

#[cfg(all(test, target_os = "macos"))]
mod graph_tests {
    use super::*;
    use crate::{GpuBytes, LayerWeights, tiny};
    use inkwell_core::ModelArchitecture;
    use inkwell_gguf::GgmlType;
    use std::{cell::Cell, sync::Arc};

    struct QuantWeights {
        layer: LayerWeights,
        reads: Cell<usize>,
        fail_at: Cell<usize>,
    }

    impl InklingWeights for QuantWeights {
        fn load_layer(&mut self, _: usize) -> Result<(), GgufError> {
            Ok(())
        }
        fn layer(&self) -> &LayerWeights {
            &self.layer
        }
        fn embed_row(&self, _: u32) -> Result<Vec<f32>, GgufError> {
            unreachable!()
        }
        fn token_embd_norm(&self) -> &[f32] {
            &[]
        }
        fn output_norm(&self) -> &[f32] {
            &[]
        }
        fn ffn_mat(&self, layer: usize, part: FfnPart, slot: FfnSlot) -> Result<Mat, GgufError> {
            let FfnSlot::Routed(expert) = slot else {
                unreachable!()
            };
            Ok(Mat::Quant {
                name: crate::ffn_tensor_name(layer, part, slot),
                slice: Some(expert),
                ggml_type: if matches!(part, FfnPart::Down) {
                    GgmlType::Iq3Xxs
                } else {
                    GgmlType::Iq1S
                },
                elements: 512 * 256,
            })
        }
        fn quant_bytes(&self, name: &str, _: Option<usize>) -> Result<Arc<GpuBytes>, GgufError> {
            self.reads.set(self.reads.get() + 1);
            if self.reads.get() == self.fail_at.get() {
                return Err(GgufError::Io(std::io::Error::other(
                    "injected read failure",
                )));
            }
            let format = if name.contains("ffn_down") {
                GgmlType::Iq3Xxs
            } else {
                GgmlType::Iq1S
            };
            let bytes =
                usize::try_from(inkwell_gguf::quantized_byte_len(format, 512 * 256).unwrap())
                    .unwrap();
            Ok(Arc::new(GpuBytes::from_slice(&vec![0; bytes])))
        }
        fn output_logits<B: ComputeBackend>(
            &self,
            _: &mut B,
            _: &mut ExpertGpuCache,
            _: &[f32],
            _: usize,
        ) -> Result<Vec<f32>, GgufError> {
            unreachable!()
        }
    }

    #[test]
    #[ignore = "requires Metal device; cache admission and error cleanup"]
    #[allow(clippy::too_many_lines)]
    fn graph_admission_respects_budget_and_releases_pins() {
        let file =
            inkwell_gguf::GgufFile::parse(std::io::Cursor::new(tiny::tiny_gguf_bytes())).unwrap();
        let model = crate::InklingModel::from_gguf(&file).unwrap();
        let mut cfg = model.config().clone();
        cfg.hidden_dim = 512;
        cfg.expert_ffn_dim = 256;
        cfg.num_experts = 3;
        cfg.experts_used = 2;
        let weights = QuantWeights {
            layer: LayerWeights::default(),
            reads: Cell::new(0),
            fail_at: Cell::new(0),
        };
        let decisions: Vec<_> = (0..8u32)
            .map(|row| RoutingDecision {
                routed_experts: vec![row % 3, (row + 1) % 3],
                routed_weights: vec![0.7, 0.3],
                shared_experts: vec![],
                shared_weights: vec![],
            })
            .collect();
        let groups = group_assignments(3, &decisions);
        let input = vec![0.5; 8 * cfg.hidden_dim];
        let packed = 3 * (2 * 50 + 98) * (512 * 256 / 256);
        let resident_size = 34;
        let mut backend = inkwell_backend_metal::MetalBackend::new();
        backend.set_moe_command_graph(true);
        for budget in [packed + resident_size - 1, packed + resident_size] {
            let mut cache = ExpertGpuCache::new(budget);
            let resident = Mat::key("resident", None);
            cache.mark_resident([resident.clone()]);
            cache
                .insert(&mut backend, &resident, GgmlType::Q8_0, &[0; 34], 32)
                .unwrap();
            cache.unpin_all();
            weights.reads.set(0);
            let result = try_routed_graph(
                &cfg,
                &weights,
                &mut backend,
                &mut cache,
                0,
                &input,
                &decisions,
                &groups,
            )
            .unwrap();
            if budget < packed + resident_size {
                assert!(result.is_none());
                assert_eq!(
                    weights.reads.get(),
                    0,
                    "reject before reading/uploading experts"
                );
                assert_eq!(cache.resident_bytes(), resident_size);
            } else {
                assert_eq!(result.unwrap(), vec![0.0; input.len()]);
                assert_eq!(weights.reads.get(), 9);
                assert_eq!(cache.resident_bytes(), packed + resident_size);
            }
            assert!(cache.contains(&resident));
            cache.set_budget_bytes(0, &mut backend).unwrap();
            assert_eq!(cache.resident_bytes(), 0, "success must release all pins");
        }
        let mut cache = ExpertGpuCache::new(packed);
        weights.reads.set(0);
        weights.fail_at.set(2);
        assert!(
            try_routed_graph(
                &cfg,
                &weights,
                &mut backend,
                &mut cache,
                0,
                &input,
                &decisions,
                &groups
            )
            .is_err()
        );
        assert!(
            cache.resident_bytes() > 0,
            "first upload happened before injected error"
        );
        cache.set_budget_bytes(0, &mut backend).unwrap();
        assert_eq!(
            cache.resident_bytes(),
            0,
            "error must release existing pins"
        );
        weights.fail_at.set(0);
        weights.reads.set(0);
        // Unsupported execution shape after admission/loads must also unpin.
        cache.set_budget_bytes(packed, &mut backend).unwrap();
        cfg.hidden_dim = 256;
        assert!(
            try_routed_graph(
                &cfg,
                &weights,
                &mut backend,
                &mut cache,
                0,
                &input[..8 * 256],
                &decisions,
                &groups
            )
            .unwrap()
            .is_none()
        );
        cache.set_budget_bytes(0, &mut backend).unwrap();
        assert_eq!(
            cache.resident_bytes(),
            0,
            "backend fallback must release pins"
        );
        cfg.hidden_dim = 512;
        cache.set_budget_bytes(packed, &mut backend).unwrap();
        weights.reads.set(0);
        let short_groups = group_assignments(3, &decisions[..2]);
        assert!(
            try_routed_graph(
                &cfg,
                &weights,
                &mut backend,
                &mut cache,
                0,
                &input[..2 * 512],
                &decisions[..2],
                &short_groups
            )
            .unwrap()
            .is_none()
        );
        assert_eq!(
            weights.reads.get(),
            0,
            "small batches must keep the token path"
        );
        backend.set_moe_command_graph(false);
        assert!(
            try_routed_graph(
                &cfg,
                &weights,
                &mut backend,
                &mut cache,
                0,
                &input,
                &decisions,
                &groups
            )
            .unwrap()
            .is_none()
        );
        assert_eq!(
            weights.reads.get(),
            0,
            "disabled graph must not read experts"
        );
    }
}
