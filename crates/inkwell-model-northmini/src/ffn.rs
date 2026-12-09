//! North-Mini dense FFN and streamed routed-expert execution.

use super::{GgufFile, NorthMiniModel, RoutingDecision, TensorInfo};

use std::io;
use std::path::Path;

/// The per-position expert handle slots a routed `MoE` layer fills in: one
/// entry per routed expert, [`None`] until that expert's weights are
/// resident.
type Slots = Vec<Option<inkwell_core::DeviceHandle>>;

impl NorthMiniModel {
    /// Runs a dense `SwiGLU` FFN on the already-normed hidden state `normed`
    /// (`[seq_len, hidden_dim]`) and returns the raw FFN output
    /// (`[seq_len, hidden_dim]`), without the residual added, as in
    /// [`Self::attention_forward`].
    ///
    /// # Panics
    ///
    /// Panics if `load_dense_ffn_layer` hasn't been called for `layer`.
    #[must_use]
    pub fn dense_ffn_forward<B: inkwell_core::ComputeBackend>(
        &self,
        normed: &[f32],
        seq_len: usize,
        layer: usize,
        backend: &mut B,
    ) -> Vec<f32> {
        let w = self.dense_ffn_weights[layer].as_ref().unwrap_or_else(|| {
            panic!(
                "dense FFN weights for layer {layer} not loaded — call load_dense_ffn_layer first"
            )
        });

        // Handles uploaded once by `load_dense_ffn_layer`.
        let gate_out = backend
            .matmul(w.gate, normed, seq_len, self.config.hidden_dim)
            .expect("cached dense ffn gate matmul should succeed");
        let up_out = backend
            .matmul(w.up, normed, seq_len, self.config.hidden_dim)
            .expect("cached dense ffn up matmul should succeed");
        let activated = inkwell_core::swiglu(&gate_out, &up_out);
        backend
            .matmul(w.down, &activated, seq_len, w.ffn_dim)
            .expect("cached dense ffn down matmul should succeed")
    }

    /// Runs layer `layer`'s sparse `MoE` FFN on one token's already-normed
    /// hidden state (`normed_row`, length `hidden_dim`) and returns the raw
    /// FFN output (length `hidden_dim`), without the residual added, as in
    /// [`Self::attention_forward`] and [`Self::dense_ffn_forward`].
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `reader` fails, or if an expert tensor's
    /// `ggml_type` has no dequantization support yet.
    ///
    /// # Panics
    ///
    /// Panics if `decision.routed_experts.len() != decision.routed_weights.len()`,
    /// or if layer `layer` has no expert tensors.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_lines)] // read/upload/dispatch telemetry timing, not new logic
    pub fn moe_ffn_forward<B: inkwell_core::ComputeBackend>(
        &self,
        normed_row: &[f32],
        layer: usize,
        decision: &RoutingDecision,
        path: &Path,
        file: &GgufFile,
        backend: &mut B,
        expert_cache: &mut inkwell_gguf::ByteQuotaCache,
        gpu_expert_cache: &mut inkwell_core::ExpertGpuCache,
    ) -> io::Result<Vec<f32>> {
        assert_eq!(
            decision.routed_experts.len(),
            decision.routed_weights.len(),
            "routed_experts and routed_weights must be the same length"
        );

        let experts = &self.experts_by_layer[layer];
        let gate_tensor = experts
            .iter()
            .find(|t| t.name.contains("ffn_gate_exps"))
            .expect("gate expert tensor present");
        let up_tensor = experts
            .iter()
            .find(|t| t.name.contains("ffn_up_exps"))
            .expect("up expert tensor present");
        let down_tensor = experts
            .iter()
            .find(|t| t.name.contains("ffn_down_exps"))
            .expect("down expert tensor present");

        let total_file_len = std::fs::metadata(path)?.len();
        let mut accum = vec![0.0f32; self.config.hidden_dim];

        // Each routed expert's `DeviceHandle` comes from `gpu_expert_cache`
        // first; only a miss falls through to `ByteQuotaCache`'s disk-to-RAM
        // leg. Handles are not freed here: `gpu_expert_cache` owns their
        // lifetime across calls. Keys are `(tensor.name, expert_index)`,
        // since the GGUF tensor name already encodes layer and gate/up/down.
        //
        // Misses are resolved in two passes rather than one expert at a time:
        // GPU-cache hits first, then all remaining misses read concurrently
        // via `ByteQuotaCache::get_or_read_many` and uploaded sequentially
        // (backend calls are not safe to run concurrently). A routed
        // selection is scattered across each tensor, so serial reads leave
        // the device queue at depth 1.
        let routed_len = decision.routed_experts.len();
        let mut gate_handles: Vec<Option<inkwell_core::DeviceHandle>> = vec![None; routed_len];
        let mut up_handles: Vec<Option<inkwell_core::DeviceHandle>> = vec![None; routed_len];
        let mut down_handles: Vec<Option<inkwell_core::DeviceHandle>> = vec![None; routed_len];

        // (position, kind slot 0=gate/1=up/2=down, tensor, expert_index)
        let mut misses: Vec<(usize, u8, &TensorInfo, usize)> = Vec::new();
        let resolve_start = std::time::Instant::now();
        for (pos, &expert_id) in decision.routed_experts.iter().enumerate() {
            let expert_index = usize::try_from(expert_id).unwrap_or(usize::MAX);
            for (kind, tensor, slot) in [
                (0u8, gate_tensor, &mut gate_handles),
                (1u8, up_tensor, &mut up_handles),
                (2u8, down_tensor, &mut down_handles),
            ] {
                let key = (tensor.name.clone(), expert_index);
                if let Some(handle) = gpu_expert_cache.get(&key) {
                    inkwell_telemetry::record_expert_cache_hit();
                    slot[pos] = Some(handle);
                } else {
                    inkwell_telemetry::record_expert_cache_miss();
                    misses.push((pos, kind, tensor, expert_index));
                }
            }
        }
        inkwell_telemetry::record_expert_resolve(
            u64::try_from(resolve_start.elapsed().as_micros()).unwrap_or(u64::MAX),
        );

        // GPU-compute/disk-I/O overlap: dispatch gate/up for the already
        // GPU-resident routed experts, which need no I/O, while reading the
        // missing experts from disk on this thread. The two use independent
        // resources.
        let mut hit_gate_up_calls: Vec<(inkwell_core::DeviceHandle, &[f32])> = Vec::new();
        let mut hit_gate_up_positions: Vec<(usize, u8)> = Vec::new();
        for (pos, (kind, handle)) in gate_handles
            .iter()
            .map(|h| (0u8, h))
            .chain(up_handles.iter().map(|h| (1u8, h)))
            .enumerate()
            .map(|(i, (kind, h))| (i % routed_len, (kind, h)))
        {
            if let Some(h) = handle {
                hit_gate_up_calls.push((*h, normed_row));
                hit_gate_up_positions.push((pos, kind));
            }
        }

        // Takes the three slot vecs as parameters instead of capturing them
        // mutably: the split path below reads the already-resolved hit
        // handles while this closure is still alive.
        let mut resolve_misses = |backend: &mut B,
                                  gate_handles: &mut Slots,
                                  up_handles: &mut Slots,
                                  down_handles: &mut Slots|
         -> io::Result<()> {
            if misses.is_empty() {
                return Ok(());
            }
            let read_start = std::time::Instant::now();
            let requests: Vec<(&TensorInfo, usize)> = misses
                .iter()
                .map(|&(_, _, tensor, idx)| (tensor, idx))
                .collect();
            let (raws, read_stats) = expert_cache
                .get_or_read_many_shared_with_stats(path, file, &requests, total_file_len)
                .map_err(io::Error::other)?;
            // `record_expert_read` stays the full demand-resolution wall
            // clock; the phases below say how much of it was disk and how
            // much was scheduling or cache bookkeeping.
            inkwell_telemetry::record_expert_read(
                u64::try_from(read_start.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
            inkwell_telemetry::record_expert_read_queue_wait(read_stats.queue_wait_micros);
            inkwell_telemetry::record_expert_read_syscall(read_stats.syscall_micros);
            inkwell_telemetry::record_expert_cache_maintenance(read_stats.cache_maintenance_micros);
            inkwell_telemetry::record_expert_reader_jobs(read_stats.jobs);

            let upload_start = std::time::Instant::now();
            for ((pos, kind, tensor, expert_index), raw) in misses.iter().zip(&raws) {
                let key = (tensor.name.clone(), *expert_index);
                let elements_per_expert = usize::try_from(tensor.shape[0]).unwrap_or(0)
                    * usize::try_from(tensor.shape[1]).unwrap_or(0);
                let handle = gpu_expert_cache
                    .insert_bytes(
                        backend,
                        &key,
                        tensor.ggml_type,
                        raw,
                        elements_per_expert as u64,
                    )
                    .map_err(|e| io::Error::other(e.to_string()))?;
                let slot = match kind {
                    0 => &mut *gate_handles,
                    1 => &mut *up_handles,
                    _ => &mut *down_handles,
                };
                slot[*pos] = Some(handle);
            }
            inkwell_telemetry::record_expert_upload(
                u64::try_from(upload_start.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
            Ok(())
        };

        // Per-layer format check, not a blanket backend capability flag: this
        // model's `ffn_down_exps` uses a different quantization on a few
        // layers, where `moe_experts_fused` returns `None` no matter what the
        // backend supports in general. Gating on the backend alone would skip
        // the hit-group dispatch on those layers and leave hit experts
        // unresolved.
        let fused_eligible = backend.moe_experts_fused_eligible_format(
            gate_tensor.ggml_type,
            up_tensor.ggml_type,
            down_tensor.ggml_type,
        );
        // Resident/missing split: when the fused path applies and the routed
        // selection mixes fully-resident and missing experts, commit the
        // fused dispatch over the resident subset without waiting, read the
        // missing experts while it computes, then dispatch those and sum the
        // two weighted partials. This is exact because the weighted expert
        // sum is linear over disjoint subsets. Falls through to the ordinary
        // resolve-then-dispatch order when there is nothing to overlap or the
        // backend cannot defer.
        if fused_eligible {
            let hit_positions: Vec<usize> = (0..routed_len)
                .filter(|&pos| {
                    gate_handles[pos].is_some()
                        && up_handles[pos].is_some()
                        && down_handles[pos].is_some()
                })
                .collect();
            // The split is only worth it when enough experts are missing that
            // their reads can hide behind the resident experts' compute: the
            // second fused dispatch costs an extra command buffer. Opt-in via
            // `INKWELL_MOE_SPLIT`.
            let missing_expert_count = routed_len - hit_positions.len();
            if hit_positions.len() >= 2
                && missing_expert_count >= 3
                && std::env::var_os("INKWELL_MOE_SPLIT").is_some()
            {
                let hit_calls: Vec<_> = hit_positions
                    .iter()
                    .map(|&pos| {
                        (
                            gate_handles[pos].expect("hit position"),
                            up_handles[pos].expect("hit position"),
                            down_handles[pos].expect("hit position"),
                        )
                    })
                    .collect();
                let hit_weights: Vec<f32> = hit_positions
                    .iter()
                    .map(|&pos| decision.routed_weights[pos])
                    .collect();
                let fused_start = std::time::Instant::now();
                let pending = backend
                    .moe_experts_fused_weighted_begin(
                        &hit_calls,
                        &hit_weights,
                        normed_row,
                        self.config.hidden_dim,
                        self.config.expert_ffn_dim,
                        self.config.hidden_dim,
                    )
                    .map_err(|e| io::Error::other(e.to_string()))?;
                if let Some(pending) = pending {
                    resolve_misses(
                        backend,
                        &mut gate_handles,
                        &mut up_handles,
                        &mut down_handles,
                    )?;
                    let miss_positions: Vec<usize> = (0..routed_len)
                        .filter(|pos| !hit_positions.contains(pos))
                        .collect();
                    let miss_calls: Vec<_> = miss_positions
                        .iter()
                        .map(|&pos| {
                            (
                                gate_handles[pos].expect("resolved by resolve_misses"),
                                up_handles[pos].expect("resolved by resolve_misses"),
                                down_handles[pos].expect("resolved by resolve_misses"),
                            )
                        })
                        .collect();
                    let miss_weights: Vec<f32> = miss_positions
                        .iter()
                        .map(|&pos| decision.routed_weights[pos])
                        .collect();
                    let miss_out = backend
                        .moe_experts_fused_weighted(
                            &miss_calls,
                            &miss_weights,
                            normed_row,
                            self.config.hidden_dim,
                            self.config.expert_ffn_dim,
                            self.config.hidden_dim,
                        )
                        .map_err(|e| io::Error::other(e.to_string()))?;
                    let hit_out = backend
                        .moe_experts_fused_weighted_finish(pending)
                        .map_err(|e| io::Error::other(e.to_string()))?;
                    // `fused_eligible` held for this layer, so a `None` here
                    // is a format inconsistency, not a fallback case.
                    let miss_out = miss_out.ok_or_else(|| {
                        io::Error::other(
                            "fused-eligible layer refused the miss-subset fused dispatch",
                        )
                    })?;
                    inkwell_telemetry::record_expert_moe_fused(
                        u64::try_from(fused_start.elapsed().as_micros()).unwrap_or(u64::MAX),
                    );
                    let accum_start = std::time::Instant::now();
                    for ((a, h), m) in accum.iter_mut().zip(&hit_out).zip(&miss_out) {
                        *a += h + m;
                    }
                    inkwell_telemetry::record_expert_accum(
                        u64::try_from(accum_start.elapsed().as_micros()).unwrap_or(u64::MAX),
                    );
                    gpu_expert_cache.unpin_all();
                    return Ok(accum);
                }
            }
        }

        let (hit_gate_up_outs, read_upload_result) = if fused_eligible {
            // The fused implementation recomputes gate/up itself, so resolve
            // misses but never dispatch the speculative hit work: doing both
            // would compute gate/up twice on the critical path.
            Ok::<_, io::Error>((
                Vec::new(),
                resolve_misses(
                    backend,
                    &mut gate_handles,
                    &mut up_handles,
                    &mut down_handles,
                ),
            ))
        } else {
            let hit_overlap_start = std::time::Instant::now();
            let result = backend
                .dispatch_with_cpu_overlap(&hit_gate_up_calls, |backend| {
                    resolve_misses(
                        backend,
                        &mut gate_handles,
                        &mut up_handles,
                        &mut down_handles,
                    )
                })
                .map_err(|e| io::Error::other(e.to_string()))?;
            inkwell_telemetry::record_expert_hit_overlap(
                u64::try_from(hit_overlap_start.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
            Ok(result)
        }?;
        read_upload_result?;

        let gate_handles: Vec<inkwell_core::DeviceHandle> = gate_handles
            .into_iter()
            .map(|h| h.expect("every gate handle resolved"))
            .collect();
        let up_handles: Vec<inkwell_core::DeviceHandle> = up_handles
            .into_iter()
            .map(|h| h.expect("every up handle resolved"))
            .collect();
        let down_handles: Vec<inkwell_core::DeviceHandle> = down_handles
            .into_iter()
            .map(|h| h.expect("every down handle resolved"))
            .collect();

        // A backend may keep gate/up, SwiGLU and down inside one command
        // buffer, removing the host readback of gate/up activations, the CPU
        // SwiGLU pass and the per-expert activation re-upload. One that
        // cannot returns `None` and takes the path below.
        let fused_expert_calls: Vec<_> = gate_handles
            .iter()
            .zip(&up_handles)
            .zip(&down_handles)
            .map(|((&gate, &up), &down)| (gate, up, down))
            .collect();
        let fused_start = std::time::Instant::now();
        let fused_result = backend
            .moe_experts_fused_weighted(
                &fused_expert_calls,
                &decision.routed_weights,
                normed_row,
                self.config.hidden_dim,
                self.config.expert_ffn_dim,
                self.config.hidden_dim,
            )
            .map_err(|e| io::Error::other(e.to_string()))?;
        if fused_result.is_some() {
            inkwell_telemetry::record_expert_moe_fused(
                u64::try_from(fused_start.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
        }
        if let Some(output) = fused_result {
            let accum_start = std::time::Instant::now();
            for (a, e) in accum.iter_mut().zip(output) {
                *a += e;
            }
            inkwell_telemetry::record_expert_accum(
                u64::try_from(accum_start.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
            gpu_expert_cache.unpin_all();
            return Ok(accum);
        }

        // The miss group's gate/up is dispatched synchronously: its data only
        // just landed on the device, so there is nothing left to overlap.
        let mut miss_gate_up_calls: Vec<(inkwell_core::DeviceHandle, &[f32])> = Vec::new();
        let mut miss_gate_up_positions: Vec<(usize, u8)> = Vec::new();
        let hit_position_set: std::collections::HashSet<(usize, u8)> =
            hit_gate_up_positions.iter().copied().collect();
        for pos in 0..routed_len {
            if !hit_position_set.contains(&(pos, 0)) {
                miss_gate_up_calls.push((gate_handles[pos], normed_row));
                miss_gate_up_positions.push((pos, 0));
            }
            if !hit_position_set.contains(&(pos, 1)) {
                miss_gate_up_calls.push((up_handles[pos], normed_row));
                miss_gate_up_positions.push((pos, 1));
            }
        }
        let miss_gate_up_outs = if miss_gate_up_calls.is_empty() {
            Vec::new()
        } else {
            let miss_dispatch_start = std::time::Instant::now();
            let outputs = backend
                .matvec_multi(&miss_gate_up_calls)
                .map_err(|e| io::Error::other(e.to_string()))?;
            inkwell_telemetry::record_expert_dispatch_gate_up(
                u64::try_from(miss_dispatch_start.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
            outputs
        };

        // Reassemble gate/up outputs into the original routed-expert order:
        // the hit and miss vectors are each in their own dispatch order.
        let mut gate_out_by_pos: Vec<Option<Vec<f32>>> = vec![None; routed_len];
        let mut up_out_by_pos: Vec<Option<Vec<f32>>> = vec![None; routed_len];
        for (&(pos, kind), out) in hit_gate_up_positions
            .iter()
            .zip(hit_gate_up_outs)
            .chain(miss_gate_up_positions.iter().zip(miss_gate_up_outs))
        {
            let slot = if kind == 0 {
                &mut gate_out_by_pos
            } else {
                &mut up_out_by_pos
            };
            slot[pos] = Some(out);
        }

        let activation_start = std::time::Instant::now();
        let activated: Vec<Vec<f32>> = gate_out_by_pos
            .into_iter()
            .zip(up_out_by_pos)
            .map(|(gate_out, up_out)| {
                inkwell_core::swiglu(
                    &gate_out.expect("every gate output resolved"),
                    &up_out.expect("every up output resolved"),
                )
            })
            .collect();
        inkwell_telemetry::record_expert_activation(
            u64::try_from(activation_start.elapsed().as_micros()).unwrap_or(u64::MAX),
        );

        let down_calls: Vec<(inkwell_core::DeviceHandle, &[f32])> = down_handles
            .iter()
            .zip(&activated)
            .map(|(&handle, act)| (handle, act.as_slice()))
            .collect();
        let down_dispatch_start = std::time::Instant::now();
        let down_outs = backend
            .matvec_multi(&down_calls)
            .map_err(|e| io::Error::other(e.to_string()))?;
        inkwell_telemetry::record_expert_dispatch_down(
            u64::try_from(down_dispatch_start.elapsed().as_micros()).unwrap_or(u64::MAX),
        );

        for (expert_out, &weight) in down_outs.into_iter().zip(&decision.routed_weights) {
            for (a, e) in accum.iter_mut().zip(&expert_out) {
                *a += weight * e;
            }
        }

        // Every handle resolved by this call has been consumed by both
        // `matvec_multi` rounds, so it is safe to unpin them for eviction.
        gpu_expert_cache.unpin_all();

        Ok(accum)
    }
}
