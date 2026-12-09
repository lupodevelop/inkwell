//! `ComputeBackend` implementation and device resource lifecycle.

use super::{AlignSpec, BackendError, ComputeBackend, DeviceHandle, GpuKvCache, MetalBackend, gpu};
use objc2_metal::MTLComputePipelineState;
use std::collections::HashMap;

use super::attention::{FusedAttnOutcome, fused_attention_start};
use super::moe::{
    MoeFusedOutcome, moe_experts_fused_grouped_iq2_iq3, moe_experts_fused_grouped_iq2_iq3_device,
    moe_experts_fused_grouped_iq2_iq3_weighted, moe_experts_fused_grouped_q5q6q8,
    moe_experts_fused_grouped_q5q6q8_weighted, moe_fused_format_eligible,
};

impl ComputeBackend for MetalBackend {
    fn name(&self) -> &'static str {
        "metal"
    }

    fn upload(&mut self, weights: &[f32]) -> Result<DeviceHandle, BackendError> {
        let handle = self.next_handle;
        self.next_handle += 1;
        self.buffers.insert(handle, self.gpu.buffer(weights));
        Ok(DeviceHandle(handle))
    }

    /// Registers quant formats with a fused Metal kernel directly as a
    /// zero-copy `MTLBuffer` wrapping `raw`'s own page-aligned memory
    /// (`gpu::Gpu::register_no_copy_buffer`) — no allocation, no memcpy —
    /// since those kernels dequantize on the fly. Every other format is
    /// dequantized then uploaded, like the trait default (written out here
    /// because a `dyn` call to the default from inside an override is not
    /// expressible).
    fn upload_quantized(
        &mut self,
        ggml_type: inkwell_gguf::GgmlType,
        raw: std::sync::Arc<inkwell_core::GpuBytes>,
        element_count: u64,
    ) -> Result<DeviceHandle, BackendError> {
        if matches!(
            ggml_type,
            inkwell_gguf::GgmlType::Q2K
                | inkwell_gguf::GgmlType::Q3K
                | inkwell_gguf::GgmlType::Q4K
                | inkwell_gguf::GgmlType::Q5K
                | inkwell_gguf::GgmlType::Q6K
                | inkwell_gguf::GgmlType::Iq2Xxs
                | inkwell_gguf::GgmlType::Iq3Xxs
                | inkwell_gguf::GgmlType::Iq4Xs
                | inkwell_gguf::GgmlType::Iq2S
                | inkwell_gguf::GgmlType::Iq1S
                | inkwell_gguf::GgmlType::Q8_0
                | inkwell_gguf::GgmlType::F32
        ) {
            let handle = self.next_handle;
            self.next_handle += 1;
            // SAFETY: the buffer aliases `raw`'s memory without copying.
            // The `Arc` clone stored alongside it keeps that memory alive
            // for exactly as long as the `quantized_buffers` entry: both
            // are removed and dropped together in `free()`, never before.
            let buf = unsafe { self.gpu.register_no_copy_buffer(&raw) };
            self.quantized_buffers.insert(handle, (ggml_type, buf, raw));
            return Ok(DeviceHandle(handle));
        }
        let dequantized = inkwell_gguf::dequantize(ggml_type, &raw, element_count)
            .map_err(|e| BackendError::Compute(e.to_string()))?;
        let handle = self.upload(&dequantized)?;
        self.dequantized_formats.insert(handle.0, ggml_type);
        Ok(handle)
    }

    fn matvec(&self, weights: DeviceHandle, input: &[f32]) -> Result<Vec<f32>, BackendError> {
        if let Some((ggml_type, qw, _)) = self.quantized_buffers.get(&weights.0) {
            return match ggml_type {
                inkwell_gguf::GgmlType::Q2K => self.matvec_q2k(qw, input),
                inkwell_gguf::GgmlType::Q3K => self.matvec_q3k(qw, input),
                inkwell_gguf::GgmlType::Q4K => self.matvec_q4k(qw, input),
                inkwell_gguf::GgmlType::Q5K => self.matvec_q5k(qw, input),
                inkwell_gguf::GgmlType::Q6K => self.matvec_q6k(qw, input),
                inkwell_gguf::GgmlType::Iq2Xxs => self.matvec_iq2xxs(qw, input),
                inkwell_gguf::GgmlType::Iq3Xxs => self.matvec_iq3xxs(qw, input),
                inkwell_gguf::GgmlType::Iq4Xs => self.matvec_iq4xs(qw, input),
                inkwell_gguf::GgmlType::Iq2S => self.matvec_iq2s(qw, input),
                inkwell_gguf::GgmlType::Iq1S => self.matvec_iq1s(qw, input),
                inkwell_gguf::GgmlType::Q8_0 => self.matvec_q80(qw, input),
                inkwell_gguf::GgmlType::F32 => self.matvec_f32_raw(qw, input),
                other => Err(BackendError::Compute(format!(
                    "no fused matvec kernel for {other:?}"
                ))),
            };
        }

        let w = self
            .buffers
            .get(&weights.0)
            .ok_or_else(|| BackendError::Compute(format!("unknown device handle {}", weights.0)))?;

        let k_dim = input.len();
        if k_dim == 0 || w.len % k_dim != 0 {
            return Err(BackendError::Compute(format!(
                "weight buffer length {} is not a multiple of input length {k_dim}",
                w.len
            )));
        }
        let n = w.len / k_dim;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        // N routinely exceeds one threadgroup's max thread count, and
        // dispatching more threads than the pipeline's
        // `maxTotalThreadsPerThreadgroup` does not error — it silently
        // computes wrong results. Split across threadgroups instead;
        // `thread_position_in_grid` is a global index, so the kernel is
        // unaffected by the split.
        let max_threads_per_group = self.gemv_pipeline.maxTotalThreadsPerThreadgroup().max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_pipeline,
                &[&x_buf.raw, &w.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// One dispatch for the whole batch: tries the tiled `simdgroup_matrix`
    /// kernel (`matmul_tiled`, `half` inputs, matrix units), falling back
    /// to `gemm_batch_f32` (one thread per output element) when the shape
    /// does not fit the tiled kernel's requirements.
    fn matmul(
        &self,
        weights: DeviceHandle,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if input.len() != rows * k_dim {
            return Err(BackendError::Compute(format!(
                "input length {} does not match rows*k_dim ({rows}*{k_dim}={})",
                input.len(),
                rows * k_dim
            )));
        }
        if let Some((ggml_type, qw, _)) = self.quantized_buffers.get(&weights.0) {
            return match ggml_type {
                inkwell_gguf::GgmlType::Q2K => self.matmul_q2k(qw, input, rows, k_dim),
                inkwell_gguf::GgmlType::Q3K => self.matmul_q3k(qw, input, rows, k_dim),
                inkwell_gguf::GgmlType::Q4K => self.matmul_q4k(qw, input, rows, k_dim),
                inkwell_gguf::GgmlType::Q5K => self.matmul_q5k(qw, input, rows, k_dim),
                inkwell_gguf::GgmlType::Q6K => self.matmul_q6k(qw, input, rows, k_dim),
                inkwell_gguf::GgmlType::Iq2Xxs => self.matmul_iq2xxs(qw, input, rows, k_dim),
                inkwell_gguf::GgmlType::Q8_0 => self.matmul_q80(qw, input, rows, k_dim),
                inkwell_gguf::GgmlType::F32 => self.matmul_f32_raw(qw, input, rows, k_dim),
                inkwell_gguf::GgmlType::Iq1S
                | inkwell_gguf::GgmlType::Iq3Xxs
                | inkwell_gguf::GgmlType::Iq4Xs
                    if rows > 1 =>
                {
                    self.matmul_serial_gemv(*ggml_type, qw, input, rows, k_dim)
                }
                // No batched kernel for this format yet, but there is a
                // fused *matvec* one: run it once per row rather than
                // refusing the call. A batched matmul is a row loop by
                // definition, so this is the same arithmetic, just one
                // dispatch per row instead of one for the batch — slower for
                // a long prefill, identical in result, and it keeps every
                // quantized format usable through the same entry point.
                _ => {
                    let mut out = Vec::new();
                    for r in 0..rows {
                        out.extend(self.matvec(weights, &input[r * k_dim..(r + 1) * k_dim])?);
                    }
                    Ok(out)
                }
            };
        }
        if rows > 0 {
            if let Some(tiled) = self.matmul_tiled(weights, input, rows, k_dim)? {
                return Ok(tiled);
            }
        }

        let w = self
            .buffers
            .get(&weights.0)
            .ok_or_else(|| BackendError::Compute(format!("unknown device handle {}", weights.0)))?;

        if k_dim == 0 || w.len % k_dim != 0 {
            return Err(BackendError::Compute(format!(
                "weight buffer length {} is not a multiple of k_dim {k_dim}",
                w.len
            )));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let n = w.len / k_dim;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(rows * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemm_batch_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group_n = max_threads_per_group.min(n).max(1);
        let num_groups_n = n.div_ceil(threads_per_group_n);

        // Grid height is exactly `rows`, one thread per threadgroup along
        // that axis, so `gid.y` is a valid row index by construction and
        // the kernel needs no bounds check on it (unlike `n`, which can
        // exceed one threadgroup and does need one).
        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemm_batch_pipeline,
                &[&x_buf.raw, &w.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups_n, rows),
                gpu::size(threads_per_group_n, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Batches every weight into one command buffer via
    /// `Self::matmul_batch_tiled` when possible, falling back to the
    /// trait default (looping [`ComputeBackend::matmul`], one round trip
    /// per weight) otherwise.
    fn matmul_batch(
        &self,
        weights: &[DeviceHandle],
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        if input.len() != rows * k_dim {
            return Err(BackendError::Compute(format!(
                "input length {} does not match rows*k_dim ({rows}*{k_dim}={})",
                input.len(),
                rows * k_dim
            )));
        }
        // `matmul_batch_tiled` only knows `self.buffers` (dequantized f32),
        // so any quantized handle in the batch must skip the ICB path and
        // go through `matmul`, which checks `quantized_buffers` first.
        let any_quantized = weights
            .iter()
            .any(|w| self.quantized_buffers.contains_key(&w.0));
        if !any_quantized {
            if let Some(batched) = self.matmul_batch_tiled(weights, input, rows, k_dim)? {
                return Ok(batched);
            }
        } else if weights.len() >= 2 {
            // All-quantized and all the same GgmlType (e.g. attention's
            // Q/K/V against the same input): one command buffer for the
            // whole group instead of `weights.len()` separate ones. See
            // `matmul_batch_same_format_quantized`'s doc comment.
            let types: Option<Vec<inkwell_gguf::GgmlType>> = weights
                .iter()
                .map(|w| self.quantized_buffers.get(&w.0).map(|(ty, ..)| *ty))
                .collect();
            if let Some(types) = types {
                if let [first, rest @ ..] = types.as_slice() {
                    if rest.iter().all(|ty| ty == first) {
                        let qws: Vec<&gpu::Buffer<u8>> = weights
                            .iter()
                            .map(|w| &self.quantized_buffers.get(&w.0).expect("checked above").1)
                            .collect();
                        if let Ok(batched) = self
                            .matmul_batch_same_format_quantized(*first, &qws, input, rows, k_dim)
                        {
                            return Ok(batched);
                        }
                        // Unsupported GgmlType for this path: fall through
                        // to the per-weight loop below.
                    }
                }
            }
        }
        weights
            .iter()
            .map(|&w| self.matmul(w, input, rows, k_dim))
            .collect()
    }

    /// One command buffer for the whole projection group, and — when the
    /// first three are `Q5_K` with matching K/V widths — **one dispatch**
    /// over their concatenated row space via `gemm_qkv_q5k_fused_simd`,
    /// instead of three dispatches of 4096/1024/1024 rows.
    ///
    /// The row count is what matters. K3 measured this GEMV family
    /// spanning a 10x throughput range purely on rows per dispatch (2.6
    /// GB/s at 2048, 26.1 at 201024), with Inkling's Q/K/V sitting at the
    /// bottom of that curve at 2.9 GB/s. Any projection past the third
    /// (Inkling's `Q8_0` `attn_r`) keeps its own dispatch — there is no
    /// mixed-format kernel — but rides in the same command buffer.
    ///
    /// Any weight without a batched kernel for its format sends the entire
    /// group back to [`ComputeBackend::matmul_batch`], rather than
    /// splitting it into a fast half and a slow half.
    fn attn_projections(
        &self,
        weights: &[DeviceHandle],
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        if rows == 0 || k_dim == 0 || weights.len() < 2 || input.len() != rows * k_dim {
            return self.matmul_batch(weights, input, rows, k_dim);
        }
        let Some(resolved) = self.resolve_projection_group(weights, k_dim) else {
            return self.matmul_batch(weights, input, rows, k_dim);
        };

        // The merged kernel indexes Q, then K, then V out of one row space,
        // so it needs all three in `Q5_K` and K and V the same width (GQA
        // gives that).
        //
        // `rows == 1` is a hard requirement, not a heuristic:
        // `gemm_qkv_q5k_fused_simd` spends its grid's row axis on the
        // concatenated *output* space and reads `x` from offset zero, so it
        // computes only the first input row. Decode is `rows == 1`; a
        // multi-row prefill takes the per-weight path. Dropping this guard
        // silently corrupts prefill — caught here by " Paris" (18.50)
        // becoming " one" (14.54).
        let merged = rows == 1
            && resolved.len() >= 3
            && resolved[..3]
                .iter()
                .all(|&(ty, ..)| ty == inkwell_gguf::GgmlType::Q5K)
            && resolved[1].3 == resolved[2].3;

        // Everything fallible or allocating happens here: `gpu.run` may
        // re-invoke its closure against a fresh command buffer.
        let x_buf = self.gpu.buffer_pooled(&self.buffer_pool, input);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer_pooled(&self.buffer_pool, &[k_dim_u32]);
        // Per weight, not once for the group: unlike every other batched
        // call site these projections do NOT share a `ggml_type` — Inkling's
        // group is three `Q5_K` plus one `Q8_0` — so the ported-kernel
        // decision is taken per matrix.
        //
        // This is what the `attn_qkv` stage's undiagnosed GPU time was.
        // `batched_quant_pipeline` hands back `gemm_batch_*`, one thread per
        // output row, and the grid below then asks for `min(1024, n)` threads
        // per threadgroup: at `attn_r`'s 512 output rows that is a *single*
        // threadgroup, i.e. one GPU core walking 2.2 MB of weights a byte at
        // a time. Measured by `diagnostic_attn_qkv_stage_kernels`: 0.3091
        // ms/layer at 7.2 GB/s, against 0.0148 at 150.4 for the port — 13.0
        // vs 0.6 ms/token over 42 layers, three quarters of the stage.
        let (prepared, kernels) = self.prepare_projection_dispatches(&resolved, rows)?;
        // Bound whether or not any weight wants it: the small-batch ports
        // take `rows` at buffer(5) and the decision is per matrix, so this is
        // one pooled scalar rather than a branch on the group.
        let rows_buf = self.gpu.buffer_pooled(
            &self.buffer_pool,
            &[u32::try_from(rows)
                .map_err(|_| BackendError::Compute("rows overflows u32".to_string()))?],
        );
        let merged_shape = if merged {
            let n_q = resolved[0].3;
            let n_kv = resolved[1].3;
            let (pipeline, threads, groups) = self.qkv_q5k_merged(n_q, n_kv);
            let n_q_buf = self.gpu.buffer_pooled(
                &self.buffer_pool,
                &[u32::try_from(n_q)
                    .map_err(|_| BackendError::Compute("n_q overflows u32".to_string()))?],
            );
            let n_kv_buf = self.gpu.buffer_pooled(
                &self.buffer_pool,
                &[u32::try_from(n_kv)
                    .map_err(|_| BackendError::Compute("n_kv overflows u32".to_string()))?],
            );
            Some((pipeline, threads, groups, n_q_buf, n_kv_buf))
        } else {
            None
        };

        // No barriers in this body: every dispatch reads the same read-only
        // `x_buf`/`k_buf` and writes its own `y_buf`, so the merged QKV
        // dispatch, the extra projections past it (Inkling's `Q8_0` `attn_r`)
        // and — on the non-merged branch — Q/K/V themselves are all mutually
        // independent. On a concurrent encoder they overlap; the whole point
        // is that a 1024-row projection cannot saturate memory alone.
        self.gpu.run_labeled_concurrent("attn_projections", |enc| {
            let rest_from =
                if let Some((pipeline, threads, groups, n_q_buf, n_kv_buf)) = &merged_shape {
                    gpu::dispatch(
                        enc,
                        pipeline,
                        &[
                            &x_buf.raw,
                            &prepared[0].qw.raw,
                            &prepared[1].qw.raw,
                            &prepared[2].qw.raw,
                            &prepared[0].y_buf.raw,
                            &prepared[1].y_buf.raw,
                            &prepared[2].y_buf.raw,
                            &k_buf.raw,
                            &n_q_buf.raw,
                            &n_kv_buf.raw,
                        ],
                        gpu::size(*groups, rows),
                        gpu::size(*threads, 1),
                    );
                    3
                } else {
                    0
                };
            for (p, &pipeline) in prepared.iter().zip(&kernels).skip(rest_from) {
                let mut bufs = vec![
                    &*x_buf.raw,
                    &*p.qw.raw,
                    &*p.y_buf.raw,
                    &*k_buf.raw,
                    &*p.n_buf.raw,
                ];
                if p.binds_rows {
                    bufs.push(&rows_buf.raw);
                }
                gpu::dispatch(
                    enc,
                    pipeline,
                    &bufs,
                    gpu::size(p.num_groups_n, p.grid_rows),
                    gpu::size(p.threads_per_group_n, 1),
                );
            }
        });

        Ok(prepared
            .iter()
            .map(|p| p.y_buf.as_slice().to_vec())
            .collect())
    }

    fn qkv_with_rope(
        &self,
        q: DeviceHandle,
        k: DeviceHandle,
        v: DeviceHandle,
        input: &[f32],
        rows: usize,
        k_dim: usize,
        rope: Option<inkwell_core::QkvRopeParams>,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), BackendError> {
        if let Some((q_buf, k_buf, v_buf)) =
            self.qkv_with_rope_fused(q, k, v, input, rows, k_dim, rope, None)?
        {
            return Ok((
                q_buf.as_slice().to_vec(),
                k_buf.as_slice().to_vec(),
                v_buf.as_slice().to_vec(),
            ));
        }
        let mut outs = self.matmul_batch(&[q, k, v], input, rows, k_dim)?;
        let v_out = outs.pop().expect("matmul_batch returned 3 outputs");
        let mut k_out = outs.pop().expect("matmul_batch returned 3 outputs");
        let mut q_out = outs.pop().expect("matmul_batch returned 3 outputs");
        if let Some(p) = rope {
            inkwell_core::apply_rope_at(
                &mut q_out,
                p.start_pos,
                rows,
                p.num_heads,
                p.head_dim,
                p.freq_base,
                p.style,
            );
            inkwell_core::apply_rope_at(
                &mut k_out,
                p.start_pos,
                rows,
                p.num_kv_heads,
                p.head_dim,
                p.freq_base,
                p.style,
            );
        }
        Ok((q_out, k_out, v_out))
    }

    /// Device-resident counterpart of [`Self::qkv_with_rope`]: the fused
    /// path keeps the three output buffers in `self.buffers` and returns
    /// handles, with no readback. Unsupported formats take the fallback
    /// path and upload its results, so callers always receive handles.
    #[allow(clippy::too_many_arguments)]
    fn qkv_with_rope_device(
        &mut self,
        q: DeviceHandle,
        k: DeviceHandle,
        v: DeviceHandle,
        input: &[f32],
        rows: usize,
        k_dim: usize,
        rope: Option<inkwell_core::QkvRopeParams>,
    ) -> Result<(DeviceHandle, DeviceHandle, DeviceHandle), BackendError> {
        if let Some((q_buf, k_buf, v_buf)) =
            self.qkv_with_rope_fused(q, k, v, input, rows, k_dim, rope, None)?
        {
            let handles = [self.next_handle, self.next_handle + 1, self.next_handle + 2];
            self.next_handle += 3;
            self.buffers.insert(handles[0], q_buf);
            self.buffers.insert(handles[1], k_buf);
            self.buffers.insert(handles[2], v_buf);
            return Ok((
                DeviceHandle(handles[0]),
                DeviceHandle(handles[1]),
                DeviceHandle(handles[2]),
            ));
        }

        let (q_out, k_out, v_out) =
            <Self as ComputeBackend>::qkv_with_rope(self, q, k, v, input, rows, k_dim, rope)?;
        Ok((
            self.upload(&q_out)?,
            self.upload(&k_out)?,
            self.upload(&v_out)?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn qkv_with_rope_device_cached(
        &mut self,
        q: DeviceHandle,
        k: DeviceHandle,
        v: DeviceHandle,
        input: &[f32],
        rows: usize,
        k_dim: usize,
        rope: Option<inkwell_core::QkvRopeParams>,
        cache: inkwell_core::KvCacheHandle,
        dim: usize,
        head_dim: usize,
    ) -> Result<(DeviceHandle, DeviceHandle, DeviceHandle), BackendError> {
        let Some(entry) = self.kv_caches.get(&cache.0) else {
            return Err(BackendError::Compute(format!(
                "unknown KV cache handle {}",
                cache.0
            )));
        };
        let end = entry.len.checked_add(rows).ok_or_else(|| {
            BackendError::Compute("fused KV cache length overflows usize".to_string())
        })?;
        if end > entry.capacity {
            return Err(BackendError::Compute(format!(
                "fused QKV/KV append would exceed capacity {}",
                entry.capacity
            )));
        }
        if let Some((q_buf, k_buf, v_buf)) = self.qkv_with_rope_fused(
            q,
            k,
            v,
            input,
            rows,
            k_dim,
            rope,
            Some((entry, dim, head_dim)),
        )? {
            let handles = [self.next_handle, self.next_handle + 1, self.next_handle + 2];
            self.next_handle += 3;
            self.buffers.insert(handles[0], q_buf);
            self.buffers.insert(handles[1], k_buf);
            self.buffers.insert(handles[2], v_buf);
            self.kv_caches
                .get_mut(&cache.0)
                .expect("cache checked above")
                .len = end;
            return Ok((
                DeviceHandle(handles[0]),
                DeviceHandle(handles[1]),
                DeviceHandle(handles[2]),
            ));
        }

        // Formats without a fused QKV matmul kernel take the generic path:
        // `qkv_with_rope_device` then a separate append. These are the two
        // calls the trait default makes, inlined here — calling the default
        // through `<Self as ComputeBackend>::...` would resolve back to this
        // override and recurse forever.
        let outputs = <Self as ComputeBackend>::qkv_with_rope_device(
            self, q, k, v, input, rows, k_dim, rope,
        )?;
        self.kv_cache_append_device(cache, outputs.1, outputs.2, rows, dim, head_dim)?;
        Ok(outputs)
    }

    fn matmul_device(
        &mut self,
        weights: DeviceHandle,
        input: DeviceHandle,
        rows: usize,
        k_dim: usize,
    ) -> Result<DeviceHandle, BackendError> {
        let input_buf = self.buffers.get(&input.0).ok_or_else(|| {
            BackendError::Compute(format!("unknown activation handle {}", input.0))
        })?;
        let Some((ggml_type, weight_buf, _)) = self.quantized_buffers.get(&weights.0) else {
            return Err(BackendError::Unavailable(
                "device-resident f32 matmul is not implemented",
            ));
        };
        let output =
            self.matmul_quantized_device_buffer(*ggml_type, weight_buf, input_buf, rows, k_dim)?;
        let handle = self.next_handle;
        self.next_handle += 1;
        self.buffers.insert(handle, output);
        Ok(DeviceHandle(handle))
    }

    fn matvec_device(
        &mut self,
        weights: DeviceHandle,
        input: DeviceHandle,
        rows: usize,
        k_dim: usize,
    ) -> Result<DeviceHandle, BackendError> {
        let input_buf = self.buffers.get(&input.0).ok_or_else(|| {
            BackendError::Compute(format!("unknown activation handle {}", input.0))
        })?;
        let weight_buf = self.buffers.get(&weights.0).ok_or_else(|| {
            BackendError::Compute(format!("unknown f32 weight handle {}", weights.0))
        })?;
        if k_dim == 0 || input_buf.len != rows * k_dim || weight_buf.len % k_dim != 0 {
            return Err(BackendError::Compute(
                "invalid device matvec shape".to_string(),
            ));
        }
        let output_dim = weight_buf.len / k_dim;
        let output = self.gpu.alloc(rows * output_dim);
        let k_dim_buf = self.gpu.buffer(&[u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("matvec k dimension overflows u32".to_string()))?]);
        let output_dim_buf = self.gpu.buffer(&[u32::try_from(output_dim).map_err(|_| {
            BackendError::Compute("matvec output dimension overflows u32".to_string())
        })?]);
        self.gpu.run_labeled("matvec_device", |enc| {
            if rows == 1 {
                let threads = self
                    .gemv_pipeline
                    .maxTotalThreadsPerThreadgroup()
                    .max(1)
                    .min(output_dim.max(1));
                gpu::dispatch(
                    enc,
                    &self.gemv_pipeline,
                    &[
                        &input_buf.raw,
                        &weight_buf.raw,
                        &output.raw,
                        &k_dim_buf.raw,
                        &output_dim_buf.raw,
                    ],
                    gpu::size(output_dim.div_ceil(threads), 1),
                    gpu::size(threads, 1),
                );
            } else {
                gpu::dispatch(
                    enc,
                    &self.gemm_batch_pipeline,
                    &[
                        &input_buf.raw,
                        &weight_buf.raw,
                        &output.raw,
                        &k_dim_buf.raw,
                        &output_dim_buf.raw,
                    ],
                    gpu::size(output_dim, rows),
                    gpu::size(1, 1),
                );
            }
        });
        let handle = self.next_handle;
        self.next_handle += 1;
        self.buffers.insert(handle, output);
        Ok(DeviceHandle(handle))
    }

    fn rms_norm_device(
        &mut self,
        input: DeviceHandle,
        weight: DeviceHandle,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<DeviceHandle, BackendError> {
        let input_buf = self.buffers.get(&input.0).ok_or_else(|| {
            BackendError::Compute(format!("unknown activation handle {}", input.0))
        })?;
        let weight_buf = self.buffers.get(&weight.0).ok_or_else(|| {
            BackendError::Compute(format!("unknown norm weight handle {}", weight.0))
        })?;
        if dim == 0 || input_buf.len != rows * dim || weight_buf.len != dim {
            return Err(BackendError::Compute(
                "invalid RMSNorm device shape".to_string(),
            ));
        }
        let output = self.gpu.alloc(rows * dim);
        let dim_buf = self.gpu.buffer(&[u32::try_from(dim)
            .map_err(|_| BackendError::Compute("RMSNorm dimension overflows u32".to_string()))?]);
        let rows_buf = self.gpu.buffer(&[u32::try_from(rows)
            .map_err(|_| BackendError::Compute("RMSNorm row count overflows u32".to_string()))?]);
        let eps_buf = self.gpu.buffer(&[eps]);
        self.gpu.run_labeled("rms_norm_device", |enc| {
            gpu::dispatch(
                enc,
                &self.rms_norm_pipeline,
                &[
                    &input_buf.raw,
                    &weight_buf.raw,
                    &output.raw,
                    &dim_buf.raw,
                    &rows_buf.raw,
                    &eps_buf.raw,
                ],
                gpu::size(rows.max(1), 1),
                gpu::size(1, 1),
            );
        });
        let handle = self.next_handle;
        self.next_handle += 1;
        self.buffers.insert(handle, output);
        Ok(DeviceHandle(handle))
    }

    fn add_device(
        &mut self,
        lhs: DeviceHandle,
        rhs: DeviceHandle,
        len: usize,
    ) -> Result<DeviceHandle, BackendError> {
        let lhs_buf = self.buffers.get(&lhs.0).ok_or_else(|| {
            BackendError::Compute(format!("unknown lhs activation handle {}", lhs.0))
        })?;
        let rhs_buf = self.buffers.get(&rhs.0).ok_or_else(|| {
            BackendError::Compute(format!("unknown rhs activation handle {}", rhs.0))
        })?;
        if lhs_buf.len != len || rhs_buf.len != len {
            return Err(BackendError::Compute(
                "invalid device add shape".to_string(),
            ));
        }
        let output = self.gpu.alloc(len);
        let len_buf = self.gpu.buffer(&[u32::try_from(len)
            .map_err(|_| BackendError::Compute("device add length overflows u32".to_string()))?]);
        let threads = self
            .add_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1)
            .min(len.max(1));
        self.gpu.run_labeled("add_device", |enc| {
            gpu::dispatch(
                enc,
                &self.add_pipeline,
                &[&lhs_buf.raw, &rhs_buf.raw, &output.raw, &len_buf.raw],
                gpu::size(len.div_ceil(threads), 1),
                gpu::size(threads, 1),
            );
        });
        let handle = self.next_handle;
        self.next_handle += 1;
        self.buffers.insert(handle, output);
        Ok(DeviceHandle(handle))
    }

    fn moe_routed_batch_enabled(&self) -> bool {
        self.moe_graph.is_some()
    }

    fn moe_routed_batch(
        &mut self,
        experts: &[inkwell_core::RoutedExpert],
        input: &[f32],
        weights: &[f32],
        rows: usize,
        slots: usize,
        input_dim: usize,
        intermediate_dim: usize,
        output_dim: usize,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        super::moe_graph::run(
            self,
            experts,
            input,
            weights,
            rows,
            slots,
            input_dim,
            intermediate_dim,
            output_dim,
        )
    }

    fn moe_weighted_sum(
        &self,
        outputs: &[f32],
        weights: &[f32],
        rows: usize,
        experts: usize,
        output_dim: usize,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        let assignments = rows.checked_mul(experts);
        if experts == 0
            || output_dim == 0
            || assignments != Some(weights.len())
            || assignments.and_then(|n| n.checked_mul(output_dim)) != Some(outputs.len())
        {
            return Err(BackendError::Compute(
                "invalid expert reduction shape".into(),
            ));
        }
        if rows == 0 {
            return Ok(Some(Vec::new()));
        }
        let count = u32::try_from(experts)
            .map_err(|_| BackendError::Compute("expert count overflows u32".into()))?;
        let dim = u32::try_from(output_dim)
            .map_err(|_| BackendError::Compute("output dimension overflows u32".into()))?;
        let input = self.gpu.buffer(outputs);
        let weights = self.gpu.buffer(weights);
        let result: gpu::Buffer<f32> = self.gpu.alloc(rows * output_dim);
        let count_buf = self.gpu.buffer(&[count]);
        let dim_buf = self.gpu.buffer(&[dim]);
        let pipeline = &self.weighted_sum_experts_pipeline;
        let threads = pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1)
            .min(output_dim);
        self.gpu.run(|encoder| {
            for row in 0..rows {
                gpu::dispatch_with_offsets(
                    encoder,
                    pipeline,
                    &[
                        (&*input.raw, row * experts * output_dim * size_of::<f32>()),
                        (&*weights.raw, row * experts * size_of::<f32>()),
                        (&*result.raw, row * output_dim * size_of::<f32>()),
                        (&*count_buf.raw, 0),
                        (&*dim_buf.raw, 0),
                    ],
                    gpu::size(output_dim.div_ceil(threads), 1),
                    gpu::size(threads, 1),
                );
            }
        });
        Ok(Some(result.as_slice().to_vec()))
    }

    fn moe_expert_batch_eligible_format(
        &self,
        gate: inkwell_gguf::GgmlType,
        up: inkwell_gguf::GgmlType,
        down: inkwell_gguf::GgmlType,
    ) -> bool {
        gate == inkwell_gguf::GgmlType::Iq1S
            && up == gate
            && matches!(
                down,
                inkwell_gguf::GgmlType::Iq3Xxs | inkwell_gguf::GgmlType::Iq4Xs
            )
    }

    fn moe_expert_batch(
        &mut self,
        expert: (DeviceHandle, DeviceHandle, DeviceHandle),
        input: &[f32],
        rows: usize,
        input_dim: usize,
        intermediate_dim: usize,
        output_dim: usize,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        super::moe::moe_expert_batch(
            self,
            expert,
            input,
            rows,
            input_dim,
            intermediate_dim,
            output_dim,
        )
    }

    fn moe_experts_fused_weighted_begin(
        &mut self,
        experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
        weights: &[f32],
        input: &[f32],
        input_dim: usize,
        intermediate_dim: usize,
        output_dim: usize,
    ) -> Result<Option<inkwell_core::MoePending>, BackendError> {
        if experts.len() != weights.len() {
            return Ok(None);
        }
        Ok(
            match moe_experts_fused_grouped_iq2_iq3_device(
                self,
                experts,
                input,
                input_dim,
                intermediate_dim,
                output_dim,
                Some(weights),
                true,
                1,
                false,
            )? {
                Some(MoeFusedOutcome::Pending(pending)) => Some(pending),
                Some(MoeFusedOutcome::Ready(_)) => {
                    unreachable!("defer=true never completes synchronously")
                }
                None => None,
            },
        )
    }

    fn moe_experts_fused_weighted_finish(
        &mut self,
        pending: inkwell_core::MoePending,
    ) -> Result<Vec<f32>, BackendError> {
        let state = self.pending_moe.remove(&pending.0).ok_or_else(|| {
            BackendError::Compute(format!("no pending fused MoE with token {}", pending.0))
        })?;
        state.cb.wait();
        for buf in state.f32_bufs {
            self.buffer_pool.release(buf);
        }
        for buf in state.u32_bufs {
            self.buffer_pool.release(buf);
        }
        let output = state.weighted.as_slice().to_vec();
        self.buffer_pool.release(state.weighted);
        Ok(output)
    }

    fn moe_experts_fused_weighted(
        &mut self,
        experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
        weights: &[f32],
        input: &[f32],
        input_dim: usize,
        intermediate_dim: usize,
        output_dim: usize,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        // Inkling's shared experts (Q5_K/Q6_K/Q8_0) first: their triple is
        // disjoint from the IQ path's, so the order only decides which
        // format check runs first, and this one is the cheaper of the two.
        if let Some(output) = moe_experts_fused_grouped_q5q6q8_weighted(
            self,
            experts,
            weights,
            input,
            input_dim,
            intermediate_dim,
            output_dim,
        )? {
            return Ok(Some(output));
        }
        if let Some(output) = moe_experts_fused_grouped_iq2_iq3_weighted(
            self,
            experts,
            weights,
            input,
            input_dim,
            intermediate_dim,
            output_dim,
        )? {
            return Ok(Some(output));
        }
        let dequant_start = std::time::Instant::now();
        let dequantized = self.moe_experts_fused_dequantized_weighted(
            experts,
            weights,
            input,
            input_dim,
            intermediate_dim,
            output_dim,
        )?;
        if let Some(output) = dequantized {
            inkwell_telemetry::record_moe_fused_dequant(
                u64::try_from(dequant_start.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
            return Ok(Some(output));
        }

        // Last resort: the unweighted `moe_experts_fused` plus a CPU
        // weighted sum, leaving that method's contract unchanged.
        let Some(outputs) =
            self.moe_experts_fused(experts, input, input_dim, intermediate_dim, output_dim)?
        else {
            return Ok(None);
        };
        if outputs.len() != weights.len() || outputs.iter().any(|output| output.len() != output_dim)
        {
            return Ok(None);
        }
        let mut weighted = vec![0.0f32; output_dim];
        for (output, &weight) in outputs.iter().zip(weights) {
            for (acc, &value) in weighted.iter_mut().zip(output) {
                *acc += weight * value;
            }
        }
        Ok(Some(weighted))
    }

    #[allow(clippy::too_many_lines, clippy::items_after_statements)]
    fn moe_experts_fused(
        &mut self,
        experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
        input: &[f32],
        input_dim: usize,
        intermediate_dim: usize,
        output_dim: usize,
    ) -> Result<Option<Vec<Vec<f32>>>, BackendError> {
        if experts.is_empty() || input.len() != input_dim {
            return Ok(None);
        }
        if let Some(outputs) = moe_experts_fused_grouped_q5q6q8(
            self,
            experts,
            input,
            input_dim,
            intermediate_dim,
            output_dim,
        )? {
            return Ok(Some(outputs));
        }
        if let Some(outputs) = moe_experts_fused_grouped_iq2_iq3(
            self,
            experts,
            input,
            input_dim,
            intermediate_dim,
            output_dim,
        )? {
            return Ok(Some(outputs));
        }
        if let Some(outputs) = self.moe_experts_fused_dequantized(
            experts,
            input,
            input_dim,
            intermediate_dim,
            output_dim,
        )? {
            return Ok(Some(outputs));
        }
        struct Prepared<'a> {
            gate_w: &'a gpu::Buffer<u8>,
            up_w: &'a gpu::Buffer<u8>,
            down_w: &'a gpu::Buffer<u8>,
            gate_pipeline: &'a gpu::Pipeline,
            up_pipeline: &'a gpu::Pipeline,
            down_pipeline: &'a gpu::Pipeline,
            gate_out: gpu::Buffer<f32>,
            up_out: gpu::Buffer<f32>,
            activated: gpu::Buffer<f32>,
            output: gpu::Buffer<f32>,
            gate_groups: usize,
            up_groups: usize,
            down_groups: usize,
            gate_threads: usize,
            up_threads: usize,
            down_threads: usize,
        }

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
        let mut prepared = Vec::with_capacity(experts.len());
        for &(gate, up, down) in experts {
            let Some((gate_type, gate_w, _)) = self.quantized_buffers.get(&gate.0) else {
                return Ok(None);
            };
            let Some((up_type, up_w, _)) = self.quantized_buffers.get(&up.0) else {
                return Ok(None);
            };
            let Some((down_type, down_w, _)) = self.quantized_buffers.get(&down.0) else {
                return Ok(None);
            };
            let Some((gate_pipeline, gate_qk, gate_block)) = self.gemv_pipeline_for(*gate_type)
            else {
                return Ok(None);
            };
            let Some((up_pipeline, up_qk, up_block)) = self.gemv_pipeline_for(*up_type) else {
                return Ok(None);
            };
            let Some((down_pipeline, down_qk, down_block)) = self.gemv_pipeline_for(*down_type)
            else {
                return Ok(None);
            };
            let gate_row_bytes = (input_dim / gate_qk) * gate_block;
            let up_row_bytes = (input_dim / up_qk) * up_block;
            let down_row_bytes = (intermediate_dim / down_qk) * down_block;
            if input_dim == 0
                || input_dim % gate_qk != 0
                || input_dim % up_qk != 0
                || intermediate_dim % down_qk != 0
                || gate_row_bytes == 0
                || up_row_bytes == 0
                || down_row_bytes == 0
                || gate_w.len % gate_row_bytes != 0
                || up_w.len % up_row_bytes != 0
                || down_w.len % down_row_bytes != 0
                || gate_w.len / gate_row_bytes != intermediate_dim
                || up_w.len / up_row_bytes != intermediate_dim
                || down_w.len / down_row_bytes != output_dim
            {
                return Ok(None);
            }
            let gate_threads = gate_pipeline
                .maxTotalThreadsPerThreadgroup()
                .max(1)
                .min(intermediate_dim);
            let up_threads = up_pipeline
                .maxTotalThreadsPerThreadgroup()
                .max(1)
                .min(intermediate_dim);
            let down_threads = down_pipeline
                .maxTotalThreadsPerThreadgroup()
                .max(1)
                .min(output_dim);
            prepared.push(Prepared {
                gate_w,
                up_w,
                down_w,
                gate_pipeline,
                up_pipeline,
                down_pipeline,
                gate_out: self.gpu.alloc(intermediate_dim),
                up_out: self.gpu.alloc(intermediate_dim),
                activated: self.gpu.alloc(intermediate_dim),
                output: self.gpu.alloc(output_dim),
                gate_groups: intermediate_dim.div_ceil(gate_threads),
                up_groups: intermediate_dim.div_ceil(up_threads),
                down_groups: output_dim.div_ceil(down_threads),
                gate_threads,
                up_threads,
                down_threads,
            });
        }
        self.gpu.run(|enc| {
            for p in &prepared {
                gpu::dispatch(
                    enc,
                    p.gate_pipeline,
                    &[
                        &input_buf.raw,
                        &p.gate_w.raw,
                        &p.gate_out.raw,
                        &input_dim_buf.raw,
                        &intermediate_dim_buf.raw,
                    ],
                    gpu::size(p.gate_groups, 1),
                    gpu::size(p.gate_threads, 1),
                );
                gpu::dispatch(
                    enc,
                    p.up_pipeline,
                    &[
                        &input_buf.raw,
                        &p.up_w.raw,
                        &p.up_out.raw,
                        &input_dim_buf.raw,
                        &intermediate_dim_buf.raw,
                    ],
                    gpu::size(p.up_groups, 1),
                    gpu::size(p.up_threads, 1),
                );
                gpu::dispatch(
                    enc,
                    &self.swiglu_pipeline,
                    &[
                        &p.gate_out.raw,
                        &p.up_out.raw,
                        &p.activated.raw,
                        &intermediate_dim_buf.raw,
                    ],
                    gpu::size(intermediate_dim, 1),
                    gpu::size(1, 1),
                );
                gpu::dispatch(
                    enc,
                    p.down_pipeline,
                    &[
                        &p.activated.raw,
                        &p.down_w.raw,
                        &p.output.raw,
                        &intermediate_dim_buf.raw,
                        &output_dim_buf.raw,
                    ],
                    gpu::size(p.down_groups, 1),
                    gpu::size(p.down_threads, 1),
                );
            }
        });
        Ok(Some(
            prepared
                .iter()
                .map(|p| p.output.as_slice().to_vec())
                .collect(),
        ))
    }

    /// Predicts, before any handle exists, whether `moe_experts_fused`
    /// would take one of its fused paths. Must match those paths' format
    /// guards exactly; both delegate to `moe_fused_format_eligible`, which
    /// is the single source of truth.
    fn moe_experts_fused_eligible_format(
        &self,
        gate: inkwell_gguf::GgmlType,
        up: inkwell_gguf::GgmlType,
        down: inkwell_gguf::GgmlType,
    ) -> bool {
        moe_fused_format_eligible(gate, up, down)
    }

    #[allow(clippy::too_many_arguments)]
    fn causal_self_attention_int8kv_device(
        &mut self,
        q: DeviceHandle,
        k_i8: &[i8],
        k_scales: &[f32],
        v_i8: &[i8],
        v_scales: &[f32],
        q_len: usize,
        kv_len: usize,
        start_pos: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        window: Option<usize>,
    ) -> Result<DeviceHandle, BackendError> {
        Self::causal_self_attention_int8kv_device(
            self,
            q,
            k_i8,
            k_scales,
            v_i8,
            v_scales,
            q_len,
            kv_len,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            window,
        )
    }

    fn read_activation(&self, activation: DeviceHandle) -> Result<Vec<f32>, BackendError> {
        self.buffers
            .get(&activation.0)
            .map(|buffer| buffer.as_slice().to_vec())
            .ok_or_else(|| {
                BackendError::Compute(format!("unknown activation handle {}", activation.0))
            })
    }

    fn alloc_kv_cache_device(
        &mut self,
        max_len: usize,
        dim: usize,
        head_dim: usize,
    ) -> Result<inkwell_core::KvCacheHandle, BackendError> {
        if max_len == 0 {
            return Err(BackendError::Compute(
                "device KV cache capacity must be greater than zero".to_string(),
            ));
        }
        if head_dim == 0 || dim == 0 || dim % head_dim != 0 {
            return Err(BackendError::Compute(format!(
                "dim ({dim}) must be nonzero and a multiple of head_dim ({head_dim})"
            )));
        }
        let groups_per_row = dim / head_dim;
        let elements = max_len.checked_mul(dim).ok_or_else(|| {
            BackendError::Compute("device KV cache element count overflows usize".to_string())
        })?;
        let scales = max_len.checked_mul(groups_per_row).ok_or_else(|| {
            BackendError::Compute("device KV cache scale count overflows usize".to_string())
        })?;
        let cache = GpuKvCache {
            k: self.gpu.alloc(elements),
            k_scales: self.gpu.alloc(scales),
            v: self.gpu.alloc(elements),
            v_scales: self.gpu.alloc(scales),
            len: 0,
            capacity: max_len,
            dim,
            head_dim,
        };
        let handle = self.next_kv_cache_handle;
        self.next_kv_cache_handle += 1;
        self.kv_caches.insert(handle, cache);
        Ok(inkwell_core::KvCacheHandle(handle))
    }

    fn kv_cache_append_device(
        &mut self,
        cache: inkwell_core::KvCacheHandle,
        k_new: DeviceHandle,
        v_new: DeviceHandle,
        new_len: usize,
        dim: usize,
        head_dim: usize,
    ) -> Result<(), BackendError> {
        if new_len == 0 {
            return Ok(());
        }
        let entry = self
            .kv_caches
            .get(&cache.0)
            .ok_or_else(|| BackendError::Compute(format!("unknown KV cache handle {}", cache.0)))?;
        if entry.dim != dim || entry.head_dim != head_dim {
            return Err(BackendError::Compute(format!(
                "kv_cache_append_device: cache was allocated with dim={}/head_dim={}, called with \
                 dim={dim}/head_dim={head_dim}",
                entry.dim, entry.head_dim
            )));
        }
        let end = entry
            .len
            .checked_add(new_len)
            .ok_or_else(|| BackendError::Compute("KV cache length overflows usize".to_string()))?;
        if end > entry.capacity {
            return Err(BackendError::Compute(format!(
                "kv_cache_append_device: appending {new_len} to {} would exceed capacity {}",
                entry.len, entry.capacity
            )));
        }
        let k_buf = self.buffers.get(&k_new.0).ok_or_else(|| {
            BackendError::Compute(format!("unknown activation handle {}", k_new.0))
        })?;
        let v_buf = self.buffers.get(&v_new.0).ok_or_else(|| {
            BackendError::Compute(format!("unknown activation handle {}", v_new.0))
        })?;
        let new_elements = new_len.checked_mul(dim).ok_or_else(|| {
            BackendError::Compute("K/V activation size overflows usize".to_string())
        })?;
        if k_buf.len != new_elements || v_buf.len != new_elements {
            return Err(BackendError::Compute(format!(
                "kv_cache_append_device: K/V activation buffers must be new_len*dim ({})",
                new_len * dim
            )));
        }

        let new_len_u32 = u32::try_from(new_len)
            .map_err(|_| BackendError::Compute("new_len overflows u32".to_string()))?;
        let dim_u32 = u32::try_from(dim)
            .map_err(|_| BackendError::Compute("dim overflows u32".to_string()))?;
        let head_dim_u32 = u32::try_from(head_dim)
            .map_err(|_| BackendError::Compute("head_dim overflows u32".to_string()))?;
        let start_pos_u32 = u32::try_from(entry.len)
            .map_err(|_| BackendError::Compute("start_pos overflows u32".to_string()))?;
        let new_len_buf = self.gpu.buffer(&[new_len_u32]);
        let dim_buf = self.gpu.buffer(&[dim_u32]);
        let head_dim_buf = self.gpu.buffer(&[head_dim_u32]);
        let groups_per_row = dim / head_dim;

        let start_pos_buf = self.gpu.buffer(&[start_pos_u32]);
        self.gpu.run(|enc| {
            for (new_rows, out_q, out_scales) in [
                (k_buf, &entry.k, &entry.k_scales),
                (v_buf, &entry.v, &entry.v_scales),
            ] {
                gpu::dispatch(
                    enc,
                    &self.kv_quantize_append_pipeline,
                    &[
                        &new_rows.raw,
                        &out_q.raw,
                        &out_scales.raw,
                        &new_len_buf.raw,
                        &dim_buf.raw,
                        &head_dim_buf.raw,
                        &start_pos_buf.raw,
                    ],
                    gpu::size(new_len, groups_per_row),
                    gpu::size(1, 1),
                );
            }
        });

        self.kv_caches.get_mut(&cache.0).expect("checked above").len = end;
        Ok(())
    }

    fn causal_self_attention_int8kv_device_cached(
        &mut self,
        q: DeviceHandle,
        cache: inkwell_core::KvCacheHandle,
        q_len: usize,
        kv_len: usize,
        start_pos: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        window: Option<usize>,
    ) -> Result<DeviceHandle, BackendError> {
        if q_len != 1 || kv_len != start_pos + 1 {
            return Err(BackendError::Compute(
                "device decode attention currently requires q_len=1 and kv_len=start_pos+1"
                    .to_string(),
            ));
        }
        let q_buf = self
            .buffers
            .get(&q.0)
            .ok_or_else(|| BackendError::Compute(format!("unknown activation handle {}", q.0)))?;
        let entry = self
            .kv_caches
            .get(&cache.0)
            .ok_or_else(|| BackendError::Compute(format!("unknown KV cache handle {}", cache.0)))?;
        if entry.len != kv_len {
            return Err(BackendError::Compute(format!(
                "causal_self_attention_int8kv_device_cached: cache has {} positions, expected {kv_len}",
                entry.len
            )));
        }

        let y_buf = self.causal_self_attention_int8kv_decode_splitk_device_bufs(
            q_buf,
            &entry.k,
            &entry.k_scales,
            &entry.v,
            &entry.v_scales,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            window,
        )?;
        let handle = self.next_handle;
        self.next_handle += 1;
        self.buffers.insert(handle, y_buf);
        Ok(DeviceHandle(handle))
    }

    fn free_kv_cache_device(
        &mut self,
        cache: inkwell_core::KvCacheHandle,
    ) -> Result<(), BackendError> {
        self.kv_caches.remove(&cache.0);
        Ok(())
    }

    /// Runs a whole decode attention block in one command buffer: QKV
    /// matmul, `RoPE` and KV-cache append (as in
    /// `Self::qkv_with_rope_fused`), causal attention (as in
    /// `Self::causal_self_attention_int8kv_decode_splitk_device_bufs`),
    /// then O-projection (as in `Self::matmul_quantized_device_buffer`) —
    /// all encoded into one `MTLComputeCommandEncoder`, one
    /// `commit`+`waitUntilCompleted`.
    ///
    /// No explicit barrier is needed between stages: dispatches in a single
    /// encoder execute in issue order and Metal tracks read/write hazards
    /// on every buffer here (none opts out via
    /// `MTLResourceOptions::hazardTrackingModeUntracked`), so the KV-append
    /// writes to `entry.k`/`entry.v` complete before causal attention reads
    /// them.
    ///
    /// Returns `Ok(None)` when ineligible (mixed or unsupported Q/K/V
    /// formats, unsupported O-proj format, unknown handle) so the caller
    /// falls back to the sequential path.
    #[allow(clippy::too_many_arguments)]
    fn attention_block_device_cached(
        &mut self,
        q_proj: DeviceHandle,
        k_proj: DeviceHandle,
        v_proj: DeviceHandle,
        o_proj: DeviceHandle,
        input: &[f32],
        hidden_dim: usize,
        rope: Option<inkwell_core::QkvRopeParams>,
        cache: inkwell_core::KvCacheHandle,
        kv_dim: usize,
        head_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        window: Option<usize>,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        Ok(
            match fused_attention_start(
                self,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                input,
                hidden_dim,
                rope,
                cache,
                kv_dim,
                head_dim,
                num_heads,
                num_kv_heads,
                window,
                false,
            )? {
                Some(FusedAttnOutcome::Ready(output)) => Some(output),
                Some(FusedAttnOutcome::Pending(_)) => {
                    unreachable!("defer=false never parks a pending buffer")
                }
                None => None,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_block_device_cached_begin(
        &mut self,
        q_proj: DeviceHandle,
        k_proj: DeviceHandle,
        v_proj: DeviceHandle,
        o_proj: DeviceHandle,
        input: &[f32],
        hidden_dim: usize,
        rope: Option<inkwell_core::QkvRopeParams>,
        cache: inkwell_core::KvCacheHandle,
        kv_dim: usize,
        head_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        window: Option<usize>,
    ) -> Result<Option<inkwell_core::AttnPending>, BackendError> {
        // The per-stage diagnostic needs a command buffer per stage, which
        // no single pending handle can stand for. Declining here sends the
        // caller down its synchronous fallback, which is where that mode
        // does its measuring.
        if self.attention_stage_profile {
            return Ok(None);
        }
        Ok(
            match fused_attention_start(
                self,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                input,
                hidden_dim,
                rope,
                cache,
                kv_dim,
                head_dim,
                num_heads,
                num_kv_heads,
                window,
                true,
            )? {
                Some(FusedAttnOutcome::Pending(pending)) => Some(pending),
                Some(FusedAttnOutcome::Ready(_)) => {
                    unreachable!("defer=true never completes synchronously")
                }
                None => None,
            },
        )
    }

    fn attention_block_device_cached_finish(
        &mut self,
        pending: inkwell_core::AttnPending,
    ) -> Result<Vec<f32>, BackendError> {
        let state = self.pending_attn.remove(&pending.0).ok_or_else(|| {
            BackendError::Compute(format!(
                "no pending fused attention with token {}",
                pending.0
            ))
        })?;
        state.cb.wait();
        for buf in state.f32_bufs {
            self.buffer_pool.release(buf);
        }
        for buf in state.u32_bufs {
            self.buffer_pool.release(buf);
        }
        let output = state.oproj_output.as_slice().to_vec();
        self.buffer_pool.release(state.oproj_output);
        self.kv_caches
            .get_mut(&state.cache_id)
            .ok_or_else(|| {
                BackendError::Compute("pending attention's KV cache was freed mid-flight".into())
            })?
            .len = state.end;
        Ok(output)
    }

    /// Runs `calls` on the GPU while `cpu_work` runs on the host.
    ///
    /// Overlap is only attempted for the one eligible shape: every call
    /// `Iq2Xxs` and all sharing an identical input row. Those calls are
    /// chunked into groups of at most 8 (the grouped kernel's bind-slot
    /// limit, same as `matvec_multi`'s chunking) and *all* chunks are
    /// submitted asynchronously before `cpu_work` runs, so more than one
    /// chunk can be in flight at a time.
    ///
    /// Anything ineligible — mixed formats, differing inputs, an empty
    /// slice, or a chunk whose dispatch setup fails — falls back to the
    /// trait default (`matvec_multi` then `cpu_work()`: correct, but no
    /// overlap). That default is written out here because a `dyn` call to
    /// it from inside an override is not expressible, same as in
    /// `upload_quantized`.
    fn dispatch_with_cpu_overlap<F, R>(
        &mut self,
        calls: &[(DeviceHandle, &[f32])],
        cpu_work: F,
    ) -> Result<(Vec<Vec<f32>>, R), BackendError>
    where
        F: FnOnce(&mut Self) -> R,
    {
        let eligible = !calls.is_empty()
            && calls.iter().all(|&(h, _)| {
                matches!(
                    self.quantized_buffers.get(&h.0),
                    Some((inkwell_gguf::GgmlType::Iq2Xxs, ..))
                )
            })
            && calls.iter().all(|&(_, x)| x == calls[0].1);

        if eligible {
            let mut all_pending = Vec::with_capacity(calls.len().div_ceil(8));
            let mut setup_failed = false;
            for chunk in calls.chunks(8) {
                let qws: Vec<&gpu::Buffer<u8>> = chunk
                    .iter()
                    .map(|&(h, _)| &self.quantized_buffers.get(&h.0).expect("checked above").1)
                    .collect();
                if let Ok(pending) = self.matvec_grouped8_iq2xxs_submit(&qws, chunk[0].1) {
                    all_pending.push(pending);
                } else {
                    setup_failed = true;
                    break;
                }
            }
            if !setup_failed {
                let side = cpu_work(self);
                let mut gpu_results = Vec::with_capacity(calls.len());
                for pending in all_pending {
                    gpu_results.extend(pending.wait());
                }
                return Ok((gpu_results, side));
            }
            // Fall through to the synchronous path on a dispatch-setup
            // error. Chunks already submitted complete on their own; not
            // waiting on them leaks nothing, since Metal owns running a
            // committed command buffer to completion.
        }

        let gpu_results = self.matvec_multi(calls)?;
        let side = cpu_work(self);
        Ok((gpu_results, side))
    }

    fn matvec_multi(
        &self,
        calls: &[(DeviceHandle, &[f32])],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        let mut results: Vec<Option<Vec<f32>>> = vec![None; calls.len()];
        let mut groups: HashMap<(inkwell_gguf::GgmlType, usize, usize), Vec<usize>> =
            HashMap::new();
        let mut fallback: Vec<usize> = Vec::new();

        for (i, &(handle, x)) in calls.iter().enumerate() {
            // Group anything `quantized_n` understands.
            let groupable = self
                .quantized_buffers
                .get(&handle.0)
                .and_then(|(ty, qw, _)| {
                    Self::quantized_n(*ty, qw, x.len()).map(|n| (*ty, x.len(), n))
                });
            match groupable {
                Some(key) => groups.entry(key).or_default().push(i),
                None => fallback.push(i),
            }
        }

        for ((ggml_type, k_dim, n), idxs) in groups {
            if idxs.len() < 2 {
                fallback.extend(idxs);
                continue;
            }

            if ggml_type == inkwell_gguf::GgmlType::Iq3Xxs {
                // Always routed through the multi-input kernel: the
                // down-projection never shares an input across experts
                // (see `gemv_iq3xxs_grouped8_multix`'s doc comment).
                for chunk in idxs.chunks(8) {
                    let qws: Vec<&gpu::Buffer<u8>> = chunk
                        .iter()
                        .map(|&i| {
                            &self
                                .quantized_buffers
                                .get(&calls[i].0.0)
                                .expect("checked above")
                                .1
                        })
                        .collect();
                    let inputs: Vec<&[f32]> = chunk.iter().map(|&i| calls[i].1).collect();
                    let outs = self.matvec_grouped8_multix_iq3xxs(&qws, &inputs)?;
                    for (&i, out) in chunk.iter().zip(outs) {
                        results[i] = Some(out);
                    }
                }
                continue;
            }

            if ggml_type == inkwell_gguf::GgmlType::Iq2Xxs {
                // Chunks of <=8, the kernel's fixed bind-slot count.
                // `matvec_grouped8_iq2xxs` requires every member of a
                // chunk to share the same input row; when that does not
                // hold, use the multi-input variant instead.
                for chunk in idxs.chunks(8) {
                    let first_x = calls[chunk[0]].1;
                    let same_x = chunk.iter().all(|&i| calls[i].1 == first_x);
                    let qws: Vec<&gpu::Buffer<u8>> = chunk
                        .iter()
                        .map(|&i| {
                            &self
                                .quantized_buffers
                                .get(&calls[i].0.0)
                                .expect("checked above")
                                .1
                        })
                        .collect();
                    let outs = if same_x {
                        self.matvec_grouped8_iq2xxs(&qws, first_x)?
                    } else {
                        let inputs: Vec<&[f32]> = chunk.iter().map(|&i| calls[i].1).collect();
                        self.matvec_grouped8_multix_iq2xxs(&qws, &inputs)?
                    };
                    for (&i, out) in chunk.iter().zip(outs) {
                        results[i] = Some(out);
                    }
                }
                continue;
            }

            if self.icb_pipeline_for(ggml_type).is_none() {
                fallback.extend(idxs);
                continue;
            }
            let group_calls: Vec<(&gpu::Buffer<u8>, &[f32])> = idxs
                .iter()
                .map(|&i| {
                    let (handle, x) = calls[i];
                    let qw = &self
                        .quantized_buffers
                        .get(&handle.0)
                        .expect("checked above")
                        .1;
                    (qw, x)
                })
                .collect();
            let outs = self.matvec_multi_icb(ggml_type, k_dim, n, &group_calls)?;
            for (&i, out) in idxs.iter().zip(outs) {
                results[i] = Some(out);
            }
        }

        for i in fallback {
            let (handle, x) = calls[i];
            results[i] = Some(self.matvec(handle, x)?);
        }

        Ok(results
            .into_iter()
            .map(|r| r.expect("every call computed"))
            .collect())
    }

    /// Fused causal self-attention against an int8 `LayerKvCache`; see
    /// `attention.metal`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Compute`] if `head_dim` exceeds 256 (the
    /// kernel's fixed per-thread accumulator size; a larger value would
    /// silently corrupt output) or if `num_heads` is not a nonzero
    /// multiple of `num_kv_heads`.
    #[allow(clippy::too_many_arguments)]
    fn causal_self_attention_int8kv(
        &self,
        q: &[f32],
        k_i8: &[i8],
        k_scales: &[f32],
        v_i8: &[i8],
        v_scales: &[f32],
        q_len: usize,
        kv_len: usize,
        start_pos: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        window: Option<usize>,
    ) -> Result<Vec<f32>, BackendError> {
        if head_dim > 256 {
            return Err(BackendError::Compute(format!(
                "causal_self_attention_int8kv: head_dim {head_dim} exceeds the kernel's fixed 256-element accumulator"
            )));
        }
        if num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(BackendError::Compute(format!(
                "num_heads ({num_heads}) must be a nonzero multiple of num_kv_heads ({num_kv_heads})"
            )));
        }
        // The kernels index the KV cache up to `kv_len * num_kv_heads *
        // head_dim`, and one scale per `head_dim` group. Short slices used
        // to be handed straight to the GPU, which then read past the end of
        // the buffer and returned whatever happened to be in that page.
        let kv_elements = kv_len
            .checked_mul(num_kv_heads)
            .and_then(|groups| groups.checked_mul(head_dim))
            .ok_or_else(|| BackendError::Compute("KV cache extent overflows usize".to_string()))?;
        let kv_groups = kv_len * num_kv_heads;
        for (name, len, needed) in [
            ("k_i8", k_i8.len(), kv_elements),
            ("v_i8", v_i8.len(), kv_elements),
            ("k_scales", k_scales.len(), kv_groups),
            ("v_scales", v_scales.len(), kv_groups),
        ] {
            if len < needed {
                return Err(BackendError::Compute(format!(
                    "causal_self_attention_int8kv: {name} holds {len} entries but kv_len \
                     {kv_len} with {num_kv_heads} KV heads of {head_dim} needs {needed}"
                )));
            }
        }

        // Decode (`q_len == 1`) has no query-row parallelism, so the
        // single-pass kernel below would run only `num_heads` threads.
        // Split-K spreads the causal K/V range across `DECODE_SPLIT_K`
        // threads per head instead — see
        // `causal_self_attention_int8kv_decode_splitk` in `attention.metal`.
        if q_len == 1 {
            return self.causal_self_attention_int8kv_decode_splitk(
                q,
                k_i8,
                k_scales,
                v_i8,
                v_scales,
                start_pos,
                num_heads,
                num_kv_heads,
                head_dim,
                window,
            );
        }

        let q_buf = self.gpu.buffer(q);
        let k_buf = self.gpu.buffer(k_i8);
        let k_scales_buf = self.gpu.buffer(k_scales);
        let v_buf = self.gpu.buffer(v_i8);
        let v_scales_buf = self.gpu.buffer(v_scales);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(q_len * num_heads * head_dim);

        let q_len_u32 = u32::try_from(q_len)
            .map_err(|_| BackendError::Compute("q_len overflows u32".to_string()))?;
        let kv_len_u32 = u32::try_from(kv_len)
            .map_err(|_| BackendError::Compute("kv_len overflows u32".to_string()))?;
        let start_pos_u32 = u32::try_from(start_pos)
            .map_err(|_| BackendError::Compute("start_pos overflows u32".to_string()))?;
        let num_heads_u32 = u32::try_from(num_heads)
            .map_err(|_| BackendError::Compute("num_heads overflows u32".to_string()))?;
        let num_kv_heads_u32 = u32::try_from(num_kv_heads)
            .map_err(|_| BackendError::Compute("num_kv_heads overflows u32".to_string()))?;
        let head_dim_u32 = u32::try_from(head_dim)
            .map_err(|_| BackendError::Compute("head_dim overflows u32".to_string()))?;
        // 0 is the "unbounded" sentinel, matching `window == None`.
        let window_u32 = u32::try_from(window.unwrap_or(0))
            .map_err(|_| BackendError::Compute("window overflows u32".to_string()))?;
        let q_len_buf = self.gpu.buffer(&[q_len_u32]);
        let kv_len_buf = self.gpu.buffer(&[kv_len_u32]);
        let start_pos_buf = self.gpu.buffer(&[start_pos_u32]);
        let num_heads_buf = self.gpu.buffer(&[num_heads_u32]);
        let num_kv_heads_buf = self.gpu.buffer(&[num_kv_heads_u32]);
        let head_dim_buf = self.gpu.buffer(&[head_dim_u32]);
        let window_buf = self.gpu.buffer(&[window_u32]);

        // Threads per threadgroup must be clamped to the pipeline's own
        // `maxTotalThreadsPerThreadgroup`: exceeding it does not error, it
        // silently produces wrong results.
        let max_threads_per_group = self
            .causal_self_attention_int8kv_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(q_len).max(1);
        let num_groups = q_len.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.causal_self_attention_int8kv_pipeline,
                &[
                    &q_buf.raw,
                    &k_buf.raw,
                    &k_scales_buf.raw,
                    &v_buf.raw,
                    &v_scales_buf.raw,
                    &y_buf.raw,
                    &q_len_buf.raw,
                    &kv_len_buf.raw,
                    &start_pos_buf.raw,
                    &num_heads_buf.raw,
                    &num_kv_heads_buf.raw,
                    &head_dim_buf.raw,
                    &window_buf.raw,
                ],
                gpu::size(num_groups, num_heads),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    fn align_requirements(&self) -> AlignSpec {
        AlignSpec {
            buffer_bytes: 16_384,
            row_bytes: 0,
        }
    }

    /// Exact device residency of `handle`: the `MTLBuffer`'s byte length,
    /// whichever table it lives in.
    ///
    /// For a zero-copy quantized registration this equals the packed length
    /// the caller passed in; for a format this backend still dequantizes it
    /// is `4 * element_count`, i.e. what the caller would otherwise
    /// under-count by ~4x.
    fn device_bytes(&self, handle: DeviceHandle) -> Option<usize> {
        if let Some((_, buf, _)) = self.quantized_buffers.get(&handle.0) {
            return Some(buf.len);
        }
        self.buffers
            .get(&handle.0)
            .map(|buf| buf.len * std::mem::size_of::<f32>())
    }

    fn free(&mut self, handle: DeviceHandle) -> Result<(), BackendError> {
        if let Some(buf) = self.buffers.remove(&handle.0) {
            // A real Metal-owned allocation: recycle it through
            // `buffer_pool` rather than dropping it.
            self.buffer_pool.release(buf);
        }
        self.dequantized_formats.remove(&handle.0);
        // Zero-copy registrations have no Metal-owned allocation to
        // recycle: dropping releases the `MTLBuffer` reference and the
        // `Arc<GpuBytes>` that actually owns the memory. If the R2
        // residency-set fix (`INKWELL_EXPERT_RESIDENCY=1`) added this buffer
        // to its residency set, that membership must be dropped in step —
        // otherwise the set keeps its own reference resident forever and
        // grows past the expert-cache budget on every eviction.
        if let Some((_, buf, _)) = self.quantized_buffers.remove(&handle.0) {
            self.gpu.forget_expert_buffer(&buf.raw);
        }
        self.f16_weights.borrow_mut().remove(&handle.0);
        Ok(())
    }
}
