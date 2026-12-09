//! Dense and quantized matrix dispatch, including grouped projections.

use super::{
    BackendError, DeviceHandle, F32_BLOCK_SIZE, F32_QK, GpuKvCache, IQ1S_BLOCK_SIZE, IQ1S_QK,
    IQ2S_BLOCK_SIZE, IQ2S_QK, IQ2XXS_BLOCK_SIZE, IQ2XXS_QK, IQ3XXS_BLOCK_SIZE, IQ3XXS_QK,
    IQ4XS_BLOCK_SIZE, IQ4XS_QK, LCPP_MULTIROW_MAX_ROWS, LCPP_Q6K_ROWS_PER_SIMDGROUP,
    LCPP_Q8_0_ROWS_PER_SIMDGROUP, LCPP_ROWS_PER_SIMDGROUP, LcppGemv, LcppGemvMultirow,
    MetalBackend, PendingGroupedIq2xxs, PreparedQkMatmul, Q2K_BLOCK_SIZE, Q2K_QK, Q3K_BLOCK_SIZE,
    Q3K_QK, Q4K_BLOCK_SIZE, Q4K_QK, Q5K_BLOCK_SIZE, Q5K_QK, Q6K_BLOCK_SIZE, Q6K_QK, Q80_BLOCK_SIZE,
    Q80_QK, QuantGemmPlan, ResolvedProjection, TILE, gpu, simdgroups_for,
};
use objc2_metal::{MTLComputePipelineState, MTLIndirectCommandBuffer, MTLIndirectComputeCommand};

impl MetalBackend {
    /// Encode independent row GEMVs into one command buffer. This retains the
    /// single-row kernel's reduction order but removes per-row allocations,
    /// submissions, waits, and readbacks. It does not reuse weights in a GEMM tile.
    pub(super) fn matmul_serial_gemv(
        &self,
        format: inkwell_gguf::GgmlType,
        weights: &gpu::Buffer<u8>,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<f32>, BackendError> {
        let output_dim = Self::quantized_n(format, weights, k_dim)
            .ok_or_else(|| BackendError::Compute("invalid quantized matrix shape".into()))?;
        let (pipeline, _, _) = self
            .gemv_pipeline_for(format)
            .ok_or_else(|| BackendError::Compute("no serial GEMV pipeline".into()))?;
        let output_len = rows
            .checked_mul(output_dim)
            .ok_or_else(|| BackendError::Compute("output shape overflows usize".into()))?;
        if output_len == 0 {
            return Ok(Vec::new());
        }
        let k = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".into()))?;
        let n = u32::try_from(output_dim)
            .map_err(|_| BackendError::Compute("output dimension overflows u32".into()))?;
        let input_buffer = self.gpu.buffer(input);
        let output: gpu::Buffer<f32> = self.gpu.alloc(output_len);
        let k_buffer = self.gpu.buffer(&[k]);
        let n_buffer = self.gpu.buffer(&[n]);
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
                        (&*input_buffer.raw, row * k_dim * size_of::<f32>()),
                        (&*weights.raw, 0),
                        (&*output.raw, row * output_dim * size_of::<f32>()),
                        (&*k_buffer.raw, 0),
                        (&*n_buffer.raw, 0),
                    ],
                    gpu::size(output_dim.div_ceil(threads), 1),
                    gpu::size(threads, 1),
                );
            }
        });
        Ok(output.as_slice().to_vec())
    }

    /// Returns `qw`'s row count (`n`) for `ggml_type` and `k_dim`, or `None`
    /// if `ggml_type` has no fused kernel or the shape does not divide
    /// evenly. Callers read `None` as "not groupable, use a plain `matvec`".
    pub(super) fn quantized_n(
        ggml_type: inkwell_gguf::GgmlType,
        qw: &gpu::Buffer<u8>,
        k_dim: usize,
    ) -> Option<usize> {
        let (qk, block_size) = match ggml_type {
            inkwell_gguf::GgmlType::Q2K => (Q2K_QK, Q2K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q3K => (Q3K_QK, Q3K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q4K => (Q4K_QK, Q4K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q5K => (Q5K_QK, Q5K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q6K => (Q6K_QK, Q6K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Iq2Xxs => (IQ2XXS_QK, IQ2XXS_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Iq3Xxs => (IQ3XXS_QK, IQ3XXS_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Iq4Xs => (IQ4XS_QK, IQ4XS_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Iq2S => (IQ2S_QK, IQ2S_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Iq1S => (IQ1S_QK, IQ1S_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q8_0 => (Q80_QK, Q80_BLOCK_SIZE),
            inkwell_gguf::GgmlType::F32 => (F32_QK, F32_BLOCK_SIZE),
            _ => return None,
        };
        if k_dim == 0 || k_dim % qk != 0 {
            return None;
        }
        let row_bytes = (k_dim / qk) * block_size;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return None;
        }
        Some(qw.len / row_bytes)
    }

    pub(super) fn gemv_pipeline_for(
        &self,
        ggml_type: inkwell_gguf::GgmlType,
    ) -> Option<(&gpu::Pipeline, usize, usize)> {
        Some(match ggml_type {
            inkwell_gguf::GgmlType::Q2K => (&self.gemv_q2k_pipeline, Q2K_QK, Q2K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q3K => (&self.gemv_q3k_pipeline, Q3K_QK, Q3K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q4K => (&self.gemv_q4k_pipeline, Q4K_QK, Q4K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q5K => (&self.gemv_q5k_pipeline, Q5K_QK, Q5K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q6K => (&self.gemv_q6k_pipeline, Q6K_QK, Q6K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Iq2Xxs => {
                (&self.gemv_iq2xxs_pipeline, IQ2XXS_QK, IQ2XXS_BLOCK_SIZE)
            }
            inkwell_gguf::GgmlType::Iq4Xs => {
                (&self.gemv_iq4xs_pipeline, IQ4XS_QK, IQ4XS_BLOCK_SIZE)
            }
            inkwell_gguf::GgmlType::Iq3Xxs => {
                (&self.gemv_iq3xxs_pipeline, IQ3XXS_QK, IQ3XXS_BLOCK_SIZE)
            }
            inkwell_gguf::GgmlType::Iq1S => (&self.gemv_iq1s_pipeline, IQ1S_QK, IQ1S_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q8_0 => (&self.gemv_q8zero_pipeline, Q80_QK, Q80_BLOCK_SIZE),
            inkwell_gguf::GgmlType::F32 => (&self.gemv_pipeline, F32_QK, F32_BLOCK_SIZE),
            _ => return None,
        })
    }

    /// The llama.cpp-derived GEMV for `ggml_type`, or `None` to keep whatever
    /// pipeline the caller's own format table picked.
    ///
    /// `None` for anything but `rows == 1`: these kernels spend the grid's row
    /// axis on their *output* row range, so unlike the `gemm_batch_*` kernels
    /// they have no batch dimension left to carry an input row. A `rows > 1`
    /// caller that took one anyway would silently compute the first input row
    /// for every position. `None` also whenever the
    /// [`MetalBackend::set_llamacpp_kernels`] kill switch is off.
    ///
    /// Every kernel reachable here takes the same `(x, w, y, k_dim, n_total)`
    /// bindings as the kernel it replaces and fills the same `y[0..n]`, so a
    /// call site swaps one for the other by changing the pipeline and the
    /// grid ([`LcppGemv::grid`]) and nothing else.
    pub(super) fn lcpp_gemv_for(
        &self,
        ggml_type: inkwell_gguf::GgmlType,
        rows: usize,
    ) -> Option<LcppGemv<'_>> {
        if rows != 1 || !self.llamacpp_kernels {
            return None;
        }
        match ggml_type {
            inkwell_gguf::GgmlType::Q5K => Some(LcppGemv {
                pipeline: &self.gemv_q5k_llamacpp_pipeline,
                rows_per_simdgroup: LCPP_ROWS_PER_SIMDGROUP,
            }),
            // `_r2`, not `_r4`, and not for symmetry's sake: measured 187.7
            // vs 185.2 GB/s at 4096 rows and 172.9 vs 169.7 at 32768, the
            // same ordering llama.cpp's own `N_R0_Q6_K = 2` encodes. Q5_K
            // goes the other way (157.0 at `_r4` vs 147.2 at `_r2`), so this
            // is per-format and not a global tuning knob.
            inkwell_gguf::GgmlType::Q6K => Some(LcppGemv {
                pipeline: &self.gemv_q6k_llamacpp_pipeline,
                rows_per_simdgroup: LCPP_Q6K_ROWS_PER_SIMDGROUP,
            }),
            // `_r2` over `_r4`, measured at Inkling's `attn_r` shape (k
            // 4096, n 512): 0.0148 vs 0.0215 ms, 150.4 vs 103.9 GB/s —
            // llama.cpp's own `N_R0_Q8_0 = 2` again, and at only 512 output
            // rows the wider tiling also leaves fewer threadgroups to fill
            // the machine with.
            inkwell_gguf::GgmlType::Q8_0 => Some(LcppGemv {
                pipeline: &self.gemv_q8zero_llamacpp_pipeline,
                rows_per_simdgroup: LCPP_Q8_0_ROWS_PER_SIMDGROUP,
            }),
            _ => None,
        }
    }

    /// Input rows per threadgroup (`mr`, llama.cpp's `r1ptg`) for a batch of
    /// `rows`, or `None` for a batch the small-batch ports do not cover.
    ///
    /// **Not llama.cpp's table.** Upstream's `ggml_metal_op_mul_mat` picks a
    /// tile that divides the batch — 2 stays 2, 3 and 6 take 3, 4/7/8 take 4,
    /// 5 takes 5 — and `diagnostic_gemv_multirow_bandwidth` times all five
    /// tiles at Inkling's attention shapes. On this GPU only `rows == 2` pays
    /// for a wide tile: `mr2` runs Inkling's 6144x4096 QKV batch of two in
    /// 0.239 ms against `mr1`'s 0.346, and its 4096x4096 `Q6_K` in 0.247
    /// against 0.447. From three rows up the wide tiles lose or land inside
    /// the noise band, and `mr1` — which carries the batch on the grid's row
    /// axis and reads the weights once per input row — is the best or tied
    /// best at every shape measured. Two of the four shapes disagreed at
    /// `rows == 3` (`mr3` won the QKV shape 0.350 to 0.607, `mr1` won the
    /// O-projection shape 0.214 to 0.263), so 3 takes `mr1` on the majority
    /// and on the cheaper failure: a wrong tile costs at most ~1.7x inside a
    /// win of 5-10x over `gemm_batch_*`, and `mr1` is the one that never
    /// regresses.
    ///
    /// `rows == 1` is excluded because [`Self::lcpp_gemv_for`] already owns
    /// it, and anything past [`LCPP_MULTIROW_MAX_ROWS`] because llama.cpp
    /// switches to its tiled matrix-matrix kernel there and we keep
    /// `gemm_batch_*`.
    pub(super) const fn lcpp_multirow_tile(rows: usize) -> Option<usize> {
        match rows {
            2 => Some(2),
            3..=LCPP_MULTIROW_MAX_ROWS => Some(1),
            _ => None,
        }
    }

    /// The five small-batch entry points for `ggml_type`, `mr` 1 through 5,
    /// or `None` for a format with no port. Exists for
    /// `diagnostic_gemv_multirow_bandwidth`, which has to time tiles the
    /// table does not pick in order to justify the ones it does.
    pub(super) fn lcpp_multirow_pipelines(
        &self,
        ggml_type: inkwell_gguf::GgmlType,
    ) -> Option<&[gpu::Pipeline; 5]> {
        match ggml_type {
            inkwell_gguf::GgmlType::Q5K => Some(&self.gemv_q5k_llamacpp_mr_pipelines),
            inkwell_gguf::GgmlType::Q6K => Some(&self.gemv_q6k_llamacpp_mr_pipelines),
            inkwell_gguf::GgmlType::Q8_0 => Some(&self.gemv_q8zero_llamacpp_mr_pipelines),
            _ => None,
        }
    }

    pub(super) fn lcpp_gemv_multirow_for(
        &self,
        ggml_type: inkwell_gguf::GgmlType,
        rows: usize,
    ) -> Option<LcppGemvMultirow<'_>> {
        if !self.llamacpp_kernels {
            return None;
        }
        let mr = Self::lcpp_multirow_tile(rows)?;
        let rows_per_simdgroup = match ggml_type {
            inkwell_gguf::GgmlType::Q5K => LCPP_ROWS_PER_SIMDGROUP,
            inkwell_gguf::GgmlType::Q6K => LCPP_Q6K_ROWS_PER_SIMDGROUP,
            inkwell_gguf::GgmlType::Q8_0 => LCPP_Q8_0_ROWS_PER_SIMDGROUP,
            _ => return None,
        };
        Some(LcppGemvMultirow {
            pipeline: &self.lcpp_multirow_pipelines(ggml_type)?[mr - 1],
            rows_per_simdgroup,
            rows_per_threadgroup: mr,
        })
    }

    /// The llama.cpp-derived kernel and dispatch shape for a weight of
    /// `ggml_type` at `rows` input rows, or `None` to keep whatever the call
    /// site's own format table picked.
    ///
    /// The single place the two ported families are chosen between:
    /// [`Self::lcpp_gemv_for`] at `rows == 1`, [`Self::lcpp_gemv_multirow_for`]
    /// from 2 to [`LCPP_MULTIROW_MAX_ROWS`]. Both are gated on
    /// [`MetalBackend::set_llamacpp_kernels`], so this is `None` throughout
    /// for a backend that has not opted in — which is what keeps North-Mini
    /// on `gemm_batch_*` and bit-exact.
    pub(super) fn lcpp_plan(
        &self,
        ggml_type: inkwell_gguf::GgmlType,
        rows: usize,
    ) -> Option<QuantGemmPlan<'_>> {
        if let Some(lc) = self.lcpp_gemv_for(ggml_type, rows) {
            return Some(QuantGemmPlan {
                pipeline: lc.pipeline,
                rows_per_simdgroup: lc.rows_per_simdgroup,
                grid_rows: rows,
                binds_rows: false,
            });
        }
        let lc = self.lcpp_gemv_multirow_for(ggml_type, rows)?;
        Some(QuantGemmPlan {
            pipeline: lc.pipeline,
            rows_per_simdgroup: lc.rows_per_simdgroup,
            grid_rows: rows.div_ceil(lc.rows_per_threadgroup),
            binds_rows: true,
        })
    }

    /// The llama.cpp-derived grouped-4 GEMV for `ggml_type` and its output
    /// rows per simdgroup, or `None` to keep the kernel this crate grew.
    ///
    /// No `rows` parameter, unlike [`Self::lcpp_gemv_for`]: the grouped
    /// kernels never had a batch dimension to lose — the grid's `y` axis is
    /// the weight slot, in the ports exactly as in the kernels they replace.
    /// Same grouped-4 ABI on both sides (4 slots, `count`, `x_stride`), so
    /// this is a pipeline swap plus a grid divisor.
    pub(super) fn lcpp_grouped4_for(
        &self,
        ggml_type: inkwell_gguf::GgmlType,
    ) -> Option<(&gpu::Pipeline, usize)> {
        if !self.llamacpp_kernels {
            return None;
        }
        match ggml_type {
            inkwell_gguf::GgmlType::Q5K => Some((
                &self.gemv_q5k_llamacpp_grouped4_pipeline,
                LCPP_ROWS_PER_SIMDGROUP,
            )),
            inkwell_gguf::GgmlType::Q6K => Some((
                &self.gemv_q6k_llamacpp_grouped4_pipeline,
                LCPP_Q6K_ROWS_PER_SIMDGROUP,
            )),
            inkwell_gguf::GgmlType::Q8_0 => Some((
                &self.gemv_q8zero_llamacpp_grouped4_pipeline,
                LCPP_Q8_0_ROWS_PER_SIMDGROUP,
            )),
            _ => None,
        }
    }

    /// The merged Q/K/V `Q5_K` kernel and its `(threads_per_threadgroup,
    /// threadgroups)` for a concatenated row space of `n_q + 2 * n_kv`.
    ///
    /// Both candidates take identical bindings and fill the same three output
    /// buffers. Callers must already have established the merge conditions,
    /// `rows == 1` among them — neither kernel has a batch dimension.
    ///
    /// Measured by `diagnostic_qkv_merged_vs_split` at Inkling's decode shape
    /// (k 4096, `n_q` 4096, `n_kv` 1024): 0.4206 ms for the old kernel,
    /// 0.1096 for this one, and 0.1177 for three separate `_r4` dispatches in
    /// one command buffer. Merging still earns its keep — by more than it did
    /// before, since the staged activations are a function of `x` alone and Q,
    /// K and V all multiply the same `x`.
    pub(super) fn qkv_q5k_merged(&self, n_q: usize, n_kv: usize) -> (&gpu::Pipeline, usize, usize) {
        let total = n_q + 2 * n_kv;
        if self.llamacpp_kernels {
            let p = &self.gemv_qkv_q5k_llamacpp_pipeline;
            let sg = simdgroups_for(p);
            (p, sg * 32, total.div_ceil(sg * LCPP_ROWS_PER_SIMDGROUP))
        } else {
            let p = &self.gemm_qkv_q5k_simd_pipeline;
            let sg = simdgroups_for(p);
            (p, sg * 32, total.div_ceil(sg))
        }
    }

    /// The ICB-capable pipeline for `ggml_type`, or `None` if it has none
    /// (including `Iq2Xxs`, deliberately — see `gemv_q2k_icb_pipeline`).
    /// `matvec_multi` falls back to per-call `matvec` for `None`.
    pub(super) fn icb_pipeline_for(
        &self,
        ggml_type: inkwell_gguf::GgmlType,
    ) -> Option<&gpu::Pipeline> {
        match ggml_type {
            inkwell_gguf::GgmlType::Q2K => Some(&self.gemv_q2k_icb_pipeline),
            inkwell_gguf::GgmlType::Q3K => Some(&self.gemv_q3k_icb_pipeline),
            inkwell_gguf::GgmlType::Q6K => Some(&self.gemv_q6k_icb_pipeline),
            _ => None,
        }
    }

    /// Runs `calls.len()` independent fused-quantized `matvec`s, all of the
    /// same `ggml_type`/`k_dim`/`n` shape, as one ICB with a single
    /// commit and wait. The caller must have grouped the calls by shape.
    pub(super) fn matvec_multi_icb(
        &self,
        ggml_type: inkwell_gguf::GgmlType,
        k_dim: usize,
        n: usize,
        calls: &[(&gpu::Buffer<u8>, &[f32])],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        let count = calls.len();
        let Some(pipeline) = self.icb_pipeline_for(ggml_type) else {
            return Err(BackendError::Compute(format!(
                "no ICB-capable kernel for {ggml_type:?}"
            )));
        };

        let icb_key = (ggml_type, k_dim, n, count);
        if !self.expert_icb_cache.borrow().contains_key(&icb_key) {
            let icb = self.gpu.new_indirect_command_buffer(count);
            self.expert_icb_cache.borrow_mut().insert(icb_key, icb);
        }
        let icb_cache = self.expert_icb_cache.borrow();
        let icb = icb_cache.get(&icb_key).expect("inserted above");

        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = pipeline.maxTotalThreadsPerThreadgroup().max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        let mut x_bufs = Vec::with_capacity(count);
        let mut y_bufs = Vec::with_capacity(count);
        for (i, &(qw, x)) in calls.iter().enumerate() {
            let x_buf = self.gpu.buffer(x);
            let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
            // SAFETY: `i < count`, the `max_commands` this ICB was allocated
            // with; buffer indices 0..5 match `gemv_q{2,3,6}k_fused`'s own
            // `[[buffer(N)]]` attributes.
            let cmd = unsafe { icb.indirectComputeCommandAtIndex(i) };
            cmd.setComputePipelineState(pipeline);
            unsafe {
                cmd.setKernelBuffer_offset_atIndex(&x_buf.raw, 0, 0);
                cmd.setKernelBuffer_offset_atIndex(&qw.raw, 0, 1);
                cmd.setKernelBuffer_offset_atIndex(&y_buf.raw, 0, 2);
                cmd.setKernelBuffer_offset_atIndex(&k_buf.raw, 0, 3);
                cmd.setKernelBuffer_offset_atIndex(&n_buf.raw, 0, 4);
            }
            cmd.concurrentDispatchThreadgroups_threadsPerThreadgroup(
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
            x_bufs.push(x_buf);
            y_bufs.push(y_buf);
        }

        let mut resources = vec![&*k_buf.raw, &*n_buf.raw];
        for (i, &(qw, _)) in calls.iter().enumerate() {
            resources.push(&*qw.raw);
            resources.push(&*x_bufs[i].raw);
            resources.push(&*y_bufs[i].raw);
        }
        self.gpu.execute_indirect(icb, count, &resources);

        Ok(y_bufs.iter().map(|b| b.as_slice().to_vec()).collect())
    }

    /// Fused `Q2_K` `matvec`. `qw` holds the tensor's raw `Q2_K` bytes (one
    /// row is `k_dim / Q2K_QK` blocks of `Q2K_BLOCK_SIZE` bytes);
    /// `gemv_q2k_fused` unpacks each block while accumulating the dot
    /// product, so the weights are never dequantized on the CPU.
    pub(super) fn matvec_q2k(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        if k_dim == 0 || k_dim % Q2K_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q2K_QK} for Q2_K"
            )));
        }
        let row_bytes = (k_dim / Q2K_QK) * Q2K_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemv_q2k_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_q2k_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Batched form of [`Self::matvec_q2k`]: `input` is `[rows, k_dim]` and
    /// one dispatch covers every row.
    pub(super) fn matmul_q2k(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        if k_dim == 0 || k_dim % Q2K_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q2K_QK} for Q2_K"
            )));
        }
        let row_bytes = (k_dim / Q2K_QK) * Q2K_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(rows * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemm_batch_q2k_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group_n = max_threads_per_group.min(n).max(1);
        let num_groups_n = n.div_ceil(threads_per_group_n);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemm_batch_q2k_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups_n, rows),
                gpu::size(threads_per_group_n, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Fused `Q3_K` `matvec`, as [`Self::matvec_q2k`] but against
    /// `gemv_q3k_fused` and `Q3_K`'s block layout.
    pub(super) fn matvec_q3k(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        if k_dim == 0 || k_dim % Q3K_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q3K_QK} for Q3_K"
            )));
        }
        let row_bytes = (k_dim / Q3K_QK) * Q3K_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemv_q3k_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_q3k_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Batched form of [`Self::matvec_q3k`]; see [`Self::matmul_q2k`].
    pub(super) fn matmul_q3k(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        if k_dim == 0 || k_dim % Q3K_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q3K_QK} for Q3_K"
            )));
        }
        let row_bytes = (k_dim / Q3K_QK) * Q3K_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(rows * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemm_batch_q3k_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group_n = max_threads_per_group.min(n).max(1);
        let num_groups_n = n.div_ceil(threads_per_group_n);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemm_batch_q3k_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups_n, rows),
                gpu::size(threads_per_group_n, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Fused `Q4_K` `matvec`, as [`Self::matvec_q2k`] but against
    /// `gemv_q4k_fused` and `Q4_K`'s block layout.
    pub(super) fn matvec_q4k(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        if k_dim == 0 || k_dim % Q4K_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q4K_QK} for Q4_K"
            )));
        }
        let row_bytes = (k_dim / Q4K_QK) * Q4K_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemv_q4k_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_q4k_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Batched form of [`Self::matvec_q4k`]; see [`Self::matmul_q2k`].
    pub(super) fn matmul_q4k(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        if k_dim == 0 || k_dim % Q4K_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q4K_QK} for Q4_K"
            )));
        }
        let row_bytes = (k_dim / Q4K_QK) * Q4K_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(rows * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemm_batch_q4k_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group_n = max_threads_per_group.min(n).max(1);
        let num_groups_n = n.div_ceil(threads_per_group_n);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemm_batch_q4k_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups_n, rows),
                gpu::size(threads_per_group_n, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Fused `Q5_K` `matvec`, as [`Self::matvec_q2k`] but against
    /// `gemv_q5k_fused` and `Q5_K`'s block layout.
    pub(super) fn matvec_q5k(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        if k_dim == 0 || k_dim % Q5K_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q5K_QK} for Q5_K"
            )));
        }
        let row_bytes = (k_dim / Q5K_QK) * Q5K_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        // A `matvec` is `rows == 1` by definition, so it always qualifies for
        // the llama.cpp-derived GEMV; `gemv_q5k_fused`, one thread per output
        // row, stays as the `INKWELL_LCPP_KERNELS=0` fallback.
        let (pipeline, threads_per_group, num_groups) =
            if let Some(lc) = self.lcpp_gemv_for(inkwell_gguf::GgmlType::Q5K, 1) {
                let (t, g) = lc.grid(n);
                (lc.pipeline, t, g)
            } else {
                let t = self
                    .gemv_q5k_pipeline
                    .maxTotalThreadsPerThreadgroup()
                    .max(1)
                    .min(n)
                    .max(1);
                (&self.gemv_q5k_pipeline, t, n.div_ceil(t))
            };

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Batched form of [`Self::matvec_q5k`]; see [`Self::matmul_q2k`].
    pub(super) fn matmul_q5k(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        if k_dim == 0 || k_dim % Q5K_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q5K_QK} for Q5_K"
            )));
        }
        let row_bytes = (k_dim / Q5K_QK) * Q5K_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(rows * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        // `rows == 1` is a GEMV wearing a GEMM's signature, and the
        // llama.cpp-derived kernel writes exactly the same `y[0..n]`. Anything
        // wider keeps the batch kernel, which needs `tgid.y` for the input row.
        let lcpp = self.lcpp_plan(inkwell_gguf::GgmlType::Q5K, rows);
        let (pipeline, threads_per_group_n, num_groups_n, grid_rows, binds_rows) = lcpp
            .map_or_else(
                || {
                    let (t, g) = Self::batch_grid(&self.gemm_batch_q5k_pipeline, n);
                    (&self.gemm_batch_q5k_pipeline, t, g, rows, false)
                },
                |p| {
                    let (t, g) = p.grid(n);
                    (p.pipeline, t, g, p.grid_rows, p.binds_rows)
                },
            );
        let rows_buf = self.gpu.buffer(&[u32::try_from(rows)
            .map_err(|_| BackendError::Compute("rows overflows u32".to_string()))?]);
        let mut bufs = vec![&*x_buf.raw, &*qw.raw, &*y_buf.raw, &*k_buf.raw, &*n_buf.raw];
        if binds_rows {
            bufs.push(&rows_buf.raw);
        }

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                pipeline,
                &bufs,
                gpu::size(num_groups_n, grid_rows),
                gpu::size(threads_per_group_n, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Fused `Q8_0` `matvec`, as [`Self::matvec_q5k`] but against
    /// `gemv_q8_0_fused` and `Q8_0`'s 32-element blocks.
    pub(super) fn matvec_q80(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        if k_dim == 0 || k_dim % Q80_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q80_QK} for Q8_0"
            )));
        }
        let row_bytes = (k_dim / Q80_QK) * Q80_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemv_q8zero_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_q8zero_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Batched form of [`Self::matvec_q80`]; see [`Self::matmul_q5k`].
    pub(super) fn matmul_q80(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        if k_dim == 0 || k_dim % Q80_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q80_QK} for Q8_0"
            )));
        }
        let row_bytes = (k_dim / Q80_QK) * Q80_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(rows * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let lcpp = self.lcpp_plan(inkwell_gguf::GgmlType::Q8_0, rows);
        let (pipeline, threads_per_group_n, num_groups_n, grid_rows, binds_rows) = lcpp
            .map_or_else(
                || {
                    let t = self
                        .gemm_batch_q8zero_pipeline
                        .maxTotalThreadsPerThreadgroup()
                        .max(1)
                        .min(n)
                        .max(1);
                    (
                        &self.gemm_batch_q8zero_pipeline,
                        t,
                        n.div_ceil(t),
                        rows,
                        false,
                    )
                },
                |p| {
                    let (t, g) = p.grid(n);
                    (p.pipeline, t, g, p.grid_rows, p.binds_rows)
                },
            );
        let rows_buf = self.gpu.buffer(&[u32::try_from(rows)
            .map_err(|_| BackendError::Compute("rows overflows u32".to_string()))?]);
        let mut bufs = vec![&*x_buf.raw, &*qw.raw, &*y_buf.raw, &*k_buf.raw, &*n_buf.raw];
        if binds_rows {
            bufs.push(&rows_buf.raw);
        }

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                pipeline,
                &bufs,
                gpu::size(num_groups_n, grid_rows),
                gpu::size(threads_per_group_n, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// `matvec` against an `F32` weight that was registered *no-copy* by
    /// [`inkwell_core::ComputeBackend::upload_quantized`] rather than uploaded through
    /// [`inkwell_core::ComputeBackend::upload`].
    ///
    /// There is nothing to dequantize, so this is the ordinary `gemv_f32`
    /// kernel pointed at the caller's own page-aligned bytes: Metal binds a
    /// buffer as bytes and the kernel's `device const float*` reinterprets
    /// them, which is exact because `GpuBytes` is page-aligned (and so
    /// 4-byte aligned). The win is not arithmetic but residency — the
    /// previous path built a `Vec<f32>` copy and then a second `MTLBuffer`
    /// copy of the same values.
    pub(super) fn matvec_f32_raw(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        let row_bytes = k_dim * F32_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "f32 buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self.gemv_pipeline.maxTotalThreadsPerThreadgroup().max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Batched form of [`Self::matvec_f32_raw`], against `gemm_batch_f32`.
    pub(super) fn matmul_f32_raw(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        let row_bytes = k_dim * F32_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "f32 buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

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

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemm_batch_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups_n, rows),
                gpu::size(threads_per_group_n, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// `(threads per threadgroup, threadgroups)` for the `gemm_batch_*`
    /// family over `n` output rows.
    ///
    /// These kernels give each *thread* one output row and share nothing
    /// between threads — no threadgroup memory, no barrier, no cross-lane
    /// reduction, only `thread_position_in_grid`. The threadgroup size is
    /// therefore free to choose, and every choice computes bit-identical
    /// results: a thread's dot product does not depend on how its neighbours
    /// were grouped. What it does decide is *occupancy*, because a
    /// threadgroup runs on one GPU core.
    ///
    /// `min(maxTotalThreadsPerThreadgroup, n)` — what every call site used to
    /// compute inline — therefore put Inkling's 1024-row K/V projection and
    /// its 512-row `attn_r` in a **single** threadgroup: one core walking
    /// every weight byte while the other seven idled. Harmless at
    /// `rows == 1`, where the llama.cpp-derived GEMVs take the call instead,
    /// and the whole cost of a multi-row (prefill, or speculative verify)
    /// forward, where they do not: measured on a 2-row Inkling forward,
    /// `attn_qkv` 422 ms of GPU execution against 14 ms for a 1-row one.
    const BATCH_ROWS_PER_GROUP: usize = 64;

    pub(super) fn batch_grid(pipeline: &gpu::Pipeline, n: usize) -> (usize, usize) {
        let cap = pipeline
            .maxTotalThreadsPerThreadgroup()
            .min(Self::BATCH_ROWS_PER_GROUP)
            .min(n);
        let t = cap.max(1);
        (t, n.div_ceil(t))
    }

    /// The batched (`[rows, k]` input) dequant-and-GEMV pipeline for
    /// `ggml_type`, with its block geometry, or `None` for a format that
    /// only has a per-row `matvec` kernel.
    ///
    /// One table instead of the match repeated in every `matmul_q*`, so a
    /// caller that wants to encode several *different* formats into one
    /// command buffer can look them all up the same way.
    pub(super) fn batched_quant_pipeline(
        &self,
        ggml_type: inkwell_gguf::GgmlType,
    ) -> Option<(&gpu::Pipeline, usize, usize)> {
        match ggml_type {
            inkwell_gguf::GgmlType::Q2K => {
                Some((&self.gemm_batch_q2k_pipeline, Q2K_QK, Q2K_BLOCK_SIZE))
            }
            inkwell_gguf::GgmlType::Q3K => {
                Some((&self.gemm_batch_q3k_pipeline, Q3K_QK, Q3K_BLOCK_SIZE))
            }
            inkwell_gguf::GgmlType::Q4K => {
                Some((&self.gemm_batch_q4k_pipeline, Q4K_QK, Q4K_BLOCK_SIZE))
            }
            inkwell_gguf::GgmlType::Q5K => {
                Some((&self.gemm_batch_q5k_pipeline, Q5K_QK, Q5K_BLOCK_SIZE))
            }
            inkwell_gguf::GgmlType::Q6K => {
                Some((&self.gemm_batch_q6k_pipeline, Q6K_QK, Q6K_BLOCK_SIZE))
            }
            inkwell_gguf::GgmlType::Q8_0 => {
                Some((&self.gemm_batch_q8zero_pipeline, Q80_QK, Q80_BLOCK_SIZE))
            }
            _ => None,
        }
    }

    /// Allocates one output buffer and settles one kernel + grid per
    /// resolved projection, returning them side by side.
    ///
    /// Per weight, not once for the group: unlike every other batched call
    /// site these projections do NOT share a `ggml_type` — Inkling's group is
    /// three `Q5_K` plus one `Q8_0` — so the ported-kernel decision
    /// ([`Self::lcpp_gemv_for`], off unless
    /// [`MetalBackend::set_llamacpp_kernels`] is on) is taken per matrix.
    ///
    /// This is where the `attn_qkv` stage's undiagnosed GPU time was.
    /// [`Self::batched_quant_pipeline`] hands back `gemm_batch_*`, one thread
    /// per output row, and the fallback grid asks for `min(1024, n)` threads
    /// per threadgroup: at `attn_r`'s 512 output rows that is a **single**
    /// threadgroup, i.e. one GPU core walking 2.2 MB of weights a byte at a
    /// time. `diagnostic_attn_qkv_stage_kernels` measures it at 0.3091
    /// ms/layer / 7.2 GB/s against 0.0148 / 150.4 for the port — 13.0 vs 0.6
    /// ms/token over 42 layers, three quarters of the stage.
    ///
    /// Everything fallible or allocating belongs here rather than in the
    /// caller's encode closure, which `gpu.run` may re-invoke.
    pub(super) fn prepare_projection_dispatches<'a>(
        &'a self,
        resolved: &[ResolvedProjection<'a>],
        rows: usize,
    ) -> Result<(Vec<PreparedQkMatmul<'a>>, Vec<&'a gpu::Pipeline>), BackendError> {
        let mut prepared = Vec::with_capacity(resolved.len());
        let mut kernels = Vec::with_capacity(resolved.len());
        for &(ty, qw, pipeline, n) in resolved {
            let y_buf: gpu::Buffer<f32> = self.gpu.alloc_pooled(&self.buffer_pool, rows * n);
            let n_u32 = u32::try_from(n)
                .map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
            let n_buf = self.gpu.buffer_pooled(&self.buffer_pool, &[n_u32]);
            let lcpp = self.lcpp_plan(ty, rows);
            let pipeline = lcpp.map_or(pipeline, |p| p.pipeline);
            let (threads_per_group_n, num_groups_n, grid_rows, binds_rows) = lcpp.map_or_else(
                || {
                    let (t, g) = Self::batch_grid(pipeline, n);
                    (t, g, rows, false)
                },
                |p| {
                    let (threads, groups) = p.grid(n);
                    (threads, groups, p.grid_rows, p.binds_rows)
                },
            );
            kernels.push(pipeline);
            prepared.push(PreparedQkMatmul {
                qw,
                y_buf,
                n_buf,
                num_groups_n,
                threads_per_group_n,
                grid_rows,
                binds_rows,
            });
        }
        Ok((prepared, kernels))
    }

    /// Resolves a projection group to `(format, buffer, pipeline, output
    /// rows)` per weight, or `None` if *any* of them lacks a batched kernel
    /// or has a length inconsistent with `k_dim`.
    ///
    /// All-or-nothing on purpose: a group half-encoded into one command
    /// buffer and half looped would be slower than either, and the caller's
    /// fallback path already handles every weight correctly.
    pub(super) fn resolve_projection_group(
        &self,
        weights: &[DeviceHandle],
        k_dim: usize,
    ) -> Option<Vec<ResolvedProjection<'_>>> {
        let mut resolved = Vec::with_capacity(weights.len());
        for w in weights {
            let (ty, qw, _) = self.quantized_buffers.get(&w.0)?;
            let (pipeline, qk, block_size) = self.batched_quant_pipeline(*ty)?;
            if k_dim % qk != 0 {
                return None;
            }
            let row_bytes = (k_dim / qk) * block_size;
            if row_bytes == 0 || qw.len % row_bytes != 0 {
                return None;
            }
            resolved.push((*ty, qw, pipeline, qw.len / row_bytes));
        }
        Some(resolved)
    }

    /// Batched matmul of `N` quantized weights that share one `GgmlType`
    /// against one `input`, encoding all `N` dispatches into a single
    /// command buffer (one commit and wait) instead of `N` synchronous
    /// round trips.
    ///
    /// Supports the plain K-quant formats only
    /// (`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`); `IQ2_XXS`/`IQ3_XXS` use the
    /// group-bind path in `matvec_multi` instead.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` if `ggml_type` is unsupported or if
    /// `k_dim`/`qw.len` are inconsistent with `ggml_type`'s block layout,
    /// the same validation as the single-weight `matmul_q*k` methods.
    pub(super) fn matmul_batch_same_format_quantized(
        &self,
        ggml_type: inkwell_gguf::GgmlType,
        qws: &[&gpu::Buffer<u8>],
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        let (pipeline, qk, block_size) = match ggml_type {
            inkwell_gguf::GgmlType::Q2K => (&self.gemm_batch_q2k_pipeline, Q2K_QK, Q2K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q3K => (&self.gemm_batch_q3k_pipeline, Q3K_QK, Q3K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q4K => (&self.gemm_batch_q4k_pipeline, Q4K_QK, Q4K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q5K => (&self.gemm_batch_q5k_pipeline, Q5K_QK, Q5K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q6K => (&self.gemm_batch_q6k_pipeline, Q6K_QK, Q6K_BLOCK_SIZE),
            other => {
                return Err(BackendError::Compute(format!(
                    "matmul_batch_same_format_quantized: unsupported GgmlType {other:?}"
                )));
            }
        };
        if rows == 0 {
            return Ok(qws.iter().map(|_| Vec::new()).collect());
        }
        if k_dim == 0 || k_dim % qk != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {qk} for {ggml_type:?}"
            )));
        }
        let row_bytes = (k_dim / qk) * block_size;
        if row_bytes == 0 {
            return Err(BackendError::Compute("row_bytes is zero".to_string()));
        }

        let x_buf = self.gpu.buffer(input);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        // Every weight here shares one `ggml_type`, so the override is
        // resolved once and applies to all of them.
        let lcpp = self.lcpp_plan(ggml_type, rows);
        let pipeline = lcpp.map_or(pipeline, |p| p.pipeline);
        let max_threads_per_group = pipeline.maxTotalThreadsPerThreadgroup().max(1);
        let rows_buf = self.gpu.buffer(&[u32::try_from(rows)
            .map_err(|_| BackendError::Compute("rows overflows u32".to_string()))?]);

        // Allocate every output buffer and precompute every grid shape
        // before opening the shared encoder: `gpu.run` may retry its
        // closure, so the closure must contain no allocation or fallible
        // work.
        let mut prepared = Vec::with_capacity(qws.len());
        for &qw in qws {
            if qw.len % row_bytes != 0 {
                return Err(BackendError::Compute(format!(
                    "quantized buffer length {} is not a multiple of row length {row_bytes}",
                    qw.len
                )));
            }
            let n = qw.len / row_bytes;
            let y_buf: gpu::Buffer<f32> = self.gpu.alloc(rows * n);
            let n_u32 = u32::try_from(n)
                .map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
            let n_buf = self.gpu.buffer(&[n_u32]);
            let (threads_per_group_n, num_groups_n, grid_rows, binds_rows) = lcpp.map_or_else(
                || {
                    let threads = max_threads_per_group.min(n).max(1);
                    (threads, n.div_ceil(threads), rows, false)
                },
                |p| {
                    let (threads, groups) = p.grid(n);
                    (threads, groups, p.grid_rows, p.binds_rows)
                },
            );
            prepared.push(PreparedQkMatmul {
                qw,
                y_buf,
                n_buf,
                num_groups_n,
                threads_per_group_n,
                grid_rows,
                binds_rows,
            });
        }

        self.gpu.run(|enc| {
            for p in &prepared {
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

    /// Device-input counterpart of `matmul_batch_same_format_quantized` for
    /// a single weight. Returns the output buffer without a host readback,
    /// for use by the O-projection after device-resident attention.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Unavailable` for formats with no device
    /// path, or `BackendError::Compute` if `k_dim`/`qw.len` are
    /// inconsistent with `ggml_type`'s block layout.
    pub(super) fn matmul_quantized_device_buffer(
        &self,
        ggml_type: inkwell_gguf::GgmlType,
        qw: &gpu::Buffer<u8>,
        input: &gpu::Buffer<f32>,
        rows: usize,
        k_dim: usize,
    ) -> Result<gpu::Buffer<f32>, BackendError> {
        let (pipeline, qk, block_size) = match ggml_type {
            inkwell_gguf::GgmlType::Q2K => (&self.gemm_batch_q2k_pipeline, Q2K_QK, Q2K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q3K => (&self.gemm_batch_q3k_pipeline, Q3K_QK, Q3K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q4K => (&self.gemm_batch_q4k_pipeline, Q4K_QK, Q4K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q5K => (&self.gemm_batch_q5k_pipeline, Q5K_QK, Q5K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q6K => (&self.gemm_batch_q6k_pipeline, Q6K_QK, Q6K_BLOCK_SIZE),
            other => {
                return Err(BackendError::Unavailable(match other {
                    inkwell_gguf::GgmlType::Iq2Xxs => {
                        "device O-projection IQ2_XXS path is unavailable"
                    }
                    inkwell_gguf::GgmlType::Iq3Xxs => {
                        "device O-projection IQ3_XXS path is unavailable"
                    }
                    _ => "device-resident matmul format is unavailable",
                }));
            }
        };
        if rows == 0 {
            return Ok(self.gpu.alloc(0));
        }
        if k_dim == 0 || k_dim % qk != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {qk} for {ggml_type:?}"
            )));
        }
        let row_bytes = (k_dim / qk) * block_size;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;
        // Pooled rather than freshly allocated. `output` also skips the
        // zero-fill `alloc` would perform: the dispatch below covers the
        // whole `[num_groups, rows]` grid, so every element is written.
        let output: gpu::Buffer<f32> = self.gpu.alloc_pooled(&self.buffer_pool, rows * n);
        let k_buf = self.gpu.buffer_pooled(
            &self.buffer_pool,
            &[u32::try_from(k_dim)
                .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?],
        );
        let n_buf = self.gpu.buffer_pooled(
            &self.buffer_pool,
            &[u32::try_from(n)
                .map_err(|_| BackendError::Compute("n overflows u32".to_string()))?],
        );
        // The decode O-projection lands here with `rows == 1`, which is what
        // makes it eligible for the ported GEMV.
        let lcpp = self.lcpp_plan(ggml_type, rows);
        let pipeline = lcpp.map_or(pipeline, |p| p.pipeline);
        let (threads_per_group, num_groups, grid_rows, binds_rows) = lcpp.map_or_else(
            || {
                let (t, g) = Self::batch_grid(pipeline, n);
                (t, g, rows, false)
            },
            |p| {
                let (t, g) = p.grid(n);
                (t, g, p.grid_rows, p.binds_rows)
            },
        );
        let rows_buf = self.gpu.buffer_pooled(
            &self.buffer_pool,
            &[u32::try_from(rows)
                .map_err(|_| BackendError::Compute("rows overflows u32".to_string()))?],
        );
        let mut bufs = vec![
            &*input.raw,
            &*qw.raw,
            &*output.raw,
            &*k_buf.raw,
            &*n_buf.raw,
        ];
        if binds_rows {
            bufs.push(&rows_buf.raw);
        }
        self.gpu.run_timed_labeled(
            "attn_oproj",
            |enc| {
                gpu::dispatch(
                    enc,
                    pipeline,
                    &bufs,
                    gpu::size(num_groups, grid_rows),
                    gpu::size(threads_per_group, 1),
                );
            },
            inkwell_telemetry::record_attn_oproj_encode,
            inkwell_telemetry::record_attn_oproj_wait,
        );
        // `run_timed` blocks until the dispatch completes, so these scalar
        // buffers have no remaining readers and can go back to the pool.
        drop(bufs);
        self.buffer_pool.release(k_buf);
        self.buffer_pool.release(n_buf);
        self.buffer_pool.release(rows_buf);
        Ok(output)
    }

    /// Fused implementation of [`inkwell_core::ComputeBackend::qkv_with_rope`]: the same
    /// eligibility check and dispatch loop as
    /// [`Self::matmul_batch_same_format_quantized`] (all of `q`/`k`/`v`
    /// quantized in one `GgmlType`), but the encoder stays open to also
    /// dispatch `rope_at` against the Q and K outputs — not V, which `RoPE`
    /// never touches — so matmul and `RoPE` share one command buffer.
    ///
    /// Returns `Ok(None)` when the inputs are ineligible (mixed or
    /// unsupported formats), leaving the caller to use the trait's
    /// sequential default.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` if a value overflows `u32` or if an
    /// `append` request does not match the allocated cache's shape or
    /// exceeds its capacity.
    #[allow(
        clippy::too_many_arguments,
        clippy::type_complexity,
        clippy::too_many_lines
    )]
    pub(super) fn qkv_with_rope_fused(
        &self,
        q: DeviceHandle,
        k: DeviceHandle,
        v: DeviceHandle,
        input: &[f32],
        rows: usize,
        k_dim: usize,
        rope: Option<inkwell_core::QkvRopeParams>,
        append: Option<(&GpuKvCache, usize, usize)>,
    ) -> Result<Option<(gpu::Buffer<f32>, gpu::Buffer<f32>, gpu::Buffer<f32>)>, BackendError> {
        let handles = [q, k, v];
        let Some(types): Option<Vec<inkwell_gguf::GgmlType>> = handles
            .iter()
            .map(|h| self.quantized_buffers.get(&h.0).map(|(ty, ..)| *ty))
            .collect()
        else {
            return Ok(None);
        };
        let [first, rest @ ..] = types.as_slice() else {
            return Ok(None);
        };
        if !rest.iter().all(|ty| ty == first) {
            return Ok(None);
        }
        let (pipeline, qk, block_size) = match *first {
            inkwell_gguf::GgmlType::Q2K => (&self.gemm_batch_q2k_pipeline, Q2K_QK, Q2K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q3K => (&self.gemm_batch_q3k_pipeline, Q3K_QK, Q3K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q4K => (&self.gemm_batch_q4k_pipeline, Q4K_QK, Q4K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q5K => (&self.gemm_batch_q5k_pipeline, Q5K_QK, Q5K_BLOCK_SIZE),
            inkwell_gguf::GgmlType::Q6K => (&self.gemm_batch_q6k_pipeline, Q6K_QK, Q6K_BLOCK_SIZE),
            _ => return Ok(None),
        };
        if rows == 0 || k_dim == 0 || k_dim % qk != 0 {
            return Ok(None);
        }
        let row_bytes = (k_dim / qk) * block_size;
        if row_bytes == 0 {
            return Ok(None);
        }

        let qws: Vec<&gpu::Buffer<u8>> = handles
            .iter()
            .map(|h| &self.quantized_buffers.get(&h.0).expect("checked above").1)
            .collect();
        if qws.iter().any(|qw| qw.len % row_bytes != 0) {
            return Ok(None);
        }

        // Pooled throughout this function (scalar constants and the y_buf
        // preallocations below), as in `matmul_quantized_device_buffer`.
        let x_buf = self.gpu.buffer_pooled(&self.buffer_pool, input);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer_pooled(&self.buffer_pool, &[k_dim_u32]);
        // Q, K and V share one `ggml_type` (checked above), so one override
        // decision covers all three.
        let lcpp = self.lcpp_plan(*first, rows);
        let pipeline = lcpp.map_or(pipeline, |p| p.pipeline);
        let max_threads_per_group = pipeline.maxTotalThreadsPerThreadgroup().max(1);
        let rows_buf = self.gpu.buffer_pooled(
            &self.buffer_pool,
            &[u32::try_from(rows)
                .map_err(|_| BackendError::Compute("rows overflows u32".to_string()))?],
        );

        let mut prepared = Vec::with_capacity(3);
        for &qw in &qws {
            let n = qw.len / row_bytes;
            let y_buf: gpu::Buffer<f32> = self.gpu.alloc_pooled(&self.buffer_pool, rows * n);
            let n_u32 = u32::try_from(n)
                .map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
            let n_buf = self.gpu.buffer_pooled(&self.buffer_pool, &[n_u32]);
            let (threads_per_group_n, num_groups_n, grid_rows, binds_rows) = lcpp.map_or_else(
                || {
                    let threads = max_threads_per_group.min(n).max(1);
                    (threads, n.div_ceil(threads), rows, false)
                },
                |p| {
                    let (threads, groups) = p.grid(n);
                    (threads, groups, p.grid_rows, p.binds_rows)
                },
            );
            prepared.push(PreparedQkMatmul {
                qw,
                y_buf,
                n_buf,
                num_groups_n,
                threads_per_group_n,
                grid_rows,
                binds_rows,
            });
        }

        let append_buffers = if let Some((entry, append_dim, append_head_dim)) = append {
            if append_dim != entry.dim || append_head_dim != entry.head_dim {
                return Err(BackendError::Compute(
                    "fused QKV/KV append shape does not match the allocated cache".to_string(),
                ));
            }
            let end = entry.len.checked_add(rows).ok_or_else(|| {
                BackendError::Compute("fused KV cache length overflows usize".to_string())
            })?;
            if end > entry.capacity {
                return Err(BackendError::Compute(format!(
                    "fused QKV/KV append would exceed capacity {}",
                    entry.capacity
                )));
            }
            let new_len_buf = self.gpu.buffer_pooled(
                &self.buffer_pool,
                &[u32::try_from(rows)
                    .map_err(|_| BackendError::Compute("new_len overflows u32".to_string()))?],
            );
            let dim_buf = self.gpu.buffer_pooled(
                &self.buffer_pool,
                &[u32::try_from(append_dim)
                    .map_err(|_| BackendError::Compute("dim overflows u32".to_string()))?],
            );
            let head_dim_buf = self.gpu.buffer_pooled(
                &self.buffer_pool,
                &[u32::try_from(append_head_dim)
                    .map_err(|_| BackendError::Compute("head_dim overflows u32".to_string()))?],
            );
            let start_pos_buf = self.gpu.buffer_pooled(
                &self.buffer_pool,
                &[u32::try_from(entry.len)
                    .map_err(|_| BackendError::Compute("start_pos overflows u32".to_string()))?],
            );
            Some((
                entry,
                new_len_buf,
                dim_buf,
                head_dim_buf,
                start_pos_buf,
                append_dim / append_head_dim,
                end,
            ))
        } else {
            None
        };

        // `RoPE` scalar buffers, built up front: no allocation may happen
        // inside `gpu.run`'s retryable closure.
        let rope_bufs = rope.map(|p| {
            let start_pos_buf = self.gpu.buffer_pooled(
                &self.buffer_pool,
                &[u32::try_from(p.start_pos).unwrap_or(0)],
            );
            let seq_len_buf = self
                .gpu
                .buffer_pooled(&self.buffer_pool, &[u32::try_from(rows).unwrap_or(0)]);
            let q_heads_buf = self.gpu.buffer_pooled(
                &self.buffer_pool,
                &[u32::try_from(p.num_heads).unwrap_or(0)],
            );
            let kv_heads_buf = self.gpu.buffer_pooled(
                &self.buffer_pool,
                &[u32::try_from(p.num_kv_heads).unwrap_or(0)],
            );
            let head_dim_buf = self
                .gpu
                .buffer_pooled(&self.buffer_pool, &[u32::try_from(p.head_dim).unwrap_or(0)]);
            let freq_base_buf = self.gpu.buffer_pooled(&self.buffer_pool, &[p.freq_base]);
            let style_u32: u32 = match p.style {
                inkwell_core::RopeStyle::Neox => 0,
                inkwell_core::RopeStyle::Norm => 1,
            };
            let style_buf = self.gpu.buffer_pooled(&self.buffer_pool, &[style_u32]);
            (
                p,
                start_pos_buf,
                seq_len_buf,
                q_heads_buf,
                kv_heads_buf,
                head_dim_buf,
                freq_base_buf,
                style_buf,
            )
        });

        self.gpu.run_timed_labeled(
            "attn_qkv",
            |enc| {
                for p in &prepared {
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
                if let Some((
                    rp,
                    start_pos_buf,
                    seq_len_buf,
                    q_heads_buf,
                    kv_heads_buf,
                    head_dim_buf,
                    freq_base_buf,
                    style_buf,
                )) = &rope_bufs
                {
                    let half = rp.head_dim / 2;
                    for (idx, heads_buf, num_heads) in [
                        (0usize, q_heads_buf, rp.num_heads),
                        (1usize, kv_heads_buf, rp.num_kv_heads),
                    ] {
                        gpu::dispatch(
                            enc,
                            &self.rope_at_pipeline,
                            &[
                                &prepared[idx].y_buf.raw,
                                &start_pos_buf.raw,
                                &seq_len_buf.raw,
                                &heads_buf.raw,
                                &head_dim_buf.raw,
                                &freq_base_buf.raw,
                                &style_buf.raw,
                            ],
                            gpu::size3(half.max(1), num_heads, rows.max(1)),
                            gpu::size(1, 1),
                        );
                    }
                }
                if let Some((
                    entry,
                    new_len_buf,
                    dim_buf,
                    head_dim_buf,
                    start_pos_buf,
                    groups_per_row,
                    _,
                )) = &append_buffers
                {
                    for (new_rows, out_q, out_scales) in [
                        (&prepared[1].y_buf, &entry.k, &entry.k_scales),
                        (&prepared[2].y_buf, &entry.v, &entry.v_scales),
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
                            gpu::size(rows, *groups_per_row),
                            gpu::size(1, 1),
                        );
                    }
                }
            },
            inkwell_telemetry::record_attn_qkv_encode,
            inkwell_telemetry::record_attn_qkv_wait,
        );

        // `run_timed` blocks until the dispatch completes, so every scalar
        // buffer can go back to the pool. `y_buf` is deliberately not
        // released: it escapes as the returned q/k/v buffer and re-enters
        // the pool when the caller frees that handle.
        self.buffer_pool.release(x_buf);
        self.buffer_pool.release(k_buf);
        self.buffer_pool.release(rows_buf);
        let mut outs = Vec::with_capacity(3);
        for p in prepared {
            self.buffer_pool.release(p.n_buf);
            outs.push(p.y_buf);
        }
        if let Some((_entry, new_len_buf, dim_buf, head_dim_buf, start_pos_buf, _, _)) =
            append_buffers
        {
            self.buffer_pool.release(new_len_buf);
            self.buffer_pool.release(dim_buf);
            self.buffer_pool.release(head_dim_buf);
            self.buffer_pool.release(start_pos_buf);
        }
        if let Some((
            _,
            start_pos_buf,
            seq_len_buf,
            q_heads_buf,
            kv_heads_buf,
            head_dim_buf,
            freq_base_buf,
            style_buf,
        )) = rope_bufs
        {
            self.buffer_pool.release(start_pos_buf);
            self.buffer_pool.release(seq_len_buf);
            self.buffer_pool.release(q_heads_buf);
            self.buffer_pool.release(kv_heads_buf);
            self.buffer_pool.release(head_dim_buf);
            self.buffer_pool.release(freq_base_buf);
            self.buffer_pool.release(style_buf);
        }

        let mut outs = outs.into_iter();
        let q_out = outs.next().expect("3 prepared");
        let k_out = outs.next().expect("3 prepared");
        let v_out = outs.next().expect("3 prepared");
        Ok(Some((q_out, k_out, v_out)))
    }

    /// Fused `Q6_K` `matvec`, as [`Self::matvec_q2k`] but against
    /// `gemv_q6k_fused` and `Q6_K`'s block layout.
    pub(super) fn matvec_q6k(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        if k_dim == 0 || k_dim % Q6K_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q6K_QK} for Q6_K"
            )));
        }
        let row_bytes = (k_dim / Q6K_QK) * Q6K_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        // A `matvec` is `rows == 1` by definition, so it always qualifies for
        // the llama.cpp-derived GEMV; `gemv_q6k_fused`, one thread per output
        // row, stays as the `INKWELL_LCPP_KERNELS=0` fallback.
        let (pipeline, threads_per_group, num_groups) =
            if let Some(lc) = self.lcpp_gemv_for(inkwell_gguf::GgmlType::Q6K, 1) {
                let (t, g) = lc.grid(n);
                (lc.pipeline, t, g)
            } else {
                let t = self
                    .gemv_q6k_pipeline
                    .maxTotalThreadsPerThreadgroup()
                    .max(1)
                    .min(n)
                    .max(1);
                (&self.gemv_q6k_pipeline, t, n.div_ceil(t))
            };

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Batched form of [`Self::matvec_q6k`]; see [`Self::matmul_q2k`].
    pub(super) fn matmul_q6k(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        if k_dim == 0 || k_dim % Q6K_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {Q6K_QK} for Q6_K"
            )));
        }
        let row_bytes = (k_dim / Q6K_QK) * Q6K_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(rows * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        // `rows == 1` is a GEMV wearing a GEMM's signature, and the
        // llama.cpp-derived kernel writes exactly the same `y[0..n]`. Anything
        // wider keeps the batch kernel, which needs `tgid.y` for the input row.
        let lcpp = self.lcpp_plan(inkwell_gguf::GgmlType::Q6K, rows);
        let (pipeline, threads_per_group_n, num_groups_n, grid_rows, binds_rows) = lcpp
            .map_or_else(
                || {
                    let t = self
                        .gemm_batch_q6k_pipeline
                        .maxTotalThreadsPerThreadgroup()
                        .max(1)
                        .min(n)
                        .max(1);
                    (&self.gemm_batch_q6k_pipeline, t, n.div_ceil(t), rows, false)
                },
                |p| {
                    let (t, g) = p.grid(n);
                    (p.pipeline, t, g, p.grid_rows, p.binds_rows)
                },
            );
        let rows_buf = self.gpu.buffer(&[u32::try_from(rows)
            .map_err(|_| BackendError::Compute("rows overflows u32".to_string()))?]);
        let mut bufs = vec![&*x_buf.raw, &*qw.raw, &*y_buf.raw, &*k_buf.raw, &*n_buf.raw];
        if binds_rows {
            bufs.push(&rows_buf.raw);
        }

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                pipeline,
                &bufs,
                gpu::size(num_groups_n, grid_rows),
                gpu::size(threads_per_group_n, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Fused `IQ2_XXS` `matvec`, as [`Self::matvec_q2k`] but against
    /// `gemv_iq2xxs_fused` and `IQ2_XXS`'s codebook-based block layout.
    pub(super) fn matvec_iq2xxs(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        if k_dim == 0 || k_dim % IQ2XXS_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {IQ2XXS_QK} for IQ2_XXS"
            )));
        }
        let row_bytes = (k_dim / IQ2XXS_QK) * IQ2XXS_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemv_iq2xxs_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_iq2xxs_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Fused `IQ1_S` `matvec`: single-row `gemv_iq1s_fused`, same shape as
    /// `matvec_iq2xxs`/`matvec_iq3xxs`/`matvec_iq4xs`.
    pub(super) fn matvec_iq1s(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        if k_dim == 0 || k_dim % IQ1S_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {IQ1S_QK} for IQ1_S"
            )));
        }
        let row_bytes = (k_dim / IQ1S_QK) * IQ1S_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemv_iq1s_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_iq1s_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Fused `IQ2_S` `matvec`. `IQ2_S` is the one format with no single-row
    /// kernel of its own, so this drives `gemv_iq2s_grouped8` with an expert
    /// count of one, binding the same weight buffer in all eight slots. The
    /// kernel bounds-checks against `count`, so the seven unused slots are
    /// never read; writing a second kernel that differs only in arity would
    /// mean maintaining the `IQ2_S` decode in two places.
    pub(super) fn matvec_iq2s(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        if k_dim == 0 || k_dim % IQ2S_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {IQ2S_QK} for IQ2_S"
            )));
        }
        let row_bytes = (k_dim / IQ2S_QK) * IQ2S_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);
        let count_buf = self.gpu.buffer(&[1u32]);

        let threads_per_group = self
            .gemv_iq2s_grouped8_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1)
            .min(n)
            .max(1);
        let num_groups = n.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            let mut bufs = vec![&*x_buf.raw];
            for _ in 0..8 {
                bufs.push(&*qw.raw);
            }
            bufs.push(&*y_buf.raw);
            bufs.push(&*k_buf.raw);
            bufs.push(&*n_buf.raw);
            bufs.push(&*count_buf.raw);
            gpu::dispatch(
                enc,
                &self.gemv_iq2s_grouped8_pipeline,
                &bufs,
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Fused `IQ3_XXS` `matvec`, as [`Self::matvec_iq2xxs`] but against
    /// `gemv_iq3xxs_fused` and `IQ3_XXS`'s codebook-based block layout.
    pub(super) fn matvec_iq3xxs(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        if k_dim == 0 || k_dim % IQ3XXS_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {IQ3XXS_QK} for IQ3_XXS"
            )));
        }
        let row_bytes = (k_dim / IQ3XXS_QK) * IQ3XXS_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemv_iq3xxs_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_iq3xxs_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Fused `IQ4_XS` `matvec`, as [`Self::matvec_iq3xxs`] but against
    /// `gemv_iq4xs_fused`. Used by any non-grouped path that receives an
    /// `IQ4_XS` handle.
    pub(super) fn matvec_iq4xs(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        let k_dim = input.len();
        if k_dim == 0 || k_dim % IQ4XS_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {IQ4XS_QK} for IQ4_XS"
            )));
        }
        let row_bytes = (k_dim / IQ4XS_QK) * IQ4XS_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemv_iq4xs_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_iq4xs_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups, 1),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// [`Self::matvec_grouped8_iq2xxs`] for `IQ3_XXS`, in the multix form
    /// only; see `gemv_iq3xxs_grouped8_multix` in `gemv_iq3xxs.metal` for
    /// why this format has no shared-single-`x` variant.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` if `qws`/`inputs` mismatch in
    /// length, any `input`'s length isn't a nonzero multiple of
    /// `IQ3XXS_QK`, or the grouped buffers don't share a row count.
    ///
    /// # Panics
    ///
    /// Panics if `qws`/`inputs` is empty or has more than 8 entries — same
    /// caller contract as `matvec_grouped8_multix_iq2xxs`.
    pub(super) fn matvec_grouped8_multix_iq3xxs(
        &self,
        qws: &[&gpu::Buffer<u8>],
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        let count = qws.len();
        assert!(
            (1..=8).contains(&count),
            "matvec_grouped8_multix_iq3xxs: count must be 1..=8, got {count}"
        );
        if inputs.len() != count {
            return Err(BackendError::Compute(format!(
                "qws/inputs length mismatch: {count} vs {}",
                inputs.len()
            )));
        }
        let k_dim = inputs[0].len();
        if k_dim == 0 || k_dim % IQ3XXS_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {IQ3XXS_QK} for IQ3_XXS"
            )));
        }
        if inputs.iter().any(|x| x.len() != k_dim) {
            return Err(BackendError::Compute(
                "all grouped inputs must share the same k_dim".to_string(),
            ));
        }
        let row_bytes = (k_dim / IQ3XXS_QK) * IQ3XXS_BLOCK_SIZE;
        if row_bytes == 0 {
            return Err(BackendError::Compute("row_bytes is zero".to_string()));
        }
        let n = qws[0].len / row_bytes;
        if n == 0 {
            return Err(BackendError::Compute(
                "quantized buffer length is not a multiple of row length".to_string(),
            ));
        }
        for &qw in qws {
            if qw.len % row_bytes != 0 || qw.len / row_bytes != n {
                return Err(BackendError::Compute(
                    "all grouped buffers must share the same row count".to_string(),
                ));
            }
        }

        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(count * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let count_u32 = u32::try_from(count)
            .map_err(|_| BackendError::Compute("count overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);
        let count_buf = self.gpu.buffer(&[count_u32]);

        let x_bufs: Vec<_> = inputs.iter().map(|x| self.gpu.buffer(x)).collect();
        let mut x_slots: Vec<&gpu::Buffer<f32>> = x_bufs.iter().collect();
        while x_slots.len() < 8 {
            x_slots.push(&x_bufs[x_bufs.len() - 1]);
        }
        let mut w_slots: Vec<&gpu::Buffer<u8>> = qws.to_vec();
        while w_slots.len() < 8 {
            w_slots.push(qws[qws.len() - 1]);
        }

        let max_threads_per_group = self
            .gemv_iq3xxs_grouped8_multix_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        let mut bufs = Vec::with_capacity(20);
        for s in &x_slots {
            bufs.push(&*s.raw);
        }
        for s in &w_slots {
            bufs.push(&*s.raw);
        }
        bufs.push(&*y_buf.raw);
        bufs.push(&*k_buf.raw);
        bufs.push(&*n_buf.raw);
        bufs.push(&*count_buf.raw);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_iq3xxs_grouped8_multix_pipeline,
                &bufs,
                gpu::size(num_groups, count),
                gpu::size(threads_per_group, 1),
            );
        });

        let flat = y_buf.as_slice();
        Ok((0..count)
            .map(|e| flat[e * n..(e + 1) * n].to_vec())
            .collect())
    }

    /// Async twin of [`Self::matvec_grouped8_iq2xxs`]: same kernel and same
    /// checks, but submitted rather than run, so it returns a
    /// [`PendingGroupedIq2xxs`] without blocking. CPU work performed
    /// between this call and [`PendingGroupedIq2xxs::wait`] overlaps the
    /// dispatch.
    ///
    /// # Errors
    ///
    /// Same conditions as [`Self::matvec_grouped8_iq2xxs`].
    ///
    /// # Panics
    ///
    /// Panics unless `qws` has 1..=8 entries.
    pub(super) fn matvec_grouped8_iq2xxs_submit(
        &self,
        qws: &[&gpu::Buffer<u8>],
        input: &[f32],
    ) -> Result<PendingGroupedIq2xxs, BackendError> {
        let count = qws.len();
        assert!(
            (1..=8).contains(&count),
            "matvec_grouped8_iq2xxs_submit: count must be 1..=8, got {count}"
        );
        let k_dim = input.len();
        if k_dim == 0 || k_dim % IQ2XXS_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {IQ2XXS_QK} for IQ2_XXS"
            )));
        }
        let row_bytes = (k_dim / IQ2XXS_QK) * IQ2XXS_BLOCK_SIZE;
        if row_bytes == 0 {
            return Err(BackendError::Compute("row_bytes is zero".to_string()));
        }
        let n = qws[0].len / row_bytes;
        if n == 0 {
            return Err(BackendError::Compute(
                "quantized buffer length is not a multiple of row length".to_string(),
            ));
        }
        for &qw in qws {
            if qw.len % row_bytes != 0 || qw.len / row_bytes != n {
                return Err(BackendError::Compute(
                    "all grouped buffers must share the same row count".to_string(),
                ));
            }
        }

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(count * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let count_u32 = u32::try_from(count)
            .map_err(|_| BackendError::Compute("count overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);
        let count_buf = self.gpu.buffer(&[count_u32]);

        let mut slots: Vec<&gpu::Buffer<u8>> = qws.to_vec();
        while slots.len() < 8 {
            slots.push(qws[qws.len() - 1]);
        }

        let max_threads_per_group = self
            .gemv_iq2xxs_grouped8_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        let mut bufs = Vec::with_capacity(12);
        bufs.push(&*x_buf.raw);
        for s in &slots {
            bufs.push(&*s.raw);
        }
        bufs.push(&*y_buf.raw);
        bufs.push(&*k_buf.raw);
        bufs.push(&*n_buf.raw);
        bufs.push(&*count_buf.raw);

        let pending = self.gpu.submit(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_iq2xxs_grouped8_pipeline,
                &bufs,
                gpu::size(num_groups, count),
                gpu::size(threads_per_group, 1),
            );
        });

        Ok(PendingGroupedIq2xxs {
            pending,
            y_buf,
            count,
            n,
        })
    }

    /// Runs up to 8 `IQ2_XXS` weights that share a `k_dim` and row count
    /// against one `input` in a single `gemv_iq2xxs_grouped8` dispatch,
    /// binding each weight buffer directly (no indirect command buffer).
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` if `input.len()` is not a nonzero
    /// multiple of `IQ2XXS_QK` or the grouped buffers do not share a row
    /// count.
    ///
    /// # Panics
    ///
    /// Panics unless `qws` has 1..=8 entries; the caller must chunk larger
    /// groups.
    pub(super) fn matvec_grouped8_iq2xxs(
        &self,
        qws: &[&gpu::Buffer<u8>],
        input: &[f32],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        let count = qws.len();
        assert!(
            (1..=8).contains(&count),
            "matvec_grouped8_iq2xxs: count must be 1..=8, got {count}"
        );
        let k_dim = input.len();
        if k_dim == 0 || k_dim % IQ2XXS_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {IQ2XXS_QK} for IQ2_XXS"
            )));
        }
        let row_bytes = (k_dim / IQ2XXS_QK) * IQ2XXS_BLOCK_SIZE;
        if row_bytes == 0 {
            return Err(BackendError::Compute("row_bytes is zero".to_string()));
        }
        let n = qws[0].len / row_bytes;
        if n == 0 {
            return Err(BackendError::Compute(
                "quantized buffer length is not a multiple of row length".to_string(),
            ));
        }
        for &qw in qws {
            if qw.len % row_bytes != 0 || qw.len / row_bytes != n {
                return Err(BackendError::Compute(
                    "all grouped buffers must share the same row count".to_string(),
                ));
            }
        }

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(count * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let count_u32 = u32::try_from(count)
            .map_err(|_| BackendError::Compute("count overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);
        let count_buf = self.gpu.buffer(&[count_u32]);

        // Pad unused slots (count < 8) by repeating the last real buffer:
        // Metal validates every bound buffer even when no thread reads it
        // (the kernel returns early for `e >= count`).
        let mut slots: Vec<&gpu::Buffer<u8>> = qws.to_vec();
        while slots.len() < 8 {
            slots.push(qws[qws.len() - 1]);
        }

        let max_threads_per_group = self
            .gemv_iq2xxs_grouped8_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        let mut bufs = Vec::with_capacity(12);
        bufs.push(&*x_buf.raw);
        for s in &slots {
            bufs.push(&*s.raw);
        }
        bufs.push(&*y_buf.raw);
        bufs.push(&*k_buf.raw);
        bufs.push(&*n_buf.raw);
        bufs.push(&*count_buf.raw);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_iq2xxs_grouped8_pipeline,
                &bufs,
                gpu::size(num_groups, count),
                gpu::size(threads_per_group, 1),
            );
        });

        let flat = y_buf.as_slice();
        Ok((0..count)
            .map(|e| flat[e * n..(e + 1) * n].to_vec())
            .collect())
    }

    /// As [`Self::matvec_grouped8_iq2xxs`] — up to 8 weight buffers, one
    /// dispatch — but for calls whose input differs per expert, which the
    /// single-`x` kernel cannot express. `matvec_multi` uses this only when
    /// the inputs differ; shared-input groups keep the cheaper kernel.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` if `qws`/`inputs` mismatch in
    /// length, any `input`'s length isn't a nonzero multiple of
    /// `IQ2XXS_QK`, or the grouped buffers don't share a row count.
    ///
    /// # Panics
    ///
    /// Panics if `qws`/`inputs` is empty or has more than 8 entries — same
    /// caller contract as `matvec_grouped8_iq2xxs`.
    pub(super) fn matvec_grouped8_multix_iq2xxs(
        &self,
        qws: &[&gpu::Buffer<u8>],
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        let count = qws.len();
        assert!(
            (1..=8).contains(&count),
            "matvec_grouped8_multix_iq2xxs: count must be 1..=8, got {count}"
        );
        if inputs.len() != count {
            return Err(BackendError::Compute(format!(
                "qws/inputs length mismatch: {count} vs {}",
                inputs.len()
            )));
        }
        let k_dim = inputs[0].len();
        if k_dim == 0 || k_dim % IQ2XXS_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {IQ2XXS_QK} for IQ2_XXS"
            )));
        }
        if inputs.iter().any(|x| x.len() != k_dim) {
            return Err(BackendError::Compute(
                "all grouped inputs must share the same k_dim".to_string(),
            ));
        }
        let row_bytes = (k_dim / IQ2XXS_QK) * IQ2XXS_BLOCK_SIZE;
        if row_bytes == 0 {
            return Err(BackendError::Compute("row_bytes is zero".to_string()));
        }
        let n = qws[0].len / row_bytes;
        if n == 0 {
            return Err(BackendError::Compute(
                "quantized buffer length is not a multiple of row length".to_string(),
            ));
        }
        for &qw in qws {
            if qw.len % row_bytes != 0 || qw.len / row_bytes != n {
                return Err(BackendError::Compute(
                    "all grouped buffers must share the same row count".to_string(),
                ));
            }
        }

        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(count * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let count_u32 = u32::try_from(count)
            .map_err(|_| BackendError::Compute("count overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);
        let count_buf = self.gpu.buffer(&[count_u32]);

        // Pad unused slots (count < 8) by repeating the last real
        // input/weight: Metal validates every bound buffer even when
        // unused.
        let x_bufs: Vec<_> = inputs.iter().map(|x| self.gpu.buffer(x)).collect();
        let mut x_slots: Vec<&gpu::Buffer<f32>> = x_bufs.iter().collect();
        while x_slots.len() < 8 {
            x_slots.push(&x_bufs[x_bufs.len() - 1]);
        }
        let mut w_slots: Vec<&gpu::Buffer<u8>> = qws.to_vec();
        while w_slots.len() < 8 {
            w_slots.push(qws[qws.len() - 1]);
        }

        let max_threads_per_group = self
            .gemv_iq2xxs_grouped8_multix_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group = max_threads_per_group.min(n).max(1);
        let num_groups = n.div_ceil(threads_per_group);

        let mut bufs = Vec::with_capacity(20);
        for s in &x_slots {
            bufs.push(&*s.raw);
        }
        for s in &w_slots {
            bufs.push(&*s.raw);
        }
        bufs.push(&*y_buf.raw);
        bufs.push(&*k_buf.raw);
        bufs.push(&*n_buf.raw);
        bufs.push(&*count_buf.raw);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemv_iq2xxs_grouped8_multix_pipeline,
                &bufs,
                gpu::size(num_groups, count),
                gpu::size(threads_per_group, 1),
            );
        });

        let flat = y_buf.as_slice();
        Ok((0..count)
            .map(|e| flat[e * n..(e + 1) * n].to_vec())
            .collect())
    }

    /// Batched form of [`Self::matvec_iq2xxs`]; see [`Self::matmul_q2k`].
    pub(super) fn matmul_iq2xxs(
        &self,
        qw: &gpu::Buffer<u8>,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        if k_dim == 0 || k_dim % IQ2XXS_QK != 0 {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} must be a nonzero multiple of {IQ2XXS_QK} for IQ2_XXS"
            )));
        }
        let row_bytes = (k_dim / IQ2XXS_QK) * IQ2XXS_BLOCK_SIZE;
        if row_bytes == 0 || qw.len % row_bytes != 0 {
            return Err(BackendError::Compute(format!(
                "quantized buffer length {} is not a multiple of row length {row_bytes}",
                qw.len
            )));
        }
        let n = qw.len / row_bytes;

        let x_buf = self.gpu.buffer(input);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(rows * n);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);
        let n_buf = self.gpu.buffer(&[n_u32]);

        let max_threads_per_group = self
            .gemm_batch_iq2xxs_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1);
        let threads_per_group_n = max_threads_per_group.min(n).max(1);
        let num_groups_n = n.div_ceil(threads_per_group_n);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemm_batch_iq2xxs_pipeline,
                &[&x_buf.raw, &qw.raw, &y_buf.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(num_groups_n, rows),
                gpu::size(threads_per_group_n, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Runs `gemm_tiled_f16` on `weights` and `input`, or returns `None` if
    /// the shape does not meet the tile kernel's requirements (`k_dim % 8
    /// == 0`, `n % 32 == 0`), in which case the caller falls back to the
    /// naive kernel. `rows` is padded up to the next multiple of [`TILE`];
    /// the padding rows are computed and then dropped from the result.
    pub(super) fn matmul_tiled(
        &self,
        weights: DeviceHandle,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Option<Vec<f32>>, BackendError> {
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
        let n = w.len / k_dim;
        if k_dim % 8 != 0 || n % TILE != 0 {
            return Ok(None);
        }

        if !self.f16_weights.borrow().contains_key(&weights.0) {
            let converted: Vec<u16> = w
                .as_slice()
                .iter()
                .map(|&v| inkwell_gguf::f32_to_f16(v))
                .collect();
            let buf = self.gpu.buffer(&converted);
            self.f16_weights.borrow_mut().insert(weights.0, buf);
        }
        let f16_weights = self.f16_weights.borrow();
        let f16_w = f16_weights.get(&weights.0).expect("just inserted above");

        let rows_padded = rows.div_ceil(TILE) * TILE;
        let mut input_f16 = vec![0u16; rows_padded * k_dim];
        for (dst, &v) in input_f16.iter_mut().zip(input) {
            *dst = inkwell_gguf::f32_to_f16(v);
        }

        let a_buf = self.gpu.buffer(&input_f16);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(rows_padded * n);
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let n_buf = self.gpu.buffer(&[n_u32]);
        let k_buf = self.gpu.buffer(&[k_dim_u32]);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.gemm_tiled_pipeline,
                &[&a_buf.raw, &f16_w.raw, &y_buf.raw, &n_buf.raw, &k_buf.raw],
                gpu::size(n / TILE, rows_padded / TILE),
                gpu::size(TILE, 1),
            );
        });

        let full = y_buf.as_slice();
        let mut out = Vec::with_capacity(rows * n);
        for r in 0..rows {
            out.extend_from_slice(&full[r * n..(r + 1) * n]);
        }
        Ok(Some(out))
    }

    /// Batched form of [`Self::matmul_tiled`]: every weight is multiplied
    /// against the same `input` in one command buffer with a single wait,
    /// rather than `weights.len()` separate round trips.
    ///
    /// Returns `None` — leaving the caller on the trait default, a loop
    /// over [`inkwell_core::ComputeBackend::matmul`] — if `rows == 0` or if any weight
    /// fails the tiled kernel's shape requirements. Mixed batches are not
    /// split per entry.
    pub(super) fn matmul_batch_tiled(
        &self,
        weights: &[DeviceHandle],
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Option<Vec<Vec<f32>>>, BackendError> {
        if rows == 0 || k_dim == 0 {
            return Ok(None);
        }

        let mut ns = Vec::with_capacity(weights.len());
        for &handle in weights {
            let w = self.buffers.get(&handle.0).ok_or_else(|| {
                BackendError::Compute(format!("unknown device handle {}", handle.0))
            })?;
            if w.len % k_dim != 0 {
                return Err(BackendError::Compute(format!(
                    "weight buffer length {} is not a multiple of k_dim {k_dim}",
                    w.len
                )));
            }
            let n = w.len / k_dim;
            if k_dim % 8 != 0 || n % TILE != 0 {
                return Ok(None);
            }
            ns.push(n);
        }

        for &handle in weights {
            if !self.f16_weights.borrow().contains_key(&handle.0) {
                let w = self.buffers.get(&handle.0).expect("checked above");
                let converted: Vec<u16> = w
                    .as_slice()
                    .iter()
                    .map(|&v| inkwell_gguf::f32_to_f16(v))
                    .collect();
                let buf = self.gpu.buffer(&converted);
                self.f16_weights.borrow_mut().insert(handle.0, buf);
            }
        }

        // Shared across the whole batch: one input upload and conversion,
        // not one per weight.
        let rows_padded = rows.div_ceil(TILE) * TILE;
        let mut input_f16 = vec![0u16; rows_padded * k_dim];
        for (dst, &v) in input_f16.iter_mut().zip(input) {
            *dst = inkwell_gguf::f32_to_f16(v);
        }
        let a_buf = self.gpu.buffer(&input_f16);
        let k_dim_u32 = u32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows u32".to_string()))?;
        let k_buf = self.gpu.buffer(&[k_dim_u32]);

        let f16_weights = self.f16_weights.borrow();
        let mut y_bufs = Vec::with_capacity(weights.len());
        let mut n_bufs = Vec::with_capacity(weights.len());
        for &n in &ns {
            let n_u32 = u32::try_from(n)
                .map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
            y_bufs.push(self.gpu.alloc::<f32>(rows_padded * n));
            n_bufs.push(self.gpu.buffer(&[n_u32]));
        }

        // Get or build the ICB for this (k_dim, [n...]) shape, then patch
        // every command's buffer bindings and dispatch geometry before
        // replaying it. See `icb_cache`.
        let icb_key = (k_dim, ns.clone());
        if !self.icb_cache.borrow().contains_key(&icb_key) {
            let icb = self.gpu.new_indirect_command_buffer(weights.len().max(1));
            self.icb_cache.borrow_mut().insert(icb_key.clone(), icb);
        }
        let icb_cache = self.icb_cache.borrow();
        let icb = icb_cache.get(&icb_key).expect("inserted above");

        let mut resources = vec![&*a_buf.raw, &*k_buf.raw];
        for (i, &handle) in weights.iter().enumerate() {
            let f16_w = f16_weights.get(&handle.0).expect("converted above");
            let n = ns[i];
            // SAFETY: `i < weights.len()`, the `max_commands` this ICB was
            // allocated with; buffer indices 0..5 match `gemm_tiled_f16`'s
            // own `[[buffer(N)]]` attributes.
            let cmd = unsafe { icb.indirectComputeCommandAtIndex(i) };
            cmd.setComputePipelineState(&self.gemm_tiled_pipeline);
            unsafe {
                cmd.setKernelBuffer_offset_atIndex(&a_buf.raw, 0, 0);
                cmd.setKernelBuffer_offset_atIndex(&f16_w.raw, 0, 1);
                cmd.setKernelBuffer_offset_atIndex(&y_bufs[i].raw, 0, 2);
                cmd.setKernelBuffer_offset_atIndex(&n_bufs[i].raw, 0, 3);
                cmd.setKernelBuffer_offset_atIndex(&k_buf.raw, 0, 4);
            }
            cmd.concurrentDispatchThreadgroups_threadsPerThreadgroup(
                gpu::size(n / TILE, rows_padded / TILE),
                gpu::size(TILE, 1),
            );
            resources.push(&*f16_w.raw);
            resources.push(&*y_bufs[i].raw);
            resources.push(&*n_bufs[i].raw);
        }

        self.gpu.execute_indirect(icb, weights.len(), &resources);

        let mut outs = Vec::with_capacity(weights.len());
        for (i, &n) in ns.iter().enumerate() {
            let full = y_bufs[i].as_slice();
            let mut out = Vec::with_capacity(rows * n);
            for r in 0..rows {
                out.extend_from_slice(&full[r * n..(r + 1) * n]);
            }
            outs.push(out);
        }
        Ok(Some(outs))
    }
}
