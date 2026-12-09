//! Attention dispatch, rotary embeddings, and fused attention blocks.

use super::{
    BackendError, DECODE_REDUCE_LANES, DECODE_SPLIT_K, DECODE_SPLIT_K_SIMD_WIDTH, DeviceHandle,
    MetalBackend, PendingAttnState, PreparedQkMatmul, Q2K_BLOCK_SIZE, Q2K_QK, Q3K_BLOCK_SIZE,
    Q3K_QK, Q4K_BLOCK_SIZE, Q4K_QK, Q5K_BLOCK_SIZE, Q5K_QK, Q6K_BLOCK_SIZE, Q6K_QK, RopeStyle, gpu,
    simdgroups_for,
};
use objc2_metal::MTLComputePipelineState;

impl MetalBackend {
    /// Split-K decode attention (`q_len == 1`), in two dispatches: the
    /// first computes `num_heads * DECODE_SPLIT_K` independent partial
    /// online-softmax results, the second merges them per head. See
    /// `causal_self_attention_int8kv_decode_splitk` in `attention.metal`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn causal_self_attention_int8kv_decode_splitk(
        &self,
        q: &[f32],
        k_i8: &[i8],
        k_scales: &[f32],
        v_i8: &[i8],
        v_scales: &[f32],
        start_pos: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        window: Option<usize>,
    ) -> Result<Vec<f32>, BackendError> {
        let q_buf = self.gpu.buffer(q);
        let k_buf = self.gpu.buffer(k_i8);
        let k_scales_buf = self.gpu.buffer(k_scales);
        let v_buf = self.gpu.buffer(v_i8);
        let v_scales_buf = self.gpu.buffer(v_scales);

        let partial_m: gpu::Buffer<f32> = self.gpu.alloc(num_heads * DECODE_SPLIT_K);
        let partial_l: gpu::Buffer<f32> = self.gpu.alloc(num_heads * DECODE_SPLIT_K);
        let partial_acc: gpu::Buffer<f32> = self.gpu.alloc(num_heads * DECODE_SPLIT_K * head_dim);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(num_heads * head_dim);

        let kv_len = start_pos + 1;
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
        // 0 is the "unbounded" sentinel, matching `window == None`; a real
        // window is always >= 1.
        let window_u32 = u32::try_from(window.unwrap_or(0))
            .map_err(|_| BackendError::Compute("window overflows u32".to_string()))?;
        let kv_len_buf = self.gpu.buffer(&[kv_len_u32]);
        let start_pos_buf = self.gpu.buffer(&[start_pos_u32]);
        let num_heads_buf = self.gpu.buffer(&[num_heads_u32]);
        let num_kv_heads_buf = self.gpu.buffer(&[num_kv_heads_u32]);
        let head_dim_buf = self.gpu.buffer(&[head_dim_u32]);
        let window_buf = self.gpu.buffer(&[window_u32]);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.causal_self_attention_int8kv_decode_splitk_pipeline,
                &[
                    &q_buf.raw,
                    &k_buf.raw,
                    &k_scales_buf.raw,
                    &v_buf.raw,
                    &v_scales_buf.raw,
                    &partial_m.raw,
                    &partial_l.raw,
                    &partial_acc.raw,
                    &kv_len_buf.raw,
                    &start_pos_buf.raw,
                    &num_heads_buf.raw,
                    &num_kv_heads_buf.raw,
                    &head_dim_buf.raw,
                    &window_buf.raw,
                ],
                gpu::size(DECODE_SPLIT_K, num_heads),
                gpu::size(DECODE_SPLIT_K_SIMD_WIDTH, 1),
            );
        });

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.causal_self_attention_int8kv_decode_reduce_pipeline,
                &[
                    &partial_m.raw,
                    &partial_l.raw,
                    &partial_acc.raw,
                    &y_buf.raw,
                    &num_heads_buf.raw,
                    &head_dim_buf.raw,
                ],
                gpu::size(num_heads, 1),
                gpu::size(DECODE_REDUCE_LANES, 1),
            );
        });

        Ok(y_buf.as_slice().to_vec())
    }

    /// Device-resident decode attention: `q` and the result stay in Metal
    /// buffers, but the host K/V cache slices are still uploaded here. See
    /// [`Self::causal_self_attention_int8kv_decode_splitk_device_bufs`] for
    /// the no-copy variant used with a GPU-resident KV cache.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn causal_self_attention_int8kv_decode_splitk_device(
        &self,
        q_buf: &gpu::Buffer<f32>,
        k_i8: &[i8],
        k_scales: &[f32],
        v_i8: &[i8],
        v_scales: &[f32],
        start_pos: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        window: Option<usize>,
    ) -> Result<gpu::Buffer<f32>, BackendError> {
        let k_buf = self.gpu.buffer(k_i8);
        let k_scales_buf = self.gpu.buffer(k_scales);
        let v_buf = self.gpu.buffer(v_i8);
        let v_scales_buf = self.gpu.buffer(v_scales);
        self.causal_self_attention_int8kv_decode_splitk_device_bufs(
            q_buf,
            &k_buf,
            &k_scales_buf,
            &v_buf,
            &v_scales_buf,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            window,
        )
    }

    /// No-copy core of
    /// [`Self::causal_self_attention_int8kv_decode_splitk_device`]: every
    /// input is already a device buffer, so a [`super::GpuKvCache`]'s persistent
    /// K/V buffers can be read with no intermediate copy.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn causal_self_attention_int8kv_decode_splitk_device_bufs(
        &self,
        q_buf: &gpu::Buffer<f32>,
        k_buf: &gpu::Buffer<i8>,
        k_scales_buf: &gpu::Buffer<f32>,
        v_buf: &gpu::Buffer<i8>,
        v_scales_buf: &gpu::Buffer<f32>,
        start_pos: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        window: Option<usize>,
    ) -> Result<gpu::Buffer<f32>, BackendError> {
        let partial_m: gpu::Buffer<f32> = self.gpu.alloc(num_heads * DECODE_SPLIT_K);
        let partial_l: gpu::Buffer<f32> = self.gpu.alloc(num_heads * DECODE_SPLIT_K);
        let partial_acc: gpu::Buffer<f32> = self.gpu.alloc(num_heads * DECODE_SPLIT_K * head_dim);
        let y_buf: gpu::Buffer<f32> = self.gpu.alloc(num_heads * head_dim);

        let kv_len = start_pos + 1;
        let kv_len_buf = self.gpu.buffer(&[u32::try_from(kv_len)
            .map_err(|_| BackendError::Compute("kv_len overflows u32".to_string()))?]);
        let start_pos_buf = self.gpu.buffer(&[u32::try_from(start_pos)
            .map_err(|_| BackendError::Compute("start_pos overflows u32".to_string()))?]);
        let num_heads_buf = self.gpu.buffer(&[u32::try_from(num_heads)
            .map_err(|_| BackendError::Compute("num_heads overflows u32".to_string()))?]);
        let num_kv_heads_buf = self.gpu.buffer(&[u32::try_from(num_kv_heads)
            .map_err(|_| BackendError::Compute("num_kv_heads overflows u32".to_string()))?]);
        let head_dim_buf = self.gpu.buffer(&[u32::try_from(head_dim)
            .map_err(|_| BackendError::Compute("head_dim overflows u32".to_string()))?]);
        // 0 is the "unbounded" sentinel, matching `window == None`.
        let window_buf = self.gpu.buffer(&[u32::try_from(window.unwrap_or(0))
            .map_err(|_| BackendError::Compute("window overflows u32".to_string()))?]);

        self.gpu.run_labeled("attn_kernel", |enc| {
            gpu::dispatch(
                enc,
                &self.causal_self_attention_int8kv_decode_splitk_pipeline,
                &[
                    &q_buf.raw,
                    &k_buf.raw,
                    &k_scales_buf.raw,
                    &v_buf.raw,
                    &v_scales_buf.raw,
                    &partial_m.raw,
                    &partial_l.raw,
                    &partial_acc.raw,
                    &kv_len_buf.raw,
                    &start_pos_buf.raw,
                    &num_heads_buf.raw,
                    &num_kv_heads_buf.raw,
                    &head_dim_buf.raw,
                    &window_buf.raw,
                ],
                gpu::size(DECODE_SPLIT_K, num_heads),
                gpu::size(DECODE_SPLIT_K_SIMD_WIDTH, 1),
            );
            gpu::dispatch(
                enc,
                &self.causal_self_attention_int8kv_decode_reduce_pipeline,
                &[
                    &partial_m.raw,
                    &partial_l.raw,
                    &partial_acc.raw,
                    &y_buf.raw,
                    &num_heads_buf.raw,
                    &head_dim_buf.raw,
                ],
                gpu::size(num_heads, 1),
                gpu::size(DECODE_REDUCE_LANES, 1),
            );
        });
        Ok(y_buf)
    }

    /// Device-resident counterpart of the int8-KV attention entry point.
    /// `q` must refer to an activation buffer owned by this backend; the
    /// returned handle is likewise an activation buffer, released through
    /// the normal `free` path.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` unless `q_len == 1` and
    /// `kv_len == start_pos + 1`, or if `q` is not a known handle.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn causal_self_attention_int8kv_device(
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
        let y_buf = self.causal_self_attention_int8kv_decode_splitk_device(
            q_buf,
            k_i8,
            k_scales,
            v_i8,
            v_scales,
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

    /// GPU port of `inkwell_core::apply_rope_at`; see `rope.metal`. Rewrites
    /// `x` in place. Standalone: the decode path dispatches `rope_at` from
    /// inside `qkv_with_rope_fused` instead.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn rope_at_gpu(
        &self,
        x: &mut [f32],
        start_pos: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        freq_base: f32,
        style: RopeStyle,
    ) {
        let half = head_dim / 2;
        let x_buf = self.gpu.buffer(x);
        let start_pos_buf = self.gpu.buffer(&[u32::try_from(start_pos).unwrap()]);
        let seq_len_buf = self.gpu.buffer(&[u32::try_from(seq_len).unwrap()]);
        let num_heads_buf = self.gpu.buffer(&[u32::try_from(num_heads).unwrap()]);
        let head_dim_buf = self.gpu.buffer(&[u32::try_from(head_dim).unwrap()]);
        let freq_base_buf = self.gpu.buffer(&[freq_base]);
        let style_u32: u32 = match style {
            RopeStyle::Neox => 0,
            RopeStyle::Norm => 1,
        };
        let style_buf = self.gpu.buffer(&[style_u32]);

        self.gpu.run(|enc| {
            gpu::dispatch(
                enc,
                &self.rope_at_pipeline,
                &[
                    &x_buf.raw,
                    &start_pos_buf.raw,
                    &seq_len_buf.raw,
                    &num_heads_buf.raw,
                    &head_dim_buf.raw,
                    &freq_base_buf.raw,
                    &style_buf.raw,
                ],
                gpu::size3(half.max(1), num_heads, seq_len.max(1)),
                gpu::size(1, 1),
            );
        });

        x.copy_from_slice(x_buf.as_slice());
    }
}

/// Result of [`fused_attention_start`]: either the finished output, or a
/// handle to a command buffer still in flight.
pub(super) enum FusedAttnOutcome {
    Ready(Vec<f32>),
    Pending(inkwell_core::AttnPending),
}

/// Encodes every stage rather than a single one; see
/// `fused_attention_start`'s `stage` parameter.
const ALL_STAGES: u8 = u8::MAX;

/// Names of the fused attention block's stages, indexed by stage number, for
/// the per-stage diagnostic mode.
const ATTENTION_STAGE_NAMES: [&str; 6] = [
    "qkv",
    "rope",
    "kv_append",
    "attn_splitk",
    "attn_reduce",
    "oproj",
];

/// Encodes QKV + `RoPE` + KV append + causal attention + O-projection into
/// one command buffer. Shared by `attention_block_device_cached` (`defer =
/// false`) and `attention_block_device_cached_begin` (`defer = true`).
///
/// Returns `Ok(None)` when the weight formats or shapes make the fused path
/// ineligible; the caller then falls back to the unfused sequence.
///
/// All dispatches share one encoder, so Metal's automatic hazard tracking
/// orders each stage's reads after the previous stage's writes. Every
/// buffer is allocated before the encoder opens, because `Gpu::run` may
/// retry its closure on command-buffer failure.
///
/// # Errors
///
/// Returns [`BackendError::Compute`] for an unknown KV cache handle, a KV
/// append that would exceed the cache capacity, a shape that does not match
/// the allocated cache, or a dimension that overflows `u32`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
pub(super) fn fused_attention_start(
    backend: &mut MetalBackend,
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
    defer: bool,
) -> Result<Option<FusedAttnOutcome>, BackendError> {
    let Some(entry) = backend.kv_caches.get(&cache.0) else {
        return Err(BackendError::Compute(format!(
            "unknown KV cache handle {}",
            cache.0
        )));
    };
    let start_pos = entry.len;
    let end = start_pos.checked_add(1).ok_or_else(|| {
        BackendError::Compute("fused attention block KV cache length overflows usize".into())
    })?;
    if end > entry.capacity {
        return Err(BackendError::Compute(format!(
            "fused attention block KV append would exceed capacity {}",
            entry.capacity
        )));
    }
    if kv_dim != entry.dim || head_dim != entry.head_dim {
        return Err(BackendError::Compute(
            "fused attention block shape does not match the allocated cache".to_string(),
        ));
    }

    // QKV eligibility, same check as `qkv_with_rope_fused`.
    let qkv_handles = [q_proj, k_proj, v_proj];
    let Some(qkv_types): Option<Vec<inkwell_gguf::GgmlType>> = qkv_handles
        .iter()
        .map(|h| backend.quantized_buffers.get(&h.0).map(|(ty, ..)| *ty))
        .collect()
    else {
        return Ok(None);
    };
    let [qkv_first, qkv_rest @ ..] = qkv_types.as_slice() else {
        return Ok(None);
    };
    if !qkv_rest.iter().all(|ty| ty == qkv_first) {
        return Ok(None);
    }
    let (qkv_pipeline, qkv_qk, qkv_block) = match *qkv_first {
        inkwell_gguf::GgmlType::Q2K => (&backend.gemm_batch_q2k_pipeline, Q2K_QK, Q2K_BLOCK_SIZE),
        inkwell_gguf::GgmlType::Q3K => (&backend.gemm_batch_q3k_pipeline, Q3K_QK, Q3K_BLOCK_SIZE),
        inkwell_gguf::GgmlType::Q4K => (&backend.gemm_batch_q4k_pipeline, Q4K_QK, Q4K_BLOCK_SIZE),
        inkwell_gguf::GgmlType::Q5K => (&backend.gemm_batch_q5k_pipeline, Q5K_QK, Q5K_BLOCK_SIZE),
        inkwell_gguf::GgmlType::Q6K => (&backend.gemm_batch_q6k_pipeline, Q6K_QK, Q6K_BLOCK_SIZE),
        _ => return Ok(None),
    };
    if hidden_dim == 0 || hidden_dim % qkv_qk != 0 {
        return Ok(None);
    }
    let qkv_row_bytes = (hidden_dim / qkv_qk) * qkv_block;
    if qkv_row_bytes == 0 {
        return Ok(None);
    }
    let qws: Vec<&gpu::Buffer<u8>> = qkv_handles
        .iter()
        .map(|h| {
            &backend
                .quantized_buffers
                .get(&h.0)
                .expect("checked above")
                .1
        })
        .collect();
    if qws.iter().any(|qw| qw.len % qkv_row_bytes != 0) {
        return Ok(None);
    }

    // O-projection eligibility, same check as
    // `matmul_quantized_device_buffer`.
    let Some((o_type, o_qw, _)) = backend.quantized_buffers.get(&o_proj.0) else {
        return Ok(None);
    };
    let (o_pipeline, o_qk, o_block) = match *o_type {
        inkwell_gguf::GgmlType::Q2K => (&backend.gemm_batch_q2k_pipeline, Q2K_QK, Q2K_BLOCK_SIZE),
        inkwell_gguf::GgmlType::Q3K => (&backend.gemm_batch_q3k_pipeline, Q3K_QK, Q3K_BLOCK_SIZE),
        inkwell_gguf::GgmlType::Q4K => (&backend.gemm_batch_q4k_pipeline, Q4K_QK, Q4K_BLOCK_SIZE),
        inkwell_gguf::GgmlType::Q5K => (&backend.gemm_batch_q5k_pipeline, Q5K_QK, Q5K_BLOCK_SIZE),
        inkwell_gguf::GgmlType::Q6K => (&backend.gemm_batch_q6k_pipeline, Q6K_QK, Q6K_BLOCK_SIZE),
        _ => return Ok(None),
    };
    let o_k_dim = num_heads * head_dim;
    if o_k_dim == 0 || o_k_dim % o_qk != 0 {
        return Ok(None);
    }
    let o_row_bytes = (o_k_dim / o_qk) * o_block;
    if o_row_bytes == 0 || o_qw.len % o_row_bytes != 0 {
        return Ok(None);
    }
    let o_n = o_qw.len / o_row_bytes;

    let rows = 1usize;
    let prep_start = std::time::Instant::now();

    // Stage 1 buffers: QKV matmul + RoPE + KV append.
    let x_buf = backend.gpu.buffer_pooled(&backend.buffer_pool, input);
    let qkv_k_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(hidden_dim)
            .map_err(|_| BackendError::Compute("hidden_dim overflows u32".to_string()))?],
    );
    // Q5_K takes the SIMD-cooperative kernel: the one-row-per-thread
    // kernel's uncoalesced access pattern dominates GPU time at this
    // weight size.
    let qkv_simd = *qkv_first == inkwell_gguf::GgmlType::Q5K;
    // This is the FALLBACK geometry — one dispatch per weight. When the
    // merged kernel below is eligible (Q5_K, `rows == 1`, matching K/V row
    // counts, i.e. every Inkling decode step) it is what actually runs and
    // these three dispatches are not encoded at all.
    let qkv_lcpp = backend.lcpp_gemv_for(*qkv_first, rows);
    let qkv_pipeline = if let Some(lc) = qkv_lcpp {
        lc.pipeline
    } else if qkv_simd {
        &backend.gemm_batch_q5k_simd_pipeline
    } else {
        qkv_pipeline
    };
    let max_threads_qkv = qkv_pipeline.maxTotalThreadsPerThreadgroup().max(1);
    let mut prepared = Vec::with_capacity(3);
    for &qw in &qws {
        let n = qw.len / qkv_row_bytes;
        let y_buf: gpu::Buffer<f32> = backend.gpu.alloc_pooled(&backend.buffer_pool, rows * n);
        let n_u32 =
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?;
        let n_buf = backend.gpu.buffer_pooled(&backend.buffer_pool, &[n_u32]);
        let (threads_per_group_n, num_groups_n) = if let Some(lc) = qkv_lcpp {
            lc.grid(n)
        } else if qkv_simd {
            let sg = simdgroups_for(qkv_pipeline);
            (sg * 32, n.div_ceil(sg))
        } else {
            let t = max_threads_qkv.min(n).max(1);
            (t, n.div_ceil(t))
        };
        prepared.push(PreparedQkMatmul {
            qw,
            y_buf,
            n_buf,
            num_groups_n,
            threads_per_group_n,
            // `rows == 1` throughout this fused decode path, so the
            // small-batch ports are unreachable here by construction.
            grid_rows: rows,
            binds_rows: false,
        });
    }

    // Merged QKV requires Q5_K on all three and a shared K/V row count
    // (GQA gives that). Falls back to three dispatches otherwise.
    // `rows == 1` is a hard requirement of BOTH merged kernels, not a
    // heuristic: each spends its grid's row axis on the concatenated *output*
    // space and reads `x` from offset zero, so with `rows > 1` it silently
    // computes the first input row for every position. Today's only caller
    // reaches this path solely on a decode step, so the constraint has been
    // satisfied by accident, one layer up in a model crate. Stating it here
    // keeps the next caller — any model wiring its prefill through this
    // block — from inheriting a silent wrong-K/V bug. A multi-row group
    // falls back to the per-weight dispatches below, which are correct.
    let qkv_merged = if rows == 1 && qkv_simd && prepared[1].y_buf.len == prepared[2].y_buf.len {
        let n_q = prepared[0].y_buf.len / rows;
        let n_kv = prepared[1].y_buf.len / rows;
        let (pipeline, threads, groups) = backend.qkv_q5k_merged(n_q, n_kv);
        let n_q_buf = backend
            .gpu
            .buffer_pooled(&backend.buffer_pool, &[u32::try_from(n_q).unwrap_or(0)]);
        let n_kv_buf = backend
            .gpu
            .buffer_pooled(&backend.buffer_pool, &[u32::try_from(n_kv).unwrap_or(0)]);
        Some((pipeline, threads, groups, n_q_buf, n_kv_buf))
    } else {
        None
    };

    let append_new_len_buf = backend.gpu.buffer_pooled(&backend.buffer_pool, &[1u32]);
    let append_dim_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(kv_dim)
            .map_err(|_| BackendError::Compute("kv_dim overflows u32".to_string()))?],
    );
    let append_head_dim_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(head_dim)
            .map_err(|_| BackendError::Compute("head_dim overflows u32".to_string()))?],
    );
    let append_start_pos_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(start_pos)
            .map_err(|_| BackendError::Compute("start_pos overflows u32".to_string()))?],
    );
    let append_groups_per_row = kv_dim / head_dim;

    let rope_bufs = rope.map(|p| {
        let start_pos_buf = backend.gpu.buffer_pooled(
            &backend.buffer_pool,
            &[u32::try_from(p.start_pos).unwrap_or(0)],
        );
        let seq_len_buf = backend
            .gpu
            .buffer_pooled(&backend.buffer_pool, &[u32::try_from(rows).unwrap_or(0)]);
        let q_heads_buf = backend.gpu.buffer_pooled(
            &backend.buffer_pool,
            &[u32::try_from(p.num_heads).unwrap_or(0)],
        );
        let kv_heads_buf = backend.gpu.buffer_pooled(
            &backend.buffer_pool,
            &[u32::try_from(p.num_kv_heads).unwrap_or(0)],
        );
        let head_dim_buf = backend.gpu.buffer_pooled(
            &backend.buffer_pool,
            &[u32::try_from(p.head_dim).unwrap_or(0)],
        );
        let freq_base_buf = backend
            .gpu
            .buffer_pooled(&backend.buffer_pool, &[p.freq_base]);
        let style_u32: u32 = match p.style {
            inkwell_core::RopeStyle::Neox => 0,
            inkwell_core::RopeStyle::Norm => 1,
        };
        let style_buf = backend
            .gpu
            .buffer_pooled(&backend.buffer_pool, &[style_u32]);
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

    // Stage 2 buffers: causal attention.
    let partial_m: gpu::Buffer<f32> = backend
        .gpu
        .alloc_pooled(&backend.buffer_pool, num_heads * DECODE_SPLIT_K);
    let partial_l: gpu::Buffer<f32> = backend
        .gpu
        .alloc_pooled(&backend.buffer_pool, num_heads * DECODE_SPLIT_K);
    let partial_acc: gpu::Buffer<f32> = backend
        .gpu
        .alloc_pooled(&backend.buffer_pool, num_heads * DECODE_SPLIT_K * head_dim);
    let context_buf: gpu::Buffer<f32> = backend
        .gpu
        .alloc_pooled(&backend.buffer_pool, num_heads * head_dim);
    let kv_len = start_pos + 1;
    let kv_len_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(kv_len)
            .map_err(|_| BackendError::Compute("kv_len overflows u32".to_string()))?],
    );
    let attn_start_pos_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(start_pos)
            .map_err(|_| BackendError::Compute("start_pos overflows u32".to_string()))?],
    );
    let attn_num_heads_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(num_heads)
            .map_err(|_| BackendError::Compute("num_heads overflows u32".to_string()))?],
    );
    let attn_num_kv_heads_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(num_kv_heads)
            .map_err(|_| BackendError::Compute("num_kv_heads overflows u32".to_string()))?],
    );
    let attn_head_dim_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(head_dim)
            .map_err(|_| BackendError::Compute("head_dim overflows u32".to_string()))?],
    );
    // 0 is the "unbounded" sentinel, matching `window == None`.
    let attn_window_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(window.unwrap_or(0))
            .map_err(|_| BackendError::Compute("window overflows u32".to_string()))?],
    );

    // Stage 3 buffers: O-projection.
    let oproj_output: gpu::Buffer<f32> = backend.gpu.alloc_pooled(&backend.buffer_pool, rows * o_n);
    let oproj_k_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(o_k_dim)
            .map_err(|_| BackendError::Compute("o_k_dim overflows u32".to_string()))?],
    );
    let oproj_n_buf = backend.gpu.buffer_pooled(
        &backend.buffer_pool,
        &[u32::try_from(o_n)
            .map_err(|_| BackendError::Compute("o_n overflows u32".to_string()))?],
    );
    let o_simd = *o_type == inkwell_gguf::GgmlType::Q5K;
    // `rows` is 1 here (asserted by the merged-QKV comment below and by this
    // function only being reachable on a decode step), which is what lets the
    // O-projection take the `rows == 1`-only llama.cpp-derived GEMV.
    let (o_pipeline, o_threads, o_groups) = if let Some(lc) = backend.lcpp_gemv_for(*o_type, rows) {
        let (t, g) = lc.grid(o_n);
        (lc.pipeline, t, g)
    } else if o_simd {
        let p = &backend.gemm_batch_q5k_simd_pipeline;
        let sg = simdgroups_for(p);
        (p, sg * 32, o_n.div_ceil(sg))
    } else {
        let t = o_pipeline
            .maxTotalThreadsPerThreadgroup()
            .max(1)
            .min(o_n)
            .max(1);
        (o_pipeline, t, o_n.div_ceil(t))
    };
    inkwell_telemetry::record_attn_fused_prep(
        u64::try_from(prep_start.elapsed().as_micros()).unwrap_or(u64::MAX),
    );

    // `stage` selects which stages to encode: `ALL_STAGES` for the normal
    // fused path, or a single stage index for the diagnostic mode that
    // measures each stage's GPU time in a command buffer of its own.
    let encoder_body_staged =
        |enc: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
         stage: u8| {
            let want = |s: u8| stage == ALL_STAGES || stage == s;
            // Stage 1a: Q/K/V in one dispatch when shapes allow. Each
            // dispatch carries a fixed cost that dominates the small K and
            // V projections, so merging removes two of the three.
            if want(0) {
                if let Some((qkv_pl, qkv_threads, qkv_groups, n_q_buf, n_kv_buf)) = &qkv_merged {
                    gpu::dispatch(
                        enc,
                        qkv_pl,
                        &[
                            &x_buf.raw,
                            &prepared[0].qw.raw,
                            &prepared[1].qw.raw,
                            &prepared[2].qw.raw,
                            &prepared[0].y_buf.raw,
                            &prepared[1].y_buf.raw,
                            &prepared[2].y_buf.raw,
                            &qkv_k_buf.raw,
                            &n_q_buf.raw,
                            &n_kv_buf.raw,
                        ],
                        gpu::size(*qkv_groups, rows),
                        gpu::size(*qkv_threads, 1),
                    );
                } else {
                    for p in &prepared {
                        gpu::dispatch(
                            enc,
                            qkv_pipeline,
                            &[
                                &x_buf.raw,
                                &p.qw.raw,
                                &p.y_buf.raw,
                                &qkv_k_buf.raw,
                                &p.n_buf.raw,
                            ],
                            gpu::size(p.num_groups_n, rows),
                            gpu::size(p.threads_per_group_n, 1),
                        );
                    }
                }
            }
            // Stage 1b: RoPE on Q and K outputs.
            if want(1)
                && let Some((
                    rp,
                    rope_start_pos_buf,
                    seq_len_buf,
                    q_heads_buf,
                    kv_heads_buf,
                    rope_head_dim_buf,
                    freq_base_buf,
                    style_buf,
                )) = &rope_bufs
            {
                let half = rp.head_dim / 2;
                for (idx, heads_buf, rp_num_heads) in [
                    (0usize, q_heads_buf, rp.num_heads),
                    (1usize, kv_heads_buf, rp.num_kv_heads),
                ] {
                    gpu::dispatch(
                        enc,
                        &backend.rope_at_pipeline,
                        &[
                            &prepared[idx].y_buf.raw,
                            &rope_start_pos_buf.raw,
                            &seq_len_buf.raw,
                            &heads_buf.raw,
                            &rope_head_dim_buf.raw,
                            &freq_base_buf.raw,
                            &style_buf.raw,
                        ],
                        gpu::size3(half.max(1), rp_num_heads, rows.max(1)),
                        gpu::size(1, 1),
                    );
                }
            }
            // Stage 1c: KV cache append. Writes `entry.k`/`entry.v`, which
            // stage 2 reads; the same encoder's hazard tracking orders
            // that read after this write.
            for (new_rows, out_q, out_scales) in [
                (&prepared[1].y_buf, &entry.k, &entry.k_scales),
                (&prepared[2].y_buf, &entry.v, &entry.v_scales),
            ]
            .into_iter()
            .take(if want(2) { 2 } else { 0 })
            {
                gpu::dispatch(
                    enc,
                    &backend.kv_quantize_append_pipeline,
                    &[
                        &new_rows.raw,
                        &out_q.raw,
                        &out_scales.raw,
                        &append_new_len_buf.raw,
                        &append_dim_buf.raw,
                        &append_head_dim_buf.raw,
                        &append_start_pos_buf.raw,
                    ],
                    gpu::size(rows, append_groups_per_row),
                    gpu::size(1, 1),
                );
            }
            // Stage 2: causal attention over the now-updated KV cache.
            if want(3) {
                gpu::dispatch(
                    enc,
                    &backend.causal_self_attention_int8kv_decode_splitk_pipeline,
                    &[
                        &prepared[0].y_buf.raw,
                        &entry.k.raw,
                        &entry.k_scales.raw,
                        &entry.v.raw,
                        &entry.v_scales.raw,
                        &partial_m.raw,
                        &partial_l.raw,
                        &partial_acc.raw,
                        &kv_len_buf.raw,
                        &attn_start_pos_buf.raw,
                        &attn_num_heads_buf.raw,
                        &attn_num_kv_heads_buf.raw,
                        &attn_head_dim_buf.raw,
                        &attn_window_buf.raw,
                    ],
                    gpu::size(DECODE_SPLIT_K, num_heads),
                    gpu::size(DECODE_SPLIT_K_SIMD_WIDTH, 1),
                );
            }
            if want(4) {
                gpu::dispatch(
                    enc,
                    &backend.causal_self_attention_int8kv_decode_reduce_pipeline,
                    &[
                        &partial_m.raw,
                        &partial_l.raw,
                        &partial_acc.raw,
                        &context_buf.raw,
                        &attn_num_heads_buf.raw,
                        &attn_head_dim_buf.raw,
                    ],
                    gpu::size(num_heads, 1),
                    gpu::size(DECODE_REDUCE_LANES, 1),
                );
            }
            // Stage 3: O-projection over the causal-attention context.
            if want(5) {
                gpu::dispatch(
                    enc,
                    o_pipeline,
                    &[
                        &context_buf.raw,
                        &o_qw.raw,
                        &oproj_output.raw,
                        &oproj_k_buf.raw,
                        &oproj_n_buf.raw,
                    ],
                    gpu::size(o_groups, rows),
                    gpu::size(o_threads, 1),
                );
            }
        };
    let encoder_body = |enc: &objc2::runtime::ProtocolObject<
        dyn objc2_metal::MTLComputeCommandEncoder,
    >| encoder_body_staged(enc, ALL_STAGES);

    // The per-stage diagnostic runs synchronously: it needs one command
    // buffer per stage, which the deferred path's single pending handle
    // cannot represent.
    if defer && !backend.attention_stage_profile {
        // Commit without waiting; the caller collects the output via
        // `attention_block_device_cached_finish`. Pooled buffers are
        // parked in the pending state rather than released, since
        // releasing memory still in flight would let a concurrent pooled
        // allocation hand it to another dispatch.
        let pending_cb = backend.gpu.submit(encoder_body);
        let qkv_merged_bufs = qkv_merged.map(|(_, _, _, a, b)| (a, b));
        let mut f32_bufs = vec![x_buf, partial_m, partial_l, partial_acc, context_buf];
        let mut u32_bufs = vec![
            qkv_k_buf,
            append_new_len_buf,
            append_dim_buf,
            append_head_dim_buf,
            append_start_pos_buf,
            kv_len_buf,
            attn_start_pos_buf,
            attn_num_heads_buf,
            attn_num_kv_heads_buf,
            attn_head_dim_buf,
            attn_window_buf,
            oproj_k_buf,
            oproj_n_buf,
        ];
        if let Some((n_q_buf, n_kv_buf)) = qkv_merged_bufs {
            u32_bufs.push(n_q_buf);
            u32_bufs.push(n_kv_buf);
        }
        for p in prepared {
            f32_bufs.push(p.y_buf);
            u32_bufs.push(p.n_buf);
        }
        if let Some((
            _,
            rope_start_pos_buf,
            seq_len_buf,
            q_heads_buf,
            kv_heads_buf,
            rope_head_dim_buf,
            freq_base_buf,
            style_buf,
        )) = rope_bufs
        {
            u32_bufs.extend([
                rope_start_pos_buf,
                seq_len_buf,
                q_heads_buf,
                kv_heads_buf,
                rope_head_dim_buf,
                style_buf,
            ]);
            f32_bufs.push(freq_base_buf);
        }
        let id = backend.next_pending_attn;
        backend.next_pending_attn += 1;
        backend.pending_attn.insert(
            id,
            PendingAttnState {
                cb: pending_cb,
                f32_bufs,
                u32_bufs,
                oproj_output,
                cache_id: cache.0,
                end,
            },
        );
        return Ok(Some(FusedAttnOutcome::Pending(inkwell_core::AttnPending(
            id,
        ))));
    }

    if backend.attention_stage_profile {
        // Diagnostic: one command buffer per stage, so Metal reports a
        // `GPUStartTime`/`GPUEndTime` for each. Wall-clock is worse by five
        // extra command buffers, but what this reads is GPU execution, not
        // queueing, so the per-stage attribution holds. The stages keep
        // their order on one queue, so the computed result is unchanged.
        for (stage, name) in ATTENTION_STAGE_NAMES.iter().enumerate() {
            let stage = u8::try_from(stage).unwrap_or(ALL_STAGES);
            backend.gpu.run_profiled(
                name,
                |enc| encoder_body_staged(enc, stage),
                |_| {},
                |_| {},
                |micros| inkwell_telemetry::record_attention_stage_gpu(name, micros),
                |_| {},
            );
        }
    } else {
        backend.gpu.run_timed_labeled(
            "attn_fused",
            encoder_body,
            |_| {},
            inkwell_telemetry::record_attn_fused,
        );
    }

    // `run_timed_labeled` blocks until the encoder completes, so every
    // intermediate buffer is safe to return to the pool. `oproj_output`
    // never escapes as a `DeviceHandle` here — the caller gets a
    // `Vec<f32>` — so it is released too, after readback.
    let readback_start = std::time::Instant::now();
    if let Some((_, _, _, n_q_buf, n_kv_buf)) = qkv_merged {
        backend.buffer_pool.release(n_q_buf);
        backend.buffer_pool.release(n_kv_buf);
    }
    backend.buffer_pool.release(x_buf);
    backend.buffer_pool.release(qkv_k_buf);
    for p in prepared {
        backend.buffer_pool.release(p.n_buf);
        backend.buffer_pool.release(p.y_buf);
    }
    backend.buffer_pool.release(append_new_len_buf);
    backend.buffer_pool.release(append_dim_buf);
    backend.buffer_pool.release(append_head_dim_buf);
    backend.buffer_pool.release(append_start_pos_buf);
    if let Some((
        _,
        rope_start_pos_buf,
        seq_len_buf,
        q_heads_buf,
        kv_heads_buf,
        rope_head_dim_buf,
        freq_base_buf,
        style_buf,
    )) = rope_bufs
    {
        backend.buffer_pool.release(rope_start_pos_buf);
        backend.buffer_pool.release(seq_len_buf);
        backend.buffer_pool.release(q_heads_buf);
        backend.buffer_pool.release(kv_heads_buf);
        backend.buffer_pool.release(rope_head_dim_buf);
        backend.buffer_pool.release(freq_base_buf);
        backend.buffer_pool.release(style_buf);
    }
    backend.buffer_pool.release(partial_m);
    backend.buffer_pool.release(partial_l);
    backend.buffer_pool.release(partial_acc);
    backend.buffer_pool.release(context_buf);
    backend.buffer_pool.release(kv_len_buf);
    backend.buffer_pool.release(attn_start_pos_buf);
    backend.buffer_pool.release(attn_num_heads_buf);
    backend.buffer_pool.release(attn_num_kv_heads_buf);
    backend.buffer_pool.release(attn_head_dim_buf);
    backend.buffer_pool.release(attn_window_buf);
    let output = oproj_output.as_slice().to_vec();
    backend.buffer_pool.release(oproj_output);
    backend.buffer_pool.release(oproj_k_buf);
    backend.buffer_pool.release(oproj_n_buf);
    inkwell_telemetry::record_attn_fused_readback(
        u64::try_from(readback_start.elapsed().as_micros()).unwrap_or(u64::MAX),
    );

    backend
        .kv_caches
        .get_mut(&cache.0)
        .expect("cache checked above")
        .len = end;

    Ok(Some(FusedAttnOutcome::Ready(output)))
}
