//! The compute backend porting surface. `inkwell-core` never names a
//! concrete backend.
//!
//! [`ComputeBackend::upload`] takes `&[f32]`, never raw bytes:
//! dequantization happens upstream in `inkwell_gguf::dequantize` so it is
//! defined once rather than per backend. [`ComputeBackend::upload_quantized`]
//! is the opt-in exception for backends with a fused dequant kernel.

use std::sync::Arc;

use thiserror::Error;

use crate::{GpuBytes, RopeStyle};

fn weighted_expert_sum(
    outputs: &[Vec<f32>],
    weights: &[f32],
    output_dim: usize,
) -> Option<Vec<f32>> {
    if outputs.len() != weights.len() || outputs.iter().any(|output| output.len() != output_dim) {
        return None;
    }
    let mut weighted = vec![0.0f32; output_dim];
    for (output, &weight) in outputs.iter().zip(weights) {
        for (acc, &value) in weighted.iter_mut().zip(output) {
            *acc += weight * value;
        }
    }
    Some(weighted)
}

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("backend unavailable: {0}")]
    Unavailable(&'static str),
    #[error("upload failed: {0}")]
    Upload(String),
    #[error("compute failed: {0}")]
    Compute(String),
    #[error("alignment violation: required {required}, got {got}")]
    Alignment { required: usize, got: usize },
}

/// Opaque handle to a device-resident buffer.
///
/// Interpretation is backend-specific: a handle is only ever valid with the
/// backend that issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceHandle(pub u64);

/// One resident expert and its destinations in a flattened `[token, rank]`
/// routing table. Each destination must occur exactly once across all experts.
#[derive(Debug, Clone)]
pub struct RoutedExpert {
    pub weights: (DeviceHandle, DeviceHandle, DeviceHandle),
    pub destinations: Vec<usize>,
}

/// Opaque handle to a device-resident int8 KV cache with per-head scales,
/// grown one [`ComputeBackend::kv_cache_append_device`] call at a time.
///
/// Distinct from [`DeviceHandle`] so the two cannot be interchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheHandle(pub u64);

/// Opaque token for an in-flight fused attention dispatch.
///
/// Returned by [`ComputeBackend::attention_block_device_cached_begin`] and
/// consumed exactly once by
/// [`ComputeBackend::attention_block_device_cached_finish`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttnPending(pub u64);

/// Opaque token for an in-flight fused-`MoE` dispatch.
///
/// Returned by [`ComputeBackend::moe_experts_fused_weighted_begin`] and
/// consumed exactly once by
/// [`ComputeBackend::moe_experts_fused_weighted_finish`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MoePending(pub u64);

/// Per-backend alignment requirements for [`ComputeBackend::upload`].
#[derive(Debug, Clone, Copy)]
pub struct AlignSpec {
    pub buffer_bytes: usize,
    pub row_bytes: usize,
}

/// `RoPE` parameters for [`ComputeBackend::qkv_with_rope`].
#[derive(Debug, Clone, Copy)]
pub struct QkvRopeParams {
    pub start_pos: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub freq_base: f32,
    pub style: RopeStyle,
}

/// A compute device Inkwell can run a model on.
///
/// Only [`Self::name`], [`Self::upload`], [`Self::matvec`], and
/// [`Self::align_requirements`] are required; every other method has a
/// default that is correct for any backend but forgoes device-side fusion.
///
/// Weight buffers are always `[N, K]` row-major with row `n` contiguous —
/// the layout `inkwell_gguf` reads tensors into. Every implementation must
/// agree on it.
pub trait ComputeBackend: Send {
    fn name(&self) -> &'static str;

    /// Uploads already-dequantized weights to the device.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Upload` on a device-side upload failure or
    /// `BackendError::Alignment` if `weights`'s byte length doesn't meet
    /// `align_requirements()`.
    fn upload(&mut self, weights: &[f32]) -> Result<DeviceHandle, BackendError>;

    /// Matrix-vector product of the buffer at `weights` — `[N, input.len()]`
    /// row-major — against `input`, returning `N` outputs.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` on a kernel launch/execution
    /// failure, or if `weights`'s length isn't a multiple of
    /// `input.len()`.
    fn matvec(&self, weights: DeviceHandle, input: &[f32]) -> Result<Vec<f32>, BackendError>;

    /// Free bytes in a device memory pool separate from host RAM (CUDA
    /// VRAM), for sizing device-side caches. `None` on unified memory, where
    /// host-RAM rules already cover the device.
    fn device_memory_free(&self) -> Option<usize> {
        None
    }

    /// Whether [`Self::matvec_exact`] is implemented. A caller checks this
    /// before uploading weights only that method would read.
    fn matvec_exact_enabled(&self) -> bool {
        false
    }

    /// [`Self::matvec`] over an `f32` buffer from [`Self::upload`], with
    /// every output bit-identical to the host's sequential sum
    /// `input.iter().zip(row).map(|(a, b)| a * b).sum::<f32>()`: unfused
    /// products, added left to right. For outputs where reassociation is not
    /// acceptable, such as a `MoE` router, whose top-k pick can flip on the
    /// last bit of a logit.
    ///
    /// # Errors
    ///
    /// The default returns `BackendError::Unavailable`; the caller computes
    /// the sum on the host instead.
    fn matvec_exact(
        &self,
        _weights: DeviceHandle,
        _input: &[f32],
    ) -> Result<Vec<f32>, BackendError> {
        Err(BackendError::Unavailable(
            "exact matvec is not implemented by this backend",
        ))
    }

    /// Batched [`Self::matvec`]: `input` is `[rows, k_dim]` row-major,
    /// returns `[rows, N]` row-major.
    ///
    /// The default loops `matvec` once per row. GPU backends should override
    /// it with a single dispatch covering every row.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` if `input.len() != rows * k_dim`, or
    /// if any row's `matvec` fails.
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
        let mut out = Vec::new();
        for r in 0..rows {
            let row = &input[r * k_dim..(r + 1) * k_dim];
            out.extend(self.matvec(weights, row)?);
        }
        Ok(out)
    }

    /// Runs [`Self::matmul`] against the same `input`/`rows`/`k_dim` for
    /// each of several independent weight matrices.
    ///
    /// This is the shape of Q/K/V projection and of one expert's gate/up
    /// projections. A GPU backend can encode all of them into a single
    /// dispatch; the default loops `matmul` once per weight.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` if any weight's `matmul` fails.
    fn matmul_batch(
        &self,
        weights: &[DeviceHandle],
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        weights
            .iter()
            .map(|&w| self.matmul(w, input, rows, k_dim))
            .collect()
    }

    /// One attention layer's projections against one input — Q, K, V and
    /// any further ones (a fifth `R` projection, say) — in as few dispatches
    /// and command buffers as the backend can manage.
    ///
    /// Separate from [`Self::matmul_batch`] on two counts. The weights need
    /// *not* share a quantization format, which `matmul_batch`'s grouped
    /// path requires; and the contract here is explicitly about **filling**
    /// a dispatch rather than merely batching command buffers. Attention's
    /// projections have very different row counts (4096 / 1024 / 1024 /
    /// 512 on Inkling), and GEMV throughput on this hardware tracks rows
    /// per dispatch, not dispatch count: measured 2.6 GB/s at 2048 rows
    /// against 26.1 GB/s at 201024, the same kernel family. A backend that
    /// can concatenate the row space of several projections into one
    /// dispatch should.
    ///
    /// The default is [`Self::matmul_batch`], i.e. no merging beyond
    /// whatever that already does.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` if any projection fails.
    fn attn_projections(
        &self,
        weights: &[DeviceHandle],
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        self.matmul_batch(weights, input, rows, k_dim)
    }

    /// Batches N independent [`Self::matvec`] calls, each with its own
    /// weight handle *and* its own input, into as few dispatches as possible.
    ///
    /// This is the shape sparse `MoE` routing produces at `seq_len == 1`,
    /// which neither [`Self::matmul`] (many rows, one weight) nor
    /// [`Self::matmul_batch`] (many weights, one input) covers. The default
    /// loops `matvec`.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` if any call's `matvec` fails.
    fn matvec_multi(
        &self,
        calls: &[(DeviceHandle, &[f32])],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        calls.iter().map(|&(h, x)| self.matvec(h, x)).collect()
    }

    /// Runs [`Self::matvec_multi`] and `cpu_work` with as much overlap as
    /// the backend can manage, returning both results.
    ///
    /// `cpu_work` receives `&mut Self` rather than capturing the backend so
    /// that CPU-side work needing backend access (uploading a newly-read
    /// expert, say) can reuse the same borrow.
    ///
    /// The default runs `matvec_multi` to completion and then `cpu_work` —
    /// correct, but sequential.
    ///
    /// # Errors
    ///
    /// Returns whatever `matvec_multi` returns (default path only).
    fn dispatch_with_cpu_overlap<F, R>(
        &mut self,
        calls: &[(DeviceHandle, &[f32])],
        cpu_work: F,
    ) -> Result<(Vec<Vec<f32>>, R), BackendError>
    where
        F: FnOnce(&mut Self) -> R,
        Self: Sized,
    {
        let gpu_results = self.matvec_multi(calls)?;
        let side = cpu_work(self);
        Ok((gpu_results, side))
    }

    /// Uploads a still-quantized weight: `raw` is `ggml_type`-encoded and
    /// holds `element_count` elements once dequantized.
    ///
    /// Backends that fuse dequantization into their `matvec`/`matmul` kernel
    /// override this and skip the CPU dequant pass entirely. The default
    /// dequantizes via `inkwell_gguf::dequantize` and calls [`Self::upload`].
    ///
    /// `raw` is an owned `Arc` rather than a borrow so a backend may register
    /// the caller's page-aligned memory as a GPU buffer without copying: the
    /// clone keeps that memory alive for as long as the returned handle, and
    /// the backend drops it in [`Self::free`].
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` if dequantizing `raw` fails (default
    /// path only), or whatever `upload` returns.
    fn upload_quantized(
        &mut self,
        ggml_type: inkwell_gguf::GgmlType,
        raw: Arc<GpuBytes>,
        element_count: u64,
    ) -> Result<DeviceHandle, BackendError> {
        let dequantized = inkwell_gguf::dequantize(ggml_type, &raw, element_count)
            .map_err(|e| BackendError::Compute(e.to_string()))?;
        self.upload(&dequantized)
    }

    /// Bytes `handle` actually occupies on the device, if the backend knows.
    ///
    /// Callers that enforce a byte budget (`ExpertGpuCache`) would otherwise
    /// have to assume a handle costs exactly what they handed to
    /// [`Self::upload_quantized`] — which is wrong by 4x or more whenever
    /// the backend has no fused kernel for a format and dequantizes it to
    /// `f32` on the way in. Reporting the real figure is what lets a budget
    /// bound the process rather than bound a proxy for it.
    ///
    /// The default returns `None`, meaning "no better answer than the
    /// caller's own"; a backend that tracks its allocations overrides it.
    fn device_bytes(&self, handle: DeviceHandle) -> Option<usize> {
        let _ = handle;
        None
    }

    /// GQA-aware causal self-attention against a still-quantized int8 KV
    /// cache: `k_i8`/`v_i8` carry one `f32` scale per `head_dim`-sized group
    /// in `k_scales`/`v_scales`, while `q` is already `f32`.
    ///
    /// `window` is the optional sliding-attention-window size, with the same
    /// meaning as [`crate::causal_self_attention_with_cache`]'s `window`
    /// parameter: `None` is plain unbounded causal attention.
    ///
    /// The default dequantizes K/V on the CPU and calls
    /// [`crate::causal_self_attention_with_cache`]; a backend that overrides
    /// it can fold the dequant into the attention kernel.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` on a backend-specific dispatch
    /// failure. The default path never errors.
    ///
    /// # Panics
    ///
    /// The default path panics on the same shape mismatches
    /// [`crate::causal_self_attention_with_cache`] does.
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
        let dequant = |raw: &[i8], scales: &[f32]| -> Vec<f32> {
            raw.chunks_exact(head_dim)
                .zip(scales)
                .flat_map(|(group, &scale)| group.iter().map(move |&v| f32::from(v) * scale))
                .collect()
        };
        let k = dequant(k_i8, k_scales);
        let v = dequant(v_i8, v_scales);
        Ok(crate::causal_self_attention_with_cache(
            q,
            &k,
            &v,
            q_len,
            kv_len,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            window,
        ))
    }

    /// Computes Q, K, and V with one [`Self::matmul_batch`], then applies
    /// `RoPE` to Q and K when `rope` is `Some`. V is never rotated.
    ///
    /// The default follows the batched matmul with a CPU `apply_rope_at`; a
    /// backend that overrides it can fuse the rotation into the same
    /// dispatch.
    ///
    /// # Errors
    ///
    /// Returns whatever `matmul_batch` returns (default path only).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn qkv_with_rope(
        &self,
        q: DeviceHandle,
        k: DeviceHandle,
        v: DeviceHandle,
        input: &[f32],
        rows: usize,
        k_dim: usize,
        rope: Option<QkvRopeParams>,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), BackendError> {
        let mut outs = self.matmul_batch(&[q, k, v], input, rows, k_dim)?;
        let v_out = outs.pop().expect("matmul_batch returned 3 outputs");
        let mut k_out = outs.pop().expect("matmul_batch returned 3 outputs");
        let mut q_out = outs.pop().expect("matmul_batch returned 3 outputs");
        if let Some(p) = rope {
            crate::apply_rope_at(
                &mut q_out,
                p.start_pos,
                rows,
                p.num_heads,
                p.head_dim,
                p.freq_base,
                p.style,
            );
            crate::apply_rope_at(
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

    /// Device-resident form of [`Self::qkv_with_rope`]: the three outputs
    /// stay in device buffers the caller must later [`Self::free`].
    ///
    /// The default calls the value-returning path and re-uploads its results.
    ///
    /// # Errors
    ///
    /// Returns whatever `qkv_with_rope`/`upload` return (default path only).
    #[allow(clippy::too_many_arguments)]
    fn qkv_with_rope_device(
        &mut self,
        q: DeviceHandle,
        k: DeviceHandle,
        v: DeviceHandle,
        input: &[f32],
        rows: usize,
        k_dim: usize,
        rope: Option<QkvRopeParams>,
    ) -> Result<(DeviceHandle, DeviceHandle, DeviceHandle), BackendError> {
        let (q_out, k_out, v_out) = self.qkv_with_rope(q, k, v, input, rows, k_dim, rope)?;
        Ok((
            self.upload(&q_out)?,
            self.upload(&k_out)?,
            self.upload(&v_out)?,
        ))
    }

    /// [`Self::qkv_with_rope_device`] with the K/V cache append fused into
    /// the same submission where the backend supports it.
    ///
    /// The default issues the append as a separate call afterwards.
    ///
    /// # Errors
    ///
    /// Returns a backend compute/upload error if QKV production or KV append
    /// fails.
    #[allow(clippy::too_many_arguments)]
    fn qkv_with_rope_device_cached(
        &mut self,
        q: DeviceHandle,
        k: DeviceHandle,
        v: DeviceHandle,
        input: &[f32],
        rows: usize,
        k_dim: usize,
        rope: Option<QkvRopeParams>,
        cache: KvCacheHandle,
        dim: usize,
        head_dim: usize,
    ) -> Result<(DeviceHandle, DeviceHandle, DeviceHandle), BackendError> {
        let outputs = self.qkv_with_rope_device(q, k, v, input, rows, k_dim, rope)?;
        self.kv_cache_append_device(cache, outputs.1, outputs.2, rows, dim, head_dim)?;
        Ok(outputs)
    }

    /// [`Self::causal_self_attention_int8kv`] over a device-resident `q`,
    /// returning another device-resident activation.
    ///
    /// There is no useful default: `inkwell-core` cannot read the opaque
    /// handle without the host round trip this method exists to avoid.
    ///
    /// # Errors
    ///
    /// Default always returns `BackendError::Unavailable`. A real
    /// implementation returns `BackendError::Compute` on a backend-specific
    /// dispatch failure or an unknown `q` handle.
    #[allow(clippy::too_many_arguments)]
    fn causal_self_attention_int8kv_device(
        &mut self,
        _q: DeviceHandle,
        _k_i8: &[i8],
        _k_scales: &[f32],
        _v_i8: &[i8],
        _v_scales: &[f32],
        _q_len: usize,
        _kv_len: usize,
        _start_pos: usize,
        _num_heads: usize,
        _num_kv_heads: usize,
        _head_dim: usize,
        _window: Option<usize>,
    ) -> Result<DeviceHandle, BackendError> {
        Err(BackendError::Unavailable(
            "device-resident int8-KV attention is not implemented by this backend",
        ))
    }

    /// Reads a device-resident activation back to the host. Deliberately an
    /// explicit call, so every device-to-host transfer is visible at its
    /// call site.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Unavailable` when the backend cannot expose a
    /// device buffer to the host, or `BackendError::Compute` for an unknown
    /// handle/backend readback failure.
    fn read_activation(&self, _activation: DeviceHandle) -> Result<Vec<f32>, BackendError> {
        Err(BackendError::Unavailable(
            "activation readback is not implemented by this backend",
        ))
    }

    /// [`Self::matmul`] over a device-resident input. The returned handle
    /// stays resident until [`Self::free`].
    ///
    /// The default is unavailable rather than a readback, so callers choose
    /// their own fallback instead of silently paying a round trip.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Unavailable` when the backend has no resident
    /// matmul path, or a backend compute error for invalid handles/shapes.
    fn matmul_device(
        &mut self,
        _weights: DeviceHandle,
        _input: DeviceHandle,
        _rows: usize,
        _k_dim: usize,
    ) -> Result<DeviceHandle, BackendError> {
        Err(BackendError::Unavailable(
            "device-resident matmul is not implemented by this backend",
        ))
    }

    /// [`Self::matvec`] over a device-resident input. The result stays on the
    /// device until the caller reads or frees it.
    ///
    /// # Errors
    ///
    /// Returns a backend-specific error for unsupported shapes or handles.
    fn matvec_device(
        &mut self,
        _weights: DeviceHandle,
        _input: DeviceHandle,
        _rows: usize,
        _k_dim: usize,
    ) -> Result<DeviceHandle, BackendError> {
        Err(BackendError::Unavailable(
            "device-resident matvec is not implemented by this backend",
        ))
    }

    /// Applies `RMSNorm` to a device-resident activation.
    ///
    /// # Errors
    ///
    /// Returns a backend-specific error for unsupported shapes or handles.
    fn rms_norm_device(
        &mut self,
        _input: DeviceHandle,
        _weight: DeviceHandle,
        _rows: usize,
        _dim: usize,
        _eps: f32,
    ) -> Result<DeviceHandle, BackendError> {
        Err(BackendError::Unavailable(
            "device-resident RMSNorm is not implemented by this backend",
        ))
    }

    /// Adds two device-resident activations elementwise.
    ///
    /// # Errors
    ///
    /// Returns a backend-specific error for unsupported shapes or handles.
    fn add_device(
        &mut self,
        _lhs: DeviceHandle,
        _rhs: DeviceHandle,
        _len: usize,
    ) -> Result<DeviceHandle, BackendError> {
        Err(BackendError::Unavailable(
            "device-resident add is not implemented by this backend",
        ))
    }

    /// Runs the routed experts' gate/up projections, `SwiGLU`, and down
    /// projections from one host input, returning one output vector per
    /// expert.
    ///
    /// `Ok(None)` means the backend cannot fuse this combination and the
    /// caller should use its own fallback. The default is always `None`.
    ///
    /// # Errors
    ///
    /// Returns a backend compute error for invalid handles/shapes.
    fn moe_experts_fused(
        &mut self,
        _experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
        _input: &[f32],
        _input_dim: usize,
        _intermediate_dim: usize,
        _output_dim: usize,
    ) -> Result<Option<Vec<Vec<f32>>>, BackendError> {
        Ok(None)
    }

    /// Whether a format triple has a fused multi-token expert implementation.
    /// Query before resolving streamed weights; shape checks still happen at execution.
    fn moe_expert_batch_eligible_format(
        &self,
        _gate: inkwell_gguf::GgmlType,
        _up: inkwell_gguf::GgmlType,
        _down: inkwell_gguf::GgmlType,
    ) -> bool {
        false
    }

    /// Run one expert's gate/up, `SwiGLU`, and down over `[rows, input_dim]`,
    /// returning `[rows, output_dim]` in token order. No routing weights are
    /// applied. `Ok(None)` requests the caller's unfused fallback.
    ///
    /// # Errors
    /// Returns a backend execution error. Unsupported handles, shapes, or batch
    /// sizes may return `Ok(None)` without dispatching; Metal currently supports
    /// 1–16 rows with `IQ1_S` gate/up and `IQ3_XXS` or `IQ4_XS` down.
    #[allow(clippy::too_many_arguments)]
    fn moe_expert_batch(
        &mut self,
        _expert: (DeviceHandle, DeviceHandle, DeviceHandle),
        _input: &[f32],
        _rows: usize,
        _input_dim: usize,
        _intermediate_dim: usize,
        _output_dim: usize,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        Ok(None)
    }

    /// Whether the backend opts into a resident routed-batch command graph.
    fn moe_routed_batch_enabled(&self) -> bool {
        false
    }

    /// Gather token inputs, execute resident experts, and reduce in routing rank
    /// order without intermediate host readbacks. Weights are `[rows, slots]`.
    /// The caller keeps every expert pinned until this synchronous call returns.
    /// `Ok(None)` means unsupported, with no GPU work submitted.
    ///
    /// # Errors
    /// Returns a compute error for malformed routing or backend execution errors.
    #[allow(clippy::too_many_arguments)]
    fn moe_routed_batch(
        &mut self,
        _experts: &[RoutedExpert],
        _input: &[f32],
        _weights: &[f32],
        _rows: usize,
        _slots: usize,
        _input_dim: usize,
        _intermediate_dim: usize,
        _output_dim: usize,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        Ok(None)
    }

    /// Reduce `[rows, experts, output_dim]` outputs with `[rows, experts]`
    /// weights, preserving the backend's fused expert reduction arithmetic.
    /// `Ok(None)` requests the caller's host reduction.
    ///
    /// # Errors
    /// Returns a compute error for malformed shapes.
    fn moe_weighted_sum(
        &self,
        _outputs: &[f32],
        _weights: &[f32],
        _rows: usize,
        _experts: usize,
        _output_dim: usize,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        Ok(None)
    }

    /// [`Self::moe_experts_fused`] followed by the router-weighted sum of
    /// its outputs.
    ///
    /// The default reduces on the host; a backend with a device-side
    /// reduction can override it and read back one vector instead of one per
    /// expert. `Ok(None)` has the same meaning as in
    /// [`Self::moe_experts_fused`], and also covers
    /// `experts.len() != weights.len()`.
    ///
    /// # Errors
    ///
    /// Returns the underlying fused-expert backend error, if any.
    fn moe_experts_fused_weighted(
        &mut self,
        experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
        weights: &[f32],
        input: &[f32],
        input_dim: usize,
        intermediate_dim: usize,
        output_dim: usize,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        if experts.len() != weights.len() {
            return Ok(None);
        }
        let Some(outputs) =
            self.moe_experts_fused(experts, input, input_dim, intermediate_dim, output_dim)?
        else {
            return Ok(None);
        };
        Ok(weighted_expert_sum(&outputs, weights, output_dim))
    }

    /// Non-blocking variant of [`Self::moe_experts_fused_weighted`]:
    /// commits the dispatch and returns a token to finish later.
    ///
    /// `experts` may be any subset of a routed selection — typically the
    /// already-resident ones, letting the caller fetch the rest while this
    /// runs. The weighted sum is linear, so partial sums over disjoint
    /// subsets add exactly. Default `None`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::moe_experts_fused_weighted`].
    fn moe_experts_fused_weighted_begin(
        &mut self,
        _experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
        _weights: &[f32],
        _input: &[f32],
        _input_dim: usize,
        _intermediate_dim: usize,
        _output_dim: usize,
    ) -> Result<Option<MoePending>, BackendError> {
        Ok(None)
    }

    /// Blocks on `pending`, releases its intermediates, and returns the
    /// weighted partial sum.
    ///
    /// Every token from [`Self::moe_experts_fused_weighted_begin`] must be
    /// finished exactly once.
    ///
    /// # Errors
    ///
    /// `BackendError::Compute` on an unknown/already-finished token.
    fn moe_experts_fused_weighted_finish(
        &mut self,
        pending: MoePending,
    ) -> Result<Vec<f32>, BackendError> {
        Err(BackendError::Compute(format!(
            "no pending fused MoE with token {}",
            pending.0
        )))
    }

    /// Whether [`Self::moe_experts_fused`] accepts this `(gate, up, down)`
    /// format combination — a cheap query answerable before any expert
    /// weight is resolved.
    ///
    /// Eligibility is per format, not per backend, so callers must ask about
    /// the formats of the layer they are about to run. An implementation must
    /// stay consistent with what `moe_experts_fused` checks: answering `true`
    /// here and `None` there for the same formats leaves the caller with
    /// neither a fused result nor a fallback.
    fn moe_experts_fused_eligible_format(
        &self,
        _gate: inkwell_gguf::GgmlType,
        _up: inkwell_gguf::GgmlType,
        _down: inkwell_gguf::GgmlType,
    ) -> bool {
        false
    }

    /// Allocates a device-resident int8 KV cache with room for `max_len`
    /// positions of `dim`-wide keys/values, quantized in groups of
    /// `head_dim` elements.
    ///
    /// Device-resident counterpart of [`crate::LayerKvCache::with_capacity`].
    /// Release it with [`Self::free_kv_cache_device`].
    ///
    /// # Errors
    ///
    /// Default always returns `BackendError::Unavailable`. A real
    /// implementation returns `BackendError::Compute` on an allocation
    /// failure.
    fn alloc_kv_cache_device(
        &mut self,
        _max_len: usize,
        _dim: usize,
        _head_dim: usize,
    ) -> Result<KvCacheHandle, BackendError> {
        Err(BackendError::Unavailable(
            "device-resident KV cache is not implemented by this backend",
        ))
    }

    /// Appends `new_len` positions of device-resident keys/values to
    /// `cache`, quantizing to int8 on the device without a host round trip.
    ///
    /// Device-resident counterpart of [`crate::LayerKvCache::append`].
    ///
    /// # Errors
    ///
    /// Default always returns `BackendError::Unavailable`. A real
    /// implementation returns `BackendError::Compute` on an unknown handle
    /// or a shape mismatch.
    #[allow(clippy::too_many_arguments)]
    fn kv_cache_append_device(
        &mut self,
        _cache: KvCacheHandle,
        _k_new: DeviceHandle,
        _v_new: DeviceHandle,
        _new_len: usize,
        _dim: usize,
        _head_dim: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::Unavailable(
            "device-resident KV cache is not implemented by this backend",
        ))
    }

    /// [`Self::causal_self_attention_int8kv_device`] reading K/V straight out
    /// of a device-resident `cache` instead of host slices.
    ///
    /// # Errors
    ///
    /// Default always returns `BackendError::Unavailable`. A real
    /// implementation returns `BackendError::Compute` on a backend-specific
    /// dispatch failure or an unknown handle.
    #[allow(clippy::too_many_arguments)]
    fn causal_self_attention_int8kv_device_cached(
        &mut self,
        _q: DeviceHandle,
        _cache: KvCacheHandle,
        _q_len: usize,
        _kv_len: usize,
        _start_pos: usize,
        _num_heads: usize,
        _num_kv_heads: usize,
        _head_dim: usize,
        _window: Option<usize>,
    ) -> Result<DeviceHandle, BackendError> {
        Err(BackendError::Unavailable(
            "device-resident cached int8-KV attention is not implemented by this backend",
        ))
    }

    /// The whole single-token decode attention block in one dispatch: Q/K/V
    /// projection, `RoPE`, KV-cache append, causal attention, and
    /// O-projection, with the O-projection output the only host readback.
    ///
    /// Decode only: `q_len` is always 1, unlike the
    /// [`Self::qkv_with_rope_device_cached`] /
    /// [`Self::causal_self_attention_int8kv_device_cached`] /
    /// [`Self::matmul_device`] sequence it replaces.
    ///
    /// `Ok(None)` means the backend cannot fuse this (ineligible weight
    /// format, missing pipeline) and the caller should fall back to that
    /// sequence. The default is always `Ok(None)`.
    ///
    /// # Errors
    ///
    /// Default never errors (always returns `Ok(None)`). A real
    /// implementation returns `BackendError::Compute` on an unknown
    /// handle, KV-cache-capacity overflow, or a backend-specific dispatch
    /// failure.
    #[allow(clippy::too_many_arguments)]
    fn attention_block_device_cached(
        &mut self,
        _q_proj: DeviceHandle,
        _k_proj: DeviceHandle,
        _v_proj: DeviceHandle,
        _o_proj: DeviceHandle,
        _input: &[f32],
        _hidden_dim: usize,
        _rope: Option<QkvRopeParams>,
        _cache: KvCacheHandle,
        _kv_dim: usize,
        _head_dim: usize,
        _num_heads: usize,
        _num_kv_heads: usize,
        _window: Option<usize>,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        Ok(None)
    }

    /// Non-blocking variant of [`Self::attention_block_device_cached`]:
    /// commits the dispatch and returns a token to finish later.
    ///
    /// Only sound for architectures whose decode block is parallel — where
    /// the router and `MoE` read the same pre-attention normed input, so
    /// nothing consumes the attention output before the final residual sum.
    /// `Ok(None)` has the same meaning as in the blocking variant; the
    /// default is always `None`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::attention_block_device_cached`].
    #[allow(clippy::too_many_arguments)]
    fn attention_block_device_cached_begin(
        &mut self,
        _q_proj: DeviceHandle,
        _k_proj: DeviceHandle,
        _v_proj: DeviceHandle,
        _o_proj: DeviceHandle,
        _input: &[f32],
        _hidden_dim: usize,
        _rope: Option<QkvRopeParams>,
        _cache: KvCacheHandle,
        _kv_dim: usize,
        _head_dim: usize,
        _num_heads: usize,
        _num_kv_heads: usize,
        _window: Option<usize>,
    ) -> Result<Option<AttnPending>, BackendError> {
        Ok(None)
    }

    /// Blocks on `pending`, reads back the attention output, and releases
    /// every intermediate the begin call parked.
    ///
    /// Every token from [`Self::attention_block_device_cached_begin`] must be
    /// finished exactly once.
    ///
    /// # Errors
    ///
    /// `BackendError::Compute` on an unknown or already-finished token. The
    /// default can never have issued one, so it always errors.
    fn attention_block_device_cached_finish(
        &mut self,
        pending: AttnPending,
    ) -> Result<Vec<f32>, BackendError> {
        Err(BackendError::Compute(format!(
            "no pending fused attention with token {}",
            pending.0
        )))
    }

    /// Releases a KV cache allocated by [`Self::alloc_kv_cache_device`].
    /// Default no-op.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` on a backend-specific deallocation
    /// failure (default path never errors).
    fn free_kv_cache_device(&mut self, _cache: KvCacheHandle) -> Result<(), BackendError> {
        Ok(())
    }

    fn align_requirements(&self) -> AlignSpec;

    /// Releases the device-resident buffer at `handle`.
    ///
    /// Any backend that allocates on [`Self::upload`] must override this;
    /// otherwise every upload stays resident for the life of the backend.
    /// The default no-op only suits a backend that allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns `BackendError::Compute` on a backend-specific deallocation
    /// failure. Freeing an unknown handle is not an error.
    fn free(&mut self, _handle: DeviceHandle) -> Result<(), BackendError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{AlignSpec, BackendError, ComputeBackend, DeviceHandle, weighted_expert_sum};

    /// Overrides only `moe_experts_fused_weighted`, with a rejecting
    /// implementation, so the test can tell an unavailable capability
    /// (`Ok(None)`) apart from an invalid call (`Err`).
    struct FakeContractBackend;

    impl ComputeBackend for FakeContractBackend {
        fn name(&self) -> &'static str {
            "fake-contract"
        }

        fn upload(&mut self, _weights: &[f32]) -> Result<DeviceHandle, BackendError> {
            unimplemented!("not exercised by the contract test")
        }

        fn matvec(&self, _weights: DeviceHandle, _input: &[f32]) -> Result<Vec<f32>, BackendError> {
            unimplemented!("not exercised by the contract test")
        }

        fn align_requirements(&self) -> AlignSpec {
            unimplemented!("not exercised by the contract test")
        }

        fn moe_experts_fused_weighted(
            &mut self,
            _experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
            _weights: &[f32],
            _input: &[f32],
            _input_dim: usize,
            _intermediate_dim: usize,
            _output_dim: usize,
        ) -> Result<Option<Vec<f32>>, BackendError> {
            Err(BackendError::Compute(
                "malformed routing record".to_string(),
            ))
        }
    }

    #[test]
    fn callers_distinguish_unavailable_capability_from_malformed_route() {
        let mut backend = FakeContractBackend;
        let handle = DeviceHandle(0);
        let experts = [(handle, handle, handle)];

        let fused = backend.moe_experts_fused(&experts, &[0.0; 8], 8, 8, 8);
        assert!(
            matches!(fused, Ok(None)),
            "untouched default = capability unavailable, not an error: {fused:?}"
        );

        let weighted = backend.moe_experts_fused_weighted(&experts, &[1.0], &[0.0; 8], 8, 8, 8);
        assert!(
            matches!(weighted, Err(BackendError::Compute(_))),
            "a deliberately malformed/rejected call must be Err, never Ok(None): {weighted:?}"
        );
    }

    #[test]
    fn weighted_expert_sum_matches_router_weights() {
        let outputs = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        assert_eq!(
            weighted_expert_sum(&outputs, &[0.25, 0.75], 2),
            Some(vec![2.5, 3.5])
        );
    }

    #[test]
    fn weighted_expert_sum_rejects_mismatched_shapes() {
        assert_eq!(weighted_expert_sum(&[vec![1.0]], &[], 1), None);
        assert_eq!(weighted_expert_sum(&[vec![1.0, 2.0]], &[1.0], 1), None);
    }
}
