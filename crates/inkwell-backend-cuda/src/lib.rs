//! CUDA [`ComputeBackend`]. Kernels are compiled at runtime through nvrtc:
//! `gemv.cu` for dense `f32` weights, `gemv_quant.cu` (after the IQ tables)
//! for GGML blocks kept packed on the device.
//!
//! Partial. Quantized weights in the formats `gemv_quant.cu` covers stay
//! packed in VRAM and run through a fused dequant + GEMV; any other format
//! is dequantized to `f32` on upload. Every other trait method falls through
//! to its default.
//!
//! Builds without CUDA present (cudarc's `dynamic-loading` feature defers
//! `libcuda`/`libnvrtc` to runtime), but constructing a [`CudaBackend`]
//! requires a real device, so the tests are `#[ignore]`d.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig,
    PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;

use inkwell_core::{AlignSpec, BackendError, ComputeBackend, DeviceHandle, GpuBytes};
use inkwell_gguf::GgmlType;

const KERNEL_SOURCE: &str = include_str!("gemv.cu");
const QUANT_KERNEL_SOURCE: &str =
    concat!(include_str!("iq_tables.cuh"), include_str!("gemv_quant.cu"));

/// Packed formats with a fused kernel, and that kernel's name.
const QUANT_KERNELS: [(GgmlType, &str); 8] = [
    (GgmlType::Q8_0, "gemv_q8_0"),
    (GgmlType::Q4K, "gemv_q4_k"),
    (GgmlType::Q5K, "gemv_q5_k"),
    (GgmlType::Q6K, "gemv_q6_k"),
    (GgmlType::Iq2Xxs, "gemv_iq2_xxs"),
    (GgmlType::Iq3Xxs, "gemv_iq3_xxs"),
    (GgmlType::Iq1S, "gemv_iq1_s"),
    (GgmlType::Iq4Xs, "gemv_iq4_xs"),
];

/// Warps per thread block in the quantized GEMV: one output row per warp,
/// all sharing the block's staged copy of the input row.
const QUANT_WARPS_PER_BLOCK: u32 = 8;

/// Dynamic shared memory the quantized GEMV may use for its staged input:
/// 96 KiB, below the opt-in ceiling of every architecture since Volta.
/// Caps `k` at 23 831 (`k + k / 32` floats).
const QUANT_MAX_SHARED_BYTES: u32 = 96 * 1024;

enum Buffer {
    F32(CudaSlice<f32>),
    Quant {
        kernel: usize,
        bytes: CudaSlice<u8>,
        elements: u64,
    },
}

pub struct CudaBackend {
    stream: Arc<CudaStream>,
    gemv_fn: CudaFunction,
    exact_fn: CudaFunction,
    swiglu_fn: CudaFunction,
    quant_fns: Vec<CudaFunction>,
    buffers: HashMap<u64, Buffer>,
    next_handle: u64,
}

// SAFETY: cudarc's device handles aren't `Send` by default for the same
// reason Metal's Objective-C objects aren't — the underlying driver context
// is thread-affine in general. Same pattern as `MetalBackend` and
// `skeg-kv-cache`'s `MetalBackend`: honored by never sharing a
// `CudaBackend` across threads concurrently.
unsafe impl Send for CudaBackend {}

impl Default for CudaBackend {
    fn default() -> Self {
        Self::new()
    }
}

fn compute_err(e: impl std::fmt::Debug) -> BackendError {
    BackendError::Compute(format!("{e:?}"))
}

impl CudaBackend {
    /// Same construction contract as `MetalBackend::new` — panics loudly on
    /// missing hardware/driver rather than returning `Result`, so
    /// `inkwell-cli` can treat every backend identically (`Backend::default()`).
    ///
    /// # Panics
    ///
    /// Panics if no CUDA device/driver is present, or if the kernel source
    /// fails to compile — both unrecoverable for this backend, same as a
    /// missing Metal device is unrecoverable for `MetalBackend`.
    #[must_use]
    pub fn new() -> Self {
        let ctx = CudaContext::new(0).expect("no CUDA device");
        let stream = ctx.default_stream();
        let load = |source: &str| {
            let ptx = compile_ptx(source).unwrap_or_else(|e| panic!("nvrtc compile failed: {e:?}"));
            ctx.load_module(ptx)
                .unwrap_or_else(|e| panic!("module load failed: {e:?}"))
        };
        let function = |module: &Arc<cudarc::driver::CudaModule>, name: &str| {
            module
                .load_function(name)
                .unwrap_or_else(|e| panic!("function {name} load failed: {e:?}"))
        };

        let dense = load(KERNEL_SOURCE);
        let gemv_fn = function(&dense, "gemv_f32");
        let exact_fn = function(&dense, "matvec_exact_f32");
        let swiglu_fn = function(&dense, "swiglu_f32");
        let quant = load(QUANT_KERNEL_SOURCE);
        let quant_fns = QUANT_KERNELS
            .iter()
            .map(|(_, name)| {
                let f = function(&quant, name);
                f.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    i32::try_from(QUANT_MAX_SHARED_BYTES).expect("fits i32"),
                )
                .unwrap_or_else(|e| panic!("{name}: shared memory opt-in failed: {e:?}"));
                f
            })
            .collect();

        Self {
            stream,
            gemv_fn,
            exact_fn,
            swiglu_fn,
            quant_fns,
            buffers: HashMap::new(),
            next_handle: 0,
        }
    }

    fn insert(&mut self, buffer: Buffer) -> DeviceHandle {
        let handle = self.next_handle;
        self.next_handle += 1;
        self.buffers.insert(handle, buffer);
        DeviceHandle(handle)
    }

    /// Queues the fused quantized GEMV `y[r] = W · x[r]` for `rows` input
    /// rows of length `k_dim`, without synchronizing. `weights` must be a
    /// packed buffer from `upload_quantized`.
    fn launch_quant(
        &self,
        weights: DeviceHandle,
        x: &CudaView<f32>,
        y: &mut CudaViewMut<f32>,
        rows: usize,
        k_dim: usize,
    ) -> Result<(), BackendError> {
        let Buffer::Quant {
            kernel,
            bytes,
            elements,
        } = self.buffer(weights)?
        else {
            return Err(BackendError::Compute(format!(
                "handle {} is not a packed quantized buffer",
                weights.0
            )));
        };
        let n = output_rows(usize::try_from(*elements).map_err(compute_err)?, k_dim)?;
        if x.len() != rows * k_dim || y.len() != rows * n {
            return Err(BackendError::Compute(format!(
                "quantized GEMV shapes: x {} y {} for rows {rows}, k {k_dim}, n {n}",
                x.len(),
                y.len()
            )));
        }
        let shared = to_u32((k_dim + k_dim / 32) * size_of::<f32>(), "k_dim")?;
        if shared > QUANT_MAX_SHARED_BYTES {
            return Err(BackendError::Compute(format!(
                "k_dim {k_dim} needs {shared} bytes of shared memory, over {QUANT_MAX_SHARED_BYTES}"
            )));
        }
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(n, "n")?.div_ceil(QUANT_WARPS_PER_BLOCK),
                to_u32(rows, "rows")?,
                1,
            ),
            block_dim: (32 * QUANT_WARPS_PER_BLOCK, 1, 1),
            shared_mem_bytes: shared,
        };
        let (k, n_i32) = (to_i32(k_dim, "k_dim")?, to_i32(n, "n")?);
        let mut launch = self.stream.launch_builder(&self.quant_fns[*kernel]);
        launch.arg(x).arg(bytes).arg(y).arg(&k).arg(&n_i32);
        unsafe { launch.launch(cfg) }.map(drop).map_err(compute_err)
    }

    fn is_packed(&self, handle: DeviceHandle) -> bool {
        matches!(self.buffers.get(&handle.0), Some(Buffer::Quant { .. }))
    }

    fn buffer(&self, handle: DeviceHandle) -> Result<&Buffer, BackendError> {
        self.buffers
            .get(&handle.0)
            .ok_or_else(|| BackendError::Compute(format!("unknown device handle {}", handle.0)))
    }
}

/// `[rows, k]` input against an `[n, k]` weight; `n` from the weight's size.
fn output_rows(weight_elements: usize, k_dim: usize) -> Result<usize, BackendError> {
    if k_dim == 0 || weight_elements % k_dim != 0 {
        return Err(BackendError::Compute(format!(
            "weight of {weight_elements} elements is not a multiple of input length {k_dim}"
        )));
    }
    Ok(weight_elements / k_dim)
}

fn to_i32(v: usize, what: &str) -> Result<i32, BackendError> {
    i32::try_from(v).map_err(|_| BackendError::Compute(format!("{what} overflows i32")))
}

fn to_u32(v: usize, what: &str) -> Result<u32, BackendError> {
    u32::try_from(v).map_err(|_| BackendError::Compute(format!("{what} overflows u32")))
}

impl ComputeBackend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn upload(&mut self, weights: &[f32]) -> Result<DeviceHandle, BackendError> {
        let buf = self
            .stream
            .clone_htod(weights)
            .map_err(|e| BackendError::Upload(format!("{e:?}")))?;
        Ok(self.insert(Buffer::F32(buf)))
    }

    fn upload_quantized(
        &mut self,
        ggml_type: GgmlType,
        raw: Arc<GpuBytes>,
        element_count: u64,
    ) -> Result<DeviceHandle, BackendError> {
        let Some(kernel) = QUANT_KERNELS.iter().position(|(t, _)| *t == ggml_type) else {
            let dense = inkwell_gguf::dequantize(ggml_type, &raw, element_count)
                .map_err(|e| BackendError::Compute(e.to_string()))?;
            return self.upload(&dense);
        };
        let len = inkwell_gguf::quantized_byte_len(ggml_type, element_count)
            .and_then(|l| usize::try_from(l).ok())
            .filter(|&l| l <= raw.len())
            .ok_or_else(|| {
                BackendError::Upload(format!(
                    "{ggml_type:?}: {} bytes do not hold {element_count} elements",
                    raw.len()
                ))
            })?;
        let bytes = self
            .stream
            .clone_htod(&raw[..len])
            .map_err(|e| BackendError::Upload(format!("{e:?}")))?;
        Ok(self.insert(Buffer::Quant {
            kernel,
            bytes,
            elements: element_count,
        }))
    }

    fn device_bytes(&self, handle: DeviceHandle) -> Option<usize> {
        match self.buffers.get(&handle.0)? {
            Buffer::F32(buf) => Some(buf.len() * size_of::<f32>()),
            Buffer::Quant { bytes, .. } => Some(bytes.len()),
        }
    }

    fn matvec(&self, weights: DeviceHandle, input: &[f32]) -> Result<Vec<f32>, BackendError> {
        self.matmul(weights, input, 1, input.len())
    }

    fn device_memory_free(&self) -> Option<usize> {
        self.stream
            .context()
            .mem_get_info()
            .ok()
            .map(|(free, _total)| free)
    }

    fn matvec_exact_enabled(&self) -> bool {
        true
    }

    fn matvec_exact(&self, weights: DeviceHandle, input: &[f32]) -> Result<Vec<f32>, BackendError> {
        let Buffer::F32(w) = self.buffer(weights)? else {
            return Err(BackendError::Compute(
                "exact matvec needs an f32 buffer from upload".to_string(),
            ));
        };
        let n = output_rows(w.len(), input.len())?;
        let (k, n_i32) = (to_i32(input.len(), "k_dim")?, to_i32(n, "n")?);
        let x_dev = self.stream.clone_htod(input).map_err(compute_err)?;
        let mut y_dev: CudaSlice<f32> = self.stream.alloc_zeros(n).map_err(compute_err)?;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n, "n")?.div_ceil(32), 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.exact_fn);
        launch
            .arg(&x_dev)
            .arg(w)
            .arg(&mut y_dev)
            .arg(&k)
            .arg(&n_i32);
        unsafe { launch.launch(cfg) }.map_err(compute_err)?;
        self.stream.clone_dtoh(&y_dev).map_err(compute_err)
    }

    fn matmul(
        &self,
        weights: DeviceHandle,
        input: &[f32],
        rows: usize,
        k_dim: usize,
    ) -> Result<Vec<f32>, BackendError> {
        if input.len() != rows * k_dim {
            return Err(BackendError::Compute(format!(
                "input length {} does not match rows*k_dim ({rows}*{k_dim})",
                input.len()
            )));
        }
        let x_dev = self.stream.clone_htod(input).map_err(compute_err)?;
        match self.buffer(weights)? {
            Buffer::F32(w) => {
                let n = output_rows(w.len(), k_dim)?;
                let (k, n_i32) = (to_i32(k_dim, "k_dim")?, to_i32(n, "n")?);
                let mut y_dev: CudaSlice<f32> =
                    self.stream.alloc_zeros(rows * n).map_err(compute_err)?;
                // gemv_f32 has no batch axis: one launch per input row, on views.
                for r in 0..rows {
                    let x_row = x_dev.slice(r * k_dim..(r + 1) * k_dim);
                    let mut y_row = y_dev.slice_mut(r * n..(r + 1) * n);
                    let mut launch = self.stream.launch_builder(&self.gemv_fn);
                    launch
                        .arg(&x_row)
                        .arg(w)
                        .arg(&mut y_row)
                        .arg(&k)
                        .arg(&n_i32);
                    unsafe { launch.launch(LaunchConfig::for_num_elems(to_u32(n, "n")?)) }
                        .map_err(compute_err)?;
                }
                self.stream.clone_dtoh(&y_dev).map_err(compute_err)
            }
            Buffer::Quant { elements, .. } => {
                let elements = usize::try_from(*elements).map_err(compute_err)?;
                let n = output_rows(elements, k_dim)?;
                let mut y_dev: CudaSlice<f32> =
                    self.stream.alloc_zeros(rows * n).map_err(compute_err)?;
                self.launch_quant(
                    weights,
                    &x_dev.slice(..),
                    &mut y_dev.slice_mut(..),
                    rows,
                    k_dim,
                )?;
                self.stream.clone_dtoh(&y_dev).map_err(compute_err)
            }
        }
    }

    fn moe_experts_fused_eligible_format(
        &self,
        gate: GgmlType,
        up: GgmlType,
        down: GgmlType,
    ) -> bool {
        [gate, up, down]
            .iter()
            .all(|t| QUANT_KERNELS.iter().any(|(k, _)| k == t))
    }

    /// Every expert's gate/up GEMVs, `SwiGLU` and down GEMV queued on the
    /// stream back to back, with one input upload and one readback for the
    /// whole set; intermediates never leave the device.
    fn moe_experts_fused(
        &mut self,
        experts: &[(DeviceHandle, DeviceHandle, DeviceHandle)],
        input: &[f32],
        input_dim: usize,
        intermediate_dim: usize,
        output_dim: usize,
    ) -> Result<Option<Vec<Vec<f32>>>, BackendError> {
        if experts
            .iter()
            .any(|&(g, u, d)| !(self.is_packed(g) && self.is_packed(u) && self.is_packed(d)))
        {
            return Ok(None);
        }
        let x = self.stream.clone_htod(input).map_err(compute_err)?;
        let mut gate: CudaSlice<f32> = self
            .stream
            .alloc_zeros(intermediate_dim)
            .map_err(compute_err)?;
        let mut up: CudaSlice<f32> = self
            .stream
            .alloc_zeros(intermediate_dim)
            .map_err(compute_err)?;
        let mut out: CudaSlice<f32> = self
            .stream
            .alloc_zeros(experts.len() * output_dim)
            .map_err(compute_err)?;
        let n_i32 = to_i32(intermediate_dim, "intermediate_dim")?;
        let act_cfg = LaunchConfig::for_num_elems(to_u32(intermediate_dim, "intermediate_dim")?);
        for (e, &(g, u, d)) in experts.iter().enumerate() {
            self.launch_quant(g, &x.slice(..), &mut gate.slice_mut(..), 1, input_dim)?;
            self.launch_quant(u, &x.slice(..), &mut up.slice_mut(..), 1, input_dim)?;
            // SwiGLU in place: gate <- silu(gate) * up.
            let mut launch = self.stream.launch_builder(&self.swiglu_fn);
            launch.arg(&mut gate).arg(&up).arg(&n_i32);
            unsafe { launch.launch(act_cfg) }.map_err(compute_err)?;
            let mut row = out.slice_mut(e * output_dim..(e + 1) * output_dim);
            self.launch_quant(d, &gate.slice(..), &mut row, 1, intermediate_dim)?;
        }
        let flat = self.stream.clone_dtoh(&out).map_err(compute_err)?;
        Ok(Some(
            flat.chunks_exact(output_dim).map(<[f32]>::to_vec).collect(),
        ))
    }

    fn align_requirements(&self) -> AlignSpec {
        // cudaMallocPitch-style row alignment isn't exercised by this GEMV
        // (no pitched 2D allocation yet) — trivial values until batched
        // matmul needs a real number here.
        AlignSpec {
            buffer_bytes: 1,
            row_bytes: 0,
        }
    }

    fn free(&mut self, handle: DeviceHandle) -> Result<(), BackendError> {
        self.buffers.remove(&handle.0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requires a real CUDA device — see the module doc comment. Not
    /// runnable without an NVIDIA GPU.
    #[test]
    #[ignore = "requires a real CUDA device"]
    fn matvec_matches_hand_computed_dot_products() {
        let mut backend = CudaBackend::new();
        let handle = backend.upload(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let out = backend.matvec(handle, &[1.0, 0.0, 1.0]).unwrap();
        assert_eq!(out, vec![4.0, 10.0]);
    }

    /// xorshift64: deterministic bytes without a rand dependency.
    fn pseudo_random_bytes(len: usize, mut state: u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[0]
            })
            .collect()
    }

    /// Random bytes are a valid block in every supported format except for
    /// the fp16 super-block scales, which could come out NaN or huge: those
    /// are pinned to small finite values so the reference stays meaningful.
    fn random_blocks(ty: GgmlType, n_blocks: usize, seed: u64) -> Vec<u8> {
        let (block_bytes, fp16_offsets): (usize, &[usize]) = match ty {
            GgmlType::Q8_0 => (34, &[0]),
            GgmlType::Q4K => (144, &[0, 2]),
            GgmlType::Q5K => (176, &[0, 2]),
            GgmlType::Q6K => (210, &[208]),
            GgmlType::Iq2Xxs => (66, &[0]),
            GgmlType::Iq3Xxs => (98, &[0]),
            GgmlType::Iq1S => (50, &[0]),
            GgmlType::Iq4Xs => (136, &[0]),
            other => panic!("no test layout for {other:?}"),
        };
        let mut bytes = pseudo_random_bytes(n_blocks * block_bytes, seed);
        for (i, block) in bytes.chunks_exact_mut(block_bytes).enumerate() {
            for &off in fp16_offsets {
                // 0x2000..0x2FFF: positive fp16 in roughly [0.008, 0.12].
                block[off] = u8::try_from(i * 37 % 256).unwrap();
                block[off + 1] = 0x20 | u8::try_from(i % 16).unwrap();
            }
        }
        bytes
    }

    /// Every quantized format the CUDA backend keeps packed must match the
    /// CPU dequantizer followed by a plain dot product, on several input
    /// rows at once (the `matmul` path) and on one row (`matvec`).
    #[test]
    #[ignore = "requires a real CUDA device"]
    fn quantized_matmul_matches_cpu_dequant_reference() {
        let mut backend = CudaBackend::new();
        let (n, k, rows) = (37, 512, 3);
        for (seed, ty) in [
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Iq2Xxs,
            GgmlType::Iq3Xxs,
            GgmlType::Iq1S,
            GgmlType::Iq4Xs,
        ]
        .into_iter()
        .enumerate()
        {
            let elements = n * k;
            let per_block = if ty == GgmlType::Q8_0 { 32 } else { 256 };
            let raw = random_blocks(ty, elements / per_block, seed as u64 + 1);
            let dense = inkwell_gguf::dequantize(ty, &raw, elements as u64).unwrap();
            let x: Vec<f32> = pseudo_random_bytes(rows * k, 99 + seed as u64)
                .iter()
                .map(|&b| f32::from(b) / 128.0 - 1.0)
                .collect();

            let handle = backend
                .upload_quantized(ty, Arc::new(GpuBytes::from_slice(&raw)), elements as u64)
                .unwrap();
            assert_eq!(
                backend.device_bytes(handle),
                Some(raw.len()),
                "{ty:?} kept packed"
            );
            let got = backend.matmul(handle, &x, rows, k).unwrap();
            let single = backend.matvec(handle, &x[..k]).unwrap();

            for r in 0..rows {
                for i in 0..n {
                    let want: f32 = (0..k).map(|j| dense[i * k + j] * x[r * k + j]).sum();
                    let scale: f32 = (0..k)
                        .map(|j| (dense[i * k + j] * x[r * k + j]).abs())
                        .sum();
                    let err = (got[r * n + i] - want).abs();
                    assert!(
                        err <= 1e-4 * scale.max(1.0),
                        "{ty:?} row {r} out {i}: got {} want {want}",
                        got[r * n + i]
                    );
                }
            }
            assert_eq!(single, got[..n], "{ty:?} matvec == first matmul row");
            backend.free(handle).unwrap();
        }
    }

    /// The router contract: bit-identical to the host's sequential sum, on
    /// a router-shaped matrix whose row count is not a multiple of the
    /// kernel's 32-row tile, with signed values so that rounding differs
    /// under any reassociation.
    #[test]
    #[ignore = "requires a real CUDA device"]
    fn matvec_exact_is_bit_identical_to_host_sequential_sum() {
        let mut backend = CudaBackend::new();
        assert!(backend.matvec_exact_enabled());
        let (n, k) = (258, 4096);
        let to_f32 = |b: &u8| (f32::from(*b) - 127.5) / 37.0;
        let w: Vec<f32> = pseudo_random_bytes(n * k, 5).iter().map(to_f32).collect();
        let x: Vec<f32> = pseudo_random_bytes(k, 11).iter().map(to_f32).collect();
        let handle = backend.upload(&w).unwrap();
        let got = backend.matvec_exact(handle, &x).unwrap();
        for (i, row) in w.chunks_exact(k).enumerate() {
            let want: f32 = x.iter().zip(row).map(|(a, b)| a * b).sum();
            assert_eq!(
                got[i].to_bits(),
                want.to_bits(),
                "row {i}: {} vs {want}",
                got[i]
            );
        }
    }

    /// The fused expert path must equal the unfused one built from the same
    /// handles: gate and up GEMVs, host `SwiGLU`, down GEMV. Only `SwiGLU`'s
    /// `exp` differs between host and device, hence a tolerance.
    #[test]
    #[ignore = "requires a real CUDA device"]
    fn moe_experts_fused_matches_unfused_expert_body() {
        let mut backend = CudaBackend::new();
        let (d, inter) = (512, 256);
        let upload = |backend: &mut CudaBackend, ty: GgmlType, elements: usize, seed: u64| {
            let raw = random_blocks(ty, elements / 256, seed);
            backend
                .upload_quantized(ty, Arc::new(GpuBytes::from_slice(&raw)), elements as u64)
                .unwrap()
        };
        let (g, u, dn) = (GgmlType::Iq1S, GgmlType::Iq2Xxs, GgmlType::Iq3Xxs);
        assert!(backend.moe_experts_fused_eligible_format(g, u, dn));
        assert!(!backend.moe_experts_fused_eligible_format(g, u, GgmlType::F16));
        let experts: Vec<_> = (0..3)
            .map(|e| {
                (
                    upload(&mut backend, g, inter * d, 10 + e),
                    upload(&mut backend, u, inter * d, 20 + e),
                    upload(&mut backend, dn, d * inter, 30 + e),
                )
            })
            .collect();
        let x: Vec<f32> = pseudo_random_bytes(d, 3)
            .iter()
            .map(|&b| f32::from(b) / 128.0 - 1.0)
            .collect();

        let fused = backend
            .moe_experts_fused(&experts, &x, d, inter, d)
            .unwrap()
            .expect("eligible formats are fused");
        assert_eq!(fused.len(), experts.len());
        for (e, &(gate, up, down)) in experts.iter().enumerate() {
            let act = inkwell_core::swiglu(
                &backend.matvec(gate, &x).unwrap(),
                &backend.matvec(up, &x).unwrap(),
            );
            let want = backend.matvec(down, &act).unwrap();
            for (i, (&got, &want)) in fused[e].iter().zip(&want).enumerate() {
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "expert {e} out {i}: {got} vs {want}"
                );
            }
        }
    }
}
