//! CUDA [`ComputeBackend`] with a GEMV kernel (`gemv.cu`) compiled at
//! runtime through nvrtc. One thread per output row, matching the Metal
//! backend's contract.
//!
//! **Partial, and not yet able to run a model.** It implements `upload`
//! and `matvec` over dense `f32` weights. The streaming-MoE decode path
//! needs the quantized fused kernels as well — the ones that read `IQ2_XXS`
//! and friends without a CPU dequant pass — and those do not exist here.
//! Every other trait method falls through to the default, which returns
//! [`BackendError::Unavailable`].
//!
//! Kept in the workspace for the same reason as
//! [`inkwell_backend_rocm`](../inkwell_backend_rocm/index.html): it is
//! where the work goes, and it keeps [`ComputeBackend`] honest about not
//! being a Metal-shaped trait. Planned, not scheduled.
//!
//! Builds without CUDA present (cudarc's `dynamic-loading` feature defers
//! `libcuda`/`libnvrtc` to runtime), but constructing a [`CudaBackend`]
//! requires a real device, so the tests are `#[ignore]`d.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;

use inkwell_core::{AlignSpec, BackendError, ComputeBackend, DeviceHandle};

const KERNEL_SOURCE: &str = include_str!("gemv.cu");

pub struct CudaBackend {
    stream: Arc<CudaStream>,
    gemv_fn: CudaFunction,
    buffers: HashMap<u64, CudaSlice<f32>>,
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

        let ptx =
            compile_ptx(KERNEL_SOURCE).unwrap_or_else(|e| panic!("nvrtc compile failed: {e:?}"));
        let module = ctx
            .load_module(ptx)
            .unwrap_or_else(|e| panic!("module load failed: {e:?}"));
        let gemv_fn = module
            .load_function("gemv_f32")
            .unwrap_or_else(|e| panic!("function load failed: {e:?}"));

        Self {
            stream,
            gemv_fn,
            buffers: HashMap::new(),
            next_handle: 0,
        }
    }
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
        let handle = self.next_handle;
        self.next_handle += 1;
        self.buffers.insert(handle, buf);
        Ok(DeviceHandle(handle))
    }

    #[allow(clippy::similar_names)] // n_as_i32/n_as_u32: same value, two APIs need different int types
    fn matvec(&self, weights: DeviceHandle, input: &[f32]) -> Result<Vec<f32>, BackendError> {
        let w = self
            .buffers
            .get(&weights.0)
            .ok_or_else(|| BackendError::Compute(format!("unknown device handle {}", weights.0)))?;

        let k_dim = input.len();
        if k_dim == 0 || w.len() % k_dim != 0 {
            return Err(BackendError::Compute(format!(
                "weight buffer length {} is not a multiple of input length {k_dim}",
                w.len()
            )));
        }
        let n = w.len() / k_dim;

        let x_dev = self
            .stream
            .clone_htod(input)
            .map_err(|e| BackendError::Compute(format!("{e:?}")))?;
        let mut y_dev: CudaSlice<f32> = self
            .stream
            .alloc_zeros(n)
            .map_err(|e| BackendError::Compute(format!("{e:?}")))?;
        let k_dim_i32 = i32::try_from(k_dim)
            .map_err(|_| BackendError::Compute("k_dim overflows i32".to_string()))?;
        // Kernel arg needs `int` (i32), LaunchConfig needs u32 — same value, two APIs.
        let (n_as_i32, n_as_u32) = (
            i32::try_from(n).map_err(|_| BackendError::Compute("n overflows i32".to_string()))?,
            u32::try_from(n).map_err(|_| BackendError::Compute("n overflows u32".to_string()))?,
        );

        let cfg = LaunchConfig::for_num_elems(n_as_u32);
        let mut launch = self.stream.launch_builder(&self.gemv_fn);
        launch.arg(&x_dev);
        launch.arg(w);
        launch.arg(&mut y_dev);
        launch.arg(&k_dim_i32);
        launch.arg(&n_as_i32);
        unsafe { launch.launch(cfg) }.map_err(|e| BackendError::Compute(format!("{e:?}")))?;

        self.stream
            .clone_dtoh(&y_dev)
            .map_err(|e| BackendError::Compute(format!("{e:?}")))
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
}
