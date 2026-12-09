//! `ROCm` [`ComputeBackend`] — **scaffolding, not an implementation.**
//!
//! Deliberately kept in the workspace: it is the place a `ROCm` backend
//! goes, and having it compile against the current trait means the trait
//! cannot drift into something Metal-only without this breaking.
//!
//! Status: `upload` and `matvec` return
//! [`BackendError::Unavailable`]; nothing else is implemented, so no model
//! runs on it. Planned, not scheduled.
//!
//! Implementing it means the same path
//! [`inkwell_backend_cuda`](../inkwell_backend_cuda/index.html) is on:
//! start from `upload`/`matvec` against the CPU backend as the oracle,
//! then add the fused quantized kernels the expert path needs.

use inkwell_core::{AlignSpec, BackendError, ComputeBackend, DeviceHandle};

#[derive(Default)]
pub struct RocmBackend;

impl ComputeBackend for RocmBackend {
    fn name(&self) -> &'static str {
        "rocm"
    }

    fn upload(&mut self, _weights: &[f32]) -> Result<DeviceHandle, BackendError> {
        Err(BackendError::Unavailable("rocm backend not implemented"))
    }

    fn matvec(&self, _weights: DeviceHandle, _input: &[f32]) -> Result<Vec<f32>, BackendError> {
        Err(BackendError::Unavailable("rocm backend not implemented"))
    }

    fn align_requirements(&self) -> AlignSpec {
        AlignSpec {
            buffer_bytes: 1,
            row_bytes: 1,
        }
    }
}
