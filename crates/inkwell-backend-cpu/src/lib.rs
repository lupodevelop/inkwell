//! Pure-Rust [`ComputeBackend`]: no GPU, no `unsafe`, runs anywhere.
//!
//! Intended as the reference implementation accelerated backends are tested
//! against rather than as a deployment target.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use inkwell_core::{AlignSpec, BackendError, ComputeBackend, DeviceHandle};

#[derive(Default)]
pub struct CpuBackend {
    buffers: HashMap<u64, Vec<f32>>,
    next_handle: u64,
}

impl CpuBackend {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn upload(&mut self, weights: &[f32]) -> Result<DeviceHandle, BackendError> {
        let handle = self.next_handle;
        self.next_handle += 1;
        self.buffers.insert(handle, weights.to_vec());
        Ok(DeviceHandle(handle))
    }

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

        Ok((0..n)
            .map(|row| {
                let row_weights = &w[row * k_dim..(row + 1) * k_dim];
                input.iter().zip(row_weights).map(|(a, b)| a * b).sum()
            })
            .collect())
    }

    fn align_requirements(&self) -> AlignSpec {
        // No real alignment constraint on plain heap memory; report the
        // trivial case rather than an arbitrary GPU-shaped number.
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

    #[test]
    fn matvec_matches_hand_computed_dot_products() {
        let mut backend = CpuBackend::new();
        // 2x3 weight matrix, row-major: [[1,2,3],[4,5,6]]
        let handle = backend.upload(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let input = [1.0, 0.0, 1.0];
        let out = backend.matvec(handle, &input).unwrap();
        assert_eq!(
            out,
            vec![
                1.0 * 1.0 + 2.0 * 0.0 + 3.0 * 1.0,
                4.0 * 1.0 + 5.0 * 0.0 + 6.0 * 1.0
            ]
        );
    }

    #[test]
    fn rejects_unknown_handle() {
        let backend = CpuBackend::new();
        let err = backend.matvec(DeviceHandle(999), &[1.0]).unwrap_err();
        assert!(matches!(err, BackendError::Compute(_)));
    }

    #[test]
    fn rejects_zero_length_input_instead_of_dividing_by_zero() {
        let mut backend = CpuBackend::new();
        let handle = backend.upload(&[1.0, 2.0, 3.0]).unwrap();
        let err = backend.matvec(handle, &[]).unwrap_err();
        assert!(matches!(err, BackendError::Compute(_)));
    }

    #[test]
    fn rejects_weight_length_not_a_multiple_of_input_length() {
        let mut backend = CpuBackend::new();
        let handle = backend.upload(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap(); // 5 elements
        let err = backend.matvec(handle, &[1.0, 1.0]).unwrap_err(); // k_dim=2, 5%2 != 0
        assert!(matches!(err, BackendError::Compute(_)));
    }

    #[test]
    fn uploading_empty_weights_then_matvec_with_nonempty_input_errors_cleanly() {
        let mut backend = CpuBackend::new();
        let handle = backend.upload(&[]).unwrap();
        // w.len()=0, k_dim=1: 0 % 1 == 0, so this "succeeds" with n=0 outputs
        // — zero rows is a valid (if useless) answer, not a panic.
        let out = backend.matvec(handle, &[1.0]).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn single_row_weight_matrix() {
        // N=1: the smallest real (non-empty) case, distinct from the
        // "N=0" edge case above.
        let mut backend = CpuBackend::new();
        let handle = backend.upload(&[2.0, 3.0, 4.0]).unwrap();
        let out = backend.matvec(handle, &[1.0, 1.0, 1.0]).unwrap();
        assert_eq!(out, vec![9.0]);
    }
}
