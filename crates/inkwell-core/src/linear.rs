//! Batched matrix-vector application.
//!
//! [`linear`] is the plain-CPU path; the `backend_linear*` functions do the
//! identical computation through a [`crate::ComputeBackend`]. All of them
//! take weights in the same row-major `[out_dim, in_dim]` layout, so
//! switching a call site between them changes nothing else.

use crate::backend::ComputeBackend;

/// Applies a `[out_dim, in_dim]` row-major weight matrix to each of `rows`
/// input rows: `y[r][n] = dot(x[r], weight[n])`.
///
/// `x` is `[rows, in_dim]` and the result is `[rows, out_dim]` — the same
/// layout `inkwell_gguf` dequantizes tensors into and
/// [`crate::ComputeBackend`] expects.
///
/// # Panics
///
/// Panics if `x.len() != rows * in_dim` or `weight.len() != out_dim * in_dim`.
#[must_use]
pub fn linear(x: &[f32], weight: &[f32], rows: usize, in_dim: usize, out_dim: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * in_dim, "x must be rows*in_dim");
    assert_eq!(
        weight.len(),
        out_dim * in_dim,
        "weight must be out_dim*in_dim"
    );

    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let x_row = &x[r * in_dim..(r + 1) * in_dim];
        for n in 0..out_dim {
            let w_row = &weight[n * in_dim..(n + 1) * in_dim];
            out[r * out_dim + n] = x_row.iter().zip(w_row).map(|(a, b)| a * b).sum();
        }
    }
    out
}

/// [`linear`] routed through a [`ComputeBackend`]: uploads `weight`, runs
/// one batched `matmul`, and frees the handle before returning.
///
/// Stateless — the upload is repeated on every call. Use
/// [`backend_linear_cached`] for a weight that lives across calls.
/// `_out_dim` is unused, implied by `weight.len() / in_dim`, and kept only
/// for signature symmetry with [`linear`].
///
/// # Panics
///
/// Panics if `x.len() != rows * in_dim`, or if the backend's `upload`,
/// `matmul`, or `free` call fails.
pub fn backend_linear<B: ComputeBackend>(
    backend: &mut B,
    x: &[f32],
    weight: &[f32],
    rows: usize,
    in_dim: usize,
    _out_dim: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), rows * in_dim, "x must be rows*in_dim");

    let handle = backend
        .upload(weight)
        .expect("backend upload should succeed");
    let out = backend
        .matmul(handle, x, rows, in_dim)
        .expect("backend matmul should succeed");
    backend.free(handle).expect("backend free should succeed");
    out
}

/// [`backend_linear`] over a still-quantized `ggml_type`-encoded weight,
/// via [`crate::ComputeBackend::upload_quantized`].
///
/// A backend with a fused dequant kernel never materializes the `f32`
/// weight array at all; one without dequantizes internally, at the same
/// cost as [`backend_linear`].
///
/// # Panics
///
/// Panics if `x.len() != rows * in_dim`, or if the backend's
/// `upload_quantized`/`matmul`/`free` calls fail.
pub fn backend_linear_quantized<B: ComputeBackend>(
    backend: &mut B,
    x: &[f32],
    ggml_type: inkwell_gguf::GgmlType,
    raw_weight: &[u8],
    element_count: u64,
    rows: usize,
    in_dim: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), rows * in_dim, "x must be rows*in_dim");

    // Upload, matmul, and free all happen here, so the `Arc` only has to
    // outlive this body — see `ComputeBackend::upload_quantized` for why it
    // takes an owned `Arc` rather than a borrow.
    let raw = std::sync::Arc::new(crate::GpuBytes::from_slice(raw_weight));
    let handle = backend
        .upload_quantized(ggml_type, raw, element_count)
        .expect("backend upload_quantized should succeed");
    let out = backend
        .matmul(handle, x, rows, in_dim)
        .expect("backend matmul should succeed");
    backend.free(handle).expect("backend free should succeed");
    out
}

/// [`backend_linear`] over several independent weight matrices applied to
/// the same `x`, in one [`ComputeBackend::matmul_batch`].
///
/// Every handle is freed before returning. This is the shape of Q/K/V
/// projection and of one expert's gate/up projections; looping
/// [`backend_linear`] instead would dispatch once per weight.
///
/// # Panics
///
/// Panics if `x.len() != rows * in_dim`, or if the backend's `upload`/
/// `matmul_batch`/`free` calls fail.
#[must_use]
pub fn backend_linear_batch<B: ComputeBackend>(
    backend: &mut B,
    x: &[f32],
    weights: &[&[f32]],
    rows: usize,
    in_dim: usize,
) -> Vec<Vec<f32>> {
    assert_eq!(x.len(), rows * in_dim, "x must be rows*in_dim");

    let handles: Vec<_> = weights
        .iter()
        .map(|w| backend.upload(w).expect("backend upload should succeed"))
        .collect();
    let out = backend
        .matmul_batch(&handles, x, rows, in_dim)
        .expect("backend matmul_batch should succeed");
    for handle in handles {
        backend.free(handle).expect("backend free should succeed");
    }
    out
}

/// [`backend_linear`] for a weight reused across many calls: uploads
/// `weight` the first time `handle_cache` is `None` and reuses that handle
/// thereafter.
///
/// `handle_cache` is caller-owned, so the upload's lifetime is the caller's
/// choice — typically one decode session, ending when `backend` and
/// `handle_cache` go out of scope together. The handle is never freed here.
///
/// # Panics
///
/// Panics if `x.len() != rows * in_dim`, or if the backend's `upload`/
/// `matmul` calls fail.
pub fn backend_linear_cached<B: ComputeBackend>(
    backend: &mut B,
    x: &[f32],
    weight: &[f32],
    handle_cache: &mut Option<crate::DeviceHandle>,
    rows: usize,
    in_dim: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), rows * in_dim, "x must be rows*in_dim");

    let handle = *handle_cache.get_or_insert_with(|| {
        backend
            .upload(weight)
            .expect("backend upload should succeed")
    });
    backend
        .matmul(handle, x, rows, in_dim)
        .expect("backend matmul should succeed")
}

#[cfg(test)]
mod tests {
    use super::{backend_linear_cached, backend_linear_quantized, linear};
    use crate::backend::{AlignSpec, BackendError, ComputeBackend, DeviceHandle};
    use std::collections::HashMap;

    #[test]
    fn matches_hand_computed_dot_products() {
        // 2 rows of input, in_dim=3, out_dim=2 weight [[1,2,3],[4,5,6]]
        let x = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let weight = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let out = linear(&x, &weight, 2, 3, 2);
        assert_eq!(out, vec![1.0 + 3.0, 4.0 + 6.0, 2.0, 5.0]);
    }

    /// Counts `upload` calls: a re-uploading implementation would produce
    /// identical numbers, so only the count proves the caching happened.
    struct CountingBackend {
        buffers: HashMap<u64, Vec<f32>>,
        next_handle: u64,
        upload_calls: u32,
    }

    impl CountingBackend {
        fn new() -> Self {
            Self {
                buffers: HashMap::new(),
                next_handle: 0,
                upload_calls: 0,
            }
        }
    }

    impl ComputeBackend for CountingBackend {
        fn name(&self) -> &'static str {
            "counting-test"
        }

        fn upload(&mut self, weights: &[f32]) -> Result<DeviceHandle, BackendError> {
            self.upload_calls += 1;
            let h = self.next_handle;
            self.next_handle += 1;
            self.buffers.insert(h, weights.to_vec());
            Ok(DeviceHandle(h))
        }

        fn matvec(&self, weights: DeviceHandle, input: &[f32]) -> Result<Vec<f32>, BackendError> {
            let w = self.buffers.get(&weights.0).unwrap();
            let n = w.len() / input.len();
            Ok((0..n)
                .map(|row| {
                    input
                        .iter()
                        .zip(&w[row * input.len()..(row + 1) * input.len()])
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect())
        }

        fn align_requirements(&self) -> AlignSpec {
            AlignSpec {
                buffer_bytes: 1,
                row_bytes: 0,
            }
        }
    }

    #[test]
    fn backend_linear_cached_uploads_only_once_across_many_calls() {
        let weight = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [out_dim=2, in_dim=3]
        let mut backend = CountingBackend::new();
        let mut handle_cache = None;

        let out1 = backend_linear_cached(
            &mut backend,
            &[1.0, 0.0, 1.0],
            &weight,
            &mut handle_cache,
            1,
            3,
        );
        let out2 = backend_linear_cached(
            &mut backend,
            &[0.0, 1.0, 0.0],
            &weight,
            &mut handle_cache,
            1,
            3,
        );
        let out3 = backend_linear_cached(
            &mut backend,
            &[1.0, 1.0, 1.0],
            &weight,
            &mut handle_cache,
            1,
            3,
        );

        assert_eq!(out1, vec![1.0 + 3.0, 4.0 + 6.0]);
        assert_eq!(out2, vec![2.0, 5.0]);
        assert_eq!(out3, vec![1.0 + 2.0 + 3.0, 4.0 + 5.0 + 6.0]);
        assert_eq!(
            backend.upload_calls, 1,
            "weight must be uploaded exactly once, not once per call"
        );
        assert!(handle_cache.is_some());
    }

    /// On a backend with no fused-kernel override,
    /// `backend_linear_quantized` must produce exactly the same numbers as
    /// `backend_linear` on the dequantized weight.
    #[test]
    fn backend_linear_quantized_matches_backend_linear_on_dequantized_weight() {
        let weight = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [out_dim=2, in_dim=3]
        let raw: Vec<u8> = weight.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = [1.0, 0.0, 1.0];

        let mut backend = CountingBackend::new();
        let expected = backend_linear_quantized(
            &mut backend,
            &x,
            inkwell_gguf::GgmlType::F32,
            &raw,
            weight.len() as u64,
            1,
            3,
        );

        let mut backend2 = CountingBackend::new();
        let via_backend_linear = super::backend_linear(&mut backend2, &x, &weight, 1, 3, 2);

        assert_eq!(expected, via_backend_linear);
        assert_eq!(expected, vec![1.0 + 3.0, 4.0 + 6.0]);
    }
}
