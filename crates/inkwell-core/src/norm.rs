//! `RMSNorm`.

/// Root-mean-square layer norm: `y = x / sqrt(mean(x^2) + eps) * weight`.
///
/// `x` is row-major `[rows, dim]` and is normalized one row at a time;
/// `weight` is `[dim]`, shared across rows.
///
/// # Panics
///
/// Panics if `x.len() != rows * dim` or `weight.len() != dim`.
#[must_use]
pub fn rms_norm(x: &[f32], weight: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), rows * dim, "x must be rows*dim");
    assert_eq!(weight.len(), dim, "weight must be dim");

    let mut out = vec![0.0f32; x.len()];
    #[allow(clippy::cast_precision_loss)] // dim is a small tensor dimension
    let dim_f = dim as f32;
    for row in 0..rows {
        let src = &x[row * dim..(row + 1) * dim];
        let mean_sq: f32 = src.iter().map(|v| v * v).sum::<f32>() / dim_f;
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        let dst = &mut out[row * dim..(row + 1) * dim];
        for i in 0..dim {
            dst[i] = src[i] * inv_rms * weight[i];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::rms_norm;

    #[test]
    fn normalizes_constant_row_to_unit_scale_times_weight() {
        // A row of all-2.0s has mean_sq = 4.0, inv_rms = 1/2 (eps negligible).
        // With weight=1 everywhere, output should be all-1.0s.
        let x = [2.0f32; 4];
        let weight = [1.0f32; 4];
        let out = rms_norm(&x, &weight, 1, 4, 1e-6);
        for v in out {
            assert!((v - 1.0).abs() < 1e-3, "got {v}");
        }
    }

    #[test]
    fn weight_scales_each_column_independently() {
        let x = [1.0f32, 1.0, 1.0, 1.0];
        let weight = [2.0f32, 0.0, 1.0, -1.0];
        let out = rms_norm(&x, &weight, 1, 4, 1e-6);
        // mean_sq = 1.0, inv_rms = 1.0 (eps negligible)
        assert!((out[0] - 2.0).abs() < 1e-3);
        assert!((out[1] - 0.0).abs() < 1e-3);
        assert!((out[2] - 1.0).abs() < 1e-3);
        assert!((out[3] - (-1.0)).abs() < 1e-3);
    }

    /// An all-zero row would divide by zero without `eps`.
    #[test]
    fn all_zero_row_does_not_produce_nan_or_inf() {
        let x = [0.0f32; 4];
        let weight = [1.0f32; 4];
        let out = rms_norm(&x, &weight, 1, 4, 1e-6);
        assert!(out.iter().all(|v| v.is_finite()), "got {out:?}");
        assert_eq!(out, vec![0.0; 4], "0 normalized is still 0, just not NaN");
    }

    /// `rows == 0` is legal and must return an empty vec.
    #[test]
    fn zero_rows_returns_empty_output() {
        let out = rms_norm(&[], &[1.0, 2.0], 0, 2, 1e-6);
        assert!(out.is_empty());
    }
}
