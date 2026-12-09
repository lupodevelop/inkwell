//! Quality metrics for comparing a reconstructed tensor against a reference,
//! used to screen quantization candidates on reconstruction error before
//! committing one to a GPU kernel.
//!
//! A cheap first filter, not a substitute for a perplexity or imatrix eval.

/// Relative L2 error: `||reference - candidate|| / ||reference||`.
/// `0.0` is a perfect reconstruction; values near `1.0` mean the candidate
/// carries almost no signal from the reference.
///
/// # Panics
///
/// Panics if the vectors have different lengths.
#[must_use]
pub fn relative_l2_error(reference: &[f32], candidate: &[f32]) -> f32 {
    assert_eq!(
        reference.len(),
        candidate.len(),
        "quantization metrics require equal-length vectors"
    );
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&r, &c) in reference.iter().zip(candidate) {
        let diff = f64::from(r) - f64::from(c);
        num += diff * diff;
        den += f64::from(r) * f64::from(r);
    }
    if den == 0.0 {
        return if num == 0.0 { 0.0 } else { f32::INFINITY };
    }
    #[allow(clippy::cast_possible_truncation)]
    let result = (num / den).sqrt() as f32;
    result
}

/// Cosine similarity between `reference` and `candidate`, in `[-1.0, 1.0]`
/// (`1.0` = identical direction). `0.0` if either vector is all-zero.
///
/// # Panics
///
/// Panics if the vectors have different lengths.
#[must_use]
pub fn cosine_similarity(reference: &[f32], candidate: &[f32]) -> f32 {
    assert_eq!(
        reference.len(),
        candidate.len(),
        "quantization metrics require equal-length vectors"
    );
    let mut dot = 0.0f64;
    let mut norm_r = 0.0f64;
    let mut norm_c = 0.0f64;
    for (&r, &c) in reference.iter().zip(candidate) {
        dot += f64::from(r) * f64::from(c);
        norm_r += f64::from(r) * f64::from(r);
        norm_c += f64::from(c) * f64::from(c);
    }
    if norm_r == 0.0 || norm_c == 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_possible_truncation)]
    let result = (dot / (norm_r.sqrt() * norm_c.sqrt())) as f32;
    result
}

/// One row of a candidate-comparison table: what was measured, and its
/// error against the reference.
#[derive(Debug, Clone)]
pub struct QuantReport {
    pub label: String,
    pub relative_l2: f32,
    pub cosine_similarity: f32,
}

impl QuantReport {
    #[must_use]
    pub fn measure(label: impl Into<String>, reference: &[f32], candidate: &[f32]) -> Self {
        Self {
            label: label.into(),
            relative_l2: relative_l2_error(reference, candidate),
            cosine_similarity: cosine_similarity(reference, candidate),
        }
    }
}

/// Formats `reports` as an aligned table for human reading, not for machine
/// parsing.
#[must_use]
pub fn format_report_table(reports: &[QuantReport]) -> String {
    use std::fmt::Write;

    let mut out = String::from("label                                  rel_l2    cosine\n");
    for r in reports {
        let _ = writeln!(
            out,
            "{:<38} {:>8.4}  {:>8.6}",
            r.label, r.relative_l2, r.cosine_similarity
        );
    }
    out
}

/// Mean, standard deviation and maximum relative L2 error across rows.
/// Richer than a single flat-vector [`relative_l2_error`], since a
/// mixed-precision policy decision needs the worst-case row, not just the
/// average.
///
/// Callers are responsible for holding these rows out of calibration;
/// nothing here checks that.
#[derive(Debug, Clone)]
pub struct RowErrorSummary {
    pub label: String,
    pub n_rows: usize,
    pub mean_relative_l2: f32,
    pub std_relative_l2: f32,
    pub max_relative_l2: f32,
}

impl RowErrorSummary {
    /// # Panics
    ///
    /// Panics if `reference_rows.len() != candidate_rows.len()` or either is
    /// empty.
    #[must_use]
    pub fn from_rows(
        label: impl Into<String>,
        reference_rows: &[Vec<f32>],
        candidate_rows: &[Vec<f32>],
    ) -> Self {
        assert_eq!(
            reference_rows.len(),
            candidate_rows.len(),
            "row summary requires equal-length row sets"
        );
        assert!(
            !reference_rows.is_empty(),
            "row summary requires at least one row"
        );

        let errors: Vec<f32> = reference_rows
            .iter()
            .zip(candidate_rows)
            .map(|(r, c)| relative_l2_error(r, c))
            .collect();
        let n = errors.len();
        #[allow(clippy::cast_precision_loss)] // row counts are small, exact in f32
        let n_f32 = n as f32;
        let mean = errors.iter().sum::<f32>() / n_f32;
        let variance = errors.iter().map(|e| (e - mean) * (e - mean)).sum::<f32>() / n_f32;
        let max = errors.iter().copied().fold(0.0f32, f32::max);

        Self {
            label: label.into(),
            n_rows: n,
            mean_relative_l2: mean,
            std_relative_l2: variance.sqrt(),
            max_relative_l2: max,
        }
    }
}

/// Formats `summaries` as a simple aligned table, same spirit as
/// `format_report_table`.
#[must_use]
pub fn format_row_summary_table(summaries: &[RowErrorSummary]) -> String {
    use std::fmt::Write;

    let mut out = String::from(
        "label                                  n_rows      mean       std       max\n",
    );
    for s in summaries {
        let _ = writeln!(
            out,
            "{:<38} {:>6}  {:>8.4}  {:>8.4}  {:>8.4}",
            s.label, s.n_rows, s.mean_relative_l2, s.std_relative_l2, s.max_relative_l2
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::float_cmp)] // exact-zero is the actual invariant being checked
    fn identical_vectors_have_zero_error_and_unit_cosine() {
        let v = [1.0f32, -2.0, 3.5, 0.0];
        assert_eq!(relative_l2_error(&v, &v), 0.0);
        assert!((cosine_similarity(&v, &v) - 1.0).abs() < 1e-6);
    }

    #[test]
    #[allow(clippy::float_cmp)] // exact-zero is the actual invariant being checked
    fn zero_reference_all_zero_candidate_is_zero_error() {
        let z = [0.0f32; 4];
        assert_eq!(relative_l2_error(&z, &z), 0.0);
        assert_eq!(cosine_similarity(&z, &z), 0.0);
    }

    #[test]
    fn opposite_vectors_have_negative_cosine() {
        let a = [1.0f32, 2.0, 3.0];
        let b = [-1.0f32, -2.0, -3.0];
        assert!((cosine_similarity(&a, &b) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn scaled_reference_has_nonzero_l2_error_despite_perfect_cosine() {
        // Same direction, different magnitude: cosine cannot see a pure
        // scale error but relative L2 can, which is why `QuantReport`
        // reports both.
        let reference = [1.0f32, 2.0, 3.0];
        let candidate = [2.0f32, 4.0, 6.0];
        assert!((cosine_similarity(&reference, &candidate) - 1.0).abs() < 1e-6);
        assert!(relative_l2_error(&reference, &candidate) > 0.5);
    }

    #[test]
    fn row_summary_reports_mean_std_and_max_across_rows() {
        // Two perfect rows and one off by a known relative error: the mean
        // must sit strictly between zero and the max.
        let reference = vec![
            vec![1.0f32, 2.0, 3.0],
            vec![1.0, 2.0, 3.0],
            vec![1.0, 2.0, 3.0],
        ];
        let candidate = vec![
            vec![1.0f32, 2.0, 3.0],
            vec![1.0, 2.0, 3.0],
            vec![2.0, 4.0, 6.0], // this row is way off
        ];
        let summary = RowErrorSummary::from_rows("test", &reference, &candidate);
        assert_eq!(summary.n_rows, 3);
        assert!(summary.max_relative_l2 > summary.mean_relative_l2);
        assert!(summary.std_relative_l2 > 0.0);
        assert!(summary.mean_relative_l2 > 0.0);
    }

    #[test]
    #[should_panic(expected = "equal-length row sets")]
    fn row_summary_rejects_mismatched_row_counts() {
        let reference = vec![vec![1.0f32, 2.0]];
        let candidate = vec![vec![1.0f32, 2.0], vec![3.0, 4.0]];
        let _ = RowErrorSummary::from_rows("test", &reference, &candidate);
    }
}
