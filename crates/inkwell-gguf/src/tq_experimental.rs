//! Experimental TurboQuant-style scalar quantizer, in memory only: no GGUF
//! encode path, no GPU kernel, not wired into any model crate.
//!
//! Evaluates whether a rotation plus scalar-quantize scheme holds up on real
//! transformer weight rows. Rotation is
//! a per-dimension pseudo-random sign flip followed by a normalized
//! Walsh-Hadamard transform, `O(dim log dim)` with no `O(dim^2)` storage.
//! Reconstruction levels are calibrated empirically per tensor rather than
//! taken from a fixed Gaussian codebook, so the scheme adapts if weights are
//! not roughly Gaussian after rotation.

/// Normalized, in-place fast Walsh-Hadamard transform. `v.len()` must be a
/// power of two.
///
/// Self-inverse up to float rounding: the `1/sqrt(n)` normalization is what
/// makes a second pass recover the original values instead of scaling by
/// `n`.
#[allow(clippy::many_single_char_names)] // a/b/i/j/n are the standard fast-WHT butterfly names
fn fwht_normalized(v: &mut [f32]) {
    let n = v.len();
    debug_assert!(n.is_power_of_two());
    let mut len = 1;
    while len < n {
        let mut i = 0;
        while i < n {
            for j in i..i + len {
                let a = v[j];
                let b = v[j + len];
                v[j] = a + b;
                v[j + len] = a - b;
            }
            i += len * 2;
        }
        len *= 2;
    }
    #[allow(clippy::cast_precision_loss)] // n is a small power-of-two dim, exact in f32
    let norm = 1.0 / (n as f32).sqrt();
    for x in v.iter_mut() {
        *x *= norm;
    }
}

fn apply_sign(v: &mut [f32], sign: &[f32]) {
    for (x, s) in v.iter_mut().zip(sign) {
        *x *= s;
    }
}

/// Deterministic pseudo-random `+-1.0` mask via xorshift64, reproducible
/// from the same `seed`. This is a decorrelation step, not a
/// security-sensitive one.
fn pseudo_random_signs(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if state & 1 == 0 { 1.0 } else { -1.0 }
        })
        .collect()
}

/// Iterative Lloyd-Max calibration: finds the `n_levels` reconstruction
/// levels minimizing mean squared error against `samples`.
fn calibrate_lloyd_max(samples: &[f32], n_levels: usize, iterations: usize) -> Vec<f32> {
    assert!(n_levels >= 2, "need at least 2 levels to quantize");
    assert!(!samples.is_empty(), "need at least one calibration sample");

    let mut sorted: Vec<f32> = samples.to_vec();
    sorted.sort_by(f32::total_cmp);

    #[allow(clippy::cast_precision_loss)] // n_levels/sorted.len() are small counts
    let mut levels: Vec<f32> = (0..n_levels)
        .map(|i| {
            let q = (i as f32 + 0.5) / n_levels as f32;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let idx = ((q * sorted.len() as f32) as usize).min(sorted.len() - 1);
            sorted[idx]
        })
        .collect();

    for _ in 0..iterations {
        let mut sums = vec![0.0f64; n_levels];
        let mut counts = vec![0u64; n_levels];
        for &s in samples {
            let idx = nearest_level(&levels, s);
            sums[idx] += f64::from(s);
            counts[idx] += 1;
        }
        for i in 0..n_levels {
            if counts[i] > 0 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                let mean = (sums[i] / counts[i] as f64) as f32;
                levels[i] = mean;
            }
        }
        levels.sort_by(f32::total_cmp);
    }
    levels
}

fn nearest_level(levels: &[f32], value: f32) -> usize {
    levels
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (value - **a).abs().total_cmp(&(value - **b).abs()))
        .map(|(i, _)| i)
        .expect("levels is never empty, checked in calibrate_lloyd_max")
}

/// A calibrated quantizer for fixed-length weight rows: sign-flip and
/// normalized-WHT rotation, then per-coordinate scalar quantization against
/// empirically calibrated levels.
///
/// Uses `2^bits` reconstruction levels, so `bits` must be at most 8 to fit a
/// `u8` code.
pub struct TqQuantizer {
    original_dim: usize,
    padded_dim: usize,
    sign_mask: Vec<f32>,
    levels: Vec<f32>,
}

impl TqQuantizer {
    /// Calibrates a quantizer for rows of `dim` elements from
    /// `calibration_rows`, which should be real weight rows from the tensor
    /// being evaluated. Rows are padded to the next power of two internally
    /// for the WHT, and `seed` picks the deterministic sign mask.
    ///
    /// # Panics
    ///
    /// Panics if `calibration_rows` is empty or any row is longer than
    /// `dim`.
    #[must_use]
    pub fn calibrate(dim: usize, bits: u32, calibration_rows: &[Vec<f32>], seed: u64) -> Self {
        assert!(!calibration_rows.is_empty(), "need calibration data");
        assert!(dim != 0, "TQ dimension must be non-zero");
        assert!(bits <= 8, "TQ pilot stores level indices in u8");
        let padded_dim = dim.next_power_of_two();
        let sign_mask = pseudo_random_signs(padded_dim, seed);

        let mut rotated_pool = Vec::with_capacity(calibration_rows.len() * padded_dim);
        for row in calibration_rows {
            assert!(row.len() <= dim, "calibration row longer than dim");
            let mut padded = vec![0.0f32; padded_dim];
            padded[..row.len()].copy_from_slice(row);
            apply_sign(&mut padded, &sign_mask);
            fwht_normalized(&mut padded);
            rotated_pool.extend_from_slice(&padded);
        }

        let n_levels = 1usize << bits;
        let levels = calibrate_lloyd_max(&rotated_pool, n_levels, 20);

        Self {
            original_dim: dim,
            padded_dim,
            sign_mask,
            levels,
        }
    }

    /// Encodes one row into `padded_dim` level-index codes (`0..2^bits`).
    ///
    /// # Panics
    ///
    /// Panics if `v.len()` exceeds this quantizer's `dim`.
    #[must_use]
    pub fn encode(&self, v: &[f32]) -> Vec<u8> {
        assert!(
            v.len() <= self.original_dim,
            "row longer than calibrated dimension"
        );
        let mut padded = vec![0.0f32; self.padded_dim];
        padded[..v.len()].copy_from_slice(v);
        apply_sign(&mut padded, &self.sign_mask);
        fwht_normalized(&mut padded);
        #[allow(clippy::cast_possible_truncation)] // level count is 2^bits, bits <= 8
        padded
            .iter()
            .map(|&x| nearest_level(&self.levels, x) as u8)
            .collect()
    }

    /// Reconstructs a row of `original_len` elements from `codes`.
    ///
    /// # Panics
    ///
    /// Panics if `codes` does not match the padded dimension, if a code is
    /// outside the calibrated codebook, or if `original_len` exceeds the
    /// calibrated dimension.
    #[must_use]
    pub fn decode(&self, codes: &[u8], original_len: usize) -> Vec<f32> {
        assert_eq!(
            codes.len(),
            self.padded_dim,
            "code length must match the calibrated dimension"
        );
        assert!(
            original_len <= self.original_dim,
            "decoded row cannot exceed calibrated dimension"
        );
        assert!(
            codes
                .iter()
                .all(|&code| usize::from(code) < self.levels.len()),
            "code contains a level outside the calibrated codebook"
        );
        let mut v: Vec<f32> = codes.iter().map(|&c| self.levels[c as usize]).collect();
        fwht_normalized(&mut v);
        apply_sign(&mut v, &self.sign_mask);
        v.truncate(original_len);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant_metrics::{QuantReport, format_report_table, relative_l2_error};

    #[test]
    fn fwht_is_self_inverse() {
        let original = [1.0f32, -2.0, 3.0, 0.5, -0.25, 7.0, 2.0, -1.0];
        let mut v = original;
        fwht_normalized(&mut v);
        fwht_normalized(&mut v);
        for (a, b) in original.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    #[allow(clippy::float_cmp)] // xorshift sign flip must round-trip to bit-identical floats
    fn sign_flip_is_self_inverse() {
        let sign = pseudo_random_signs(8, 42);
        let original = [1.0f32, -2.0, 3.0, 0.5, -0.25, 7.0, 2.0, -1.0];
        let mut v = original;
        apply_sign(&mut v, &sign);
        apply_sign(&mut v, &sign);
        assert_eq!(v, original);
    }

    #[test]
    fn lloyd_max_two_level_separates_a_bimodal_sample() {
        let mut samples = vec![-1.0f32; 50];
        samples.extend(vec![1.0f32; 50]);
        let levels = calibrate_lloyd_max(&samples, 2, 10);
        assert_eq!(levels.len(), 2);
        assert!((levels[0] - -1.0).abs() < 1e-3);
        assert!((levels[1] - 1.0).abs() < 1e-3);
    }

    #[allow(clippy::cast_precision_loss)] // synthetic test indices are small, exact in f32
    fn synthetic_row(r: usize, dim: usize) -> Vec<f32> {
        (0..dim)
            .map(|i| (((r * 7 + i) as f32) * 0.37).sin())
            .collect()
    }

    #[test]
    fn round_trip_on_synthetic_rows_has_bounded_error() {
        // Synthetic, not real weights: checks shapes and the inverse
        // rotation. 4 bits (16 levels) should reconstruct a smooth signal
        // fairly tightly.
        let dim = 64;
        let rows: Vec<Vec<f32>> = (0..32).map(|r| synthetic_row(r, dim)).collect();
        let q = TqQuantizer::calibrate(dim, 4, &rows, 1234);

        let mut reports = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let codes = q.encode(row);
            let decoded = q.decode(&codes, row.len());
            reports.push(QuantReport::measure(format!("row{i}"), row, &decoded));
        }
        let worst = reports.iter().map(|r| r.relative_l2).fold(0.0f32, f32::max);
        assert!(
            worst < 0.5,
            "4-bit round trip on a smooth synthetic signal should stay well under 0.5 relative L2, got {worst}\n{}",
            format_report_table(&reports)
        );
    }

    #[test]
    fn two_bit_is_worse_than_four_bit_on_the_same_data() {
        let dim = 64;
        let rows: Vec<Vec<f32>> = (0..32).map(|r| synthetic_row(r, dim)).collect();
        let q2 = TqQuantizer::calibrate(dim, 2, &rows, 1234);
        let q4 = TqQuantizer::calibrate(dim, 4, &rows, 1234);

        let mut err2 = 0.0f32;
        let mut err4 = 0.0f32;
        for row in &rows {
            err2 += relative_l2_error(row, &q2.decode(&q2.encode(row), row.len()));
            err4 += relative_l2_error(row, &q4.decode(&q4.encode(row), row.len()));
        }
        assert!(
            err4 < err2,
            "more bits should reconstruct at least as well: 2-bit={err2} 4-bit={err4}"
        );
    }

    fn tq_reports_for_tensor(
        path: &std::path::Path,
        tensor_name: &str,
        expected_type: crate::GgmlType,
    ) -> Vec<QuantReport> {
        use crate::{GgufFile, read_and_dequantize_expert_slice};

        let total_file_len = std::fs::metadata(path).expect("stat GGUF").len();
        let file = std::fs::File::open(path).expect("open GGUF");
        let gguf = GgufFile::parse(std::io::BufReader::new(file)).expect("parse GGUF");
        let tensor = gguf.tensor(tensor_name).expect("expert tensor present");
        assert_eq!(tensor.ggml_type, expected_type);
        let [in_dim, _, num_experts] = tensor.shape[..] else {
            panic!("expected 3D expert-packed tensor");
        };
        let in_dim = usize::try_from(in_dim).expect("in_dim fits usize");
        assert!(in_dim.is_power_of_two(), "pilot needs power-of-two rows");
        let expert_indices = [0usize, 5, 16, 32, 63]
            .into_iter()
            .filter(|&index| (index as u64) < num_experts);
        let mut reader = std::fs::File::open(path).expect("reopen GGUF");
        let mut reports = Vec::new();
        for expert_index in expert_indices {
            let reference = read_and_dequantize_expert_slice(
                &mut reader,
                &gguf,
                tensor,
                expert_index,
                total_file_len,
            )
            .expect("dequantize expert");
            let rows: Vec<Vec<f32>> = reference
                .chunks_exact(in_dim)
                .map(<[f32]>::to_vec)
                .collect();
            for bits in [2u32, 4] {
                let quantizer =
                    TqQuantizer::calibrate(in_dim, bits, &rows, 0x00C0_FFEE ^ u64::from(bits));
                let candidate: Vec<f32> = rows
                    .iter()
                    .flat_map(|row| quantizer.decode(&quantizer.encode(row), row.len()))
                    .collect();
                reports.push(QuantReport::measure(
                    format!("{tensor_name}/expert{expert_index}/tq{bits}"),
                    &reference,
                    &candidate,
                ));
            }
        }
        reports
    }

    /// Reconstruction error on one routed tensor.
    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn tq_reconstruction_error_on_real_expert_rows() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let reports =
            tq_reports_for_tensor(&path, "blk.0.ffn_gate_exps.weight", crate::GgmlType::Q2K);
        println!("{}", format_report_table(&reports));
        for r in &reports {
            assert!(r.relative_l2.is_finite(), "{}: non-finite error", r.label);
        }
    }

    /// Reports TQ reconstruction error for every routed gate tensor by layer.
    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn tq_reconstruction_error_by_layer() {
        use crate::{GgmlType, GgufFile};

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let file = std::fs::File::open(&path).expect("open OLMoE GGUF");
        let gguf = GgufFile::parse(std::io::BufReader::new(file)).expect("parse OLMoE GGUF");
        let tensor_names: Vec<String> = gguf
            .tensors
            .iter()
            .filter(|tensor| {
                tensor.name.contains(".ffn_gate_exps.weight") && tensor.ggml_type == GgmlType::Q2K
            })
            .map(|tensor| tensor.name.clone())
            .collect();
        assert!(!tensor_names.is_empty(), "no routed gate tensors found");

        let mut reports = Vec::new();
        for tensor_name in tensor_names {
            reports.extend(tq_reports_for_tensor(&path, &tensor_name, GgmlType::Q2K));
        }
        println!("{}", format_report_table(&reports));
        assert!(reports.iter().all(|report| report.relative_l2.is_finite()));
    }

    /// Held-out version of `tq_reconstruction_error_by_layer`: the same
    /// `ffn_gate_exps` tensors, scored on rows never seen during
    /// calibration.
    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn tq_held_out_error_by_layer() {
        use crate::quant_metrics::format_row_summary_table;
        use crate::{GgmlType, GgufFile};

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let file = std::fs::File::open(&path).expect("open OLMoE GGUF");
        let gguf = GgufFile::parse(std::io::BufReader::new(file)).expect("parse OLMoE GGUF");
        let tensor_names: Vec<String> = gguf
            .tensors
            .iter()
            .filter(|tensor| {
                tensor.name.contains(".ffn_gate_exps.weight") && tensor.ggml_type == GgmlType::Q2K
            })
            .map(|tensor| tensor.name.clone())
            .collect();
        assert!(!tensor_names.is_empty(), "no routed gate tensors found");

        let mut summaries = Vec::new();
        for tensor_name in tensor_names {
            summaries.extend(tq_held_out_summaries_for_tensor(
                &path,
                &tensor_name,
                GgmlType::Q2K,
            ));
        }
        println!("{}", format_row_summary_table(&summaries));
        assert!(
            summaries
                .iter()
                .all(|s| s.mean_relative_l2.is_finite() && s.max_relative_l2.is_finite())
        );
    }

    /// Same expert-tensor reading as `tq_reports_for_tensor`, but with an
    /// explicit calibration/evaluation split: every 5th row is held out of
    /// calibration and used only for evaluation. Fitting and scoring on the
    /// same rows biases reconstruction error downward.
    fn tq_held_out_summaries_for_tensor(
        path: &std::path::Path,
        tensor_name: &str,
        expected_type: crate::GgmlType,
    ) -> Vec<crate::quant_metrics::RowErrorSummary> {
        use crate::quant_metrics::RowErrorSummary;
        use crate::{GgufFile, read_and_dequantize_expert_slice};

        let total_file_len = std::fs::metadata(path).expect("stat GGUF").len();
        let file = std::fs::File::open(path).expect("open GGUF");
        let gguf = GgufFile::parse(std::io::BufReader::new(file)).expect("parse GGUF");
        let tensor = gguf.tensor(tensor_name).expect("expert tensor present");
        assert_eq!(tensor.ggml_type, expected_type);
        let [in_dim, _, num_experts] = tensor.shape[..] else {
            panic!("expected 3D expert-packed tensor");
        };
        let in_dim = usize::try_from(in_dim).expect("in_dim fits usize");
        assert!(in_dim.is_power_of_two(), "pilot needs power-of-two rows");
        let expert_indices = [0usize, 5, 16, 32, 63]
            .into_iter()
            .filter(|&index| (index as u64) < num_experts);
        let mut reader = std::fs::File::open(path).expect("reopen GGUF");
        let mut summaries = Vec::new();
        for expert_index in expert_indices {
            let reference = read_and_dequantize_expert_slice(
                &mut reader,
                &gguf,
                tensor,
                expert_index,
                total_file_len,
            )
            .expect("dequantize expert");
            let all_rows: Vec<Vec<f32>> = reference
                .chunks_exact(in_dim)
                .map(<[f32]>::to_vec)
                .collect();

            let calibration_rows: Vec<Vec<f32>> = all_rows
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 5 != 0)
                .map(|(_, row)| row.clone())
                .collect();
            let eval_rows: Vec<Vec<f32>> = all_rows
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 5 == 0)
                .map(|(_, row)| row.clone())
                .collect();
            assert!(!eval_rows.is_empty(), "expert has no held-out rows");

            for bits in [2u32, 4] {
                let quantizer = TqQuantizer::calibrate(
                    in_dim,
                    bits,
                    &calibration_rows,
                    0x00C0_FFEE ^ u64::from(bits),
                );
                let decoded_eval_rows: Vec<Vec<f32>> = eval_rows
                    .iter()
                    .map(|row| quantizer.decode(&quantizer.encode(row), row.len()))
                    .collect();
                summaries.push(RowErrorSummary::from_rows(
                    format!("{tensor_name}/expert{expert_index}/tq{bits}"),
                    &eval_rows,
                    &decoded_eval_rows,
                ));
            }
        }
        summaries
    }

    /// Held-out reconstruction error across all three routed-expert tensor
    /// roles on `blk.0`. In this file `ffn_down_exps` is `Q3_K` while
    /// gate/up are `Q2_K`.
    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn tq_held_out_error_across_tensor_roles() {
        use crate::GgmlType;
        use crate::quant_metrics::format_row_summary_table;

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");

        let mut summaries = Vec::new();
        for (tensor_name, expected_type) in [
            ("blk.0.ffn_gate_exps.weight", GgmlType::Q2K),
            ("blk.0.ffn_up_exps.weight", GgmlType::Q2K),
            ("blk.0.ffn_down_exps.weight", GgmlType::Q3K),
        ] {
            summaries.extend(tq_held_out_summaries_for_tensor(
                &path,
                tensor_name,
                expected_type,
            ));
        }
        println!("{}", format_row_summary_table(&summaries));
        for s in &summaries {
            assert!(
                s.mean_relative_l2.is_finite() && s.max_relative_l2.is_finite(),
                "{}: non-finite error",
                s.label
            );
        }
    }

    /// Compares a real `IQ2_XXS` file against TQ2/TQ4 on the same expert rows.
    ///
    /// The path is supplied out-of-band because the `OLMoE` `Q2_K` fixture in
    /// `models/` is intentionally kept as the stable baseline and the IQ2
    /// artifact is several gigabytes. Set `INKWELL_IQ2_GGUF` when running the
    /// test; it must contain `blk.0.ffn_gate_exps.weight` as `IQ2_XXS`.
    #[test]
    #[ignore = "set INKWELL_IQ2_GGUF to a real IQ2_XXS expert GGUF"]
    fn iq2_xxs_vs_tq_on_real_expert_rows() {
        let path = std::env::var_os("INKWELL_IQ2_GGUF")
            .expect("set INKWELL_IQ2_GGUF to an IQ2_XXS GGUF path");
        let path = std::path::PathBuf::from(path);
        let reports =
            tq_reports_for_tensor(&path, "blk.0.ffn_gate_exps.weight", crate::GgmlType::Iq2Xxs);
        println!("{}", format_report_table(&reports));
    }
}
