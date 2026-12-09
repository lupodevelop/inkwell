//! Checks whether a parsed GGUF's tensors follow the DS4-style asymmetric
//! quantization recipe: routed-expert
//! gate/up at `IQ2_XXS`, routed-expert down at `Q2_K`, everything else at
//! higher precision.
//!
//! Pure classification over [`TensorInfo`]. No tensor data is read, so this
//! works from a GGUF header alone, before downloading the tensor data.

use crate::{GgmlType, TensorInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRole {
    RoutedGateUp,
    RoutedDown,
    Other,
}

fn classify_role(name: &str) -> TensorRole {
    if name.contains(".ffn_gate_exps.") || name.contains(".ffn_up_exps.") {
        TensorRole::RoutedGateUp
    } else if name.contains(".ffn_down_exps.") {
        TensorRole::RoutedDown
    } else {
        TensorRole::Other
    }
}

/// Formats considered aggressively quantized, at 2 bits per weight or
/// below. The DS4 recipe never uses these outside the routed-expert path.
fn is_aggressive(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q2K
            | GgmlType::Iq1S
            | GgmlType::Iq1M
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq2S
            | GgmlType::Tq1_0
            | GgmlType::Tq2_0
    )
}

/// A tensor whose `ggml_type` doesn't match what the DS4 recipe expects for
/// its role.
#[derive(Debug, Clone)]
pub struct Ds4RecipeMismatch {
    pub tensor_name: String,
    pub role: TensorRole,
    pub actual_type: GgmlType,
    pub expected: &'static str,
}

/// Checks `tensors` against the DS4 asymmetric recipe, returning every
/// mismatch. An empty result means every tensor's format matches what its
/// role expects.
///
/// This is a policy check, not a correctness check: a GGUF using a different
/// but still reasonable asymmetric scheme reports mismatches here without
/// being wrong.
#[must_use]
pub fn check_ds4_recipe(tensors: &[TensorInfo]) -> Vec<Ds4RecipeMismatch> {
    let mut mismatches = Vec::new();
    for tensor in tensors {
        let role = classify_role(&tensor.name);
        let matches_recipe = match role {
            TensorRole::RoutedGateUp => tensor.ggml_type == GgmlType::Iq2Xxs,
            TensorRole::RoutedDown => tensor.ggml_type == GgmlType::Q2K,
            TensorRole::Other => !is_aggressive(tensor.ggml_type),
        };
        if !matches_recipe {
            let expected = match role {
                TensorRole::RoutedGateUp => "IQ2_XXS",
                TensorRole::RoutedDown => "Q2_K",
                TensorRole::Other => "not aggressively quantized (> 2 bits/weight)",
            };
            mismatches.push(Ds4RecipeMismatch {
                tensor_name: tensor.name.clone(),
                role,
                actual_type: tensor.ggml_type,
                expected,
            });
        }
    }
    mismatches
}

/// One-line-per-mismatch summary, for test and CLI output.
#[must_use]
pub fn format_mismatches(mismatches: &[Ds4RecipeMismatch]) -> String {
    use std::fmt::Write;

    if mismatches.is_empty() {
        return "matches the DS4 recipe: no mismatches found\n".to_string();
    }
    let mut out = String::new();
    for m in mismatches {
        let _ = writeln!(
            out,
            "{} ({:?}): actual {:?}, recipe expects {}",
            m.tensor_name, m.role, m.actual_type, m.expected
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(name: &str, ggml_type: GgmlType) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            shape: vec![1],
            ggml_type,
            offset: 0,
        }
    }

    #[test]
    fn a_file_following_the_recipe_reports_no_mismatches() {
        let tensors = vec![
            tensor("blk.0.ffn_gate_exps.weight", GgmlType::Iq2Xxs),
            tensor("blk.0.ffn_up_exps.weight", GgmlType::Iq2Xxs),
            tensor("blk.0.ffn_down_exps.weight", GgmlType::Q2K),
            tensor("blk.0.attn_q.weight", GgmlType::Q8_0),
            tensor("token_embd.weight", GgmlType::F16),
        ];
        assert!(check_ds4_recipe(&tensors).is_empty());
    }

    #[test]
    fn routed_gate_up_not_at_iq2_xxs_is_flagged() {
        let tensors = vec![tensor("blk.0.ffn_gate_exps.weight", GgmlType::Q2K)];
        let mismatches = check_ds4_recipe(&tensors);
        assert_eq!(mismatches.len(), 1);
        assert_eq!(mismatches[0].role, TensorRole::RoutedGateUp);
        assert_eq!(mismatches[0].actual_type, GgmlType::Q2K);
    }

    #[test]
    fn routed_down_not_at_q2_k_is_flagged() {
        let tensors = vec![tensor("blk.0.ffn_down_exps.weight", GgmlType::Q3K)];
        let mismatches = check_ds4_recipe(&tensors);
        assert_eq!(mismatches.len(), 1);
        assert_eq!(mismatches[0].role, TensorRole::RoutedDown);
    }

    #[test]
    fn aggressively_quantized_non_routed_tensor_is_flagged() {
        let tensors = vec![tensor("blk.0.attn_v.weight", GgmlType::Iq2Xxs)];
        let mismatches = check_ds4_recipe(&tensors);
        assert_eq!(mismatches.len(), 1);
        assert_eq!(mismatches[0].role, TensorRole::Other);
    }

    #[test]
    fn light_quantization_on_non_routed_tensor_is_fine() {
        let tensors = vec![
            tensor("blk.0.attn_v.weight", GgmlType::Q4K),
            tensor("output.weight", GgmlType::Q6K),
        ];
        assert!(check_ds4_recipe(&tensors).is_empty());
    }

    #[test]
    fn format_mismatches_reports_no_mismatches_message_when_empty() {
        assert!(format_mismatches(&[]).contains("no mismatches"));
    }

    /// The `OLMoE` fixture uses a `Q2_K`/`Q3_K`/`Q6_K` layout, not the DS4
    /// asymmetric split, so the checker must flag it rather than pass
    /// everything.
    #[test]
    #[ignore = "requires the ~2.56GB OLMoE GGUF file under models/"]
    fn real_olmoe_file_does_not_match_the_ds4_recipe() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
        let file = std::fs::File::open(&path).expect("open OLMoE GGUF");
        let gguf = crate::GgufFile::parse(std::io::BufReader::new(file)).expect("parse OLMoE GGUF");

        let mismatches = check_ds4_recipe(&gguf.tensors);
        println!("{}", format_mismatches(&mismatches));
        assert!(
            !mismatches.is_empty(),
            "OLMoE's real layout uses Q2_K/Q3_K/Q6_K, not the DS4 IQ2_XXS/Q2_K split — \
             an empty mismatch list here would mean the checker isn't actually checking anything"
        );
    }
}
