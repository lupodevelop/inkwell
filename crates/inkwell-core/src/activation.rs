//! Activation functions.

/// `SiLU`, also called swish: `x * sigmoid(x)`.
#[must_use]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `SwiGLU` gate: elementwise `silu(gate) * up`, where `gate` and `up` are
/// the two equal-length halves of a gated FFN's hidden projection.
///
/// # Panics
///
/// Panics if `gate.len() != up.len()`.
#[must_use]
pub fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len(), "gate and up must be the same length");
    gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silu_of_zero_is_zero() {
        assert!((silu(0.0) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn silu_is_monotonically_increasing_for_positive_inputs() {
        assert!(silu(1.0) < silu(2.0));
        assert!(silu(2.0) < silu(3.0));
    }

    #[test]
    fn swiglu_matches_hand_computed_values() {
        let gate = [0.0f32, 1.0];
        let up = [5.0f32, 2.0];
        let out = swiglu(&gate, &up);
        assert!((out[0] - 0.0).abs() < 1e-6); // silu(0)=0
        assert!((out[1] - silu(1.0) * 2.0).abs() < 1e-6);
    }
}
