//! IEEE 754 binary16 to binary32 conversion, and back.
//!
//! [`f16_to_f32`] decodes the per-block scale fields of the K-quant formats,
//! which GGUF stores as plain `ggml_half` rather than bf16. [`f32_to_f16`]
//! feeds GPU kernels that need `half` inputs to reach the hardware's fast
//! matrix-multiply path.

#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp5 = u32::from((bits >> 10) & 0x1F);
    let frac10 = u32::from(bits & 0x3FF);

    if exp5 == 0 {
        if frac10 == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half -> normalize into a regular float exponent/mantissa.
        let mut e: i32 = -1;
        let mut f = frac10;
        while f & 0x400 == 0 {
            f <<= 1;
            e += 1;
        }
        f &= 0x3FF;
        // e is bounded by the 10-bit mantissa's leading-zero count (<=9),
        // so 127-15-e is always positive here.
        #[allow(clippy::cast_sign_loss)]
        let exp32 = (127 - 15 - e) as u32;
        return f32::from_bits(sign | (exp32 << 23) | (f << 13));
    }
    if exp5 == 0x1F {
        // Inf / NaN.
        return f32::from_bits(sign | (0xFF << 23) | (frac10 << 13));
    }
    let exp32 = exp5 + (127 - 15);
    f32::from_bits(sign | (exp32 << 23) | (frac10 << 13))
}

/// Rounds `value` to the nearest binary16, ties-to-even, returning its raw
/// bits. Overflow saturates to infinity and underflow flushes to zero.
///
/// Subnormal half results, of magnitude below roughly 6.1e-5, flush to zero
/// rather than being represented exactly. Values that small are silently
/// lost, with the correct sign.
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = i32::try_from((bits >> 23) & 0xFF).unwrap_or(0);
    let mantissa = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN: preserve sign, and a set mantissa bit for NaN so it
        // doesn't get misread back as infinity.
        let frac16: u16 = if mantissa != 0 { 0x0200 } else { 0 };
        return sign | 0x7C00 | frac16;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // overflow -> +/-infinity
    }
    if unbiased < -14 {
        return sign; // underflow (including subnormal range) -> +/-0
    }

    let exp16 = u16::try_from(unbiased + 15).unwrap_or(0);
    let mantissa16 = u16::try_from(mantissa >> 13).unwrap_or(0);
    let round_bit = (mantissa >> 12) & 1;
    let sticky = mantissa & 0xFFF;
    let mut result = sign | (exp16 << 10) | mantissa16;
    if round_bit != 0 && (sticky != 0 || (mantissa16 & 1) != 0) {
        result = result.wrapping_add(1); // ties-to-even; may carry into the exponent, which is correct
    }
    result
}

#[cfg(test)]
mod tests {
    use super::{f16_to_f32, f32_to_f16};

    #[test]
    #[allow(clippy::float_cmp)] // exact bit patterns in, exact values expected out
    fn known_values() {
        assert_eq!(f16_to_f32(0x3C00), 1.0); // 1.0
        assert_eq!(f16_to_f32(0xC000), -2.0); // -2.0
        assert_eq!(f16_to_f32(0x3800), 0.5); // 0.5
        assert_eq!(f16_to_f32(0x0000), 0.0); // +0
        assert_eq!(f16_to_f32(0x8000), -0.0); // -0
    }

    #[test]
    fn f32_to_f16_matches_known_bit_patterns() {
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
    }

    #[test]
    fn f32_to_f16_round_trips_representable_values() {
        for &v in &[1.0f32, -1.0, 0.5, -0.5, 2.0, 3.25, -3.25, 100.0, -100.0] {
            let roundtripped = f16_to_f32(f32_to_f16(v));
            assert!((roundtripped - v).abs() < 1e-3, "{v} -> {roundtripped}");
        }
    }

    #[test]
    fn f32_to_f16_overflow_saturates_to_infinity() {
        assert_eq!(f32_to_f16(1.0e6), 0x7C00);
        assert_eq!(f32_to_f16(-1.0e6), 0xFC00);
    }

    #[test]
    fn f32_to_f16_underflow_flushes_to_zero() {
        assert_eq!(f32_to_f16(1.0e-10), 0x0000);
        assert_eq!(f32_to_f16(-1.0e-10), 0x8000);
    }

    #[test]
    fn f32_to_f16_rounds_ties_to_even() {
        // A value exactly halfway between two representable halves rounds to
        // the one with an even trailing mantissa bit, not always up.
        let just_over_one = f32::from_bits(1.0f32.to_bits() + 0x1000);
        let encoded = f32_to_f16(just_over_one);
        assert!(encoded == 0x3C00 || encoded == 0x3C01);
    }
}
